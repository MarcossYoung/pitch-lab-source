"""Pitch Lab end to end: synthetic match video -> the built page in headless Chrome/Edge -> zip -> ingest_contribution.py.

The video is a drawn rugby pitch seen through a KNOWN homography with moving players, written as H.264 MP4 by OpenCV.
tests/test_pitch_lab_browser.cjs drives the page with real mouse and key events (DevTools protocol, no npm packages),
clicks the landmark pixels computed from that homography, exports the zip, and checks the page never scrolls at several
window sizes. The zip is then ingested into a scratch --root (tmp_path, never output/labeling_app).
Screenshots of every step at 1366x768 go to output/pitch_lab/screens/ (PITCH_LAB_SCREENS=0 turns that off).
"""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_pitch_lab_page  # noqa: E402

from videoanalyst.labeling_app.registry import catalog_for  # noqa: E402

W, H, FPS, SECONDS = 1280, 720, 25, 90
CATALOG = catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}})
# pitch corners (0,0) (100,0) (100,70) (0,70) -> image: far touchline across the top, near touchline at the bottom.
CAMERA = cv2.getPerspectiveTransform(np.float32([[0, 0], [100, 0], [100, 70], [0, 70]]),
                                     np.float32([[160, 190], [1120, 190], [1420, 690], [-140, 690]]))
X_M = [0, 5, 22, 40, 50, 60, 78, 95, 100]
Y_M = [0, 5, 15, 55, 65, 70]
DASHED_X, DASHED_Y = {5, 40, 60, 95}, {5, 15, 55, 65}
# Clicked on every labelled frame: spread along and across the pitch, all well inside the picture.
CLICKS = ["halfway_x_touchline_a", "twenty_two_a_x_touchline_a", "twenty_two_b_x_touchline_a", "halfway_x_fifteen_m_touch_b",
          "twenty_two_a_x_fifteen_m_touch_b", "ten_m_b_x_fifteen_m_touch_a", "halfway_x_touchline_b"]

# Pitch spots (metres) marked as players and measured on the results screen.
MARKS = [(40, 12), (41, 25), (39, 34), (40, 52), (50, 16), (52, 30), (51, 47), (22, 40), (40, 40)]


def chrome_path():
    for p in (Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
              Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")):
        if p.is_file():
            return p
    return None


def project(x, y):
    v = CAMERA @ np.array([x, y, 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def pitch_background():
    rng = np.random.default_rng(5)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (95, 85, 70)  # stands (BGR)
    grass = np.array([project(x, y) for x, y in [(-12, -6), (112, -6), (112, 80), (-12, 80)]], np.int32)
    cv2.fillPoly(img, [grass], (48, 120, 52))
    for i in range(12):  # mowing stripes
        x0, x1 = -10 + i * 10, -5 + i * 10
        band = np.array([project(x, y) for x, y in [(x0, -6), (x1, -6), (x1, 80), (x0, 80)]], np.int32)
        cv2.fillPoly(img, [band], (40, 108, 44))
    noise = rng.normal(0, 7, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def seg(a, b, dashed):
        n = 30 if dashed else 1
        for k in range(n):
            if dashed and k % 2:
                continue
            p = project(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
            q = project(a[0] + (b[0] - a[0]) * (k + 1) / n, a[1] + (b[1] - a[1]) * (k + 1) / n)
            cv2.line(img, (round(p[0] * 16), round(p[1] * 16)), (round(q[0] * 16), round(q[1] * 16)), (245, 248, 245), 3,
                     cv2.LINE_AA, shift=4)
    for x in X_M:
        seg((x, 0), (x, 70), x in DASHED_X)
    for y in Y_M:
        seg((0, y), (100, y), y in DASHED_Y)
    for x in (0, 100):
        for y in (32.2, 37.8):
            bx, by = project(x, y)
            cv2.line(img, (round(bx), round(by)), (round(bx), round(by - 110)), (250, 250, 250), 4)
    return img


def make_video(path):
    """H.264 (OpenCV 'avc1') MP4 with 14 players running about; the camera never moves."""
    base = pitch_background()
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    assert writer.isOpened(), "OpenCV cannot write H.264 here"
    rng = np.random.default_rng(9)
    start = rng.uniform([10, 5], [90, 65], (14, 2))
    speed = rng.uniform(-0.25, 0.25, (14, 2))
    for i in range(FPS * SECONDS):
        frame = base.copy()
        for k, (p, v) in enumerate(zip(start, speed)):
            x, y = (p + v * i) % [100, 70]
            fx, fy = project(x, y)
            h = 10 + 26 * (fy - 190) / 500
            colour = (40, 40, 200) if k % 2 else (200, 160, 30)
            cv2.rectangle(frame, (int(fx - h / 4), int(fy - h)), (int(fx + h / 4), int(fy)), colour, -1)
        writer.write(frame)
    writer.release()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    chrome, node = chrome_path(), shutil.which("node")
    if not chrome or not node:
        pytest.skip("needs node and Chrome or Edge")
    work = tmp_path_factory.mktemp("pitch_lab_e2e")
    video = work / "synthetic-match.mp4"
    make_video(video)
    page, _, _ = build_pitch_lab_page.build(work / "pitch-lab.html")
    truth = {"width": W, "height": H, "clicks": {n: project(CATALOG[n]["pitch"]["x"], CATALOG[n]["pitch"]["y"]) for n in CLICKS},
             "marks": {f"{x},{y}": project(x, y) for x, y in MARKS}}
    (work / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    screens = ROOT / "output" / "pitch_lab" / "screens" if os.environ.get("PITCH_LAB_SCREENS", "1") != "0" else work / "screens"
    screens.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([node, str(ROOT / "tests" / "test_pitch_lab_browser.cjs"), str(chrome), str(page), str(video),
                           str(work / "truth.json"), str(work), str(screens)],
                          capture_output=True, text=True, timeout=900)
    print(proc.stdout[-6000:], proc.stderr[-6000:])
    assert proc.returncode == 0, proc.stderr[-4000:] or proc.stdout[-4000:]
    zips = sorted((work / "downloads").glob("pitchlab-*.zip"))
    assert len(zips) == 1, list((work / "downloads").iterdir())
    return {"work": work, "zip": zips[0], "stdout": proc.stdout, "truth": truth}


def test_the_zip_follows_contribution_v1(run):
    with zipfile.ZipFile(run["zip"]) as zf:
        names = set(zf.namelist())
        labels = json.loads(zf.read("labels.json"))
        sampler = json.loads(zf.read("sampler.json"))
    assert {"labels.json", "consent.json", "sampler.json"} <= names
    assert "players.json" in names, "players marked on the results screen are sent"
    assert all(n in ("labels.json", "consent.json", "sampler.json", "players.json", "frames/") or n.startswith("frames/f") for n in names)
    assert len(labels["frames"]) >= 2
    for frame in labels["frames"]:
        assert (frame["width"], frame["height"]) == (W, H)
        assert len(frame["points"]) == len(CLICKS)
        for p in frame["points"]:   # clicks land on the known landmark pixels (screen -> image rounding only)
            x, y = run["truth"]["clicks"][p["name"]]
            assert abs(p["pixel"]["x"] - x) < 1.5 and abs(p["pixel"]["y"] - y) < 1.5, p
        fit = frame["fit"]   # the page's own camera fit, in pitch metres (docs/CONTRIBUTION_FORMAT.md)
        assert fit["status"] == "checked" and fit["n_points"] == len(CLICKS) and fit["rms_m"] < 0.3, fit
        for p in frame["points"]:   # image -> pitch lands on the catalog metres
            m = np.array(fit["image_to_pitch_homography"])
            v = m @ [p["pixel"]["x"], p["pixel"]["y"], 1.0]
            want = CATALOG[p["name"]]["pitch"]
            assert abs(v[0] / v[2] - want["x"]) < 0.5 and abs(v[1] / v[2] - want["y"]) < 0.5, (p, fit)
    session = sampler["session"]
    assert session["video"]["width"] == W and session["practice"]["right"] >= 4
    assert any(s["reason"] for s in session["skips"]), "the skipped frame's reason is recorded"


def test_the_zip_ingests_with_a_good_fit(run, tmp_path):
    scratch = tmp_path / "scratch-root"   # never the live output/labeling_app
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "ingest_contribution.py"), str(run["zip"]), "--root", str(scratch)],
                          capture_output=True, text=True, env=env, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads(proc.stdout)
    assert result["status"] == "ingested" and result["review_status"] == "ok", result
    report = json.loads((scratch / "matches" / result["match_id"] / "intake-report.json").read_text(encoding="utf-8"))
    usable = [f for f in report["frames"] if f["status"] == "usable"]
    assert len(usable) >= 2 and all(f["fit_rms_m"] < 0.3 for f in usable), report["frames"]
    assert all(f["exported_fit"]["agrees"] is True for f in usable), report["frames"]   # the page's fit matches our refit
