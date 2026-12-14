"""Write tests/fixtures/pitch_lab/fit_cases.json: inputs and the Python answers of labeling_app.checks.point_check.

The JS port (static/pitch_lab_fit.js) must reproduce these numbers (tests/test_pitch_lab_fit.cjs).
Inputs: clicks from the owner's benchmark corpora (benchmark/anchors, committed in the repo) and synthetic cases with a
known homography. Re-run after changing checks.py:  PYTHONPATH=src python tests/fixtures/pitch_lab/make_fit_fixtures.py
"""
import json
from pathlib import Path

import cv2
import numpy as np

from videoanalyst.calibration import compute_homographies
from videoanalyst.labeling_app import checks
from videoanalyst.labeling_app.checks import _fit, point_check
from videoanalyst.labeling_app.registry import catalog_for

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("fit_cases.json")
CATALOG = catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}})
CORPORA = ["20250412-miami-sharks-v-houston-sabercats-cam1-wide.manual-anchors.json",
           "260718-prea-cuba-v-hindu.manual-anchors.json"]


def swap_end(name):
    """Mirror image of a name: left/right ends swapped, touchlines kept (what W-FIT-3 must catch)."""
    if name.startswith("goal_post_"):
        return {"a": "goal_post_c", "b": "goal_post_d", "c": "goal_post_a", "d": "goal_post_b"}[name[-1]]
    x, y = name.split("_x_")
    if x.endswith("_a"):
        x = x[:-2] + "_b"
    elif x.endswith("_b"):
        x = x[:-2] + "_a"
    return f"{x}_x_{y}"


def orientation(points):
    """+1 / -1 / 0: handedness of the pixel->pitch fit at the clicks' centroid (same rule as the JS)."""
    known = [p for p in points if CATALOG.get(p["name"], {}).get("pitch")]
    pixels = [(p["pixel"]["x"], p["pixel"]["y"]) for p in known]
    pitch = [(CATALOG[p["name"]]["pitch"]["x"], CATALOG[p["name"]]["pitch"]["y"]) for p in known]
    m = _fit(pixels, pitch) if len(known) >= 4 else None
    if m is None:
        return 0, None
    m = np.array(m)
    c = np.mean(np.array(pixels), axis=0)
    w = m[2] @ [c[0], c[1], 1.0]
    v = np.linalg.det(m) / w ** 3
    return (1 if v > 0 else -1 if v < 0 else 0), m.tolist()


def converged_homographies(pixel_points, pitch_points):
    """calibration.compute_homographies, but with the LM refinement run to convergence (OpenCV stops after 10 steps).

    Refined in normalised coordinates (centroid 0, mean distance sqrt 2; one scale per side, so the minimiser of the
    pitch-space error is unchanged), because raw pixel coordinates leave the solver short of full precision.
    """
    from scipy.optimize import least_squares
    pixel_to_pitch = np.array(compute_homographies(pixel_points, pitch_points)[0])
    # cv2.findHomography works on float32 copies of the points; the refinement uses the same copies.
    src = np.array(pixel_points, np.float32).astype(float)
    dst = np.array(pitch_points, np.float32).astype(float)
    if len(src) > 4:
        def normaliser(pts):
            c = pts.mean(axis=0)
            s = np.sqrt(2) / np.mean(np.hypot(*(pts - c).T))
            return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
        ts, td = normaliser(src), normaliser(dst)
        hom = lambda m, pts: (lambda q: q[:, :2] / q[:, 2:])(np.c_[pts, np.ones(len(pts))] @ m.T)
        nsrc, ndst = hom(ts, src), hom(td, dst)
        start = td @ pixel_to_pitch @ np.linalg.inv(ts)
        start = start / start[2, 2]

        def res(h):
            return (hom(np.append(h, 1.0).reshape(3, 3), nsrc) - ndst).ravel()
        fit = least_squares(res, start.ravel()[:8], method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
        pixel_to_pitch = np.linalg.inv(td) @ np.append(fit.x, 1.0).reshape(3, 3) @ ts
        pixel_to_pitch = pixel_to_pitch / pixel_to_pitch[2, 2]
    return pixel_to_pitch.tolist(), None, None


def numbers(check):
    return {k: check.get(k) for k in ("status", "n", "n_unknown_position", "worst", "worst_metric", "rms_fit_m", "points")}


def case(label, points, expect_orientation=None):
    sign, matrix = orientation(points)
    raw = numbers(point_check(points, CATALOG))
    checks.compute_homographies = converged_homographies   # same checks.py code path, converged solver
    try:
        converged = numbers(point_check(points, CATALOG))
    finally:
        checks.compute_homographies = compute_homographies
    return {"label": label, "points": points, "python": raw, "python_converged": converged, "orientation": sign,
            "matrix": matrix, "expect_orientation": expect_orientation}


def corpus_cases():
    out = []
    for fname in CORPORA:
        data = json.loads((ROOT / "benchmark" / "anchors" / fname).read_text(encoding="utf-8"))
        for k, anchor in enumerate(data["anchors"][:5]):
            pts = [{"name": i["name"], "pixel": {"x": float(i["pixel"]["x"]), "y": float(i["pixel"]["y"])}}
                   for i in anchor["intersections"] if i["name"] in CATALOG and CATALOG[i["name"]]["pitch"]][:9]
            tag = f"{fname[:12]}#{k}"
            out.append(case(f"corpus {tag} ({len(pts)} pts)", pts, 1))
            out.append(case(f"corpus {tag} first 5", pts[:5]))
            out.append(case(f"corpus {tag} mirrored", [{**p, "name": swap_end(p["name"])} for p in pts], -1))
    return out


def synthetic_cases():
    pitch_q = np.float32([[0, 0], [100, 0], [100, 70], [0, 70]])
    image_q = np.float32([[300, 250], [1620, 250], [1900, 900], [20, 900]])
    to_pixel = cv2.getPerspectiveTransform(pitch_q, image_q)
    rng = np.random.default_rng(7)

    def px(name, noise=0.0, shift=(0.0, 0.0)):
        p = CATALOG[name]["pitch"]
        v = to_pixel @ np.array([p["x"] + shift[0], p["y"] + shift[1], 1.0])
        x, y = v[0] / v[2] + rng.normal(0, noise), v[1] / v[2] + rng.normal(0, noise)
        return {"name": name, "pixel": {"x": round(float(x), 2), "y": round(float(y), 2)}}

    eight = ["halfway_x_touchline_a", "twenty_two_a_x_touchline_a", "ten_m_b_x_touchline_a", "halfway_x_fifteen_m_touch_a",
             "twenty_two_a_x_fifteen_m_touch_a", "ten_m_b_x_fifteen_m_touch_b", "halfway_x_touchline_b", "goal_post_c"]
    out = [case("synthetic exact 8", [px(n) for n in eight], 1),
           case("synthetic noisy 8", [px(n, 1.5) for n in eight], 1),
           case("synthetic 4 points", [px(n) for n in eight[:4]]),
           case("synthetic 3 points", [px(n) for n in eight[:3]]),
           case("synthetic 5, one 3 m off", [px(n, 0.8) for n in eight[:4]] + [px(eight[4], 0.8, (3.0, 0.0))]),
           case("synthetic 6, one 3 m off", [px(n, 0.8) for n in eight[:5]] + [px(eight[5], 0.8, (0.0, 3.0))]),
           case("synthetic 8, wrong name (10 m called 22)",
                [px(n, 0.8) for n in eight[:7]] + [{**px("ten_m_a_x_touchline_a", 0.8), "name": "twenty_two_a_x_touchline_b"}]),
           case("synthetic all on far touchline", [px(n) for n in ["goal_line_a_x_touchline_a", "twenty_two_a_x_touchline_a",
                                                                     "ten_m_a_x_touchline_a", "halfway_x_touchline_a",
                                                                     "ten_m_b_x_touchline_a"]]),
           case("synthetic 4 with three collinear", [px(n) for n in ["twenty_two_a_x_touchline_a", "halfway_x_touchline_a",
                                                                       "ten_m_b_x_touchline_a", "halfway_x_touchline_b"]]),
           case("synthetic with unknown-position point", [px(n, 0.5) for n in eight[:6]]
                + [{"name": "dead_ball_line_a_x_touchline_a", "pixel": {"x": 100.0, "y": 300.0}}])]
    return out


def main():
    catalog = {k: {"pitch": v["pitch"], "kind": v["kind"], "x_line": v["x_line"], "y_line": v["y_line"]}
               for k, v in CATALOG.items()}
    cases = corpus_cases() + synthetic_cases()
    OUT.write_text(json.dumps({"catalog": catalog, "cases": cases}, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
