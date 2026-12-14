"""Run one Hindu v Cuba clip up to a blind team review: frames, tracking, contact cut, (camera gate if >= 2 anchors),
team colour without positions, frozen predictions, blind page. Same steps and settings as docs/HINDU_CUBA_RUN.md.
Usage (repo root, project .venv): python scripts/run_team_review_clip.py <start_s> <end_s>
Writes only under output/clip_hindu_<start>_<end>/ (and refuses to reuse an existing folder).
"""
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ANCHOR_SEARCH_PAD = 150     # frames; same as videoanalyst.pitch_prefilter.ANCHOR_SEARCH_PAD

VIDEO = "data/HinduVSCuba/260718 PREA CUBA vs. Hindu.mov"
CORPUS = "benchmark/anchors/260718-prea-cuba-v-hindu.manual-anchors.json"
MODEL = "output/finetune/e1-v8s-1280/best.pt"


def main():
    start, end = int(sys.argv[1]), int(sys.argv[2])
    out = Path(f"output/clip_hindu_{start}_{end}")
    if out.exists():
        raise SystemExit(f"{out} exists; not reusing it")
    for d in ("00_camera", "01_tracks", "02_contact_cut", "04_teams"):
        (out / d).mkdir(parents=True)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(["src", "scripts"]), "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    status = {"clip": [start, end]}

    def run(step, *args, required=True):
        log = out / f"{step}.log"
        with log.open("w", encoding="utf-8") as fh:
            code = subprocess.run([sys.executable, *map(str, args)], env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        status[step] = "ok" if code == 0 else f"failed ({code}), see {log}"
        (out / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
        print(step, status[step], flush=True)
        if code and required:
            raise SystemExit(1)

    manifest = out / "frames/manifest.json"
    tracks, cut = out / "01_tracks/tracks.json", out / "02_contact_cut/tracks-contact.json"
    run("ingest", "-m", "videoanalyst.ingest", VIDEO, "--sample-fps", 5, "--start-seconds", start, "--duration-seconds", end - start, "--output-dir", out / "frames")
    run("tracking", "-m", "videoanalyst.tracking", manifest, "--output-json", tracks, "--model", MODEL, "--image-size", 1280, "--classes", 0, 1)
    run("contact", "-m", "videoanalyst.track_contact", "--tracks", tracks, "--output", cut)

    anchors = [int(a["frame_index"]) for a in json.loads(Path(CORPUS).read_text(encoding="utf-8"))["anchors"]
               if start <= a["frame_time_seconds"] <= end]
    status["anchors_in_window"] = len(anchors)
    if len(anchors) >= 2:       # camera is diagnostic here: the team test does not use it, and positions need in-goal depths
        # The chain must seek where the ingest sought, or its frame numbers show different pictures from the tracked samples. Anchor
        # numbers come from direct seeks and are placed by picture at calibration, so the end is padded.
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        first = int(round(meta["start_seconds"] * meta["metadata"]["fps"]))
        last = max(meta["frames"][-1]["source_frame_index"], max(anchors) + ANCHOR_SEARCH_PAD)
        cache, chain = out / "00_camera/native-cache.json", out / "00_camera/chain.json"
        run("camera_cache", "-m", "videoanalyst.tracking_proxy", "cache", "--video", VIDEO, "--first-frame", first, "--last-frame", last,
            "--model", MODEL, "--imgsz", 1280, "--conf", 0.10, "--classes", 0, 1, "--agnostic-nms", "--output", cache, required=False)
        if status["camera_cache"] == "ok":
            run("camera_chain", "-m", "videoanalyst.clip_camera", "chain", "--video", VIDEO, "--first-frame", first, "--last-frame", last,
                "--step", 1, "--detections-cache", cache, "--output", chain, required=False)
        if status.get("camera_chain") == "ok":
            run("camera_calibrate", "-m", "videoanalyst.clip_camera", "calibrate", "--chain", chain, "--corpus", CORPUS,
                "--output-dir", out / "00_camera/cal-1", "--video", VIDEO, "--frames-manifest", manifest, required=False)

    from videoanalyst.track_positions import roles_without_camera
    data = json.loads(cut.read_text(encoding="utf-8"))
    rows = roles_without_camera(data["tracks"])
    team_input, teams = out / "04_teams/input-no-camera.json", out / "04_teams/teams-v1-no-camera.json"
    team_input.write_text(json.dumps({**data, "tracks": rows, "note": "NO CAMERA: no touchline-person filter. Team test input only."}), encoding="utf-8")
    run("teams", "-m", "videoanalyst.team_colour", "--positions", team_input, "--frames-manifest", manifest, "--output", teams)
    run("freeze", "scripts/score_blind_teams.py", "freeze", teams, manifest, out / "04_teams/predictions-frozen-v1.json")
    run("blind_page", "-m", "videoanalyst.team_review", "blind", cut, manifest, out / "08_team_review", "--team-names", "Cream hoops", "Navy / pale blue")

    noncontact = [r for r in json.loads(teams.read_text(encoding="utf-8"))["tracks"] if r["role_hint"] != "contact_group"]
    heights = sorted(r["bbox_xyxy"][3] - r["bbox_xyxy"][1] for r in noncontact)
    status.update(
        frames=len(json.loads(manifest.read_text(encoding="utf-8"))["frames"]),
        observations=len(rows), contact_share=round(sum(r["role_hint"] == "contact_group" for r in rows) / len(rows), 3),
        median_box_height_px=round(heights[len(heights) // 2], 1), share_under_40px=round(sum(h < 40 for h in heights) / len(heights), 3),
        colour_unassigned_share=round(sum(r.get("team") is None for r in noncontact) / len(noncontact), 3),
        review_segments=int((out / "blind_page.log").read_text(encoding="utf-8").split()[0]))
    if (out / "00_camera/cal-1/cameras.json").exists():
        cameras = json.loads((out / "00_camera/cal-1/cameras.json").read_text(encoding="utf-8"))["frames"]
        status["camera_statuses"] = dict(Counter(v["status"] for v in cameras.values()))
    (out / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    print(json.dumps(status))


if __name__ == "__main__":
    main()
