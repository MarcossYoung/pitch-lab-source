"""Preview video of tracked, positioned players: source frame with role-coloured boxes on the left, 2D pitch map on the right."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLORS = {"team0": (255, 200, 0), "team1": (240, 240, 240), "player": (0, 220, 255), "referee": (255, 0, 255), "contact": (0, 140, 255), "touchline": (150, 150, 150), "outside": (0, 0, 255)}
MAP_W, MAP_H = 620, 380
X0, X1, Y0, Y1 = -8.0, 108.0, -2.0, 72.0


def to_map(x, y):
    return int((x - X0) / (X1 - X0) * MAP_W), int((y - Y0) / (Y1 - Y0) * MAP_H)


def draw_pitch(bounds):
    img = np.full((MAP_H, MAP_W, 3), (60, 110, 50), np.uint8)
    a, b = bounds[0], bounds[1]
    cv2.rectangle(img, to_map(a, 0), to_map(b, 70), (90, 150, 80), -1)
    cv2.rectangle(img, to_map(0, 0), to_map(100, 70), (70, 125, 60), -1)
    for x in (0, 22, 40, 50, 60, 78, 100):
        cv2.line(img, to_map(x, 0), to_map(x, 70), (235, 235, 235), 2 if x in (0, 50, 100) else 1)
    for y in (0, 70):
        cv2.line(img, to_map(a, y), to_map(b, y), (235, 235, 235), 2)
    cv2.rectangle(img, to_map(a, 0), to_map(b, 70), (235, 235, 235), 1)
    return img


def render(positions_path, frames_manifest, output, fps=5.0, banner=()):
    """Rows without positions (no `pitch_bounds_m` in the file) give a boxes-only preview with an empty map panel.
    `banner` lines are written on every frame (run labels such as "MANUAL-ASSISTED")."""
    data = json.loads(Path(positions_path).read_text(encoding="utf-8"))
    bounds = data.get("pitch_bounds_m")
    manifest = json.loads(Path(frames_manifest).read_text(encoding="utf-8"))
    frame_files = [Path(frames_manifest).parent / f["path"] if not Path(f["path"]).is_absolute() else Path(f["path"]) for f in manifest["frames"]]
    if not frame_files[0].exists():                        # manifests written by ingest store paths relative to the project root
        frame_files = [Path(f["path"]) for f in manifest["frames"]]
    by_frame = {}
    for r in data["tracks"]:
        by_frame.setdefault(r["frame_index"], []).append(r)
    if bounds is None:
        base = np.zeros((MAP_H, MAP_W, 3), np.uint8)
        cv2.putText(base, "NO PITCH POSITIONS (no usable camera input)", (40, MAP_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    else:
        base = draw_pitch(bounds)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280 + MAP_W, 720))
    if not writer.isOpened():
        raise RuntimeError("Could not open video writer")
    for index, path in enumerate(frame_files):
        image = cv2.imread(str(path))
        if image is None:
            continue
        scale = 1280 / image.shape[1]
        image = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
        pitch = base.copy()
        counts = {"player": 0, "team0": 0, "team1": 0, "referee": 0, "contact": 0, "touchline": 0}
        for r in by_frame.get(index, []):
            x1, y1, x2, y2 = (int(v * scale) for v in r["bbox_xyxy"])
            role = r.get("role_hint", "pitch_participant")
            kind = "touchline" if role == "touchline_person" else "contact" if role == "contact_group" else "referee" if role == "referee" else f"team{r['team']}" if r.get("team") in (0, 1) else "player"
            color = COLORS[kind]
            if r["pitch_state"] == "outside":
                color = COLORS["outside"]
            counts[kind] += 1
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2 if kind != "touchline" else 1)
            if kind in ("player", "referee", "team0", "team1") and r.get("segment_id"):
                cv2.putText(image, str(r["segment_id"]), (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            if r["position_status"] == "projected":
                p = to_map(r["x_m"], r["y_m"])
                if 0 <= p[0] < MAP_W and 0 <= p[1] < MAP_H:
                    if kind == "contact":
                        cv2.circle(pitch, p, 5, color, 1)
                    elif kind == "touchline":
                        cv2.circle(pitch, p, 3, color, -1)
                    else:
                        cv2.circle(pitch, p, 5, color, -1)
                        cv2.circle(pitch, p, 6, (255, 255, 255) if r["pitch_state"] == "inside" else COLORS["outside"], 1)
        t = (frame_files and manifest["frames"][index].get("timestamp_seconds"))
        panel = np.zeros((720, MAP_W, 3), np.uint8)
        panel[20:20 + MAP_H] = pitch
        lines = [f"t = {t:.1f} s", "yellow  player, no team verdict", "cyan   team 0 (identity kept)", "white  team 1 (identity kept)", "magenta referee (non-team kit)", "orange  contact (no identity)", "grey    touchline person", "red ring outside pitch (2 m margin)",
                 f"in frame: {counts['team0']} t0, {counts['team1']} t1, {counts['player']} no verdict, {counts['referee']} ref, {counts['contact']} contact, {counts['touchline']} touchline"]
        for k, text in enumerate(lines):
            cv2.putText(panel, text, (12, 20 + MAP_H + 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        for k, text in enumerate(banner):
            (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(image, (6, 6 + 26 * k), (18 + width, 32 + 26 * k), (0, 0, 0), -1)
            cv2.putText(image, text, (12, 25 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(np.hstack([image, panel]))
    writer.release()
    return {"frames": len(frame_files), "output": str(output)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--positions", type=Path, required=True); p.add_argument("--frames-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--fps", type=float, default=5.0)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("Output exists; choose a new path")
    print(json.dumps(render(a.positions, a.frames_manifest, a.output, a.fps)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
