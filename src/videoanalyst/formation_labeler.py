"""Label ruck / maul / scrum / lineout boxes on our own footage (roadmap M4). A human draws every box.

build:  write a standalone labeling page for a frames manifest (every Nth frame), optionally showing detector
        output as dashed suggestions the labeler accepts or ignores.
export: turn the page's exported JSON into a YOLO dataset folder (images/, labels/, data.yaml).
Class ids match `pilot-v4-formations` (player 0, referee 1, ball 2, ruck 3, maul 4, scrum 5, lineout 6), so the
labels can be merged straight into that set. A frame the labeler marked reviewed with no boxes is a real negative.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

FORMATIONS = {"ruck": 3, "maul": 4, "scrum": 5, "lineout": 6}
ALL_NAMES = ["player", "referee", "ball", "ruck", "maul", "scrum", "lineout"]
TEMPLATE = Path(__file__).with_name("formation_labeler.html")


def pick_frames(frames, stride):
    return frames[::max(1, stride)]


def suggestions_by_frame(detections_path, min_conf):
    """frame_index -> [{cls, box, conf}] for formation classes only."""
    data = json.loads(Path(detections_path).read_text(encoding="utf-8"))
    out = {}
    for d in data["detections"]:
        if d["class_name"] in FORMATIONS and d["confidence"] >= min_conf:
            out.setdefault(d["frame_index"], []).append(
                {"cls": d["class_name"], "box": [round(v, 1) for v in d["bbox_xyxy"]], "conf": round(d["confidence"], 3)})
    return out


def build_page(manifest_path, output_dir, stride=5, detections=None, min_conf=0.05):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sugg = suggestions_by_frame(detections, min_conf) if detections else {}
    frames = []
    for i, f in enumerate(manifest["frames"]):
        if i % max(1, stride):
            continue
        frames.append({"id": Path(f["path"]).name, "src": Path(os.path.relpath(f["path"], out_dir)).as_posix(),
                       "t": f["timestamp_seconds"], "suggest": sugg.get(i, [])})
    meta = manifest.get("metadata", {})
    payload = {"classes": list(FORMATIONS), "frames": frames, "width": meta.get("width"), "height": meta.get("height"),
               "manifest": str(manifest_path)}
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(payload))
    page = out_dir / "index.html"
    page.write_text(html, encoding="utf-8")
    return page, len(frames)


def export_yolo(labels_path, output_dir, manifest_path=None):
    """Write YOLO files for every reviewed frame. Unreviewed frames are skipped, never treated as empty."""
    data = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    out = Path(output_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    base = Path(labels_path).parent
    counts = {n: 0 for n in FORMATIONS}
    reviewed = empty = 0
    for fr in data["frames"]:
        if not fr.get("reviewed"):
            continue
        reviewed += 1
        w, h = fr["w"], fr["h"]
        lines = []
        for b in fr["boxes"]:
            x1, y1, x2, y2 = b["box"]
            x1, x2 = sorted((max(0, x1), min(w, x2)))
            y1, y2 = sorted((max(0, y1), min(h, y2)))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            lines.append(f"{FORMATIONS[b['cls']]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            counts[b["cls"]] += 1
        empty += not lines
        stem = Path(fr["id"]).stem
        src = (base / fr["src"]).resolve()
        if src.exists():
            shutil.copy2(src, out / "images" / fr["id"])
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    (out / "data.yaml").write_text(f"path: .\ntrain: images\nval: images\nnc: {len(ALL_NAMES)}\nnames: {ALL_NAMES}\n", encoding="utf-8")
    summary = {"frames_reviewed": reviewed, "frames_without_formation": empty, "instances": counts,
               "note": "only formation classes are labeled; player/referee/ball are not present in these files"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("manifest")
    b.add_argument("output_dir")
    b.add_argument("--stride", type=int, default=5, help="label every Nth manifest frame (5 = every 1 s at 5 fps)")
    b.add_argument("--detections", help="detections JSON (detect_formations.py output) to show as suggestions")
    b.add_argument("--min-conf", type=float, default=0.05)
    e = sub.add_parser("export")
    e.add_argument("labels_json")
    e.add_argument("output_dir")
    a = ap.parse_args()
    if a.cmd == "build":
        page, n = build_page(a.manifest, a.output_dir, a.stride, a.detections, a.min_conf)
        print(f"{n} frames -> {page}")
    else:
        print(json.dumps(export_yolo(a.labels_json, a.output_dir), indent=1))


if __name__ == "__main__":
    main()
