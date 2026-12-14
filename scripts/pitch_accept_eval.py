"""Apply the accept/refuse step to saved predictions and grade accepted frames against manual clicks.

Usage: pitch_accept_eval.py <predictions.json> [<predictions.json> ...] [--sweep] [--out report.json]
A "wrong accept" is an accepted frame whose median error on the clicked points is over 40 px (at 1920 width).
Use --sweep on development frames only, never on a holdout match.
"""
import argparse, itertools, json
from pathlib import Path

import numpy as np

from videoanalyst.pitch_accept import AcceptSettings, accept_frame, grade_frame

WRONG_PX = 40.0


def run(frames, settings):
    rows, px, m = [], [], []
    for f in frames:
        result = accept_frame(f["predictions"], f["width"], f["height"], settings)
        row = {"frame_index": f["frame_index"], "status": result["status"], "reason": result["reason"],
               "candidates": result["candidates"], "inliers": result["inliers"]}
        if result["status"] == "accepted":
            g = grade_frame(result, f["labels"], f["width"])
            row.update(median_px=float(np.median(g["pixel_errors"])), median_m=float(np.median(g["metre_errors"])),
                       clicked=g["clicked_points"])
            row["wrong"] = row["median_px"] > WRONG_PX
            px += g["pixel_errors"]
            m += g["metre_errors"]
        rows.append(row)
    acc = [r for r in rows if r["status"] == "accepted"]
    summary = {"frames": len(rows), "accepted": len(acc), "wrong_accepts": sum(r["wrong"] for r in acc)}
    if px:
        summary.update(median_px=round(float(np.median(px)), 1), p95_px=round(float(np.percentile(px, 95)), 1),
                       points_over_40px=round(float(np.mean(np.array(px) > WRONG_PX)), 3),
                       median_m=round(float(np.median(m)), 2), p95_m=round(float(np.percentile(m, 95)), 2))
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", nargs="+", type=Path)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    frames = [f for p in a.predictions for f in json.loads(p.read_text(encoding="utf-8"))["frames"]]
    if a.sweep:
        for score, ransac, inliers, fraction in itertools.product((0.5, 0.6, 0.7, 0.8), (12.0, 20.0, 30.0),
                                                                   (5, 6, 8), (0.4, 0.5, 0.65)):
            s, _ = run(frames, AcceptSettings(score, ransac, inliers, fraction))
            print(json.dumps({"set": [score, ransac, inliers, fraction], **s}))
        return
    summary, rows = run(frames, AcceptSettings())
    print(json.dumps(summary))
    for r in rows:
        print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}))
    if a.out:
        if a.out.exists():
            raise SystemExit("output exists")
        a.out.write_text(json.dumps({"summary": summary, "frames": rows, "inputs": [str(p) for p in a.predictions]},
                                    indent=1), encoding="utf-8")


main()
