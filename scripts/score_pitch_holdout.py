"""Score a Kaggle-runner checkpoint on a locked holdout manifest (CPU). Refuses to overwrite.

Usage: score_pitch_holdout.py <checkpoint.pt> <holdout manifest.json> <out.json> [overlay.png]
Errors are in pixels at 1920 width, on clicked points only (this does not test whether the model knows a point is visible).
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np
import torch

from videoanalyst.pitch_dataset import load_split

runner = {}
exec(compile(Path(__file__).with_name("kaggle_pitch_run.py").read_text().replace("\n\nmain()\n", "\n"), "runner", "exec"), runner)

ckpt_path, manifest, out = sys.argv[1:4]
if Path(out).exists():
    raise SystemExit("output exists")
ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
m, samples = load_split(manifest, "test")
assert ck["classes"] == m["classes"]
n = len(ck["classes"])
torch.set_num_threads(4)
model = runner["PretrainedNet"](n, None) if ck.get("backbone") == "resnet18" else runner["Net"](n)
model.load_state_dict(ck["state_dict"])
model.eval()

frames, errors, base, tiles = [], [], [], []
total = unseen = 0
for s in samples:
    with torch.no_grad():
        logits = model(runner["read"](s["image"], ck["size"])[None])[0]
    hh, ww = logits.shape[-2:]
    idx = logits.flatten(-2).argmax(-1)
    k = 1920 / s["width"]
    points = []
    for l in s["labels"]:
        if not l["supervised"]:
            continue
        total += 1
        c = l["class_id"]
        if ck["prior"][c] is None:
            unseen += 1
            continue
        pred = np.array([((idx[c] % ww).item() + .5) * s["width"] / ww - .5, ((idx[c] // ww).item() + .5) * s["height"] / hh - .5])
        truth = np.array([l["pixel"]["x"], l["pixel"]["y"]])
        e = float(np.linalg.norm(pred - truth)) * k
        errors.append(e)
        base.append(float(np.linalg.norm(np.array(ck["prior"][c]) * [s["width"], s["height"]] - .5 - truth)) * k)
        points.append({"name": l["name"], "error_px": e, "pred": pred.tolist(), "truth": truth.tolist()})
    errs = [p["error_px"] for p in points]
    frames.append({"frame_index": s["frame_index"], "points": points, "median_px": float(np.median(errs)),
                   "within_40px": sum(e <= 40 for e in errs), "n": len(errs)})
    tiles.append((s, points))


def summ(e):
    return {"points": len(e), "median_px": float(np.median(e)), "p95_px": float(np.percentile(e, 95)),
            "within_12px": float(np.mean(np.array(e) <= 12)), "within_40px": float(np.mean(np.array(e) <= 40))}


report = {"checkpoint": ckpt_path, "epoch": ck["epoch"], "model": summ(errors), "average_position_guess": summ(base),
          "eligible_points": total, "points_without_training_support": unseen, "holdout_policy": m["policy"], "frames": frames}
Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")
print("model", report["model"])
print("guess", report["average_position_guess"])
for f in frames:
    print(f["frame_index"], f"median {f['median_px']:.0f}px", f"{f['within_40px']}/{f['n']} within 40px")

if len(sys.argv) > 4:
    order = sorted(range(len(frames)), key=lambda i: frames[i]["median_px"])
    picks = [order[0], order[len(order) // 3], order[2 * len(order) // 3], order[-1]]
    imgs = []
    for i, tag in zip(picks, ("best frame", "upper third", "lower third", "worst frame")):
        s, points = tiles[i]
        im = cv2.imread(s["image"])
        for p in points:
            t, q = tuple(map(int, p["truth"])), tuple(map(int, p["pred"]))
            cv2.line(im, t, q, (0, 255, 255), 2)
            cv2.circle(im, t, 12, (0, 255, 0), 3)
            cv2.circle(im, q, 6, (0, 0, 255), -1)
        cv2.putText(im, f"{tag}: median {frames[i]['median_px']:.0f}px", (30, 70), 0, 2, (0, 255, 255), 4)
        imgs.append(cv2.resize(im, (960, 540)))
    cv2.imwrite(sys.argv[4], np.vstack([np.hstack(imgs[:2]), np.hstack(imgs[2:])]))
