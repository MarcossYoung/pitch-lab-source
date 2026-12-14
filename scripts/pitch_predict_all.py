"""Run a Kaggle-runner checkpoint on one split and save a prediction for EVERY landmark class, with its peak score.

Usage: pitch_predict_all.py <checkpoint.pt> <manifest.json> <split> <out.json>
Pixels are in the image's own resolution. The labels are copied through for later grading; the model never sees them.
"""
import json, sys
from pathlib import Path

import torch

from videoanalyst.pitch_dataset import load_split

runner = {}
exec(compile(Path(__file__).with_name("kaggle_pitch_run.py").read_text().replace("\n\nmain()\n", "\n"), "runner", "exec"), runner)

ckpt_path, manifest, split, out = sys.argv[1:5]
ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
m, samples = load_split(manifest, split)
assert ck["classes"] == m["classes"]
torch.set_num_threads(4)
n = len(ck["classes"])
model = runner["PretrainedNet"](n, None) if ck.get("backbone") == "resnet18" else runner["Net"](n)
model.load_state_dict(ck["state_dict"])
model.eval()
frames = []
for s in samples:
    with torch.no_grad():
        logits = model(runner["read"](s["image"], ck["size"])[None])[0]
    hh, ww = logits.shape[-2:]
    peaks, idx = logits.flatten(-2).softmax(-1).max(-1)
    # score = probability mass in the 5x5 cells around the peak (a sharp single peak scores near 1)
    prob = logits.flatten(-2).softmax(-1).reshape(n, 1, hh, ww)
    mass = torch.nn.functional.avg_pool2d(prob, 9, 1, 4, divisor_override=1).flatten(1)
    score = mass.gather(1, idx[:, None])[:, 0]
    preds = [{"class_id": c, "name": ck["classes"][c], "score": float(score[c]),
              "x": ((idx[c] % ww).item() + .5) * s["width"] / ww - .5,
              "y": ((idx[c] // ww).item() + .5) * s["height"] / hh - .5} for c in range(n)]
    frames.append({"frame_index": s["frame_index"], "sample_id": s.get("sample_id"), "image": s["image"],
                   "width": s["width"], "height": s["height"], "predictions": preds, "labels": s["labels"]})
Path(out).write_text(json.dumps({"checkpoint": ckpt_path, "split": split, "frames": frames}), encoding="utf-8")
print(split, len(frames), "frames")
