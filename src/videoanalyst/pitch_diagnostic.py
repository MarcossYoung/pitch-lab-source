"""Training-only four-frame memorization diagnostic; never a calibration approval."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from .auto_calibration import _write_json_atomic
from .pitch_dataset import digest, load_split
from .pitch_detector import (PitchKeypointNet, SparsePitchDataset, error_summary,
                             evaluate, masked_location_loss, training_location_prior)


def select_samples(samples, ids):
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError("Exactly four distinct training sample IDs required")
    by_id = {s["sample_id"]: s for s in samples}
    if not set(ids) <= set(by_id):
        raise ValueError("All diagnostic samples must belong to the training split")
    selected = [by_id[i] for i in ids]
    if any(not any(p["supervised"] for p in s["labels"]) for s in selected):
        raise ValueError("Every selected frame needs supervised points")
    return selected


def frame_metrics(evaluation, samples):
    return [{"sample_id": s["sample_id"], **error_summary(
        [p["error_px"] * 1920 / s["width"] for p in f["points"]], len(f["points"]))}
        for s, f in zip(samples, evaluation["frames"])]


def write_visuals(output, samples, evaluation, history):
    """Native-pixel overlays; numbered labels avoid overlapping landmark names."""
    links = []
    for sample, frame in zip(samples, evaluation["frames"]):
        image = cv2.imread(sample["image"])
        height, width = image.shape[:2]
        canvas = np.zeros((max(height + 45, 85 + 25 * len(frame["points"])), width + 610, 3), np.uint8)
        canvas[45:45 + height, :width] = image
        cv2.putText(canvas, "MEMORIZATION ONLY | green circle: click | magenta cross: prediction",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
        truths = {p["name"]: p for p in sample["labels"]}
        for i, point in enumerate(frame["points"], 1):
            truth = truths[point["name"]]["pixel"]
            a = (round(truth["x"]), round(truth["y"]) + 45)
            b = (round(point["pixel"]["x"]), round(point["pixel"]["y"]) + 45)
            cv2.line(canvas, a, b, (0, 190, 255), 1)
            cv2.circle(canvas, a, 6, (0, 255, 0), 2)
            cv2.drawMarker(canvas, b, (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
            cv2.putText(canvas, str(i), (a[0] + 6, a[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
            label = f"{i:02d} {point['name']} {point['error_px']:.1f}px"
            cv2.putText(canvas, label, (width + 10, 45 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
        name = sample["sample_id"].replace(":", "-") + ".png"
        if not cv2.imwrite(str(output / name), canvas):
            raise OSError("Cannot write diagnostic overlay")
        links.append(f'<h2>{html.escape(sample["sample_id"])}</h2><a href="{name}"><img src="{name}" width="1100"></a>')
    # A lightweight SVG displays measured error history without plotting dependencies.
    values = [r["training_at_1920_width"] for r in history]
    maximum = max(v["p95_error_px"] for v in values) or 1
    lines = []
    for key, color in (("median_error_px", "#40d99c"), ("p95_error_px", "#e9a54c")):
        points = " ".join(f'{60 + 800 * i / max(1, len(values)-1):.1f},{300 - 260*v[key]/maximum:.1f}'
                          for i, v in enumerate(values))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 350">'
           '<rect width="920" height="350" fill="#18212a"/>'
           f'<text x="10" y="22" fill="white">Error (1920-width px): green median, orange P95; top={maximum:.0f}px</text>'
           '<path d="M60 35V300H860" fill="none" stroke="white"/>' + "".join(lines) +
           f'<text x="60" y="330" fill="white">Epoch 1</text><text x="750" y="330" fill="white">Epoch {len(history)}</text></svg>')
    (output / "error-curve.svg").write_text(svg, encoding="utf-8")
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Four-frame diagnostic</title>'
        '<style>body{background:#18212a;color:white;font:16px sans-serif;margin:24px}img{max-width:100%;height:auto}a{color:#40d99c}</style>'
        '<h1>Four-frame memorization diagnostic</h1><p>Training frames only. No validation/test evaluation. '
        'Overlays use the best training-median checkpoint; legend errors are native pixels. '
        'Only reviewed, unobstructed labels are shown, not all model proposals. This does not measure presence or generalization.</p>'
        '<p><a href="report.json">Report</a> | <a href="history.json">Epoch metrics</a></p>'
        '<img src="error-curve.svg" width="920">' + "".join(links), encoding="utf-8")


def run(manifest_path, output_dir, ids, *, epochs=200, size=(384, 216), threads=2, seed=42):
    if epochs < 1 or threads < 1 or min(size) < 32 or any(v % 8 for v in size):
        raise ValueError("Invalid epochs, threads, or image dimensions")
    manifest_path, output = Path(manifest_path).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Output exists; choose a fresh diagnostic directory")
    manifest_hash = digest(manifest_path)
    # Deliberately never load validation or test split files.
    manifest, samples = load_split(manifest_path, "train")
    samples = select_samples(samples, ids)
    classes = manifest["classes"]
    prior = training_location_prior(samples, classes)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    model = PitchKeypointNet(len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    loader = torch.utils.data.DataLoader(SparsePitchDataset(samples, len(classes), size), batch_size=2,
        shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    settings = dict(epochs=epochs, batch_size=2, image_size=list(size), seed=seed, learning_rate=.001,
                    weight_decay=.01, threads=threads, device="cpu", pretrained=False,
                    architecture="PitchKeypointNet-v1", augmentation="none", heatmap_stride=2,
                    torch_version=str(torch.__version__), numpy_version=np.__version__, opencv_version=cv2.__version__)
    scope = dict(validation_split_used=False, test_split_used=False, autocalibration_enabled=False,
                 training_sample_ids=ids, manifest_sha256=manifest_hash, checkpoint_selection="training_median_then_p95")
    output.mkdir(parents=True)
    _write_json_atomic(output / "run.json", {**scope, "settings": settings,
        "source_sha256": digest(Path(__file__)),
        "detector_source_sha256": digest(Path(__file__).with_name("pitch_detector.py")),
        "samples": [{k: s[k] for k in ("sample_id", "image", "image_sha256", "frame_time_seconds")} for s in samples]})
    before = evaluate(model, samples, size, prior)
    _write_json_atomic(output / "initial.predictions.json", before)
    history, best_key, best_epoch, best = [], (float("inf"), float("inf")), None, None
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = count = 0
        for images, xy, mask in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = masked_location_loss(model(images), xy, mask)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            n = int(mask.sum())
            loss_sum += float(loss.detach()) * n
            count += n
        current = evaluate(model, samples, size, prior)
        row = dict(epoch=epoch, train_loss=loss_sum/count, training_at_1920_width=current["model_at_1920_width"],
                   per_frame_at_1920_width=frame_metrics(current, samples))
        history.append(row)
        score = current["model_at_1920_width"]
        key = (score["median_error_px"], score["p95_error_px"])
        checkpoint = {"state_dict": model.state_dict(), "classes": classes, "settings": settings,
                      "training_location_prior": prior, "epoch": epoch, **scope}
        if key < best_key:
            best_key, best_epoch, best = key, epoch, current
            torch.save(checkpoint, output / "best.pt")
            _write_json_atomic(output / "best.predictions.json", best)
        _write_json_atomic(output / "history.json", {"scope": "training_only_memorization", "epochs": history})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(json.dumps({"status": "epoch_complete", "epoch": epoch, "loss": row["train_loss"], **score}), flush=True)
    if digest(manifest_path) != manifest_hash:
        raise ValueError("Manifest changed during diagnostic")
    for sample in samples:
        if digest(sample["image"]) != sample["image_sha256"]:
            raise ValueError("Diagnostic image changed during run")
    torch.save(checkpoint, output / "last.pt")
    _write_json_atomic(output / "last.predictions.json", current)
    report = {"status": "completed_memorization_only_not_quality_approved", **scope, "epochs": epochs,
        "best_epoch": best_epoch, "initial_at_1920_width": before["model_at_1920_width"],
        "best_at_1920_width": best["model_at_1920_width"], "last_at_1920_width": current["model_at_1920_width"],
        "mean_location_baseline_at_1920_width": before["prior_at_1920_width"],
        "best_per_frame_at_1920_width": frame_metrics(best, samples),
        "best_checkpoint_sha256": digest(output / "best.pt"),
        "limitations": ["same frames used for fitting and scoring", "no generalization claim",
                        "no presence classifier", "no automatic anchors", "argmax on coarse heatmaps"]}
    _write_json_atomic(output / "report.json", report)
    write_visuals(output, samples, best, history)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-ids", nargs=4, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.output_dir, args.sample_ids, epochs=args.epochs), indent=2))


if __name__ == "__main__":
    main()
