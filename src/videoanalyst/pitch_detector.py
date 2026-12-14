"""CPU-friendly, sparse named-keypoint training baseline; not an automatic calibrator.

Missing/obstructed classes have zero loss. Predictions are conditional location
proposals, NOT calibrated visibility probabilities or accepted pitch landmarks.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .auto_calibration import _write_json_atomic
from .pitch_dataset import digest, export_dataset, load_split


class PitchKeypointNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers = []
        incoming = 3
        for outgoing, stride, dilation in ((16, 2, 1), (32, 2, 1), (48, 2, 1),
                                           (48, 1, 2), (48, 1, 4), (48, 1, 8)):
            layers.extend([nn.Conv2d(incoming, outgoing, 3, stride=stride, padding=dilation, dilation=dilation),
                           nn.GroupNorm(4, outgoing), nn.ReLU()])
            incoming = outgoing
        self.features = nn.Sequential(*layers)
        self.head = nn.Conv2d(48, classes, 1)

    def forward(self, image):
        logits = self.head(self.features(image))
        return F.interpolate(logits, size=(image.shape[-2] // 2, image.shape[-1] // 2),
                             mode="bilinear", align_corners=False)


def read_image(path, size):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    original_shape = image.shape[:2]
    image = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image.transpose(2, 0, 1).copy()).float() / 255, original_shape


class SparsePitchDataset(torch.utils.data.Dataset):
    def __init__(self, samples, classes, size):
        self.samples, self.classes, self.size = samples, classes, size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image, shape = read_image(sample["image"], self.size)
        if shape != (sample["height"], sample["width"]):
            raise ValueError("Image shape changed")
        xy = torch.zeros(self.classes, 2)
        mask = torch.zeros(self.classes, dtype=torch.bool)
        for label in sample["labels"]:
            if label["supervised"]:
                channel = label["class_id"]
                # Pixel-center convention: reversible for arbitrary image dimensions.
                xy[channel] = torch.tensor([(label["pixel"]["x"] + .5) / sample["width"],
                                            (label["pixel"]["y"] + .5) / sample["height"]])
                mask[channel] = True
        return image, xy, mask


def masked_location_loss(logits, xy, mask, sigma=1.0):
    """Spatial cross entropy ONLY for known-present, manually visible classes."""
    if not mask.any():
        raise ValueError("Batch has no supervised keypoints")
    _, _, height, width = logits.shape
    gx = torch.arange(width, device=logits.device)[None, None, None, :]
    gy = torch.arange(height, device=logits.device)[None, None, :, None]
    centers = xy * xy.new_tensor([width, height]) - .5
    target = torch.exp(-((gx - centers[..., 0, None, None]) ** 2 +
                         (gy - centers[..., 1, None, None]) ** 2) / (2 * sigma ** 2))
    target = target.flatten(2)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    losses = -(target * logits.flatten(2).log_softmax(dim=-1)).sum(dim=-1)
    return losses[mask].mean()


def decode(logits, width, height):
    """Image-space argmax locations; peak mass is NOT presence confidence."""
    heat_height, heat_width = logits.shape[-2:]
    probabilities = logits.flatten(-2).softmax(dim=-1)
    peaks, indexes = probabilities.max(dim=-1)
    x = ((indexes % heat_width).float() + .5) * width / heat_width - .5
    y = ((indexes // heat_width).float() + .5) * height / heat_height - .5
    return torch.stack((x, y), dim=-1), peaks


def error_summary(errors, total):
    return {"eligible_manual_points": total, "localized_points": len(errors),
            "median_error_px": float(np.median(errors)) if errors else None,
            "p95_error_px": float(np.percentile(errors, 95)) if errors else None,
            "fraction_within_12px_all_eligible": sum(e <= 12 for e in errors) / total if total else None}


def training_location_prior(samples, classes):
    points = [[] for _ in classes]
    for sample in samples:
        for label in sample["labels"]:
            if label["supervised"]:
                points[label["class_id"]].append([(label["pixel"]["x"] + .5) / sample["width"],
                                                   (label["pixel"]["y"] + .5) / sample["height"]])
    return [np.mean(values, axis=0).tolist() if values else None for values in points]


@torch.no_grad()
def evaluate(model, samples, size, prior):
    model.eval()
    errors, prior_errors, frames, normalized_errors, normalized_prior = [], [], [], [], []
    total = unseen = 0
    for sample in samples:
        image, _ = read_image(sample["image"], size)
        # Only the image goes to the model. Open labels for scoring after inference.
        locations, peaks = decode(model(image[None])[0], sample["width"], sample["height"])
        points = []
        for label in sample["labels"]:
            if not label["supervised"]:
                continue
            total += 1
            channel = label["class_id"]
            if prior[channel] is None:
                unseen += 1
                points.append({"name": label["name"], "error_px": None, "reason": "no_training_support"})
                continue
            xy = locations[channel].numpy()
            truth = np.array([label["pixel"]["x"], label["pixel"]["y"]])
            error = float(np.linalg.norm(xy - truth))
            prior_xy = np.array(prior[channel]) * [sample["width"], sample["height"]] - .5
            prior_errors.append(float(np.linalg.norm(prior_xy - truth)))
            normalized_errors.append(error * 1920 / sample["width"])
            normalized_prior.append(prior_errors[-1] * 1920 / sample["width"])
            errors.append(error)
            points.append({"name": label["name"], "pixel": {"x": float(xy[0]), "y": float(xy[1])},
                           "error_px": error, "peak_mass_not_presence_confidence": float(peaks[channel])})
        frames.append({"frame_index": sample["frame_index"], "sample_id": sample.get("sample_id"), "points": points})
    return {"scope": "conditional_localization_on_reviewed_visible_points_not_detection_precision",
            "model": error_summary(errors, total), "train_only_mean_location_baseline": error_summary(prior_errors, total),
            "model_at_1920_width": error_summary(normalized_errors, total),
            "prior_at_1920_width": error_summary(normalized_prior, total),
            "points_without_training_support": unseen, "frames": frames}


def train(manifest_path, output_dir, *, epochs=5, batch_size=2, size=(384, 216), seed=42, learning_rate=.001, threads=2,
          training_sample_ids=None):
    if epochs < 1 or batch_size < 1 or threads < 1 or min(size) < 32 or any(v % 8 for v in size):
        raise ValueError("Positive epochs/batch/threads and image dimensions >=32 divisible by 8 required")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    manifest_path, output_dir = Path(manifest_path).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError("Run directory already exists; choose a new --output-dir to preserve previous results")
    manifest, training_samples = load_split(manifest_path, "train")
    _, validation_samples = load_split(manifest_path, "validation")
    if training_sample_ids is not None:
        ids = set(training_sample_ids)
        if len(ids) != len(training_sample_ids) or not ids <= {s["sample_id"] for s in training_samples}:
            raise ValueError("Invalid or duplicated training subset IDs")
        training_samples = [s for s in training_samples if s["sample_id"] in ids]
    if not training_samples or any(not any(p["supervised"] for p in s["labels"]) for s in training_samples):
        raise ValueError("Selected training frames have no supervision; review them before training")
    # Test split is intentionally never loaded during training/checkpoint selection.
    classes = manifest["classes"]
    prior = training_location_prior(training_samples, classes)
    if not any(p is not None for p in prior):
        raise ValueError("No training supervision")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    model = PitchKeypointNet(len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loader = torch.utils.data.DataLoader(SparsePitchDataset(training_samples, len(classes), size),
        batch_size=batch_size, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    output_dir.mkdir(parents=True)
    settings = {"epochs": epochs, "batch_size": batch_size, "image_size": list(size), "seed": seed,
                "learning_rate": learning_rate, "threads": threads, "device": "cpu", "pretrained": False,
                "architecture": "PitchKeypointNet-v1", "augmentation": "none", "heatmap_stride": 2,
                "torch_version": str(torch.__version__), "numpy_version": np.__version__, "opencv_version": cv2.__version__}
    _write_json_atomic(output_dir / "run.json", {"settings": settings, "manifest_sha256": digest(manifest_path),
        "test_split_used": False, "autocalibration_enabled": False, "source_sha256": digest(Path(__file__)),
        "training_sample_ids": [s.get("sample_id", s["frame_index"]) for s in training_samples]})
    before = evaluate(model, validation_samples, size, prior)
    history, best_epoch, best_error = [], None, float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, count = 0., 0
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
        validation = evaluate(model, validation_samples, size, prior)
        training_metrics = evaluate(model, training_samples, size, prior)
        score = validation["model_at_1920_width"]["median_error_px"]
        row = {"epoch": epoch, "train_loss": loss_sum / count, "validation": validation["model"],
               "validation_at_1920_width": validation["model_at_1920_width"],
               "training_at_1920_width": training_metrics["model_at_1920_width"]}
        history.append(row)
        print(json.dumps({"status": "epoch_complete", **row}), flush=True)
        if score is not None and score < best_error:
            best_error, best_epoch = score, epoch
            torch.save({"state_dict": model.state_dict(), "classes": classes, "settings": settings,
                        "training_location_prior": prior, "manifest_sha256": digest(manifest_path),
                        "training_sample_ids": [s.get("sample_id", s["frame_index"]) for s in training_samples],
                        "epoch": epoch}, output_dir / "best.pt")
            _write_json_atomic(output_dir / "validation.predictions.json", validation)
        _write_json_atomic(output_dir / "history.json", {"epochs": history})
    if best_epoch is None:
        raise ValueError("Validation has no eligible classes with training support; no checkpoint selected")
    report = {"status": "training_completed_not_quality_approved", "epochs": epochs, "best_epoch": best_epoch,
              "untrained_validation": before["model"], "best_validation": history[best_epoch - 1]["validation"],
              "best_validation_at_1920_width": history[best_epoch - 1]["validation_at_1920_width"],
              "training_at_best_epoch_1920_width": history[best_epoch - 1]["training_at_1920_width"],
              "train_only_mean_location_baseline": before["train_only_mean_location_baseline"],
              "points_without_training_support": before["points_without_training_support"],
              "test_split_used": False, "checkpoint": str(output_dir / "best.pt"),
              "limitations": ["limited development-match data", "no visibility/presence classifier",
                              "sparse supervised keypoints, not line segmentation", "no automatic anchors"]}
    _write_json_atomic(output_dir / "report.json", report)
    return report


@torch.no_grad()
def predict(checkpoint_path, image_path, output_dir):
    # Never load arbitrary pickle objects from a checkpoint.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    torch.set_num_threads(2)
    model = PitchKeypointNet(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    image, (height, width) = read_image(image_path, checkpoint["settings"]["image_size"])
    locations, peaks = decode(model(image[None])[0], width, height)
    candidates = []
    for i, name in enumerate(checkpoint["classes"]):
        if checkpoint["training_location_prior"][i] is not None:
            candidates.append({"name": name, "pixel": {"x": float(locations[i, 0]), "y": float(locations[i, 1])},
                               "peak_mass_not_presence_confidence": float(peaks[i])})
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError("Prediction output directory exists; choose a new path")
    output_dir.mkdir(parents=True)
    result = {"schema_version": 1, "source_image": str(Path(image_path).resolve()),
              "checkpoint_sha256": digest(checkpoint_path), "manual_anchor_used_at_inference": False,
              "globally_validated": False, "presence_confidence_available": False, "candidates": candidates}
    _write_json_atomic(output_dir / "candidates.json", result)
    overlay = cv2.imread(str(image_path))
    for point in candidates:
        pixel = tuple(round(point["pixel"][a]) for a in ("x", "y"))
        cv2.drawMarker(overlay, pixel, (255, 0, 255), cv2.MARKER_CROSS, 10, 1)
        cv2.putText(overlay, point["name"], pixel, cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1)
    cv2.rectangle(overlay, (0, 0), (width - 1, 40), (0, 0, 0), -1)
    cv2.putText(overlay, "UNVALIDATED location proposals - visibility unknown - not a calibration", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
    if not cv2.imwrite(str(output_dir / "candidates.png"), overlay):
        raise RuntimeError("Could not write prediction overlay")
    return {"status": "unvalidated_candidates_exported", "candidate_count": len(candidates), "output_dir": str(output_dir)}


def evaluate_checkpoint(checkpoint_path, manifest_path, split, output_file):
    """Explicit evaluation, including reserved test only when requested via CLI."""
    if Path(output_file).exists():
        raise ValueError("Evaluation output already exists; choose a new path")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if digest(manifest_path) != checkpoint["manifest_sha256"]:
        raise ValueError("Checkpoint was trained with a different dataset manifest")
    manifest, samples = load_split(manifest_path, split)
    if checkpoint["classes"] != manifest["classes"]:
        raise ValueError("Checkpoint class order differs from dataset")
    torch.set_num_threads(2)
    model = PitchKeypointNet(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    report = evaluate(model, samples, checkpoint["settings"]["image_size"], checkpoint["training_location_prior"])
    report.update(split=split, checkpoint_sha256=digest(checkpoint_path), manifest_sha256=digest(manifest_path),
                  checkpoint_epoch=checkpoint["epoch"], automatic_anchor_promotion=False)
    _write_json_atomic(Path(output_file), report)
    return {"status": "evaluation_completed_not_quality_approved", "split": split,
            "model": report["model"], "report": str(Path(output_file).resolve())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--config", type=Path, required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--manifest", type=Path, required=True)
    fit.add_argument("--output-dir", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=5)
    fit.add_argument("--batch-size", type=int, default=2)
    fit.add_argument("--image-size", type=int, nargs=2, default=[384, 216], metavar=("WIDTH", "HEIGHT"))
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--learning-rate", type=float, default=.001)
    fit.add_argument("--threads", type=int, default=2)
    inference = commands.add_parser("predict")
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--image", type=Path, required=True)
    inference.add_argument("--output-dir", type=Path, required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--manifest", type=Path, required=True)
    evaluation.add_argument("--split", choices=["validation", "test"], required=True)
    evaluation.add_argument("--output-file", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = export_dataset(args.config)
        elif args.command == "train":
            result = train(args.manifest, args.output_dir, epochs=args.epochs, batch_size=args.batch_size,
                size=args.image_size, seed=args.seed, learning_rate=args.learning_rate, threads=args.threads)
        elif args.command == "evaluate":
            result = evaluate_checkpoint(args.checkpoint, args.manifest, args.split, args.output_file)
        else:
            result = predict(args.checkpoint, args.image, args.output_dir)
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2
    except Exception as exc:
        print(json.dumps({"status": "runtime_failure", "message": str(exc)}))
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
