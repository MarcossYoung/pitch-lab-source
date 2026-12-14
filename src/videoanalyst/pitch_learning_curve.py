"""Nested temporal-group learning curves with fixed validation and sealed test."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

from .auto_calibration import _read_json, _write_json_atomic
from .pitch_collection import read_config, review_payload
from .pitch_dataset import digest, load_split


def temporal_groups(samples, gap):
    groups = []
    for sample in sorted(samples, key=lambda s: (s["video_id"], s["frame_time_seconds"])):
        if not groups or sample["video_id"] != groups[-1][-1]["video_id"] or \
                sample["frame_time_seconds"] - groups[-1][-1]["frame_time_seconds"] > gap:
            groups.append([])
        groups[-1].append(sample)
    return groups


def build_plan(config_path):
    config, root = read_config(config_path)
    manifest_path = root / config["dataset_dir"] / "manifest.json"
    manifest, training = load_split(manifest_path, "train")
    _, validation = load_split(manifest_path, "validation")
    review = review_payload(config_path, root)
    if manifest.get("sources") and {s["video_id"]: s["anchor_corpus_sha256"] for s in manifest["sources"]} != \
            {s["video_id"]: s["corpus_sha256"] for s in review["sources"]}:
        raise ValueError("Corpus changed since export. Re-export the dataset before planning or training")
    # Check all collection labels for readiness, but never feed test labels to a model.
    pending = []
    for frame in review["frames"]:
        reasons = []
        if not frame["alignment_reviewed"]:
            reasons.append("image_alignment")
        if any(p["obstructed"] is None for p in frame["landmarks"]):
            reasons.append("obstruction")
        if any(g["status"] == "unreviewed" or (g["status"] == "visible" and g["pixel"] is None) for g in frame["goals"].values()):
            reasons.append("goal_posts")
        if reasons:
            pending.append({"sample_id": frame["sample_id"], "reasons": reasons})
    settings = config["learning_curve"]
    if settings["group_gap_seconds"] < config["minimum_split_gap_seconds"]:
        raise ValueError("Temporal grouping gap must not be smaller than the split gap")
    fractions = settings["fractions"]
    if not fractions or any(not isinstance(f, (int, float)) or not 0 < f <= 1 for f in fractions) or sorted(set(fractions)) != fractions:
        raise ValueError("Fractions must be unique, increasing, and in (0,1]")
    if settings["epochs"] < 1 or not settings["seeds"] or len(set(settings["seeds"])) != len(settings["seeds"]):
        raise ValueError("Positive epochs and unique nonempty seeds required")
    groups = temporal_groups(training, settings["group_gap_seconds"])
    random.Random(20260925).shuffle(groups)
    trials, used = [], set()
    for fraction in fractions:
        selected = groups[:max(1, math.ceil(fraction * len(groups)))]
        ids = sorted(s["sample_id"] for group in selected for s in group)
        if tuple(ids) in used:
            continue
        used.add(tuple(ids))
        names = {p["name"] for group in selected for sample in group for p in sample["labels"] if p["supervised"]}
        missing = sum(p["supervised"] and p["name"] not in names for s in validation for p in s["labels"])
        for seed in settings["seeds"]:
            trials.append({"id": f"n{len(ids):03d}-seed{seed}", "train_frames": len(ids), "train_groups": len(selected),
                "fraction": fraction, "seed": seed, "training_sample_ids": ids,
                "validation_points_without_training_support": missing})
    return {"schema_version": 1, "kind": "pitch_learning_curve", "status": "pending_review" if pending else "ready",
            "manifest": str(manifest_path), "manifest_sha256": digest(manifest_path),
            "review_sources": review["sources"], "pending_review": pending, "epochs": settings["epochs"],
            "fixed_validation_ids": [s["sample_id"] for s in validation], "test_split_used": False,
            "metric_units": "pixels_scaled_to_1920_image_width", "budget_policy": "equal_epochs_per_subset; larger subsets use more updates",
            "purpose": settings["purpose"], "trials": trials, "results": []}


def run_curve(config_path, output_dir):
    plan = build_plan(config_path)
    if plan["status"] != "ready":
        raise ValueError(f"Review incomplete for {len(plan['pending_review'])} frames; no training launched")
    from .pitch_detector import train

    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError("Use a fresh learning-curve output directory")
    output_dir.mkdir(parents=True)
    plan["status"] = "running"
    path = output_dir / "learning-curve.json"
    _write_json_atomic(path, plan)
    for trial in plan["trials"]:
        if digest(plan["manifest"]) != plan["manifest_sha256"]:
            plan.update(status="failed", failure={"trial": trial["id"], "message": "Dataset changed during run"})
            _write_json_atomic(path, plan)
            raise ValueError("Dataset changed during learning-curve run")
        try:
            report = train(plan["manifest"], output_dir / trial["id"], epochs=plan["epochs"], seed=trial["seed"],
                           training_sample_ids=trial["training_sample_ids"])
            plan["results"].append({"id": trial["id"], "train_frames": trial["train_frames"], "seed": trial["seed"],
                "training": report["training_at_best_epoch_1920_width"], "validation": report["best_validation_at_1920_width"],
                "best_epoch": report["best_epoch"], "points_without_training_support": report["points_without_training_support"]})
        except Exception as exc:
            plan.update(status="failed", failure={"trial": trial["id"], "message": str(exc)})
            _write_json_atomic(path, plan)
            raise
        _write_json_atomic(path, plan)
    plan["status"] = "completed_not_quality_approved"
    _write_json_atomic(path, plan)
    return {"status": plan["status"], "report": str(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        child = sub.add_parser(name)
        child.add_argument("--config", type=Path, required=True)
        child.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            plan = build_plan(args.config)
            path = args.output_dir / "learning-curve.json"
            if path.exists():
                raise ValueError("Plan output exists; choose a new directory")
            _write_json_atomic(path, plan)
            print(json.dumps({"status": plan["status"], "planned_runs": len(plan["trials"]),
                              "pending_frames": len(plan["pending_review"]), "report": str(path.resolve())}))
        else:
            print(json.dumps(run_curve(args.config, args.output_dir)))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
