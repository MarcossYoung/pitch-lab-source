"""Audited manual-only sparse landmark exports for detector training."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import cv2

from .auto_calibration import _read_json, _write_json_atomic, validate_corpus


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assign_splits(anchors, splits, minimum_gap_seconds):
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Specify train, validation, and test frame-index lists")
    if not math.isfinite(minimum_gap_seconds) or minimum_gap_seconds <= 0:
        raise ValueError("minimum_split_gap_seconds must be positive")
    assigned = {}
    for split, indices in splits.items():
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"{split} must be a nonempty frame-index list")
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or index in assigned:
                raise ValueError("Duplicate or invalid split frame index")
            assigned[index] = split
    if set(assigned) != {a["frame_index"] for a in anchors}:
        raise ValueError("Every corpus frame must appear in exactly one split; no extras")
    for i, anchor in enumerate(anchors):
        for other in anchors[i + 1:]:
            if assigned[anchor["frame_index"]] != assigned[other["frame_index"]]:
                if abs(anchor["frame_time_seconds"] - other["frame_time_seconds"]) < minimum_gap_seconds:
                    raise ValueError("Temporal leakage: different splits are too close")
    return assigned


def export_dataset(config_path):
    config_path = Path(config_path).resolve()
    config = _read_json(config_path, "detector config")
    if "sources" in config:
        return export_collection(config_path, config)
    root = (config_path.parent / config["project_root"]).resolve()
    corpus_path = (root / config["anchor_corpus"]).resolve()
    # Deliberately do not accept annotation/prediction files or symlinks to them.
    if not corpus_path.is_relative_to((root / "benchmark/anchors").resolve()):
        raise ValueError("Training corpus must be under benchmark/anchors, not annotations or predictions")
    corpus = _read_json(corpus_path, "manual corpus")
    if corpus.get("training_policy", {}).get("manual_anchors_only") is not True:
        raise ValueError("Corpus must declare manual_anchors_only")
    anchors = validate_corpus(corpus)
    for anchor in anchors:
        time = anchor.get("frame_time_seconds")
        if isinstance(time, bool) or not isinstance(time, (int, float)) or not math.isfinite(time) or time < 0:
            raise ValueError("Invalid frame time")
    split_map = assign_splits(anchors, config["splits"], config["minimum_split_gap_seconds"])
    frame_manifest_path = (root / config["frames_manifest"]).resolve()
    frame_manifest = _read_json(frame_manifest_path, "clean frames")
    if Path(frame_manifest["source_video"]).resolve() != (root / corpus["source_video"]).resolve():
        raise ValueError("Clean-frame source video differs from corpus")
    clean = {f["frame_index"]: f for f in frame_manifest["frames"]}
    if len(clean) != len(frame_manifest["frames"]):
        raise ValueError("Duplicate clean-frame indexes")
    classes = sorted({p["name"] for a in anchors for p in a["intersections"]})
    class_ids = {name: i for i, name in enumerate(classes)}
    samples = {split: [] for split in config["splits"]}
    support = {split: Counter() for split in samples}
    ignored = {split: Counter() for split in samples}
    review_tasks = []
    for anchor in anchors:
        index = anchor["frame_index"]
        split = split_map[index]
        entry = clean.get(index)
        if entry is None or entry.get("contains_overlays") is not False:
            raise ValueError(f"Missing clean image declaration for frame {index}")
        image_path = (frame_manifest_path.parent / entry["path"]).resolve()
        if not image_path.is_relative_to(frame_manifest_path.parent):
            raise ValueError("Clean image escapes frame directory")
        if digest(image_path) != entry["sha256"]:
            raise ValueError(f"Image hash mismatch for frame {index}")
        image = cv2.imread(str(image_path))
        if image is None or image.shape[:2] != (entry["height"], entry["width"]):
            raise ValueError(f"Image dimensions mismatch for frame {index}")
        if abs(entry["frame_time_seconds"] - anchor["frame_time_seconds"]) > 1e-6:
            raise ValueError("Frame timestamps disagree")
        labels = []
        for point in anchor["intersections"]:
            flags = point.get("training_labels", {})
            if flags.get("manually_clicked") is not True:
                raise ValueError(f"Unverified manual provenance: frame {index}, {point['name']}")
            obstructed = flags.get("player_obstructed")
            if obstructed is not None and not isinstance(obstructed, bool):
                raise ValueError("player_obstructed must be boolean or null")
            x, y = point["pixel"]["x"], point["pixel"]["y"]
            reason = ("unusable_frame" if flags.get("in_usable_frame") is not True else
                      "player_obstructed" if obstructed is True else
                      "obstruction_unreviewed" if obstructed is None else
                      "outside_image" if not (0 <= x < entry["width"] and 0 <= y < entry["height"]) else None)
            labels.append({"class_id": class_ids[point["name"]], "name": point["name"],
                           "pixel": {"x": x, "y": y}, "supervised": reason is None, "ignore_reason": reason})
            if reason is None:
                support[split][point["name"]] += 1
            else:
                ignored[split][reason] += 1
        sample = {"frame_index": index, "frame_time_seconds": anchor["frame_time_seconds"],
                  "image": str(image_path), "image_sha256": entry["sha256"],
                  "width": entry["width"], "height": entry["height"], "labels": labels}
        samples[split].append(sample)
        if split == "train":
            review_tasks.append({"frame_index": index, "image": str(image_path),
                                 "review_status": "pending", "visible_line_polylines": []})
    destination = (root / config["dataset_dir"]).resolve()
    if not destination.is_relative_to(root / "output"):
        raise ValueError("Generated dataset_dir must be inside project output/")
    summary = {split: {"frames": len(samples[split]), "supervised_points": sum(support[split].values()),
                       "ignored": dict(ignored[split]), "class_support": dict(support[split]),
                       "classes_without_train_support": sorted(set(support[split]) - set(support["train"]))}
               for split in samples}
    manifest = {"schema_version": 1, "task": "sparse_named_pitch_keypoints", "classes": classes,
                "anchor_corpus_sha256": digest(corpus_path), "config_sha256": digest(config_path),
                "frames_manifest_sha256": digest(frame_manifest_path), "source_video": corpus["source_video"],
                "policy": {"missing_labels": "ignore", "obstructed_labels": "ignore",
                           "homography_labels_used": False, "minimum_split_gap_seconds": config["minimum_split_gap_seconds"],
                           "evaluation_scope": "previously_inspected_single_match_development_holdouts"},
                "summary": summary, "splits": {}}
    for split, records in samples.items():
        path = destination / (split + ".json")
        _write_json_atomic(path, {"schema_version": 1, "split": split, "classes": classes, "samples": records})
        manifest["splits"][split] = {"path": path.name, "sha256": digest(path)}
    review_path = destination / "line-review-tasks.json"
    # This file can acquire human work after export: never overwrite that work.
    if not review_path.exists():
        _write_json_atomic(review_path, {
            "schema_version": 1, "status": "not_training_labels", "instructions":
            "Review visible paint only; gaps/players are not painted labels. No projected lines are prefilled.",
            "anchor_corpus_sha256": digest(corpus_path), "frames": review_tasks})
    _write_json_atomic(destination / "manifest.json", manifest)
    return {"status": "dataset_exported", "manifest": str(destination / "manifest.json"), "summary": summary,
            "classes": len(classes)}


def export_collection(config_path, config):
    """Merge per-video exports, never identifying a frame by index alone."""
    root = (config_path.parent / config["project_root"]).resolve()
    destination = (root / config["dataset_dir"]).resolve()
    if not destination.is_relative_to(root / "output"):
        raise ValueError("Collection dataset must live in output/")
    sources, names, ids = [], set(), set()
    for source in config["sources"]:
        source_config_path = root / source["config"]
        source_config = _read_json(source_config_path, "source config")
        if source_config["minimum_split_gap_seconds"] < config["minimum_split_gap_seconds"]:
            raise ValueError("Source split gap is smaller than collection policy")
        if source["video_id"] in ids:
            raise ValueError("Duplicate video_id")
        ids.add(source["video_id"])
        result = export_dataset(source_config_path)
        path = Path(result["manifest"])
        manifest = _read_json(path, "source manifest")
        names.update(manifest["classes"])
        sources.append((source, path, manifest))
    classes = sorted(names)
    class_ids = {name: index for index, name in enumerate(classes)}
    samples = {split: [] for split in ("train", "validation", "test")}
    counts = {split: Counter() for split in samples}
    provenance, seen, source_videos = [], set(), set()
    for source, path, manifest in sources:
        # A second alias for the same source would leak duplicated images between splits.
        video = str(Path(manifest["source_video"]).as_posix()).replace("\\", "/").casefold()
        if video in source_videos:
            raise ValueError("Same source video appears twice")
        source_videos.add(video)
        provenance.append({"video_id": source["video_id"], "config": source["config"],
                           "manifest_sha256": digest(path), "anchor_corpus_sha256": manifest["anchor_corpus_sha256"]})
        for split in samples:
            _, records = load_split(path, split)
            for record in records:
                record["video_id"] = source["video_id"]
                record["sample_id"] = f"{source['video_id']}:{record['frame_index']}"
                if record["sample_id"] in seen:
                    raise ValueError("Duplicate video/frame identity")
                seen.add(record["sample_id"])
                for label in record["labels"]:
                    label["class_id"] = class_ids[label["name"]]
                    if label["supervised"]:
                        counts[split][label["name"]] += 1
                samples[split].append(record)
    if len(seen) != config["expected_frames"]:
        raise ValueError(f"Expected {config['expected_frames']} frames, found {len(seen)}")
    summary = {split: {"frames": len(records), "supervised_points": sum(counts[split].values()),
                       "pending_obstruction": sum(l["ignore_reason"] == "obstruction_unreviewed" for r in records for l in r["labels"]),
                       "frames_without_supervision": sum(not any(l["supervised"] for l in r["labels"]) for r in records),
                       "class_support": dict(counts[split]),
                       "classes_without_train_support": sorted(set(counts[split]) - set(counts["train"]))}
               for split, records in samples.items()}
    combined = {"schema_version": 2, "task": "sparse_named_pitch_keypoints", "classes": classes,
                "sources": provenance, "config_sha256": digest(config_path), "summary": summary, "splits": {},
                "policy": {"missing_labels": "ignore", "obstructed_labels": "ignore", "homography_labels_used": False,
                           "minimum_split_gap_seconds": config["minimum_split_gap_seconds"],
                           "evaluation_scope": "two_match_temporal_development_holdouts_not_unseen_match_test"}}
    for split, records in samples.items():
        path = destination / f"{split}.json"
        _write_json_atomic(path, {"schema_version": 2, "split": split, "classes": classes, "samples": records})
        combined["splits"][split] = {"path": path.name, "sha256": digest(path)}
    _write_json_atomic(destination / "manifest.json", combined)
    return {"status": "collection_exported", "manifest": str(destination / "manifest.json"), "summary": summary}


def load_split(manifest_path, split):
    manifest_path = Path(manifest_path).resolve()
    manifest = _read_json(manifest_path, "detector manifest")
    entry = manifest["splits"][split]
    path = (manifest_path.parent / entry["path"]).resolve()
    if not path.is_relative_to(manifest_path.parent) or digest(path) != entry["sha256"]:
        raise ValueError("Split hash/path mismatch; re-export the dataset")
    data = _read_json(path, "detector split")
    if data["split"] != split or data["classes"] != manifest["classes"]:
        raise ValueError("Split metadata mismatch")
    for sample in data["samples"]:
        if digest(sample["image"]) != sample["image_sha256"]:
            raise ValueError("Training image changed after export")
    return manifest, data["samples"]
