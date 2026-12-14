"""Prepare an immutable development-frame selection and offline manual player review.

This is annotation preparation, not detection, calibration approval or scoring.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np

from .auto_calibration import _read_json, _write_json_atomic, validate_corpus


def file_hash(path):
    """Stream large source videos instead of loading them into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def indices(values, label):
    if not isinstance(values, list) or any(type(i) is not int or i < 0 for i in values):
        raise ValueError(f"{label}: expected nonnegative integer frame indices")
    if len(set(values)) != len(values):
        raise ValueError(f"{label}: duplicate frame indices")
    return set(values)


def select_frames(config, setup, splits, fps, minimum_gap_seconds):
    start, end, step = (config[k] for k in
                        ("start_frame_index", "end_frame_index_inclusive", "regular_step_frames"))
    if any(type(i) is not int for i in (start, end, step)) or start < 0 or end < start or step < 1:
        raise ValueError("Invalid interval or regular sampling step")
    setup = indices(setup, "setup")
    regular = set(range(start, end + 1, step))
    extra = indices(config["additional_frame_indices"], "additional")
    bursts = set()
    for burst in config["consecutive_frame_bursts"]:
        indices(burst, "burst")
        if len(burst) < 2 or burst != list(range(burst[0], burst[-1] + 1)):
            raise ValueError("Burst must contain consecutive, ordered native frames")
        bursts.update(burst)
    explicit = extra | bursts | indices(config["first_pass_frame_indices"], "first pass")
    if explicit & setup:
        raise ValueError("Explicit scored/setup overlap")
    if any(i < start or i > end for i in explicit):
        raise ValueError("Requested review frame outside clip interval")
    selected = (regular | extra | bursts) - setup
    if not selected or not set(config["first_pass_frame_indices"]) <= selected:
        raise ValueError("First pass must be a subset of selected frames")
    protected = indices(splits["validation"], "validation") | indices(splits["test"], "test")
    if not math.isfinite(fps) or fps <= 0 or minimum_gap_seconds <= 0:
        raise ValueError("Invalid frame rate or temporal separation")
    # Protect holdout neighbourhoods too, not just their exact frame numbers.
    if any(abs(i - j) / fps < minimum_gap_seconds for i in selected | setup for j in protected):
        raise ValueError("Selection enters a detector holdout or its temporal exclusion interval")
    if not setup <= indices(splits["train"], "train"):
        raise ValueError("Camera setup must remain in detector training/development")
    return [{"frame_index": i, "timestamp_seconds": i / fps,
             "first_pass": i in config["first_pass_frame_indices"],
             "sampling_reasons": [name for name, group in
                 (("regular", regular), ("existing_reference_time", extra), ("consecutive_burst", bursts)) if i in group]}
            for i in sorted(selected)]


def reference_inventory(corpus, annotations, source_paths):
    """Inventory only: never copy an old homography or promote a candidate to truth."""
    result = {}
    for source, records, key in ((source_paths[0], corpus["anchors"], "intersections"),
                                 (source_paths[1], annotations.get("calibrations", []), "landmarks_used")):
        for position, frame in enumerate(records):
            points = frame.get(key, [])
            result.setdefault(frame["frame_index"], []).append({
                "source": source, "record_index": position, "point_count": len(points),
                "reviewed_unobstructed_count": sum(p.get("training_labels", {}).get("player_obstructed") is False
                                                   for p in points),
                "status": "candidate_requires_refit_and_validation", "stored_homography_used": False})
    return result


def annotation_template(manifest, manifest_hash):
    return {"schema_version": 1, "kind": "manual_player_review", "benchmark_id": manifest["benchmark_id"],
            "manifest_sha256": manifest_hash, "source_video_sha256": manifest["source"]["sha256"],
            "reviewer": "", "frames": [
                {"frame_index": f["frame_index"], "timestamp_seconds": f["timestamp_seconds"],
                 "image_sha256": f["image_sha256"], "frame_status": "pending", "frame_reason": "",
                 "inventory_complete": False, "unresolved_groups": False, "notes": "", "players": []}
                for f in manifest["frames"]]}


def prepare(config_path, output_dir):
    config_path, output = Path(config_path).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Use a fresh output directory; existing reviews are never overwritten")
    config = _read_json(config_path, "review config")
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported review config version")
    root = (config_path.parent / config["project_root"]).resolve()
    camera_path = root / config["camera_config"]
    camera = _read_json(camera_path, "camera config")
    camera_root = (camera_path.parent / camera["project_root"]).resolve()
    corpus_path = camera_root / camera["anchor_corpus"]
    corpus = _read_json(corpus_path, "anchor corpus")
    validate_corpus(corpus)
    split_path = camera_root / camera["detector_split_config"]
    split = _read_json(split_path, "split config")
    if ((split_path.parent / split["project_root"] / split["anchor_corpus"]).resolve() != corpus_path.resolve()):
        raise ValueError("Split config belongs to a different corpus")
    source = (camera_root / corpus["source_video"]).resolve()
    refs_path = root / config["reference_annotations"]
    refs = _read_json(refs_path, "reference candidates")
    if (root / refs["video_path"]).resolve() != source:
        raise ValueError("Reference annotations belong to a different video")
    clean_path = camera_root / camera["frames_manifest"]
    clean = _read_json(clean_path, "existing clean frames")
    if (root / clean["source_video"]).resolve() != source:
        raise ValueError("Existing frame manifest belongs to a different video")
    known = {f["frame_index"]: f for f in clean["frames"]}
    if len(known) != len(clean["frames"]):
        raise ValueError("Duplicate existing clean frame")
    meta = corpus["video_metadata"]
    fps = meta["fps"]
    frames = select_frames(config, camera["setup_frame_indices"], split["splits"], fps,
                           split["minimum_split_gap_seconds"])
    references = reference_inventory(corpus, refs, [camera["anchor_corpus"], config["reference_annotations"]])
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open source video")
        actual = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        decoded_fps = capture.get(cv2.CAP_PROP_FPS)
        if actual != [meta["width"], meta["height"]] or not math.isclose(decoded_fps, fps, rel_tol=1e-6):
            raise ValueError("Source dimensions/frame rate differ from manual corpus")
        if count != meta["frame_count"] or config["end_frame_index_inclusive"] >= count:
            raise ValueError("Source frame count/interval mismatch")
        print("Hashing source video (streamed)...", flush=True)
        source_hash = file_hash(source)
        output.mkdir(parents=True)
        (output / "frames").mkdir()
        wanted = {f["frame_index"]: f for f in frames}
        start, end = min(wanted), max(wanted)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, start) or int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) != start:
            raise ValueError("Could not seek to the native start frame")
        thumbnails = []
        for index in range(start, end + 1):
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Decode failed at native frame {index}")
            if int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) != index + 1:
                raise ValueError("Decoder/native frame index mismatch")
            if index not in wanted:
                continue
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(timestamp) or abs(timestamp - index / fps) > .5 / fps:
                raise ValueError("Non-CFR timestamp or wrong frame; explicit PTS adapter required")
            entry = wanted[index]
            if index in known:
                old = known[index]
                old_path = clean_path.parent / old["path"]
                if old.get("contains_overlays") is not False or file_hash(old_path) != old["sha256"]:
                    raise ValueError("Existing clean-frame integrity check failed")
                if not np.array_equal(image, cv2.imread(str(old_path))):
                    raise ValueError(f"Decoded frame differs from existing raw anchor image at {index}")
            name = f"frames/f{index:06d}.png"
            if not cv2.imwrite(str(output / name), image):
                raise OSError("Frame image write failed")
            entry.update(image=name, image_sha256=file_hash(output / name), width=actual[0], height=actual[1],
                         decoded_timestamp_seconds=timestamp, contains_overlays=False,
                         matched_existing_clean_image=index in known, reference_candidates=references.get(index, []),
                         reference_status="pending_validation" if index in references else "missing_manual_reference")
            thumb = cv2.resize(image, (480, 270))
            cv2.rectangle(thumb, (0, 0), (480, 25), (20, 20, 20), -1)
            cv2.putText(thumb, f"{index / fps:.3f}s / {index}" + (" / FIRST" if entry["first_pass"] else ""),
                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
            thumbnails.append(thumb)
            print(json.dumps({"exported_frame": index, "reference_candidates": len(entry["reference_candidates"])}), flush=True)
    finally:
        capture.release()
    # Contact sheet is a diagnostic only; annotation uses the separate native PNGs.
    while len(thumbnails) % 4:
        thumbnails.append(np.zeros_like(thumbnails[0]))
    sheet = np.vstack([np.hstack(thumbnails[i:i+4]) for i in range(0, len(thumbnails), 4)])
    cv2.imwrite(str(output / "contact-sheet.jpg"), sheet)
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    manifest = {"schema_version": 1, "benchmark_id": config["benchmark_id"], "status": "selection_frozen_review_pending",
        "project_root": os.path.relpath(root, output).replace("\\", "/"), "source": {
            "video_id": corpus["corpus_id"], "path": os.path.relpath(source, root).replace("\\", "/"),
            "sha256": source_hash, "width": meta["width"], "height": meta["height"], "fps": fps,
            "decoder_reported_average_fps": decoded_fps,
            "frame_count": count, "index_convention": "zero_based_native_decode_order",
            "timestamp_policy": "frame_index/fps_verified_against_decoder_pts_at_exported_frames"},
        "interval": {k: config[k] for k in ("start_frame_index", "end_frame_index_inclusive")},
        "setup_frame_indices": camera["setup_frame_indices"], "frames": frames, "teams": config["teams"],
        "protocol": config["protocol"], "coordinate_system": corpus["coordinate_system"],
        "provenance": {"checkpoint_commit": git_head, "opencv_version": cv2.__version__,
            "inputs": [{"path": os.path.relpath(p, root).replace("\\", "/"), "sha256": file_hash(p)}
                       for p in (config_path, camera_path, corpus_path, split_path, refs_path, clean_path)],
            "implementation_sha256": file_hash(__file__),
            "dashboard_template_sha256": file_hash(Path(__file__).with_name("positioning_review.html"))},
        "component_execution": {"detection": "not_run", "tracking": "not_run", "teams": "not_run",
                                "reference_calibration": "not_refitted", "automatic_calibration": "not_run"},
        "exposure": {"development_only": True, "prior_pitch_training_and_algorithm_development": True,
                     "detector_holdouts_and_temporal_neighbourhoods_excluded": True,
                     "setup_frames_scored": False},
        "limitations": ["No player labels exist until a human reviews and imports the draft",
                        "Reference candidates are not validated calibrations", "No model quality approval",
                        "No roster identities; manual clip-local identities only",
                        "Source dimensions are assumed, not surveyed metric ground truth"]}
    _write_json_atomic(output / "manifest.json", manifest)
    template = annotation_template(manifest, file_hash(output / "manifest.json"))
    _write_json_atomic(output / "review-template.json", template)
    payload = json.dumps({"manifest": manifest, "draft": template}, allow_nan=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("positioning_review.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(html.replace("__REVIEW_PAYLOAD__", payload), encoding="utf-8")
    return {"status": manifest["status"], "frames": len(frames),
            "first_pass_frames": sum(f["first_pass"] for f in frames), "dashboard": str(output / "index.html")}


def _text(value, label, required=False):
    if not isinstance(value, str) or len(value) > 2000 or (required and not value.strip()):
        raise ValueError(f"Invalid {label}")


def validate_review(review, manifest, manifest_hash):
    if (review.get("schema_version") != 1 or review.get("kind") != "manual_player_review" or
            review.get("benchmark_id") != manifest["benchmark_id"] or
            review.get("manifest_sha256") != manifest_hash or
            review.get("source_video_sha256") != manifest["source"]["sha256"]):
        raise ValueError("Review belongs to a different manifest/source or schema")
    _text(review.get("reviewer"), "reviewer", required=True)
    frames = review.get("frames")
    if not isinstance(frames, list) or [f.get("frame_index") for f in frames] != [f["frame_index"] for f in manifest["frames"]]:
        raise ValueError("Review frame list changed; setup/extra/reordered frames are not allowed")
    counts = {"frames": len(frames), "completed_frames": 0, "first_pass_frames": 0,
              "completed_first_pass_frames": 0, "observations": 0, "observable_player_ground_points": 0,
              "confirmed_identity_observations": 0, "frames_with_unresolved_groups": 0}
    for frame, expected in zip(frames, manifest["frames"]):
        if (frame.get("image_sha256") != expected["image_sha256"] or
                frame.get("timestamp_seconds") != expected["timestamp_seconds"]):
            raise ValueError("Frame timestamp or image identity changed")
        status = frame.get("frame_status")
        if status not in ("pending", "usable", "unusable"):
            raise ValueError("Invalid frame status")
        for flag in ("inventory_complete", "unresolved_groups"):
            if type(frame.get(flag)) is not bool:
                raise ValueError(f"Expected boolean {flag}")
        _text(frame.get("notes"), "frame notes", required=frame["unresolved_groups"])
        _text(frame.get("frame_reason"), "frame reason", required=status == "unusable")
        players = frame.get("players")
        if not isinstance(players, list):
            raise ValueError("Expected player observation list")
        ids, identities = set(), set()
        all_reviewed = True
        for player in players:
            oid = player.get("observation_id")
            _text(oid, "observation ID", required=True)
            if oid in ids:
                raise ValueError("Duplicate observation ID in a frame")
            ids.add(oid)
            box = player.get("bbox_xyxy")
            w, h = expected["width"], expected["height"]
            if (not isinstance(box, list) or len(box) != 4 or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in box) or
                    not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
                raise ValueError("Invalid native-image bounding box")
            ground = player.get("ground_status")
            if ground not in ("unreviewed", "visible", "occluded", "airborne", "truncated", "ambiguous"):
                raise ValueError("Invalid ground visibility")
            pixel = player.get("ground_pixel")
            if ground == "visible":
                if (not isinstance(pixel, dict) or set(pixel) != {"x", "y"} or
                        any(type(pixel[k]) not in (int, float) or not math.isfinite(pixel[k]) or
                            not 0 <= pixel[k] < limit for k, limit in (("x", w), ("y", h)))):
                    raise ValueError("Visible ground requires an in-frame manual click")
            elif pixel is not None:
                raise ValueError("Hidden/ambiguous/unreviewed ground must have no coordinate")
            identity, identity_status = player.get("identity_id"), player.get("identity_status")
            if identity_status not in ("unreviewed", "confirmed", "unknown"):
                raise ValueError("Invalid identity status")
            if identity_status == "confirmed":
                _text(identity, "clip-local identity", required=True)
                if identity in identities:
                    raise ValueError("Same identity assigned to two people in one frame")
                identities.add(identity)
            elif identity is not None:
                raise ValueError("Uncertain identity must be null")
            if player.get("team_id") not in manifest["teams"] or player.get("role") not in ("unknown", "player", "referee", "other"):
                raise ValueError("Invalid team or role")
            if player.get("provenance") != "manual_review":
                raise ValueError("Predictions cannot be imported as manual player labels")
            _text(player.get("notes"), "observation notes")
            all_reviewed &= ground != "unreviewed" and identity_status != "unreviewed"
            counts["observations"] += 1
            counts["observable_player_ground_points"] += int(status == "usable" and ground == "visible" and player["role"] == "player")
            counts["confirmed_identity_observations"] += int(identity_status == "confirmed")
        complete = status == "unusable" or (status == "usable" and frame["inventory_complete"] and all_reviewed)
        counts["completed_frames"] += int(complete)
        counts["first_pass_frames"] += int(expected["first_pass"])
        counts["completed_first_pass_frames"] += int(complete and expected["first_pass"])
        counts["frames_with_unresolved_groups"] += int(frame["unresolved_groups"])
    counts["status"] = "player_review_complete_reference_validation_pending" if counts["completed_frames"] == len(frames) else "partial_player_review"
    counts["ready_for_metric_scoring"] = False
    return counts


def import_review(manifest_path, review_path, output_path, require_complete=False):
    manifest_path, review_path, output = Path(manifest_path).resolve(), Path(review_path).resolve(), Path(output_path).resolve()
    if output.exists():
        raise ValueError("Use a new annotation filename; previous manual reviews are never overwritten")
    manifest = _read_json(manifest_path, "manifest")
    root = (manifest_path.parent / manifest["project_root"]).resolve()
    if not output.is_relative_to(root / "benchmark/annotations/player-positioning"):
        raise ValueError("Import destination must be under benchmark/annotations/player-positioning")
    review = _read_json(review_path, "manual review")
    summary = validate_review(review, manifest, file_hash(manifest_path))
    if require_complete and summary["completed_frames"] != summary["frames"]:
        raise ValueError("Review is incomplete; omit --require-complete to preserve a partial review")
    for frame in manifest["frames"]:
        image = (manifest_path.parent / frame["image"]).resolve()
        if not image.is_relative_to(manifest_path.parent) or file_hash(image) != frame["image_sha256"]:
            raise ValueError("Review image changed or escaped bundle directory")
    result = copy.deepcopy(review)
    result["import_audit"] = {"review_file_sha256": file_hash(review_path), "summary": summary,
                              "importer_sha256": file_hash(__file__), "manual_labels_only": True}
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output, result)
    return {**summary, "annotations": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    imp = commands.add_parser("import-review")
    imp.add_argument("--manifest", type=Path, required=True)
    imp.add_argument("--review", type=Path, required=True)
    imp.add_argument("--output", type=Path, required=True)
    imp.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    try:
        result = (prepare(args.config, args.output_dir) if args.command == "prepare" else
                  import_review(args.manifest, args.review, args.output, args.require_complete))
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2
    except Exception as exc:
        print(json.dumps({"status": "runtime_failure", "message": str(exc)}))
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
