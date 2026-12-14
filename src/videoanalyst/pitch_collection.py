"""Training collection import, offline review artifact, and audited review apply."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path

from .auto_calibration import _read_json, _write_json_atomic, export_frames, validate_corpus
from .pitch_dataset import digest, export_dataset
from .pitch_geometry import POINT_LANDMARKS, X_LINES, Y_LINES, intersection_points


def read_config(path):
    path = Path(path).resolve()
    config = _read_json(path, "collection config")
    return config, (path.parent / config["project_root"]).resolve()


def select_lowest_rms(candidates):
    """Whole-record selection; no blending of clicks across revisions."""
    for candidate in candidates:
        rms = candidate["record"].get("rms_reprojection_error")
        if isinstance(rms, bool) or not isinstance(rms, (int, float)) or not math.isfinite(rms) or rms < 0:
            raise ValueError("Every candidate must have an explicit finite nonnegative RMS")
    return min(candidates, key=lambda c: (c["record"]["rms_reprojection_error"], c["source_file"], c["record_index"]))


def refresh_summary(corpus):
    anchors = corpus["anchors"]
    points = [p for a in anchors for p in a["intersections"]]
    flags = [p.get("training_labels", {}).get("player_obstructed") for p in points]
    corpus.setdefault("summary", {}).update(anchor_frames=len(anchors), landmark_observations=len(points),
        player_obstructed_observations=sum(v is True for v in flags),
        player_unobstructed_observations=sum(v is False for v in flags),
        player_obstruction_unreviewed_observations=sum(v is None for v in flags),
        player_obstruction_reviewed_frames=sum(all(p.get("training_labels", {}).get("player_obstructed") is not None
                                               for p in a["intersections"]) for a in anchors))


def import_candidates(config_path):
    config, root = read_config(config_path)
    spec = config["candidate_import"]
    destination = (root / spec["destination"]).resolve()
    if not destination.is_relative_to(root / "benchmark/anchors"):
        raise ValueError("Import destination must be in benchmark/anchors")
    if destination.exists():
        raise ValueError("Imported corpus already exists; preserve its reviews instead of re-importing")
    grouped, metadata = {}, None
    for value in spec["files"]:
        path = root / value
        data = _read_json(path, "calibration candidates")
        if Path(data["video_path"]).name != Path(spec["video_path"]).name:
            raise ValueError("Candidate video filename does not match selected video")
        metadata = metadata or data
        for index, record in enumerate(data["calibrations"]):
            if record["frame_index"] in spec.get("excluded_frame_indices", []):
                continue
            grouped.setdefault(record["frame_index"], []).append({"source_file": value,
                "source_sha256": digest(path), "record_index": index, "record": record})
    if len(grouped) != spec["expected_frames"]:
        raise ValueError("Unexpected frame count; refusing to expand collection")
    anchors = []
    for frame_index, candidates in sorted(grouped.items()):
        winner = select_lowest_rms(candidates)
        row = winner["record"]
        points = copy.deepcopy(row["landmarks_used"])
        for point in points:
            point["training_labels"] = {"manually_clicked": True, "in_usable_frame": True,
                "player_obstructed": None, "manual_provenance": "user_confirmed_legacy_calibration"}
        anchors.append({"frame_index": frame_index, "frame_time_seconds": row["frame_time_seconds"],
            "intersections": points, "homography": copy.deepcopy(row["homography"]),
            "internal_fit_rms_metres": row["rms_reprojection_error"],
            "selected_x_lines": row.get("selected_x_lines", []), "selected_y_lines": row.get("selected_y_lines", []),
            "goal_post_review": {name: {"status": "unreviewed", "pixel": None} for name in POINT_LANDMARKS},
            "review_status": "obstruction_and_goal_posts_pending",
            "selection_provenance": {"rule": "lowest_rms_whole_record", "rms_is_not_independent_click_validation": True,
                "tie_break": "source_file_then_record_index", "selected_source_file": winner["source_file"],
                "selected_record_index": winner["record_index"], "selected_source_sha256": winner["source_sha256"],
                "candidates": [{"source_file": c["source_file"], "source_sha256": c["source_sha256"],
                                "record_index": c["record_index"], "rms": c["record"]["rms_reprojection_error"],
                                "landmark_count": len(c["record"]["landmarks_used"])} for c in candidates]}})
    corpus = {"schema_version": 1, "corpus_id": "260718-prea-cuba-v-hindu-pitch-landmarks",
              "source_video": spec["video_path"], "video_metadata": copy.deepcopy(metadata["video_metadata"]),
              "coordinate_system": metadata["coordinate_system"],
              "training_policy": {"manual_anchors_only": True, "unreviewed_player_obstruction_value": None},
              "anchors": anchors}
    corpus["video_metadata"]["path"] = spec["video_path"]
    refresh_summary(corpus)
    validate_corpus(corpus)
    # Decode first, so missing video cannot leave a misleading completed corpus.
    export_frames(root / spec["video_path"], anchors, root / spec["frames_dir"])
    _write_json_atomic(destination, corpus)
    return {"status": "imported_pending_review", "frames": len(anchors),
            "points": sum(len(a["intersections"]) for a in anchors), "corpus": str(destination)}


def intersection_catalog(corpus):
    """Canonical names and coordinates; unknown dead-ball depths are never guessed."""
    coordinate_system = corpus.get("coordinate_system", {})
    xs, depths = list(X_LINES), {}
    for side in ("a", "b"):
        value = coordinate_system.get(f"in_goal_depth_{side}_m")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
            xs.append(f"dead_ball_line_{side}")
            depths[f"in_goal_depth_{side}_m"] = value
    return {p.name: {"name": p.name, "pitch": {"x": p.pitch_x, "y": p.pitch_y},
                     "x_line": p.x_line, "y_line": p.y_line}
            for p in intersection_points(xs, list(Y_LINES), **depths)}


def valid_pixel(pixel, frame):
    return isinstance(pixel, dict) and set(pixel) == {"x", "y"} and all(
        isinstance(pixel[a], (int, float)) and not isinstance(pixel[a], bool) and math.isfinite(pixel[a])
        and 0 <= pixel[a] < frame[limit] for a, limit in (("x", "width"), ("y", "height")))


def review_projections(anchor, image, catalog):
    """Use the shared projection contract, never a physical model's H on raw pixels."""
    from .camera_model import advisory_projections, legacy_homography
    model = anchor.get("camera_calibration")
    if model is not None:
        if (model.get("frame_index") != anchor["frame_index"] or
                model.get("image_size") != [image["width"], image["height"]]):
            return {"mode": "unavailable", "points": {}, "reason": "camera_frame_or_dimensions_mismatch"}
    else:
        matrix = (anchor.get("homography") or {}).get("pitch_to_pixel")
        try:
            model = legacy_homography(matrix, frame_index=anchor["frame_index"],
                timestamp_seconds=anchor["frame_time_seconds"], image_size=[image["width"], image["height"]])
        except (ValueError, TypeError):
            return {"mode": "unavailable", "points": {}, "reason": "no_usable_stored_homography"}
    return {"mode": model.get("mode"), "image_space": "raw_native_pixels",
            "points": advisory_projections(model, catalog)}


def review_payload(config_path, dashboard_dir):
    config, root = read_config(config_path)
    frames, sources = [], []
    for source in config["sources"]:
        cfg, cfg_root = read_config(root / source["config"])
        corpus_path = (cfg_root / cfg["anchor_corpus"]).resolve()
        corpus = _read_json(corpus_path, "corpus")
        catalog = intersection_catalog(corpus)
        post_catalog = [{"name": p.name, "pitch": {"x": p.pitch_x, "y": p.pitch_y}}
                        for p in POINT_LANDMARKS.values()]
        manifest_path = cfg_root / cfg["frames_manifest"]
        images = {f["frame_index"]: f for f in _read_json(manifest_path, "frames")["frames"]}
        sources.append({"video_id": source["video_id"], "corpus_sha256": digest(corpus_path)})
        splits = {index: split for split, indices in cfg["splits"].items() for index in indices}
        for anchor in corpus["anchors"]:
            entry = images[anchor["frame_index"]]
            image_path = (manifest_path.parent / entry["path"]).resolve()
            if digest(image_path) != entry["sha256"]:
                raise ValueError("Image hash mismatch")
            goals = copy.deepcopy(anchor.get("goal_post_review", {}))
            for name in POINT_LANDMARKS:
                point = next((p for p in anchor["intersections"] if p["name"] == name), None)
                flag = point.get("training_labels", {}).get("player_obstructed") if point else None
                goals.setdefault(name, {"status": "visible" if flag is False else "obstructed" if flag is True else "unreviewed",
                                        "pixel": point["pixel"] if point else None})
            frames.append({"sample_id": f"{source['video_id']}:{anchor['frame_index']}", "video_id": source["video_id"],
                "frame_index": anchor["frame_index"], "time": anchor["frame_time_seconds"], "split": splits[anchor["frame_index"]],
                "image": os.path.relpath(image_path, dashboard_dir).replace("\\", "/"), "image_sha256": entry["sha256"],
                "width": entry["width"], "height": entry["height"], "goals": goals,
                "intersection_catalog": list(catalog.values()),
                # Advisory only: never fit a new transform or trust a draft's geometry.
                "stored_pitch_to_pixel": copy.deepcopy((anchor.get("homography") or {}).get("pitch_to_pixel")),
                "point_landmark_catalog": post_catalog,
                "projection_advisory": review_projections(anchor, entry, [*catalog.values(), *post_catalog]),
                "alignment_reviewed": anchor.get("image_alignment_reviewed", source["video_id"] == "miami-houston"),
                "landmarks": [{"name": p["name"], "pixel": p["pixel"],
                               "obstructed": p.get("training_labels", {}).get("player_obstructed")}
                              for p in anchor["intersections"]],
                "selection": anchor.get("selection_provenance"), "rms": anchor.get("internal_fit_rms_metres")})
    if len(frames) != config["expected_frames"]:
        raise ValueError(f"Collection no longer contains exactly {config['expected_frames']} configured frames")
    compatible = []
    for migration in config.get("review_migrations", []):
        target = next((s for s in sources if s["video_id"] == migration["video_id"]), None)
        if target and target["corpus_sha256"] == migration.get("to_corpus_sha256"):
            previous_sources = copy.deepcopy(sources)
            next(s for s in previous_sources if s["video_id"] == target["video_id"])["corpus_sha256"] = migration["from_corpus_sha256"]
            compatible.append({"sources": previous_sources, "excluded_sample_ids": [
                f"{target['video_id']}:{index}" for index in migration["excluded_frame_indices"]]})
    return {"schema_version": 1, "sources": sources, "frames": frames, "compatible_reviews": compatible}


def dashboard(config_path, output_dir):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = review_payload(config_path, output_dir)
    from .pitch_learning_curve import build_plan
    payload["curve"] = build_plan(config_path)
    _, root = read_config(config_path)
    history_path = root / "output/pitch_detector/runs/baseline-20260924/history.json"
    payload["historical_smoke"] = _read_json(history_path, "history") if history_path.exists() else None
    template = Path(__file__).with_name("pitch_dashboard.html").read_text(encoding="utf-8")
    # Only trusted template is executable. Encode '<' to prevent script-tag injection.
    encoded = json.dumps(payload).replace("<", "\\u003c")
    html = template.replace("__COLLECTION_DATA__", encoded)
    path = output_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return {"status": "dashboard_ready", "frames": len(payload["frames"]), "path": str(path)}


def apply_review(config_path, review_path):
    config, root = read_config(config_path)
    review = _read_json(Path(review_path), "review")
    if review.get("schema_version") != 1:
        raise ValueError("Unsupported review schema")
    expected = review_payload(config_path, root)
    if review["sources"] != expected["sources"]:
        raise ValueError("Stale review: source corpus changed. Rebuild the dashboard before editing")
    frames = {f["sample_id"]: f for f in review["frames"]}
    if len(frames) != len(review["frames"]) or set(frames) != {f["sample_id"] for f in expected["frames"]}:
        raise ValueError("Review must contain exactly the configured frames")
    pending_writes, added, intersections_added, reviewed = [], 0, 0, 0
    for source in config["sources"]:
        cfg, cfg_root = read_config(root / source["config"])
        path = cfg_root / cfg["anchor_corpus"]
        corpus = _read_json(path, "corpus")
        catalog = intersection_catalog(corpus)
        for anchor in corpus["anchors"]:
            key = f"{source['video_id']}:{anchor['frame_index']}"
            incoming, original = frames[key], next(f for f in expected["frames"] if f["sample_id"] == key)
            if incoming["image_sha256"] != original["image_sha256"]:
                raise ValueError("Review image changed")
            # Coordinates of existing intersections may not be silently changed by this UI.
            labels = {p["name"]: p for p in incoming["landmarks"]}
            existing_names = {p["name"] for p in anchor["intersections"]}
            if len(labels) != len(incoming["landmarks"]) or not existing_names <= set(labels):
                raise ValueError("Duplicate names or removal of existing landmarks")
            alignment = incoming.get("alignment_reviewed")
            if not isinstance(alignment, bool):
                raise ValueError("Explicit alignment confirmation required")
            for name in sorted(set(labels) - existing_names):
                label = labels[name]
                if name not in catalog:
                    raise ValueError(f"Unknown intersection or unavailable pitch coordinates: {name}")
                if not alignment or not valid_pixel(label.get("pixel"), original):
                    raise ValueError("New intersections require alignment confirmation and an in-image manual click")
                obstruction = label.get("obstructed")
                if obstruction is not None and not isinstance(obstruction, bool):
                    raise ValueError("Obstruction must be true, false, or null")
                anchor["intersections"].append({**copy.deepcopy(catalog[name]), "pixel": copy.deepcopy(label["pixel"]),
                    "training_labels": {"manually_clicked": True, "in_usable_frame": True,
                                        "player_obstructed": obstruction, "manual_provenance": "interactive_intersection_review"}})
                intersections_added += 1
            for point in anchor["intersections"]:
                label = labels[point["name"]]
                if label["pixel"] != point["pixel"]:
                    raise ValueError("Existing landmark coordinates were changed")
                value = label["obstructed"]
                if value is not None and not isinstance(value, bool):
                    raise ValueError("Obstruction must be true, false, or null")
                if not alignment and value is not None and value != point.get("training_labels", {}).get("player_obstructed"):
                    raise ValueError("Confirm image/landmark alignment before reviewing obstruction")
                point.setdefault("training_labels", {})["player_obstructed"] = value
            goals = incoming["goals"]
            if set(goals) != set(POINT_LANDMARKS):
                raise ValueError("All four goal-post review fields required")
            for name, item in goals.items():
                status, pixel = item["status"], item.get("pixel")
                if status not in ("unreviewed", "visible", "obstructed", "not_in_view"):
                    raise ValueError("Unknown goal status")
                if status == "visible" and pixel is None:
                    raise ValueError(f"Click the ground-contact base of {name}")
                if pixel is not None:
                    if not valid_pixel(pixel, original):
                        raise ValueError("Goal-post pixel must be finite and inside the original image")
                existing = next((p for p in anchor["intersections"] if p["name"] == name), None)
                if existing and status == "not_in_view":
                    raise ValueError("A clicked goal post cannot simultaneously be not_in_view")
                if pixel is not None and status in ("visible", "obstructed"):
                    if not alignment:
                        raise ValueError("Confirm frame alignment before goal-post clicks")
                    canonical = POINT_LANDMARKS[name]
                    if existing is None:
                        existing = {"name": name, "pitch": {"x": canonical.pitch_x, "y": canonical.pitch_y}, "pixel": pixel}
                        anchor["intersections"].append(existing)
                        added += 1
                    if existing["pixel"] != pixel:
                        raise ValueError("This review adds missing goal posts; existing coordinates require separate calibration")
                    existing["training_labels"] = {"manually_clicked": True, "in_usable_frame": True,
                        "player_obstructed": status == "obstructed", "manual_provenance": "interactive_review"}
                elif existing:
                    existing.setdefault("training_labels", {})["player_obstructed"] = None if status == "unreviewed" else True
            anchor["goal_post_review"] = goals
            anchor["image_alignment_reviewed"] = alignment
            anchor["review_status"] = "complete" if alignment and all(p["training_labels"]["player_obstructed"] is not None
                for p in anchor["intersections"]) and all(g["status"] != "unreviewed" for g in goals.values()) else "pending"
            reviewed += anchor["review_status"] == "complete"
            anchor["stored_homography_refit_after_review"] = False
        validate_corpus(corpus)
        refresh_summary(corpus)
        pending_writes.append((path, corpus))
    # Validate all files before any mutation. Content-addressed backups are recoverable.
    for path, corpus in pending_writes:
        backup = root / "output/pitch_detector/review-backups" / (digest(path) + ".json")
        if not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(path.read_bytes())
        _write_json_atomic(path, corpus)
    return {"status": "review_applied", "frames_complete": reviewed, "goal_posts_added": added,
            "intersections_added": intersections_added,
            "next": "Re-export the collection, rebuild dashboard, then run learning curve when review is complete"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("import-candidates", "export", "dashboard", "apply-review"):
        child = sub.add_parser(command)
        child.add_argument("--config", type=Path, required=True)
        if command == "dashboard":
            child.add_argument("--output-dir", type=Path, required=True)
        if command == "apply-review":
            child.add_argument("--review", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "import-candidates":
            result = import_candidates(args.config)
        elif args.command == "export":
            result = export_dataset(args.config)
        elif args.command == "dashboard":
            result = dashboard(args.config, args.output_dir)
        else:
            result = apply_review(args.config, args.review)
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
