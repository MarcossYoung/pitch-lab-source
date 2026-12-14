"""Non-destructive, pitch-aware detection labels and reversible R1 viewer preview."""
from __future__ import annotations

import argparse
import base64
import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .auto_calibration import _read_json, _write_json_atomic
from .camera_model import image_to_pitch, pitch_to_image
from .positioning_map import MODES
from .positioning_review import file_hash
from .positioning_r1 import validate_cache

STATES = ("inside", "near_boundary", "outside", "uncertain")


def pitch_bounds(pitch):
    """Require explicit in-goal depths; zero is valid, absent is not assumed zero."""
    length, width, a, b = [float(pitch[k]) for k in
        ("playing_area_length_m", "playing_area_width_m", "in_goal_depth_a_m", "in_goal_depth_b_m")]
    if not all(math.isfinite(x) for x in (length, width, a, b)) or min(length, width) <= 0 or min(a, b) < 0:
        raise ValueError("Invalid pitch dimensions")
    return (-a, length+b, 0., width)


def region(xy, bounds, margin):
    x, y = xy
    left, right, top, bottom = bounds
    if not np.isfinite([x, y]).all():
        raise ValueError("Nonfinite pitch point")
    # Signed Euclidean distance to the rectangular enclosure, positive inside.
    if left <= x <= right and top <= y <= bottom:
        clearance = min(x-left, right-x, y-top, bottom-y)
    else:
        clearance = -math.hypot(max(left-x, 0., x-right), max(top-y, 0., y-bottom))
    state = "inside" if clearance > margin else "outside" if clearance < -margin else "near_boundary"
    return state, float(clearance)


def current_model(frame, mode):
    model = frame.get("reference", {}).get("fits", {}).get(mode, {}).get("model")
    if not model:
        raise ValueError("missing_calibration")
    if (model.get("frame_index") != frame["frame_index"] or
            abs(float(model["timestamp_seconds"])-frame["timestamp_seconds"]) > 1e-6 or
            model.get("image_size") != [frame["width"], frame["height"]]):
        raise ValueError("stale_or_mismatched_calibration")
    if model.get("mode") != mode or model.get("status") not in ("estimated", "accepted"):
        raise ValueError("unusable_calibration")
    provenance = model.get("provenance", {})
    if provenance.get("mode") in ("held_previous", "held", "rejected") or provenance.get("propagated_to_target") is False:
        raise ValueError("held_or_unreached_calibration")
    return model


def classify_detection(detection, frame, pitch, margin=2.):
    """No annotation, team, role or association may influence spatial classification."""
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Boundary margin must be finite and nonnegative")
    result = {"state": "uncertain", "reason": None, "per_model": {},
              "preview_hide_candidate": False, "pipeline_action": "keep",
              "ground_point_method": "bbox_bottom_centre", "reference_approved": frame.get("reference", {}).get("reference_approved") is True,
              "advisory_only": True}
    try:
        bounds = pitch_bounds(pitch)
        x1, y1, x2, y2 = map(float, detection["bbox_xyxy"])
        if (not np.isfinite([x1, y1, x2, y2]).all() or not 0 <= x1 < x2 <= frame["width"]
                or not 0 <= y1 < y2 <= frame["height"]):
            raise ValueError("invalid_detection_box")
        # A box cut off at the bottom/side cannot establish its foot location.
        if y2 >= frame["height"]-1 or x1 <= 1 or x2 >= frame["width"]-1:
            raise ValueError("image_edge_truncated_box")
        pixel = [(x1+x2)/2, y2]
        result["ground_pixel"] = dict(zip(("x", "y"), pixel))
    except (KeyError, TypeError, ValueError) as exc:
        result["reason"] = str(exc)
        return result
    for mode in MODES:
        try:
            model = current_model(frame, mode)
            xy = image_to_pitch(model, [pixel])[0]
            # Includes the legacy adapter; reject horizon/round-trip failures.
            if np.linalg.norm(pitch_to_image(model, [xy])[0]-pixel) > .01:
                raise ValueError("projection_round_trip_failed")
            state, clearance = region(xy, bounds, margin)
            result["per_model"][mode] = {"state": state, "x_m": float(xy[0]), "y_m": float(xy[1]),
                                          "signed_boundary_clearance_m": clearance}
        except (KeyError, TypeError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            result["per_model"][mode] = {"state": "uncertain", "reason": str(exc)}
    states = [result["per_model"][mode]["state"] for mode in MODES]
    if "uncertain" in states:
        result["reason"] = "unavailable_or_unreliable_projection"
    elif len(set(states)) != 1:
        result["reason"] = "reference_models_disagree_on_region"
    else:
        result["state"] = states[0]
        result["reason"] = "both_reference_models_agree_advisory_only"
        result["preview_hide_candidate"] = states[0] == "outside"
    return result


def boundary_segments(frame, pitch, mode):
    """Sample distortion-aware boundary edges, never join across invalid projection."""
    try:
        left, right, top, bottom = pitch_bounds(pitch)
        model = current_model(frame, mode)
    except (KeyError, TypeError, ValueError):
        return []
    corners = [(left, top), (right, top), (right, bottom), (left, bottom), (left, top)]
    segments = []
    for start, end in zip(corners, corners[1:]):
        current = []
        for point in np.linspace(start, end, 160):
            try:
                uv = pitch_to_image(model, [point])[0]
                if not np.isfinite(uv).all() or not (-frame["width"] < uv[0] < 2*frame["width"] and -frame["height"] < uv[1] < 2*frame["height"]):
                    raise ValueError("far_outside_image")
                current.append(uv.tolist())
            except (KeyError, TypeError, ValueError, cv2.error, np.linalg.LinAlgError):
                if len(current) >= 2:
                    segments.append(current)
                current = []
        if len(current) >= 2:
            segments.append(current)
    return segments


def annotate(comparison, margin=2.):
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Boundary margin must be finite and nonnegative")
    result = copy.deepcopy(comparison)
    result["pitch_filter_policy"] = {
        "schema_version": 1, "boundary_margin_m": margin, "includes_in_goal": True,
        "method": "consensus_of_fixed_camera_and_legacy_reference_regions",
        "mode": "advisory_preview_only", "hard_rejection_enabled": False,
        "unknown_dimensions_or_invalid_stale_truncated_or_disagreement": "keep_uncertain",
        "source": "manual_reference_assisted_not_autonomous", "raw_detections_preserved": True,
        "r1_associations_and_metrics_unchanged": True,
        "warning": "Ground-plane approximation cannot establish player identity or elevated spectator positions; both fits share assumptions",
    }
    for frame in result["frames"]:
        counts = dict.fromkeys(STATES, 0)
        for detection in frame["detections"]:
            decision = classify_detection(detection, frame, result["pitch"], margin)
            detection["pitch_filter"] = decision
            counts[decision["state"]] += 1
        # Human labels are consulted only AFTER classification, for exclusion auditing.
        reviewed_players = {p["observation_id"] for p in frame["players"] if p["role"] == "player"}
        flagged = [d["detection_id"] for d in frame["detections"] if d["pitch_filter"]["preview_hide_candidate"]
                   and d.get("matched_observation_id") in reviewed_players]
        frame["pitch_filter_summary"] = {"counts": counts, "total_detections": len(frame["detections"]),
                                          "outside_candidates_matched_to_reviewed_players": flagged}
        frame["pitch_boundary_segments"] = {mode: boundary_segments(frame, result["pitch"], mode) for mode in MODES}
    result["pitch_filter_summary"] = {"counts": {s: sum(f["pitch_filter_summary"]["counts"][s] for f in result["frames"]) for s in STATES},
                                      "total_detections": sum(len(f["detections"]) for f in result["frames"]),
                                      "outside_candidates_matched_to_reviewed_players": [d for f in result["frames"] for d in f["pitch_filter_summary"]["outside_candidates_matched_to_reviewed_players"]]}
    return result


def run(comparison_path, manifest_path, output, margin=2.):
    if output.exists():
        raise ValueError("Use a fresh output directory")
    comparison = _read_json(comparison_path, "R1 comparison")
    manifest = _read_json(manifest_path, "frozen manifest")
    if comparison.get("schema_version") != 1 or comparison.get("variant") != "R1_vs_R0":
        raise ValueError("Expected an R1 comparison")
    manifest_hash = file_hash(manifest_path)
    if comparison["provenance"]["manifest_sha256"] != manifest_hash:
        raise ValueError("Comparison manifest mismatch")
    root = (manifest_path.parent / manifest["project_root"]).resolve()
    for source in manifest["provenance"]["inputs"]:
        if file_hash(root / source["path"]) != source["sha256"]:
            raise ValueError("Frozen input changed: " + source["path"])
    frames = [f for f in manifest["frames"] if f["first_pass"]]
    if [f["frame_index"] for f in comparison["frames"]] != [f["frame_index"] for f in frames]:
        raise ValueError("Comparison frame selection changed")
    for f, expected in zip(comparison["frames"], frames):
        if any(f[k] != expected[k] for k in ("timestamp_seconds", "width", "height", "image_sha256")) or f["frame_index"] in manifest["setup_frame_indices"]:
            raise ValueError("Comparison frame identity mismatch")
    cache = {"schema_version": 1, "manifest_sha256": manifest_hash,
             "source_video_sha256": comparison["provenance"]["source_video_sha256"], "frames": comparison["frames"]}
    if cache["source_video_sha256"] != manifest["source"]["sha256"]:
        raise ValueError("Comparison video mismatch")
    validate_cache(cache, comparison, manifest_hash)
    images = {}
    for f in frames:
        path = manifest_path.parent / f["image"]
        if file_hash(path) != f["image_sha256"]:
            raise ValueError("Source image changed")
        images[str(f["frame_index"])] = "data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode("ascii")
    result = annotate(comparison, margin)
    result["provenance"]["pitch_filter_input_sha256"] = file_hash(comparison_path)
    result["provenance"]["pitch_filter_implementation_sha256"] = file_hash(__file__)
    template_path = Path(__file__).with_name("positioning_map.html")
    result["provenance"]["pitch_filter_template_sha256"] = file_hash(template_path)
    template = template_path.read_text(encoding="utf-8")
    data = json.dumps({"map": result, "images": images}, allow_nan=False).replace("<", "\\u003c")
    output.mkdir(parents=True)
    _write_json_atomic(output / "comparison.json", result)
    (output / "index.html").write_text(template.replace("__MAP_DATA__", data), encoding="utf-8")
    lines = ["# Pitch-aware filtering preview", "", "Advisory only. Original detections, R1 associations and metrics are unchanged.",
             f"Boundary buffer: {margin:g}m on both sides of the enclosure edge, including in-goal. Unknown/invalid or disagreeing projections stay uncertain.", "",
             "| Time | Inside | Near boundary | Outside candidates | Uncertain | Outside candidates matched to reviewed players |",
             "| --- | --- | --- | --- | --- | --- |"]
    for f in result["frames"]:
        c, audit = f["pitch_filter_summary"]["counts"], f["pitch_filter_summary"]["outside_candidates_matched_to_reviewed_players"]
        lines.append(f"| {f['timestamp_seconds']} | {c['inside']} | {c['near_boundary']} | {c['outside']} | {c['uncertain']} | {len(audit)} |")
    lines += ["", "[Open viewer](index.html)", "", "Use 'Hide outside candidates (preview)' to hide only outside detector boxes/paired R1 squares; all table rows and manual R0 circles remain. Selecting a hidden detection temporarily reveals it.",
              "", "This does not identify players, label false positives, approve calibration or improve benchmark scores. Elevated spectators and uncertain feet violate the ground-plane approximation. No model was retrained or rerun."]
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison", "manifest", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--boundary-margin-metres", type=float, default=2.)
    args = parser.parse_args()
    try:
        result = run(args.comparison, args.manifest, args.output_dir, args.boundary_margin_metres)
        print(json.dumps({"status": "completed_advisory_only", "summary": result["pitch_filter_summary"], "viewer": str(args.output_dir / "index.html")}))
        return 0
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
