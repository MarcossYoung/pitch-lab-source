"""One-shot, leave-one-anchor-out full-image calibration benchmark.

The predictor never receives the target frame's clicked pixels. It transfers the
pitch homography using feature matches and independent paint support, refines locally,
writes predictions, and only then opens the held-out clicks for scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from .benchmark import (
    EXIT_BENCHMARK_FAILED,
    EXIT_INVALID_INPUT,
    EXIT_RUNTIME_FAILURE,
    EXIT_SUCCESS,
    BenchmarkInputError,
)
from .calibration import apply_homography, compute_homographies
from .calibration_flow import redetect_landmark_pixel
from .transfer_validation import DEFAULTS, detect_painted_segments, spatial_support, validate_pitch_grid
from .pitch_lines import associate_pitch_lines, group_painted_segments, refine_grid_from_lines, draw_line_groups


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise BenchmarkInputError(f"{label.upper()}_NOT_FOUND", f"{label} not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkInputError(
            f"{label.upper()}_INVALID_JSON", f"Could not read {label}: {path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise BenchmarkInputError(f"{label.upper()}_INVALID_ROOT", f"{label} must be an object")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _percentile(values: Sequence[float], proportion: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * proportion
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def validate_corpus(corpus: dict[str, Any]) -> list[dict[str, Any]]:
    anchors = corpus.get("anchors")
    if not isinstance(anchors, list) or len(anchors) < 2:
        raise BenchmarkInputError("INVALID_ANCHORS", "anchor corpus needs at least two anchors")
    seen: set[int] = set()
    validated: list[dict[str, Any]] = []
    for position, anchor in enumerate(anchors):
        if not isinstance(anchor, dict):
            raise BenchmarkInputError("INVALID_ANCHOR", f"anchors[{position}] must be an object")
        frame_index = anchor.get("frame_index")
        if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
            raise BenchmarkInputError(
                "INVALID_FRAME_INDEX", f"anchors[{position}].frame_index must be non-negative integer"
            )
        if frame_index in seen:
            raise BenchmarkInputError("DUPLICATE_FRAME", f"duplicate anchor frame {frame_index}")
        seen.add(frame_index)
        records = anchor.get("intersections")
        if not isinstance(records, list) or len(records) < 4:
            raise BenchmarkInputError(
                "INSUFFICIENT_LANDMARKS", f"anchor frame {frame_index} needs at least four landmarks"
            )
        names: set[str] = set()
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get("name"), str):
                raise BenchmarkInputError("INVALID_LANDMARK", f"invalid landmark in frame {frame_index}")
            if record["name"] in names:
                raise BenchmarkInputError(
                    "DUPLICATE_LANDMARK", f"duplicate {record['name']} in frame {frame_index}"
                )
            names.add(record["name"])
            for group in ("pitch", "pixel"):
                point = record.get(group)
                if not isinstance(point, dict):
                    raise BenchmarkInputError("INVALID_LANDMARK", f"{record['name']}.{group} missing")
                for axis in ("x", "y"):
                    value = point.get(axis)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise BenchmarkInputError(
                            "INVALID_LANDMARK", f"{record['name']}.{group}.{axis} must be finite"
                        )
        validated.append(anchor)
    return sorted(validated, key=lambda value: int(value["frame_index"]))


def select_reference_anchor(
    target_frame_index: int, anchors: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    return select_reference_anchor_candidates(target_frame_index, anchors, maximum_candidates=1)[0]


def select_reference_anchor_candidates(
    target_frame_index: int, anchors: Sequence[dict[str, Any]], *, maximum_candidates: int = 3
) -> list[dict[str, Any]]:
    if maximum_candidates < 1:
        raise BenchmarkInputError("INVALID_CANDIDATE_COUNT", "maximum_candidates must be positive")
    candidates = [anchor for anchor in anchors if int(anchor["frame_index"]) != target_frame_index]
    if not candidates:
        raise BenchmarkInputError("NO_REFERENCE_ANCHOR", "no different reference anchor is available")
    return sorted(
        candidates,
        key=lambda anchor: (abs(int(anchor["frame_index"]) - target_frame_index), int(anchor["frame_index"])),
    )[:maximum_candidates]


def _anchor_pitch_to_pixel(anchor: dict[str, Any]) -> tuple[list[list[float]], str, float | None]:
    homography = anchor.get("homography")
    if isinstance(homography, dict) and isinstance(homography.get("pitch_to_pixel"), list):
        return homography["pitch_to_pixel"], "stored_manual_homography", anchor.get("internal_fit_rms_metres")
    records = anchor["intersections"]
    pixels = [(float(item["pixel"]["x"]), float(item["pixel"]["y"])) for item in records]
    pitch = [(float(item["pitch"]["x"]), float(item["pitch"]["y"])) for item in records]
    _pixel_to_pitch, pitch_to_pixel, rms = compute_homographies(pixels, pitch)
    return pitch_to_pixel, "refit_from_manual_reference", rms


def _feature_mask(cv2, np, frame):
    """Broad pitch-region mask which retains white paint near green turf."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([25, 25, 20]), np.array([105, 255, 255]))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    return cv2.dilate(green, np.ones((31, 31), np.uint8), iterations=1)


def estimate_image_transform(
    source_frame,
    target_frame,
    *,
    maximum_features: int,
    ratio_test: float,
    ransac_threshold_px: float,
    minimum_matches: int,
    settings: dict[str, Any] | None = None,
    feature_cache: dict | None = None,
) -> tuple[Any | None, dict[str, Any]]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    settings = {**DEFAULTS, **(settings or {})}
    cv2.setRNGSeed(0)
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=maximum_features)
        norm, detector_name = cv2.NORM_L2, "sift"
    else:  # pragma: no cover - current OpenCV distributions include SIFT
        detector = cv2.ORB_create(nfeatures=maximum_features)
        norm, detector_name = cv2.NORM_HAMMING, "orb"
    def features(frame):
        key = (id(frame), maximum_features, detector_name)
        if feature_cache is not None and key in feature_cache:
            return feature_cache[key]
        value = detector.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), _feature_mask(cv2, np, frame))
        if feature_cache is not None:
            feature_cache[key] = value
        return value

    # run() retains every frame array for this cache's entire lifetime.
    source_keypoints, source_descriptors = features(source_frame)
    target_keypoints, target_descriptors = features(target_frame)
    diagnostics: dict[str, Any] = {
        "detector": detector_name,
        "source_keypoints": len(source_keypoints),
        "target_keypoints": len(target_keypoints),
        "ratio_test": ratio_test,
        "ransac_threshold_px": ransac_threshold_px,
    }
    if source_descriptors is None or target_descriptors is None:
        diagnostics.update(status="failed", stop_reason="descriptors_unavailable", matches=0, inliers=0)
        return None, diagnostics
    pairs = cv2.BFMatcher(norm).knnMatch(source_descriptors, target_descriptors, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < ratio_test * pair[1].distance]
    # A target feature may only support one correspondence.
    matches = sorted(matches, key=lambda match: (match.distance, match.queryIdx, match.trainIdx))
    unique_matches, used_targets = [], set()
    for match in matches:
        if match.trainIdx not in used_targets:
            unique_matches.append(match)
            used_targets.add(match.trainIdx)
    matches = unique_matches
    diagnostics["matches"] = len(matches)
    if len(matches) < minimum_matches:
        diagnostics.update(status="failed", stop_reason="insufficient_feature_matches", inliers=0)
        return None, diagnostics
    source_points = np.float32([source_keypoints[item.queryIdx].pt for item in matches]).reshape(-1, 1, 2)
    target_points = np.float32([target_keypoints[item.trainIdx].pt for item in matches]).reshape(-1, 1, 2)
    transform, inlier_mask = cv2.findHomography(
        source_points, target_points, cv2.RANSAC, ransac_threshold_px
    )
    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    diagnostics["inliers"] = inliers
    diagnostics["inlier_ratio"] = inliers / len(matches) if matches else 0.0
    if transform is None or inlier_mask is None:
        diagnostics.update(status="failed", stop_reason="image_ransac_failed")
        return None, diagnostics
    if inliers < settings["minimum_inliers"]:
        diagnostics.update(status="failed", stop_reason="insufficient_ransac_inliers")
        return None, diagnostics
    if diagnostics["inlier_ratio"] < settings["minimum_inlier_ratio"]:
        diagnostics.update(status="failed", stop_reason="insufficient_ransac_inlier_ratio")
        return None, diagnostics
    inlier = inlier_mask.ravel().astype(bool)
    diagnostics["spatial_support"] = {
        "source": spatial_support(source_points[inlier], source_frame.shape, settings),
        "target": spatial_support(target_points[inlier], target_frame.shape, settings),
    }
    if not all(support["passed"] for support in diagnostics["spatial_support"].values()):
        diagnostics.update(status="failed", stop_reason="ransac_inliers_not_spatially_distributed")
        return None, diagnostics
    if not np.isfinite(transform).all() or abs(float(transform[2, 2])) < 1e-12:
        diagnostics.update(status="failed", stop_reason="invalid_image_homography")
        return None, diagnostics
    transform = transform / transform[2, 2]
    diagnostics.update(status="ok", stop_reason=None)
    return transform, diagnostics


def _catalog(anchors: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for anchor in anchors:
        for item in anchor["intersections"]:
            candidate = {
                "name": item["name"],
                "pitch": {"x": float(item["pitch"]["x"]), "y": float(item["pitch"]["y"])},
                "x_line": item.get("x_line"),
                "y_line": item.get("y_line"),
            }
            previous = records.get(item["name"])
            if previous and previous["pitch"] != candidate["pitch"]:
                raise BenchmarkInputError(
                    "INCONSISTENT_PITCH_COORDINATE", f"inconsistent pitch coordinate for {item['name']}"
                )
            records[item["name"]] = candidate
    return [records[name] for name in sorted(records)]


def predict_frame(
    *,
    target_frame_index: int,
    target_time_seconds: float,
    target_frame,
    reference_candidates: Sequence[dict[str, Any]],
    load_reference_frame: Callable[[dict[str, Any]], Any],
    catalog: Sequence[dict[str, Any]],
    settings: dict[str, Any],
    feature_cache: dict | None = None,
) -> dict[str, Any]:
    """Predict without accepting target landmarks or target clicked pixels."""
    import numpy as np  # type: ignore

    settings = {**DEFAULTS, **settings}
    # Reject accidental leakage even when called outside the standard run orchestrator.
    if any(int(candidate["frame_index"]) == target_frame_index for candidate in reference_candidates):
        raise BenchmarkInputError("TARGET_ANCHOR_LEAKAGE", "target frame cannot be a reference")
    segments = detect_painted_segments(target_frame)
    groups = group_painted_segments(segments, settings)
    attempts, accepted = [], []
    for anchor in reference_candidates:
        transform, diagnostics = estimate_image_transform(
            load_reference_frame(anchor), target_frame,
            maximum_features=int(settings.get("maximum_features", 5000)),
            ratio_test=float(settings.get("ratio_test", 0.75)),
            ransac_threshold_px=float(settings.get("ransac_threshold_px", 4.0)),
            minimum_matches=int(settings.get("minimum_matches", 12)), settings=settings, feature_cache=feature_cache,
        )
        attempt = {"source_frame_index": int(anchor["frame_index"]),
            "source_frame_time_seconds": float(anchor["frame_time_seconds"]),
            "feature_matching": diagnostics, "grid_validation": None,
            "stop_reason": diagnostics.get("stop_reason"), "selected": False}
        attempts.append(attempt)
        if transform is None:
            continue
        reference_h, homography_source, reference_rms = _anchor_pitch_to_pixel(anchor)
        target_h = np.asarray(transform, dtype=float) @ np.asarray(reference_h, dtype=float)
        reference_pitch = [[r["pitch"]["x"], r["pitch"]["y"]] for r in anchor.get("intersections", [])]
        grid = validate_pitch_grid(target_h, catalog, target_frame.shape, segments, settings,
            reference_pitch=reference_pitch or None)
        attempt["initial_grid_validation"] = grid
        associations = associate_pitch_lines(grid, groups, settings)
        fitted, fit = refine_grid_from_lines(target_h, associations, groups, catalog, target_frame.shape, settings)
        if fitted is not None:
            fitted_grid = validate_pitch_grid(fitted, catalog, target_frame.shape, segments, settings,
                reference_pitch=reference_pitch or None)
            fit["grid_validation"] = fitted_grid
            if fitted_grid["passed"] and fitted_grid["visual_support_score"] >= grid["visual_support_score"]:
                target_h, grid = fitted, fitted_grid
            else:
                fit.update(applied=False, stop_reason="joint_fit_failed_grid_validation_or_support_regressed")
        attempt["line_associations"] = associations
        attempt["joint_grid_refinement"] = fit
        attempt["grid_validation"] = grid
        attempt["stop_reason"] = grid["stop_reason"]
        if not grid["passed"]:
            continue
        # Only passing hypotheses compete. Image evidence precedes temporal distance.
        score = (grid["visual_support_score"] if settings.get("candidate_support_ranking") == "all_visible_lines"
                 else grid.get("best_per_axis_support_score", grid["visual_support_score"]))
        attempt["candidate_ranking_score"] = score
        rank = (score, diagnostics["inlier_ratio"], diagnostics["inliers"],
            -abs(target_frame_index - int(anchor["frame_index"])), -int(anchor["frame_index"]))
        accepted.append((rank, anchor, target_h, homography_source, reference_rms, attempt))
    provenance = {
        "mode": "full_image_feature_transfer",
        "source_frame_index": None,
        "source_frame_time_seconds": None,
        "source_delta_seconds": None,
        "target_clicks_visible_to_predictor": False,
        "reference_candidates_attempted": attempts,
        "selection_policy": settings.get("candidate_support_ranking", "best_per_axis") + "_then_inlier_ratio_count_then_distance",
        "globally_validated": False,
    }
    result = {
        "frame_index": target_frame_index,
        "frame_time_seconds": target_time_seconds,
        "intersections": [],
        "detected_lines": groups,
        "provenance": provenance,
        "quality": {"benchmark_pixel_error": None},
    }
    if not accepted:
        provenance["stop_reason"] = "no_trustworthy_reference_candidate"
        return result
    _, anchor, target_h, homography_source, reference_rms, selected = max(accepted, key=lambda item: item[0])
    selected["selected"] = True
    provenance.update(source_frame_index=int(anchor["frame_index"]),
        source_frame_time_seconds=float(anchor["frame_time_seconds"]),
        source_delta_seconds=float(target_time_seconds - anchor["frame_time_seconds"]),
        reference_homography_source=homography_source, reference_internal_fit_rms_metres=reference_rms,
        feature_matching=selected["feature_matching"], grid_validation=selected["grid_validation"],
        line_associations=selected["line_associations"], joint_grid_refinement=selected["joint_grid_refinement"],
        globally_validated=True)
    target_h = target_h / np.linalg.norm(target_h)
    pitch_points = [(item["pitch"]["x"], item["pitch"]["y"]) for item in catalog]
    projected = apply_homography(pitch_points, target_h)
    height, width = target_frame.shape[:2]
    margin = float(settings.get("visible_margin_px", 30.0))
    search_radius = float(settings.get("local_refine_search_radius_px", 30.0))
    for item, point in zip(catalog, projected, strict=True):
        x, y = float(point[0]), float(point[1])
        denominator = float(target_h[2] @ np.array([item["pitch"]["x"], item["pitch"]["y"], 1.0]))
        if denominator * selected["grid_validation"]["projection_denominator_sign"] <= 1e-10:
            continue
        if not (math.isfinite(x) and math.isfinite(y)) or not (
            -margin <= x < width + margin and -margin <= y < height + margin
        ):
            continue
        refined = None
        if item.get("x_line") and item.get("y_line"):
            import cv2  # type: ignore

            refined = redetect_landmark_pixel(
                cv2,
                np,
                target_frame,
                (x, y),
                str(item["x_line"]),
                str(item["y_line"]),
                target_h,
                search_radius=search_radius,
            )
        if refined is not None and not (0 <= refined[0] < width and 0 <= refined[1] < height):
            refined = None
        final_x, final_y = refined if refined is not None else (x, y)
        result["intersections"].append(
            {
                **item,
                "pixel": {"x": float(final_x), "y": float(final_y)},
                "projected_pixel": {"x": x, "y": y},
                "observation_provenance": "local_pitch_line_refinement" if refined else "global_image_transfer",
            }
        )
    provenance["stop_reason"] = None
    provenance["composed_pitch_to_pixel"] = target_h.tolist()
    provenance["projected_landmark_count"] = len(result["intersections"])
    return result


def export_frames(video_path: Path, anchors: Sequence[dict[str, Any]], output_dir: Path) -> dict[int, Path]:
    import cv2  # type: ignore

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[int, Path] = {}
    manifest_frames: list[dict[str, Any]] = []
    try:
        for anchor in anchors:
            frame_index = int(anchor["frame_index"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {frame_index} from {video_path}")
            name = f"t{float(anchor['frame_time_seconds']):010.2f}-f{frame_index:06d}.png"
            destination = output_dir / name
            encoded_ok, encoded = cv2.imencode(".png", frame)
            if not encoded_ok:
                raise RuntimeError(f"Could not encode frame {frame_index}")
            payload = encoded.tobytes()
            temporary = destination.with_name(f".{destination.name}.tmp")
            temporary.write_bytes(payload)
            temporary.replace(destination)
            exported[frame_index] = destination
            manifest_frames.append(
                {
                    "frame_index": frame_index,
                    "frame_time_seconds": float(anchor["frame_time_seconds"]),
                    "path": destination.name,
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                    "sha256": _sha256_bytes(payload),
                    "contains_overlays": False,
                }
            )
    finally:
        capture.release()
    _write_json_atomic(
        output_dir / "manifest.json",
        {"schema_version": 1, "source_video": str(video_path), "frames": manifest_frames},
    )
    return exported


def score_predictions(predictions: dict[str, Any], anchors: Sequence[dict[str, Any]]) -> dict[str, Any]:
    predicted_by_frame = {int(item["frame_index"]): item for item in predictions["frames"]}
    frame_reports: list[dict[str, Any]] = []
    all_errors: list[float] = []
    unobstructed_errors: list[float] = []
    totals = {
        "all_truth": 0,
        "all_matched": 0,
        "reviewed_unobstructed_truth": 0,
        "reviewed_unobstructed_matched": 0,
        "player_obstructed_truth": 0,
        "obstruction_unreviewed_truth": 0,
    }
    for anchor in anchors:
        frame_index = int(anchor["frame_index"])
        predicted = {item["name"]: item for item in predicted_by_frame[frame_index]["intersections"]}
        errors: list[float] = []
        frame_unobstructed: list[float] = []
        missing: list[str] = []
        for truth in anchor["intersections"]:
            labels = truth.get("training_labels") or {}
            obstruction_label = labels.get("player_obstructed")
            reviewed_unobstructed = obstruction_label is False
            totals["all_truth"] += 1
            if reviewed_unobstructed:
                totals["reviewed_unobstructed_truth"] += 1
            elif obstruction_label is True:
                totals["player_obstructed_truth"] += 1
            else:
                totals["obstruction_unreviewed_truth"] += 1
            found = predicted.get(truth["name"])
            if found is None:
                missing.append(truth["name"])
                continue
            error = math.hypot(
                float(found["pixel"]["x"]) - float(truth["pixel"]["x"]),
                float(found["pixel"]["y"]) - float(truth["pixel"]["y"]),
            )
            errors.append(error)
            all_errors.append(error)
            totals["all_matched"] += 1
            if reviewed_unobstructed:
                frame_unobstructed.append(error)
                unobstructed_errors.append(error)
                totals["reviewed_unobstructed_matched"] += 1
        frame_reports.append(
            {
                "frame_index": frame_index,
                "frame_time_seconds": float(anchor["frame_time_seconds"]),
                "truth_landmarks": len(anchor["intersections"]),
                "matched_landmarks": len(errors),
                "missing_landmarks": missing,
                "coverage": len(errors) / len(anchor["intersections"]),
                "reviewed_unobstructed_landmarks": sum(
                    (item.get("training_labels") or {}).get("player_obstructed") is False
                    for item in anchor["intersections"]
                ),
                "reviewed_unobstructed_matched_landmarks": len(frame_unobstructed),
                "reviewed_unobstructed_median_pvsclm_px": _percentile(frame_unobstructed, 0.5),
                "reviewed_unobstructed_p95_pvsclm_px": _percentile(frame_unobstructed, 0.95),
            }
        )
    return {
        "aggregate": {
            **totals,
            "coverage": totals["all_matched"] / totals["all_truth"] if totals["all_truth"] else 0.0,
            "reviewed_unobstructed_coverage": (
                totals["reviewed_unobstructed_matched"] / totals["reviewed_unobstructed_truth"]
                if totals["reviewed_unobstructed_truth"]
                else 0.0
            ),
            "median_pvsclm_px": _percentile(all_errors, 0.5),
            "p95_pvsclm_px": _percentile(all_errors, 0.95),
            "reviewed_unobstructed_median_pvsclm_px": _percentile(unobstructed_errors, 0.5),
            "reviewed_unobstructed_p95_pvsclm_px": _percentile(unobstructed_errors, 0.95),
        },
        "frames": frame_reports,
    }


def evaluate_gates(metrics: dict[str, Any], gates: dict[str, Any]) -> dict[str, Any]:
    aggregate = metrics["aggregate"]
    checks = [
        {
            "name": "minimum_reviewed_unobstructed_coverage",
            "actual": aggregate["reviewed_unobstructed_coverage"],
            "threshold": float(gates.get("minimum_reviewed_unobstructed_coverage", 0.85)),
            "passed": aggregate["reviewed_unobstructed_coverage"]
            >= float(gates.get("minimum_reviewed_unobstructed_coverage", 0.85)),
        },
        {
            "name": "maximum_reviewed_unobstructed_median_pvsclm_px",
            "actual": aggregate["reviewed_unobstructed_median_pvsclm_px"],
            "threshold": float(gates.get("maximum_reviewed_unobstructed_median_pvsclm_px", 5.0)),
            "passed": aggregate["reviewed_unobstructed_median_pvsclm_px"] is not None
            and aggregate["reviewed_unobstructed_median_pvsclm_px"]
            <= float(gates.get("maximum_reviewed_unobstructed_median_pvsclm_px", 5.0)),
        },
        {
            "name": "maximum_reviewed_unobstructed_p95_pvsclm_px",
            "actual": aggregate["reviewed_unobstructed_p95_pvsclm_px"],
            "threshold": float(gates.get("maximum_reviewed_unobstructed_p95_pvsclm_px", 12.0)),
            "passed": aggregate["reviewed_unobstructed_p95_pvsclm_px"] is not None
            and aggregate["reviewed_unobstructed_p95_pvsclm_px"]
            <= float(gates.get("maximum_reviewed_unobstructed_p95_pvsclm_px", 12.0)),
        },
    ]
    return {"passed": all(item["passed"] for item in checks), "checks": checks}


def write_overlays(
    frame_paths: dict[int, Path],
    predictions: dict[str, Any],
    anchors: Sequence[dict[str, Any]],
    metrics: dict[str, Any],
    output_dir: Path,
) -> None:
    import cv2  # type: ignore

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_map = {int(item["frame_index"]): item for item in predictions["frames"]}
    metric_map = {int(item["frame_index"]): item for item in metrics["frames"]}
    for anchor in anchors:
        frame_index = int(anchor["frame_index"])
        frame = cv2.imread(str(frame_paths[frame_index]))
        line_frame = draw_line_groups(frame, prediction_map[frame_index]["detected_lines"],
            prediction_map[frame_index]["provenance"].get("line_associations", []))
        source = prediction_map[frame_index]["provenance"]
        fit = source.get("joint_grid_refinement", {})
        cv2.putText(line_frame, f"frame {frame_index} validated={source['globally_validated']} joint_fit={fit.get('applied', False)}",
            (12, 55), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        line_destination = output_dir / (frame_paths[frame_index].stem + ".lines.png")
        if not cv2.imwrite(str(line_destination), line_frame):
            raise RuntimeError(f"Could not write {line_destination}")
        predicted = {item["name"]: item for item in prediction_map[frame_index]["intersections"]}
        for truth in anchor["intersections"]:
            tx, ty = int(round(truth["pixel"]["x"])), int(round(truth["pixel"]["y"]))
            obstructed = (truth.get("training_labels") or {}).get("player_obstructed") is True
            cv2.circle(frame, (tx, ty), 6, (0, 165, 255) if obstructed else (0, 255, 0), 2)
            found = predicted.get(truth["name"])
            if found:
                px, py = int(round(found["pixel"]["x"])), int(round(found["pixel"]["y"]))
                cv2.drawMarker(frame, (px, py), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
                cv2.line(frame, (tx, ty), (px, py), (255, 255, 0), 1)
        report = metric_map[frame_index]
        source = prediction_map[frame_index]["provenance"]
        error = report["reviewed_unobstructed_median_pvsclm_px"]
        error_label = f"{error:.2f}" if error is not None else "n/a"
        label = (
            f"frame {frame_index} ref {source['source_frame_index']} "
            f"coverage {report['coverage']:.1%} unobstructed median "
            f"{error_label} px"
        )
        grid = source.get("grid_validation", {})
        decision = (f"VALIDATED: paint-supported lines X={grid.get('supported_x_lines')} Y={grid.get('supported_y_lines')}"
                    if source.get("globally_validated") else f"REJECTED: {source.get('stop_reason')}")
        cv2.rectangle(frame, (0, 0), (min(frame.shape[1], 1250), 100), (0, 0, 0), -1)
        cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, decision, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, "Green circle: manual / orange: obstructed / magenta cross: prediction", (12, 84),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        destination = output_dir / frame_paths[frame_index].name
        cv2.imwrite(str(destination), frame)


def _resolve(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def validation_settings(settings: dict[str, Any]) -> dict[str, Any]:
    settings = {**DEFAULTS, **settings}
    settings.setdefault("candidate_support_ranking", "best_per_axis")
    if settings["candidate_support_ranking"] not in ("best_per_axis", "all_visible_lines"):
        raise BenchmarkInputError("INVALID_VALIDATION_SETTING", "unknown candidate_support_ranking mode")
    for key in DEFAULTS:
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise BenchmarkInputError("INVALID_VALIDATION_SETTING", f"prediction.{key} must be positive and finite")
        if isinstance(DEFAULTS[key], int) and not float(value).is_integer():
            raise BenchmarkInputError("INVALID_VALIDATION_SETTING", f"prediction.{key} must be an integer")
        if isinstance(DEFAULTS[key], int):
            settings[key] = int(value)
        if ("fraction" in key or key == "minimum_inlier_ratio") and value > 1:
            raise BenchmarkInputError("INVALID_VALIDATION_SETTING", f"prediction.{key} must be <= 1")
    if settings["minimum_inliers"] < 4 or any(settings[key] >= 90 for key in (
            "line_angle_tolerance_degrees", "line_group_angle_degrees", "line_association_angle_degrees")):
        raise BenchmarkInputError("INVALID_VALIDATION_SETTING", "need >=4 inliers and angle tolerance <90 degrees")
    if settings["joint_fit_minimum_lines"] < 5:
        raise BenchmarkInputError("INVALID_VALIDATION_SETTING", "joint fitting needs >=5 lines")
    return settings


def run(config_path: Path) -> tuple[int, dict[str, Any]]:
    config = _read_json(config_path, "config")
    project_root_value = config.get("project_root", ".")
    project_root = (config_path.parent / str(project_root_value)).resolve()
    corpus_path = _resolve(project_root, str(config["anchor_corpus"]))
    corpus = _read_json(corpus_path, "anchor corpus")
    anchors = validate_corpus(corpus)
    settings = validation_settings(config.get("prediction", {}))
    video_path = _resolve(project_root, str(corpus["source_video"]))
    if not video_path.is_file():
        raise BenchmarkInputError("SOURCE_VIDEO_NOT_FOUND", f"source video not found: {video_path}")
    outputs = config["outputs"]
    frame_dir = _resolve(project_root, str(outputs["frames_dir"]))
    prediction_path = _resolve(project_root, str(outputs["predictions_file"]))
    report_path = _resolve(project_root, str(outputs["report_file"]))
    overlay_dir = _resolve(project_root, str(outputs["overlays_dir"]))
    frame_paths = export_frames(video_path, anchors, frame_dir)

    import cv2  # type: ignore

    catalog = _catalog(anchors)
    frame_cache = {}
    feature_cache = {}

    def load_reference_frame(anchor):
        index = int(anchor["frame_index"])
        if index not in frame_cache:
            frame_cache[index] = cv2.imread(str(frame_paths[index]))
            if frame_cache[index] is None:
                raise RuntimeError(f"Could not read exported frame {frame_paths[index]}")
        return frame_cache[index]

    prediction_frames: list[dict[str, Any]] = []
    for target in anchors:
        candidates = select_reference_anchor_candidates(int(target["frame_index"]), anchors,
            maximum_candidates=settings["maximum_reference_candidates"])
        target_frame = load_reference_frame(target)
        prediction_frames.append(
            predict_frame(
                target_frame_index=int(target["frame_index"]),
                target_time_seconds=float(target["frame_time_seconds"]),
                target_frame=target_frame,
                reference_candidates=candidates,
                load_reference_frame=load_reference_frame,
                catalog=catalog,
                settings=settings,
                feature_cache=feature_cache,
            )
        )
    predictions = {
        "schema_version": 1,
        "benchmark_id": config.get("benchmark_id", "full-image-auto-calibration"),
        "method": "leave_one_anchor_out_full_image_feature_transfer",
        "target_clicks_visible_to_predictor": False,
        "prediction_settings": settings,
        "anchor_corpus_sha256": _sha256_bytes(corpus_path.read_bytes()),
        "config_sha256": _sha256_bytes(config_path.read_bytes()),
        "frames": prediction_frames,
    }
    # Prediction is persisted before any held-out target clicks are passed to scoring.
    _write_json_atomic(prediction_path, predictions)
    metrics = score_predictions(predictions, anchors)
    gates = evaluate_gates(metrics, config.get("quality_gates", {}))
    report = {
        "schema_version": 1,
        "benchmark_id": predictions["benchmark_id"],
        "anchor_corpus": str(corpus_path),
        "source_video": str(video_path),
        "frame_export": {"directory": str(frame_dir), "count": len(frame_paths), "clean_raw_frames": True},
        "prediction_file": str(prediction_path),
        "anchor_corpus_sha256": predictions["anchor_corpus_sha256"],
        "config_sha256": predictions["config_sha256"],
        "prediction_sha256": _sha256_bytes(prediction_path.read_bytes()),
        "transfer_validation": {
            "accepted_frames": sum(f["provenance"]["globally_validated"] for f in prediction_frames),
            "rejected_frames": sum(not f["provenance"]["globally_validated"] for f in prediction_frames),
            "automatic_anchor_promotion": False,
            "jointly_refined_frames": sum(f["provenance"].get("joint_grid_refinement", {}).get("applied", False)
                                         for f in prediction_frames),
        },
        "metrics": metrics,
        "metric_definition": {
            "pvsclm": "Euclidean pixel distance from predicted landmark to manually clicked landmark",
            "reviewed_unobstructed": "training_labels.player_obstructed is explicitly false; null is unreviewed",
        },
        "quality_gates": gates,
    }
    _write_json_atomic(report_path, report)
    write_overlays(frame_paths, predictions, anchors, metrics, overlay_dir)
    status = EXIT_SUCCESS if gates["passed"] else EXIT_BENCHMARK_FAILED
    return status, {
        "status": "passed" if gates["passed"] else "quality_gates_failed",
        "exit_code": status,
        "exported_frames": len(frame_paths),
        "predictions": str(prediction_path),
        "report": str(report_path),
        "overlays": str(overlay_dir),
        "aggregate": metrics["aggregate"],
    }


def detect_lines(image_path: Path, output_dir: Path) -> tuple[int, dict[str, Any]]:
    """Anchor-free image evidence export; intentionally assigns no pitch identities."""
    import cv2

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise BenchmarkInputError("IMAGE_NOT_READABLE", f"Could not read image {image_path}")
    segments = detect_painted_segments(frame)
    groups = group_painted_segments(segments)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / (image_path.stem + ".lines.json")
    overlay_path = output_dir / (image_path.stem + ".lines.png")
    if image_path.resolve() in (data_path.resolve(), overlay_path.resolve()):
        raise BenchmarkInputError("OUTPUT_OVERWRITES_INPUT", "Choose a different output directory")
    _write_json_atomic(data_path, {"schema_version": 1, "source_image": str(image_path),
        "calibration_used": False, "pitch_identities_assigned": False,
        "settings": {key: DEFAULTS[key] for key in DEFAULTS if key.startswith("line_group_")},
        "segment_count": len(segments), "detected_lines": groups})
    if not cv2.imwrite(str(overlay_path), draw_line_groups(frame, groups)):
        raise RuntimeError(f"Could not write {overlay_path}")
    return EXIT_SUCCESS, {"status": "line_evidence_exported", "exit_code": EXIT_SUCCESS,
        "line_groups": len(groups), "calibration_used": False, "pitch_identities_assigned": False,
        "lines": str(data_path), "overlay": str(overlay_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="export, predict, score, and gate all anchor frames")
    run_parser.add_argument("--config", type=Path, required=True)
    line_parser = subparsers.add_parser("detect-lines", help="detect unnamed line groups in an image without anchors")
    line_parser.add_argument("--image", type=Path, required=True)
    line_parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "detect-lines":
            status, summary = detect_lines(args.image.resolve(), args.output_dir.resolve())
        else:
            status, summary = run(args.config.resolve())
    except BenchmarkInputError as exc:
        status = EXIT_INVALID_INPUT
        summary = {"status": "invalid_input", "exit_code": status, "error_code": exc.code, "message": str(exc)}
    except Exception as exc:  # deterministic CLI boundary
        status = EXIT_RUNTIME_FAILURE
        summary = {"status": "runtime_failure", "exit_code": status, "message": str(exc)}
    print(json.dumps(summary, indent=2))
    return status


if __name__ == "__main__":
    sys.exit(main())
