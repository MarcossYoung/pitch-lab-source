"""Image evidence for pitch-transfer hypotheses; no target annotations are used."""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

from .pitch_lines import LINE_DEFAULTS


DEFAULTS = {
    **LINE_DEFAULTS,
    "maximum_reference_candidates": 3,
    "minimum_inliers": 30,
    "minimum_inlier_ratio": 0.25,
    "minimum_inlier_spread_fraction": 0.2,
    "minimum_inlier_hull_area_fraction": 0.01,
    "line_distance_threshold_px": 8.0,
    "line_angle_tolerance_degrees": 15.0,
    "minimum_line_support_fraction": 0.15,
    "minimum_supported_x_lines": 2,
    "minimum_supported_y_lines": 1,
}


def spatial_support(points, frame_shape, settings: dict[str, Any]) -> dict[str, Any]:
    """Check both extent and area: a long diagonal alone cannot constrain a plane."""
    height, width = frame_shape[:2]
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) < 4 or not np.isfinite(points).all() or min(height, width) <= 0:
        return {"passed": False, "width_fraction": 0.0, "height_fraction": 0.0, "hull_area_fraction": 0.0}
    extent = np.ptp(points, axis=0) / [width, height]
    area = float(cv2.contourArea(cv2.convexHull(points))) / (width * height)
    spread = settings["minimum_inlier_spread_fraction"]
    return {
        "passed": bool(min(extent) >= spread and area >= settings["minimum_inlier_hull_area_fraction"]),
        "width_fraction": float(extent[0]),
        "height_fraction": float(extent[1]),
        "hull_area_fraction": area,
    }


def detect_painted_segments(frame):
    """Detect elongated white paint near turf independently of any hypothesis.

    White jerseys can still contribute segments. Agreement across several named
    lines and both pitch axes is required below; white pixels alone are not proof.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    turf = cv2.inRange(hsv, np.array([25, 25, 20]), np.array([105, 255, 255]))
    near_turf = cv2.dilate(turf, np.ones((21, 21), np.uint8))
    paint = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([179, 80, 255]))
    paint = cv2.bitwise_and(paint, near_turf)
    segments = cv2.HoughLinesP(paint, 1, np.pi / 180, 20, minLineLength=20, maxLineGap=8)
    if segments is None:
        return np.empty((0, 4), dtype=float)
    return np.asarray(segments, dtype=float).reshape(-1, 4)


def _clip_projected_line(endpoints, matrix, sign, width, height):
    """Clip homogeneous coordinates before dividing, including at a horizon.

    A pole in an off-camera part of the complete pitch is not a failure of the
    visible calibration. Only the camera-facing finite part may be sampled.
    """
    points = (endpoints @ matrix.T) * sign
    constraints = np.column_stack((points[:, 2] - 1e-9, points[:, 0], points[:, 1],
        (width - 1) * points[:, 2] - points[:, 0], (height - 1) * points[:, 2] - points[:, 1]))
    lower, upper = 0.0, 1.0
    for start, end in constraints.T:
        delta = end - start
        if abs(delta) < 1e-12:
            if start < 0:
                return None
        elif delta > 0:
            lower = max(lower, float(-start / delta))
        else:
            upper = min(upper, float(-start / delta))
    if lower >= upper:
        return None
    clipped = points[0] + np.array([lower, upper])[:, None] * (points[1] - points[0])
    return clipped[:, :2] / clipped[:, 2:]


def validate_pitch_grid(matrix, catalog: Sequence[dict], frame_shape, segments, settings: dict,
                        reference_pitch=None) -> dict:
    """Compare projected lines to independently observed segments, before refinement.

    Collinearity and ordering of the mathematical projection are only sanity
    checks. Visual support measures proximity *and orientation* to actual segments.
    Dashed markings and occlusions may leave gaps in the supported samples.
    """
    matrix = np.asarray(matrix, dtype=float)
    result: dict[str, Any] = {"passed": False, "stop_reason": None, "lines": []}

    def fail(reason):
        result["stop_reason"] = reason
        return result

    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return fail("invalid_composed_homography")
    norm = float(np.linalg.norm(matrix))
    if norm == 0 or np.linalg.matrix_rank(matrix / norm) < 3:
        return fail("degenerate_composed_homography")
    if not catalog:
        return fail("empty_pitch_catalog")
    pitch = np.array([[r["pitch"]["x"], r["pitch"]["y"]] for r in catalog], dtype=float)
    low, high = pitch.min(axis=0), pitch.max(axis=0)
    corners = np.array([[low[0], low[1], 1], [low[0], high[1], 1],
                        [high[0], low[1], 1], [high[0], high[1], 1]])
    support = corners if reference_pitch is None else np.column_stack((reference_pitch, np.ones(len(reference_pitch))))
    denominators = (support @ (matrix / norm).T)[:, 2]
    if not (np.all(denominators > 1e-10) or np.all(denominators < -1e-10)):
        return fail("projective_horizon_crosses_reference_support")
    sign = 1.0 if denominators[0] > 0 else -1.0
    result["projection_denominator_sign"] = sign
    height, width = frame_shape[:2]
    segments = np.asarray(segments, dtype=float).reshape(-1, 4)
    vectors = segments[:, 2:] - segments[:, :2]
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > 1e-6
    segments, vectors, lengths = segments[valid], vectors[valid], lengths[valid]
    directions = vectors / lengths[:, None]
    families = {}
    for r in catalog:
        for axis, field in ((0, "x_line"), (1, "y_line")):
            if r.get(field):
                families[(axis, r[field])] = float(r["pitch"]["xy"[axis]])
    observed_counts = [0, 0]
    for (axis, name), coordinate in sorted(families.items()):
        endpoints = np.array([[coordinate, low[1], 1], [coordinate, high[1], 1]]) if axis == 0 else np.array(
            [[low[0], coordinate, 1], [high[0], coordinate, 1]])
        clipped = _clip_projected_line(endpoints, matrix / norm, sign, width, height)
        if clipped is None:
            continue
        start, end = clipped
        delta = end - start
        span = float(np.linalg.norm(delta))
        if span < 40:
            continue
        direction = delta / span
        samples = np.linspace(start, end, max(6, int(span / 6) + 1))
        alignment = np.abs(directions @ direction)
        aligned = alignment >= math.cos(math.radians(settings["line_angle_tolerance_degrees"]))
        nearby = segments[aligned]
        nearby_vectors = vectors[aligned]
        nearby_lengths = lengths[aligned]
        if len(nearby):
            offsets = samples[:, None, :] - nearby[None, :, :2]
            t = np.clip(np.sum(offsets * nearby_vectors[None, :, :], axis=2) / nearby_lengths[None, :] ** 2, 0, 1)
            closest = nearby[None, :, :2] + t[:, :, None] * nearby_vectors[None, :, :]
            distances = np.linalg.norm(samples[:, None, :] - closest, axis=2).min(axis=1)
        else:
            distances = np.full(len(samples), np.inf)
        supported = distances <= settings["line_distance_threshold_px"]
        fraction = float(np.mean(supported))
        passed = fraction >= settings["minimum_line_support_fraction"] and int(supported.sum()) >= 4
        observed_counts[axis] += int(passed)
        result["lines"].append({"name": name, "axis": "xy"[axis], "coordinate": coordinate,
            "start": start.tolist(), "end": end.tolist(), "visible_span_px": span,
            "sample_count": len(samples), "support_fraction": fraction, "passed": bool(passed)})
    result.update(supported_x_lines=observed_counts[0], supported_y_lines=observed_counts[1])
    # Equal weight per axis prevents numerous parallel x-lines from hiding absent y evidence.
    # Score ALL visible lines, not just the single strongest line on each axis.
    # Unsupported projected lines therefore reduce a candidate's score.
    axis_scores = [float(np.mean(values)) if values else 0.0
                   for axis in ("x", "y")
                   for values in [[r["support_fraction"] for r in result["lines"] if r["axis"] == axis]]]
    result["axis_mean_support"] = dict(zip(("x", "y"), axis_scores))
    result["visual_support_score"] = float(sum(axis_scores) / 2)
    result["best_per_axis_support_score"] = float(sum(
        max((r["support_fraction"] for r in result["lines"] if r["axis"] == axis), default=0.0)
        for axis in ("x", "y")) / 2)
    if observed_counts[0] < settings["minimum_supported_x_lines"] or observed_counts[1] < settings["minimum_supported_y_lines"]:
        return fail("insufficient_visible_pitch_line_support")
    result["passed"] = True
    return result
