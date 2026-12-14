"""Optical-flow propagation of manually-clicked pitch-calibration landmarks.

Manual calibration (see `calibration.py`) produces a handful of "anchor" entries per
stable-camera segment, each built from a human clicking known pitch-line intersections
in one frame. Between anchors, the pipeline previously had no better option than to
split the gap into wide, evenly-sized windows and hope the camera didn't drift within
one -- which it visibly does near a window's tail end.

This module instead tracks each anchor's *exact clicked pixels* forward, frame by
frame, using KLT sparse optical flow (`cv2.calcOpticalFlowPyrLK`), and recomputes the
pixel-to-pitch homography from wherever those pixels currently are. The output is a
list of calibration entries in the exact same schema `calibration.py` already reads and
writes -- `lookup_calibration_entry`, `visualize.write_overlay_video`, and the
pitch-mask filtering in `calibration.py` all need zero changes to consume it.

Between two anchors, propagation runs both forward from the earlier click and backward
from the later click. The two directional landmark sets are never mixed. If both are
valid and agree, a deterministic quality ordering selects one complete solution; if
they disagree, the frame is explicitly ambiguous and is not emitted. Each anchor's
clicked homography, landmarks, and RMS remain untouched.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

from .calibration import Landmark, apply_homography, append_calibration_entry, build_calibration_entry, compute_homographies
from .ingest import probe_video
from .pitch_geometry import LINE_CATALOG


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for optical-flow calibration propagation. "
            "Install dependencies with `python -m pip install -e .`."
        ) from exc
    return cv2


def _np():
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError("numpy is required for optical-flow calibration propagation.") from exc
    return np


_LK_PARAMS = {
    "winSize": (21, 21),
    "maxLevel": 3,
}

_INTERFRAME_RANSAC_THRESHOLD_PX = 3.0


def _landmarks_from_entry(entry: dict[str, Any]) -> tuple[list[Landmark], list[tuple[float, float]]]:
    """Rebuild Landmark objects and their clicked pixel positions from a stored entry."""

    landmarks: list[Landmark] = []
    pixels: list[tuple[float, float]] = []
    for record in entry.get("landmarks_used", []):
        landmarks.append(
            Landmark(
                name=record["name"],
                pitch_x=float(record["pitch"]["x"]),
                pitch_y=float(record["pitch"]["y"]),
            )
        )
        pixels.append((float(record["pixel"]["x"]), float(record["pixel"]["y"])))
    return landmarks, pixels


class _PropagatedFrame:
    __slots__ = (
        "frame_index",
        "frame_time_seconds",
        "pixel_points",
        "landmarks",
        "direction",
        "source_anchor_frame_index",
        "quality",
        "pitch_to_pixel",
        "landmark_provenance",
    )

    def __init__(
        self,
        frame_index,
        frame_time_seconds,
        pixel_points,
        landmarks,
        *,
        direction: str | None = None,
        source_anchor_frame_index: int | None = None,
        quality: dict[str, Any] | None = None,
        pitch_to_pixel=None,
        landmark_provenance: dict[str, Any] | None = None,
    ):
        self.frame_index = frame_index
        self.frame_time_seconds = frame_time_seconds
        self.pixel_points = pixel_points
        self.landmarks = landmarks
        self.direction = direction
        self.source_anchor_frame_index = source_anchor_frame_index
        self.quality = quality or {}
        self.pitch_to_pixel = pitch_to_pixel
        self.landmark_provenance = landmark_provenance or {}


def _finite_float(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _landmark_line_names(landmark: Landmark) -> tuple[str | None, str | None]:
    """Return the two named pitch lines for an intersection landmark."""

    if "_x_" not in landmark.name:
        return None, None
    x_line, y_line = landmark.name.split("_x_", maxsplit=1)
    return (x_line or None, y_line or None)


def _project_point(np, matrix, point) -> tuple[float, float] | None:
    homogeneous = matrix @ np.array([float(point[0]), float(point[1]), 1.0], dtype=float)
    scale = float(homogeneous[2])
    if not math.isfinite(scale) or abs(scale) < 1e-12:
        return None
    x = _finite_float(homogeneous[0] / scale)
    y = _finite_float(homogeneous[1] / scale)
    return (x, y) if x is not None and y is not None else None


def _fit_robust_projected_line(np, points, *, threshold_px: float):
    """Fit a deterministic 2-D line using the strongest pair consensus."""

    samples = np.asarray(points, dtype=float)
    if len(samples) < 2:
        return None
    best_inliers = None
    best_key = None
    for first in range(len(samples) - 1):
        for second in range(first + 1, len(samples)):
            direction = samples[second] - samples[first]
            norm = float(np.linalg.norm(direction))
            if norm < 1e-12:
                continue
            direction = direction / norm
            offsets = samples - samples[first]
            residuals = np.abs(direction[0] * offsets[:, 1] - direction[1] * offsets[:, 0])
            inliers = residuals <= threshold_px
            inlier_residuals = residuals[inliers]
            key = (
                int(inliers.sum()),
                -float(np.median(inlier_residuals)) if len(inlier_residuals) else -math.inf,
                -float(residuals.sum()),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_inliers = inliers
    if best_inliers is None or int(best_inliers.sum()) < 2:
        return None

    consensus = samples[best_inliers]
    centre = consensus.mean(axis=0)
    _u, _s, vh = np.linalg.svd(consensus - centre, full_matrices=False)
    direction = vh[0]
    norm = float(np.linalg.norm(direction))
    if norm < 1e-12:
        return None
    return centre, direction / norm, int(best_inliers.sum())


def _robust_line_residuals(
    np,
    points,
    candidate_groups: dict[str, list[int]],
    trusted_indexes: set[int],
    *,
    threshold_px: float,
) -> tuple[dict[int, float], dict[int, int]]:
    """Measure candidates against robust lines fitted without the candidate itself."""

    residuals: dict[int, float] = {}
    support_counts: dict[int, int] = {}
    for indexes in candidate_groups.values():
        for measured_index in indexes:
            peer_indexes = [index for index in indexes if index != measured_index and index in trusted_indexes]
            model = _fit_robust_projected_line(
                np,
                [points[index] for index in peer_indexes],
                threshold_px=threshold_px,
            )
            if model is None:
                continue
            centre, direction, support_count = model
            offset = np.array(points[measured_index], dtype=float) - centre
            residual = abs(float(direction[0] * offset[1] - direction[1] * offset[0]))
            if math.isfinite(residual):
                residuals[measured_index] = residual
                support_counts[measured_index] = support_count
    return residuals, support_counts


def _group_order_results(
    np,
    previous_points,
    current_points,
    pitch_coordinates,
    groups: dict[str, list[int]],
    trusted_indexes: set[int] | None = None,
) -> dict[int, bool]:
    """Check each candidate's ordering against its trusted line peers."""

    results: dict[int, bool] = {}
    for indexes in groups.values():
        for measured_index in indexes:
            peer_indexes = [
                index
                for index in indexes
                if index != measured_index
                and (trusted_indexes is None or index in trusted_indexes)
            ]
            if len(peer_indexes) < 2:
                continue
            coordinates = np.array([pitch_coordinates[index] for index in peer_indexes], dtype=float)
            previous = np.array([previous_points[index] for index in peer_indexes], dtype=float)
            centred_coordinates = coordinates - coordinates.mean()
            denominator = float(centred_coordinates @ centred_coordinates)
            if denominator < 1e-12:
                continue
            # The regression vector is oriented toward increasing pitch coordinate,
            # providing a perspective-safe ordering coordinate for this candidate.
            direction = (
                centred_coordinates[:, None] * (previous - previous.mean(axis=0))
            ).sum(axis=0)
            norm = float(np.linalg.norm(direction))
            if norm < 1e-12:
                continue
            direction = direction / norm
            measured_scalar = float(
                np.dot(np.array(current_points[measured_index], dtype=float), direction)
            )
            coordinate = pitch_coordinates[measured_index]
            results[measured_index] = all(
                (pitch_coordinates[other] - coordinate)
                * (
                    float(np.dot(np.array(current_points[other], dtype=float), direction))
                    - measured_scalar
                )
                >= -1e-6
                for other in peer_indexes
            )
    return results


def _global_pitch_grid_diagnostics(
    cv2,
    np,
    landmarks: list[Landmark],
    current_points,
    visible_indexes: list[int],
    model_indexes: list[int],
    *,
    threshold_px: float,
) -> tuple[dict[int, float], dict[int, bool], dict[str, Any]]:
    """Fit the current complete pitch grid and score every visible candidate."""

    residuals: dict[int, float] = {}
    inlier_mask: dict[int, bool] = {}
    model = None
    mask = None
    if len(model_indexes) >= 4:
        pitch = np.array(
            [(landmarks[index].pitch_x, landmarks[index].pitch_y) for index in model_indexes],
            dtype=np.float64,
        )
        pixels = np.array([current_points[index] for index in model_indexes], dtype=np.float64)
        cv2.setRNGSeed(0)
        model, mask = cv2.findHomography(pitch, pixels, cv2.RANSAC, threshold_px)
    if model is not None and mask is not None:
        for local_index, landmark_index in enumerate(model_indexes):
            inlier_mask[landmark_index] = bool(mask[local_index][0])
        for landmark_index in visible_indexes:
            projected = _project_point(
                np,
                model,
                (landmarks[landmark_index].pitch_x, landmarks[landmark_index].pitch_y),
            )
            if projected is None:
                continue
            residual = float(
                np.linalg.norm(np.array(projected) - np.array(current_points[landmark_index]))
            )
            if math.isfinite(residual):
                residuals[landmark_index] = residual

    inlier_indexes = [index for index, is_inlier in inlier_mask.items() if is_inlier]
    summary = {
        "pitch_grid_ransac_available": model is not None,
        "pitch_grid_ransac_threshold_px": float(threshold_px),
        "pitch_grid_ransac_inlier_count": sum(inlier_mask.values()) if inlier_mask else None,
        "pitch_grid_ransac_eligible_count": len(model_indexes),
        "pitch_grid_ransac_spatially_valid": (
            _ransac_consensus_has_pitch_spread(landmarks, inlier_indexes)
            if model is not None
            else False
        ),
    }
    return residuals, inlier_mask, summary


def _ransac_consensus_has_pitch_spread(landmarks: list[Landmark], inlier_indexes: list[int]) -> bool:
    """Require a homography consensus to span both pitch axes."""

    if len(inlier_indexes) < 4:
        return False
    pitch_x = {round(float(landmarks[index].pitch_x), 6) for index in inlier_indexes}
    pitch_y = {round(float(landmarks[index].pitch_y), 6) for index in inlier_indexes}
    return len(pitch_x) >= 2 and len(pitch_y) >= 2


def _landmarks_span_pitch_axes(landmarks: list[Landmark]) -> bool:
    return _ransac_consensus_has_pitch_spread(landmarks, list(range(len(landmarks))))


def calculate_klt_candidate_diagnostics(
    cv2,
    np,
    landmarks: list[Landmark],
    previous_points,
    next_points,
    status,
    back_points,
    back_status,
    *,
    fb_error_threshold_px: float,
    ransac_threshold_px: float = _INTERFRAME_RANSAC_THRESHOLD_PX,
    source_anchor_points=None,
    source_anchor_ransac_threshold_px: float = 5.0,
    pitch_line_ransac_threshold_px: float = 3.0,
    pitch_grid_ransac_threshold_px: float = 6.0,
    trusted_landmark_names: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Calculate motion/grid measurements for all candidates from trusted models."""

    previous = [tuple(map(float, point[0])) for point in previous_points]
    current = [tuple(map(float, point[0])) for point in next_points]
    forward_found = [bool(status[index][0]) for index in range(len(landmarks))]
    backward_found = [bool(back_status[index][0]) for index in range(len(landmarks))]
    visible_indexes = [index for index, found in enumerate(forward_found) if found]
    trusted = trusted_landmark_names if trusted_landmark_names is not None else {landmark.name for landmark in landmarks}

    forward_backward_errors: list[float | None] = []
    retained_by_existing_gate: list[bool] = []
    for index in range(len(landmarks)):
        fb_error = None
        if forward_found[index] and backward_found[index]:
            fb_error = _finite_float(np.linalg.norm(previous_points[index][0] - back_points[index][0]))
        forward_backward_errors.append(fb_error)
        retained_by_existing_gate.append(bool(fb_error is not None and fb_error <= fb_error_threshold_px))

    model = None
    model_inverse = None
    inlier_mask: dict[int, bool] = {}
    motion_residuals: dict[int, float] = {}
    symmetric_errors: dict[int, float] = {}
    model_indexes = [
        index
        for index, found in enumerate(forward_found)
        if found and landmarks[index].name in trusted
    ]
    if len(model_indexes) >= 4:
        source = np.array([previous[index] for index in model_indexes], dtype=np.float64)
        target = np.array([current[index] for index in model_indexes], dtype=np.float64)
        cv2.setRNGSeed(0)
        model, mask = cv2.findHomography(source, target, cv2.RANSAC, ransac_threshold_px)
        if model is not None and mask is not None:
            try:
                model_inverse = np.linalg.inv(model)
            except np.linalg.LinAlgError:
                model_inverse = None
            for local_index, landmark_index in enumerate(model_indexes):
                inlier_mask[landmark_index] = bool(mask[local_index][0])
            for landmark_index in visible_indexes:
                projected = _project_point(np, model, previous[landmark_index])
                if projected is None:
                    continue
                forward_error = float(np.linalg.norm(np.array(projected) - np.array(current[landmark_index])))
                if math.isfinite(forward_error):
                    motion_residuals[landmark_index] = forward_error
                if model_inverse is not None:
                    projected_back = _project_point(np, model_inverse, current[landmark_index])
                    if projected_back is not None:
                        backward_error = float(
                            np.linalg.norm(np.array(projected_back) - np.array(previous[landmark_index]))
                        )
                        symmetric = math.sqrt((forward_error**2 + backward_error**2) / 2.0)
                        if math.isfinite(symmetric):
                            symmetric_errors[landmark_index] = symmetric

    source_anchor_inliers: dict[int, bool] = {}
    source_anchor_residuals: dict[int, float] = {}
    source_anchor_symmetric_errors: dict[int, float] = {}
    source_anchor_model = None
    if source_anchor_points is not None and len(model_indexes) >= 4:
        anchor_source = np.array(
            [tuple(map(float, source_anchor_points[index][0])) for index in model_indexes],
            dtype=np.float64,
        )
        target = np.array([current[index] for index in model_indexes], dtype=np.float64)
        cv2.setRNGSeed(0)
        source_anchor_model, anchor_mask = cv2.findHomography(
            anchor_source,
            target,
            cv2.RANSAC,
            source_anchor_ransac_threshold_px,
        )
        if source_anchor_model is not None and anchor_mask is not None:
            try:
                source_anchor_inverse = np.linalg.inv(source_anchor_model)
            except np.linalg.LinAlgError:
                source_anchor_inverse = None
            for local_index, landmark_index in enumerate(model_indexes):
                source_anchor_inliers[landmark_index] = bool(anchor_mask[local_index][0])
            for landmark_index in visible_indexes:
                anchor_point = tuple(map(float, source_anchor_points[landmark_index][0]))
                projected = _project_point(np, source_anchor_model, anchor_point)
                if projected is None:
                    continue
                forward_error = float(np.linalg.norm(np.array(projected) - np.array(current[landmark_index])))
                if math.isfinite(forward_error):
                    source_anchor_residuals[landmark_index] = forward_error
                if source_anchor_inverse is not None:
                    projected_back = _project_point(np, source_anchor_inverse, current[landmark_index])
                    if projected_back is not None:
                        backward_error = float(
                            np.linalg.norm(np.array(projected_back) - np.array(anchor_point))
                        )
                        symmetric = math.sqrt((forward_error**2 + backward_error**2) / 2.0)
                        if math.isfinite(symmetric):
                            source_anchor_symmetric_errors[landmark_index] = symmetric

    x_groups: dict[str, list[int]] = {}
    y_groups: dict[str, list[int]] = {}
    for index in visible_indexes:
        x_line, y_line = _landmark_line_names(landmarks[index])
        if x_line:
            x_groups.setdefault(x_line, []).append(index)
        if y_line:
            y_groups.setdefault(y_line, []).append(index)

    trusted_indexes = set(model_indexes)
    x_residuals, x_support_counts = _robust_line_residuals(
        np,
        current,
        x_groups,
        trusted_indexes,
        threshold_px=pitch_line_ransac_threshold_px,
    )
    y_residuals, y_support_counts = _robust_line_residuals(
        np,
        current,
        y_groups,
        trusted_indexes,
        threshold_px=pitch_line_ransac_threshold_px,
    )
    pitch_x = [float(landmark.pitch_x) for landmark in landmarks]
    pitch_y = [float(landmark.pitch_y) for landmark in landmarks]
    x_order = _group_order_results(
        np, previous, current, pitch_y, x_groups, trusted_indexes
    )
    y_order = _group_order_results(
        np, previous, current, pitch_x, y_groups, trusted_indexes
    )
    grid_residuals, grid_inliers, grid_summary = _global_pitch_grid_diagnostics(
        cv2,
        np,
        landmarks,
        current,
        visible_indexes,
        model_indexes,
        threshold_px=pitch_grid_ransac_threshold_px,
    )

    diagnostics: list[dict[str, Any]] = []
    for index, landmark in enumerate(landmarks):
        order_checks = [result[index] for result in (x_order, y_order) if index in result]
        diagnostics.append(
            {
                "name": landmark.name,
                "pixel": {"x": current[index][0], "y": current[index][1]} if forward_found[index] else None,
                "track_status": "active" if retained_by_existing_gate[index] else "rejected_by_existing_klt_gate",
                "forward_backward_error_px": forward_backward_errors[index],
                "interframe_motion_residual_px": motion_residuals.get(index),
                "x_line_residual_px": x_residuals.get(index),
                "y_line_residual_px": y_residuals.get(index),
                "x_line_support_count": x_support_counts.get(index),
                "y_line_support_count": y_support_counts.get(index),
                "x_order_valid": x_order.get(index),
                "y_order_valid": y_order.get(index),
                "order_valid": all(order_checks) if order_checks else None,
                "pitch_grid_residual_px": grid_residuals.get(index),
                "pitch_grid_ransac_inlier": grid_inliers.get(index),
                "symmetric_pixel_reprojection_error_px": (
                    source_anchor_symmetric_errors.get(index, symmetric_errors.get(index))
                ),
                "interframe_symmetric_pixel_reprojection_error_px": symmetric_errors.get(index),
                "ransac_inlier": inlier_mask.get(index),
                "source_anchor_motion_residual_px": source_anchor_residuals.get(index),
                "source_anchor_ransac_inlier": source_anchor_inliers.get(index),
                "used_to_fit_interframe_ransac": index in model_indexes,
                "used_to_fit_source_anchor_ransac": (
                    source_anchor_points is not None and index in model_indexes
                ),
            }
        )

    interframe_inlier_indexes = [index for index, is_inlier in inlier_mask.items() if is_inlier]
    source_anchor_inlier_indexes = [
        index for index, is_inlier in source_anchor_inliers.items() if is_inlier
    ]

    frame_summary = {
        "candidate_count": len(diagnostics),
        "existing_klt_gate_retained_count": sum(retained_by_existing_gate),
        "interframe_ransac_available": model is not None,
        "interframe_ransac_threshold_px": float(ransac_threshold_px),
        "interframe_ransac_inlier_count": sum(inlier_mask.values()) if inlier_mask else None,
        "interframe_ransac_eligible_count": len(model_indexes),
        "interframe_ransac_spatially_valid": (
            _ransac_consensus_has_pitch_spread(landmarks, interframe_inlier_indexes)
            if model is not None
            else False
        ),
        "source_anchor_ransac_available": source_anchor_model is not None,
        "source_anchor_ransac_threshold_px": float(source_anchor_ransac_threshold_px),
        "source_anchor_ransac_inlier_count": (
            sum(source_anchor_inliers.values()) if source_anchor_inliers else None
        ),
        "source_anchor_ransac_eligible_count": len(model_indexes),
        "source_anchor_ransac_spatially_valid": (
            _ransac_consensus_has_pitch_spread(landmarks, source_anchor_inlier_indexes)
            if source_anchor_model is not None
            else False
        ),
        **grid_summary,
    }
    return diagnostics, frame_summary


_TRUSTED_LANDMARK_STATES = {"active", "stable"}
_RECOVERY_LANDMARK_STATES = {"recovery_candidate", "recovered"}
_ALLOWED_LANDMARK_TRANSITIONS = {
    "active": {"suspect"},
    "suspect": {"dormant"},
    "dormant": {"recovery_candidate"},
    "recovery_candidate": {"recovered", "dormant"},
    "recovered": {"stable", "dormant"},
    "stable": {"suspect"},
}


def _state_pixel(pixel) -> dict[str, float] | None:
    if pixel is None:
        return None
    array = pixel[0] if hasattr(pixel, "shape") and len(pixel.shape) > 1 else pixel
    return {"x": float(array[0]), "y": float(array[1])}


def _new_landmark_states(
    landmarks: list[Landmark],
    *,
    frame_index: int | None = None,
    pixels=None,
) -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    for index, landmark in enumerate(landmarks):
        pixel = _state_pixel(pixels[index]) if pixels is not None else None
        states[landmark.name] = {
            "track_status": "active",
            "status_reason": "manual_anchor" if frame_index is not None else None,
            "state_entered_frame_index": frame_index,
            "outlier_streak": 0,
            "last_outlier_frame_index": None,
            "eligible_for_models": True,
            "last_valid_frame_index": frame_index,
            "last_valid_pixel": pixel,
            "observation_provenance": "manual_anchor" if frame_index is not None else "initial",
            "recovery_candidate_pixel": None,
            "recovery_method": None,
            "geometric_prediction_pixel": None,
            "geometric_prediction_method": None,
            "geometric_prediction_frame_index": None,
            "geometric_prediction_evidence": None,
            "recovery_confirmation_streak": 0,
            "stable_confirmation_streak": 0,
            "last_recovery_frame_index": None,
            "last_transition": None,
            "transition_history": [],
        }
    return states


def _transition_landmark_state(
    state: dict[str, Any],
    target_status: str,
    *,
    frame_index: int,
    reason: str,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_status = str(state["track_status"])
    if target_status not in _ALLOWED_LANDMARK_TRANSITIONS.get(source_status, set()):
        raise ValueError(f"illegal landmark state transition: {source_status} -> {target_status}")
    transition = {
        "from": source_status,
        "to": target_status,
        "frame_index": int(frame_index),
        "reason": reason,
        "evidence": copy.deepcopy(evidence) if evidence is not None else None,
    }
    state["track_status"] = target_status
    state["status_reason"] = reason
    state["state_entered_frame_index"] = int(frame_index)
    state["eligible_for_models"] = target_status == "stable"
    state["last_transition"] = transition
    state["transition_history"].append(copy.deepcopy(transition))
    if target_status in {"suspect", "dormant"}:
        state["recovery_confirmation_streak"] = 0
        state["stable_confirmation_streak"] = 0
    if target_status == "dormant":
        state["recovery_candidate_pixel"] = None
        state["recovery_method"] = None
        state["last_recovery_frame_index"] = None
        state["geometric_prediction_pixel"] = None
        state["geometric_prediction_method"] = None
        state["geometric_prediction_frame_index"] = None
        state["geometric_prediction_evidence"] = None
    return transition


def apply_landmark_recovery_observation(
    state: dict[str, Any],
    *,
    frame_index: int,
    pixel,
    prediction_method: str,
    geometric_validated: bool,
    visual_validated: bool,
    recovery_confirmation_frames: int = 3,
    stable_confirmation_frames: int = 15,
    frame_step: int = 1,
) -> dict[str, Any] | None:
    """Advance an explicitly proposed recovery without permitting suspect->active."""

    if recovery_confirmation_frames < 1 or stable_confirmation_frames < 1:
        raise ValueError("recovery confirmation thresholds must be at least 1")
    status = state["track_status"]
    if status not in _RECOVERY_LANDMARK_STATES | {"dormant"}:
        raise ValueError(f"recovery observation is invalid for landmark state {status}")
    pixel_record = _state_pixel(pixel)
    validated = bool(geometric_validated and visual_validated)
    if status == "dormant":
        transition = _transition_landmark_state(
            state,
            "recovery_candidate",
            frame_index=frame_index,
            reason="recovery_proposed",
            evidence={
                "prediction_method": prediction_method,
                "geometric_validated": bool(geometric_validated),
                "visual_validated": bool(visual_validated),
            },
        )
        state["recovery_candidate_pixel"] = pixel_record
        state["recovery_method"] = prediction_method
        state["recovery_confirmation_streak"] = 1 if validated else 0
        state["last_recovery_frame_index"] = int(frame_index) if validated else None
        if state["recovery_confirmation_streak"] < recovery_confirmation_frames:
            return transition
        status = "recovery_candidate"

    if status == "recovery_candidate":
        consecutive = state["last_recovery_frame_index"] == frame_index - frame_step
        if not validated:
            return _transition_landmark_state(
                state,
                "dormant",
                frame_index=frame_index,
                reason="recovery_validation_failed",
                evidence={
                    "prediction_method": prediction_method,
                    "geometric_validated": bool(geometric_validated),
                    "visual_validated": bool(visual_validated),
                },
            )
        state["recovery_candidate_pixel"] = pixel_record
        state["recovery_method"] = prediction_method
        state["recovery_confirmation_streak"] = (
            int(state["recovery_confirmation_streak"]) + 1 if consecutive else 1
        )
        state["last_recovery_frame_index"] = int(frame_index)
        if state["recovery_confirmation_streak"] >= recovery_confirmation_frames:
            transition = _transition_landmark_state(
                state,
                "recovered",
                frame_index=frame_index,
                reason="recovery_confirmed",
                evidence={
                    "prediction_method": prediction_method,
                    "geometric_validated": True,
                    "visual_validated": True,
                    "confirmation_streak": int(state["recovery_confirmation_streak"]),
                },
            )
            state["stable_confirmation_streak"] = 0
            return transition
        return None

    if not validated:
        return _transition_landmark_state(
            state,
            "dormant",
            frame_index=frame_index,
            reason="recovery_probation_failed",
            evidence={
                "prediction_method": prediction_method,
                "geometric_validated": bool(geometric_validated),
                "visual_validated": bool(visual_validated),
            },
        )
    consecutive = state["last_recovery_frame_index"] == frame_index - frame_step
    state["stable_confirmation_streak"] = (
        int(state["stable_confirmation_streak"]) + 1 if consecutive else 1
    )
    state["last_recovery_frame_index"] = int(frame_index)
    state["recovery_candidate_pixel"] = pixel_record
    if state["stable_confirmation_streak"] >= stable_confirmation_frames:
        transition = _transition_landmark_state(
            state,
            "stable",
            frame_index=frame_index,
            reason="recovery_probation_passed",
            evidence={
                "prediction_method": prediction_method,
                "probation_streak": int(state["stable_confirmation_streak"]),
            },
        )
        state["last_valid_frame_index"] = int(frame_index)
        state["last_valid_pixel"] = pixel_record
        state["observation_provenance"] = "recovered_stable"
        return transition
    return None


def _attach_landmark_state_diagnostics(
    diagnostic: dict[str, Any],
    state: dict[str, Any],
    *,
    frame_index: int,
) -> None:
    diagnostic["track_status"] = state["track_status"]
    diagnostic["status_reason"] = state["status_reason"]
    diagnostic["state_entered_frame_index"] = state["state_entered_frame_index"]
    diagnostic["last_valid_frame_index"] = state["last_valid_frame_index"]
    diagnostic["last_valid_pixel"] = copy.deepcopy(state["last_valid_pixel"])
    diagnostic["observation_provenance"] = state["observation_provenance"]
    diagnostic["recovery_method"] = state["recovery_method"]
    diagnostic["geometric_prediction_pixel"] = copy.deepcopy(
        state["geometric_prediction_pixel"]
    )
    diagnostic["geometric_prediction_method"] = state["geometric_prediction_method"]
    diagnostic["geometric_prediction_frame_index"] = state[
        "geometric_prediction_frame_index"
    ]
    diagnostic["geometric_prediction_evidence"] = copy.deepcopy(
        state["geometric_prediction_evidence"]
    )
    diagnostic["recovery_confirmation_streak"] = int(state["recovery_confirmation_streak"])
    diagnostic["stable_confirmation_streak"] = int(state["stable_confirmation_streak"])
    # The complete lifecycle is represented once as per-frame `state_transitions`
    # across the diagnostics stream. Repeating the growing history on every landmark
    # in every frame makes a short segment quadratic in size.
    diagnostic["state_transition_count"] = len(state.get("transition_history", []))
    transition = state.get("last_transition")
    current_transitions = [
        copy.deepcopy(item)
        for item in state.get("transition_history", [])
        if item["frame_index"] == frame_index
    ]
    diagnostic["state_transitions"] = current_transitions
    diagnostic["state_transition"] = (
        copy.deepcopy(transition)
        if transition is not None and transition["frame_index"] == frame_index
        else None
    )


def _append_unobserved_landmark_diagnostics(
    candidate_diagnostics: list[dict[str, Any]],
    landmark_states: dict[str, dict[str, Any]],
    *,
    frame_index: int,
) -> None:
    observed = {diagnostic["name"] for diagnostic in candidate_diagnostics}
    for name, state in landmark_states.items():
        if name in observed:
            continue
        diagnostic = {
            "name": name,
            "pixel": None,
            "status_before": state["track_status"],
            "status_changed_this_frame": False,
            "status_reason": state["status_reason"],
            "outlier_streak": int(state["outlier_streak"]),
            "model_eligible_next_frame": False,
            "used_to_fit_homography": False,
            "evidence": None,
        }
        _attach_landmark_state_diagnostics(
            diagnostic,
            state,
            frame_index=frame_index,
        )
        candidate_diagnostics.append(diagnostic)


def _update_landmark_state_summary(
    frame_summary: dict[str, Any],
    landmark_states: dict[str, dict[str, Any]],
) -> None:
    state_counts = {
        status: sum(state["track_status"] == status for state in landmark_states.values())
        for status in _ALLOWED_LANDMARK_TRANSITIONS
    }
    frame_summary["landmark_state_counts"] = state_counts
    frame_summary["active_landmark_count"] = state_counts["active"]
    frame_summary["stable_landmark_count"] = state_counts["stable"]
    frame_summary["suspect_landmark_count"] = state_counts["suspect"]
    frame_summary["dormant_landmark_count"] = state_counts["dormant"]
    frame_summary["recovery_candidate_landmark_count"] = state_counts[
        "recovery_candidate"
    ]
    frame_summary["recovered_landmark_count"] = state_counts["recovered"]


def _fitted_line_intersection(first, second) -> tuple[float, float] | None:
    first_centre, first_direction, _first_support = first
    second_centre, second_direction, _second_support = second
    return _line_intersection(
        (
            float(first_centre[0]),
            float(first_centre[1]),
            float(first_centre[0] + first_direction[0]),
            float(first_centre[1] + first_direction[1]),
        ),
        (
            float(second_centre[0]),
            float(second_centre[1]),
            float(second_centre[0] + second_direction[0]),
            float(second_centre[1] + second_direction[1]),
        ),
    )


def _extract_gray_patch(gray, pixel, *, radius: int):
    x = int(round(float(pixel[0])))
    y = int(round(float(pixel[1])))
    if (
        radius < 1
        or x - radius < 0
        or y - radius < 0
        or x + radius >= gray.shape[1]
        or y + radius >= gray.shape[0]
    ):
        return None
    return gray[y - radius : y + radius + 1, x - radius : x + radius + 1].copy()


def _anchor_reference_patches(
    gray,
    landmarks: list[Landmark],
    pixels: list[tuple[float, float]],
    *,
    radius: int,
) -> dict[str, Any]:
    return {
        landmark.name: patch
        for landmark, pixel in zip(landmarks, pixels)
        if (patch := _extract_gray_patch(gray, pixel, radius=radius)) is not None
    }


def _validate_recovery_template(
    cv2,
    np,
    gray,
    predicted_pixel: tuple[float, float],
    reference_patch,
    *,
    search_radius_px: int,
    minimum_correlation: float,
) -> dict[str, Any]:
    if reference_patch is None:
        return {
            "validated": False,
            "reason": "anchor_template_unavailable",
            "correlation": None,
            "minimum_correlation": float(minimum_correlation),
            "match_pixel": None,
            "match_offset_px": None,
        }
    patch_height, patch_width = reference_patch.shape[:2]
    half_width = patch_width // 2
    half_height = patch_height // 2
    centre_x = int(round(float(predicted_pixel[0])))
    centre_y = int(round(float(predicted_pixel[1])))
    x0 = centre_x - half_width - search_radius_px
    y0 = centre_y - half_height - search_radius_px
    x1 = centre_x + half_width + search_radius_px + 1
    y1 = centre_y + half_height + search_radius_px + 1
    if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0]:
        return {
            "validated": False,
            "reason": "template_search_out_of_frame",
            "correlation": None,
            "minimum_correlation": float(minimum_correlation),
            "match_pixel": None,
            "match_offset_px": None,
        }
    search = gray[y0:y1, x0:x1]
    if float(np.std(reference_patch)) < 2.0 or float(np.std(search)) < 2.0:
        return {
            "validated": False,
            "reason": "template_texture_insufficient",
            "correlation": None,
            "minimum_correlation": float(minimum_correlation),
            "match_pixel": None,
            "match_offset_px": None,
        }
    scores = cv2.matchTemplate(search, reference_patch, cv2.TM_CCOEFF_NORMED)
    _minimum, maximum, _minimum_location, maximum_location = cv2.minMaxLoc(scores)
    match_x = x0 + maximum_location[0] + half_width
    match_y = y0 + maximum_location[1] + half_height
    offset = math.hypot(match_x - predicted_pixel[0], match_y - predicted_pixel[1])
    correlation = float(maximum) if math.isfinite(float(maximum)) else None
    validated = bool(correlation is not None and correlation >= minimum_correlation)
    return {
        "validated": validated,
        "reason": "template_correlation_passed" if validated else "template_correlation_failed",
        "correlation": correlation,
        "minimum_correlation": float(minimum_correlation),
        "match_pixel": {"x": float(match_x), "y": float(match_y)},
        "match_offset_px": float(offset),
        "search_radius_px": int(search_radius_px),
    }


def _predict_dormant_landmarks(
    np,
    all_landmarks: list[Landmark],
    landmark_states: dict[str, dict[str, Any]],
    accepted_observations: dict[str, tuple[float, float]],
    pitch_to_pixel,
    *,
    frame_index: int,
    frame_size: tuple[int, int],
    line_ransac_threshold_px: float,
    agreement_threshold_px: float,
    minimum_line_support: int,
) -> list[dict[str, Any]]:
    """Propose geometry-only pixels without feeding them back into any fit."""

    landmarks_by_name = {landmark.name: landmark for landmark in all_landmarks}
    x_groups: dict[str, list[tuple[float, float]]] = {}
    y_groups: dict[str, list[tuple[float, float]]] = {}
    for name, pixel in accepted_observations.items():
        landmark = landmarks_by_name.get(name)
        if landmark is None:
            continue
        x_line, y_line = _landmark_line_names(landmark)
        if x_line is not None:
            x_groups.setdefault(x_line, []).append(pixel)
        if y_line is not None:
            y_groups.setdefault(y_line, []).append(pixel)

    def fitted_groups(groups):
        models = {}
        for name, points in groups.items():
            if len(points) < minimum_line_support:
                continue
            model = _fit_robust_projected_line(
                np,
                points,
                threshold_px=line_ransac_threshold_px,
            )
            if model is not None and model[2] >= minimum_line_support:
                models[name] = model
        return models

    x_models = fitted_groups(x_groups)
    y_models = fitted_groups(y_groups)

    width, height = frame_size
    proposals: list[dict[str, Any]] = []
    for landmark in all_landmarks:
        state = landmark_states[landmark.name]
        if state["track_status"] not in {"dormant", "recovery_candidate", "recovered"}:
            continue
        x_line, y_line = _landmark_line_names(landmark)
        x_model = x_models.get(x_line) if x_line is not None else None
        y_model = y_models.get(y_line) if y_line is not None else None
        line_pixel = (
            _fitted_line_intersection(x_model, y_model)
            if x_model is not None and y_model is not None
            else None
        )
        homography_pixel = _project_point(
            np,
            pitch_to_pixel,
            (landmark.pitch_x, landmark.pitch_y),
        )
        agreement_error = (
            float(
                np.linalg.norm(
                    np.asarray(line_pixel, dtype=float)
                    - np.asarray(homography_pixel, dtype=float)
                )
            )
            if line_pixel is not None and homography_pixel is not None
            else None
        )
        in_frame = bool(
            line_pixel is not None
            and homography_pixel is not None
            and 0.0 <= line_pixel[0] < width
            and 0.0 <= line_pixel[1] < height
            and 0.0 <= homography_pixel[0] < width
            and 0.0 <= homography_pixel[1] < height
        )
        if (
            agreement_error is None
            or agreement_error > agreement_threshold_px
            or not in_frame
        ):
            if state["track_status"] in {"recovery_candidate", "recovered"}:
                _transition_landmark_state(
                    state,
                    "dormant",
                    frame_index=frame_index,
                    reason=(
                        "geometric_recovery_probation_failed"
                        if state["track_status"] == "recovered"
                        else "geometric_recovery_prediction_failed"
                    ),
                    evidence={
                        "line_intersection_available": line_pixel is not None,
                        "homography_projection_available": homography_pixel is not None,
                        "agreement_error_px": agreement_error,
                        "agreement_threshold_px": float(agreement_threshold_px),
                        "in_frame": in_frame,
                    },
                )
            continue

        evidence = {
            "prediction_method": "grid_and_homography",
            "x_line": x_line,
            "y_line": y_line,
            "x_line_support_count": int(x_model[2]),
            "y_line_support_count": int(y_model[2]),
            "line_intersection_pixel": _state_pixel(line_pixel),
            "homography_projection_pixel": _state_pixel(homography_pixel),
            "agreement_error_px": agreement_error,
            "agreement_threshold_px": float(agreement_threshold_px),
        }
        if state["track_status"] == "dormant":
            _transition_landmark_state(
                state,
                "recovery_candidate",
                frame_index=frame_index,
                reason="geometric_recovery_candidate_proposed",
                evidence=evidence,
            )
        state["recovery_candidate_pixel"] = _state_pixel(line_pixel)
        state["recovery_method"] = "grid_and_homography"
        state["geometric_prediction_pixel"] = _state_pixel(line_pixel)
        state["geometric_prediction_method"] = "grid_and_homography"
        state["geometric_prediction_frame_index"] = int(frame_index)
        state["geometric_prediction_evidence"] = copy.deepcopy(evidence)
        proposal = {
            "name": landmark.name,
            "pitch": {"x": float(landmark.pitch_x), "y": float(landmark.pitch_y)},
            "pixel": _state_pixel(line_pixel),
            "track_status": state["track_status"],
            "prediction_method": "grid_and_homography",
            "provenance": "predicted_only",
            "used_to_fit_homography": False,
            "recovery_candidate_origin_frame_index": state[
                "state_entered_frame_index"
            ],
            "geometric_prediction_frame_index": int(frame_index),
            "state_transition_count": len(state["transition_history"]),
            "state_transition": (
                copy.deepcopy(state["last_transition"])
                if state.get("last_transition") is not None
                and state["last_transition"]["frame_index"] == frame_index
                else None
            ),
            **copy.deepcopy(evidence),
        }
        proposals.append(proposal)

    return proposals


def _record_dormant_predictions(
    cv2,
    np,
    gray,
    all_landmarks: list[Landmark],
    landmark_states: dict[str, dict[str, Any]],
    reference_patches: dict[str, Any],
    candidate_diagnostics: list[dict[str, Any]],
    frame_summary: dict[str, Any],
    frame_diagnostic: dict[str, Any],
    accepted_observations: dict[str, tuple[float, float]],
    pitch_to_pixel,
    *,
    frame_index: int,
    frame_size: tuple[int, int],
    line_ransac_threshold_px: float,
    agreement_threshold_px: float,
    minimum_line_support: int,
    template_search_radius_px: int,
    template_minimum_correlation: float,
    recovery_confirmation_frames: int,
    stable_confirmation_frames: int,
    frame_step: int,
) -> list[dict[str, Any]]:
    proposals = _predict_dormant_landmarks(
        np,
        all_landmarks,
        landmark_states,
        accepted_observations,
        pitch_to_pixel,
        frame_index=frame_index,
        frame_size=frame_size,
        line_ransac_threshold_px=line_ransac_threshold_px,
        agreement_threshold_px=agreement_threshold_px,
        minimum_line_support=minimum_line_support,
    )
    for proposal in proposals:
        state = landmark_states[proposal["name"]]
        visual = _validate_recovery_template(
            cv2,
            np,
            gray,
            (float(proposal["pixel"]["x"]), float(proposal["pixel"]["y"])),
            reference_patches.get(proposal["name"]),
            search_radius_px=template_search_radius_px,
            minimum_correlation=template_minimum_correlation,
        )
        visual_transition = apply_landmark_recovery_observation(
            state,
            frame_index=frame_index,
            pixel=(float(proposal["pixel"]["x"]), float(proposal["pixel"]["y"])),
            prediction_method="grid_and_homography+anchor_template",
            geometric_validated=True,
            visual_validated=bool(visual["validated"]),
            recovery_confirmation_frames=recovery_confirmation_frames,
            stable_confirmation_frames=stable_confirmation_frames,
            frame_step=frame_step,
        )
        proposal["visual_validation"] = visual
        proposal["visual_confirmation_transition"] = copy.deepcopy(visual_transition)
        proposal["track_status"] = state["track_status"]
        proposal["recovery_confirmation_streak"] = int(
            state["recovery_confirmation_streak"]
        )
        proposal["stable_confirmation_streak"] = int(
            state["stable_confirmation_streak"]
        )
        proposal["ready_for_tracking"] = state["track_status"] == "stable"
        proposal["state_transitions"] = [
            copy.deepcopy(transition)
            for transition in state["transition_history"]
            if transition["frame_index"] == frame_index
        ]
        proposal["state_transition_count"] = len(state["transition_history"])
        if state["track_status"] == "stable":
            proposal["provenance"] = "visually_confirmed_recovered"
    proposals_by_name = {proposal["name"]: proposal for proposal in proposals}
    for diagnostic in candidate_diagnostics:
        proposal = proposals_by_name.get(diagnostic["name"])
        diagnostic["geometric_recovery_prediction"] = copy.deepcopy(proposal)
        _attach_landmark_state_diagnostics(
            diagnostic,
            landmark_states[diagnostic["name"]],
            frame_index=frame_index,
        )
    _update_landmark_state_summary(frame_summary, landmark_states)
    frame_summary["predicted_only_landmark_count"] = len(proposals)
    frame_summary["geometric_recovery_candidate_landmarks"] = [
        proposal["name"] for proposal in proposals
    ]
    frame_summary["newly_recovery_candidate_landmarks"] = [
        proposal["name"]
        for proposal in proposals
        if isinstance(proposal.get("state_transition"), dict)
        and proposal["state_transition"].get("to") == "recovery_candidate"
    ]
    frame_summary["visually_validated_recovery_landmarks"] = [
        proposal["name"]
        for proposal in proposals
        if proposal["visual_validation"]["validated"] is True
    ]
    frame_summary["newly_recovered_landmarks"] = [
        proposal["name"]
        for proposal in proposals
        if any(
            transition.get("to") == "recovered"
            for transition in proposal["state_transitions"]
        )
    ]
    frame_summary["newly_stable_landmarks"] = [
        proposal["name"]
        for proposal in proposals
        if any(
            transition.get("to") == "stable"
            for transition in proposal["state_transitions"]
        )
    ]
    frame_diagnostic.update(frame_summary)
    frame_diagnostic["recovery_candidates"] = copy.deepcopy(proposals)
    return proposals


def _reseed_newly_stable_landmarks(
    np,
    proposals: list[dict[str, Any]],
    all_landmarks: list[Landmark],
    anchor_pixels: list[tuple[float, float]],
    tracked_landmarks: list[Landmark],
    points,
    source_anchor_points,
):
    landmarks_by_name = {landmark.name: landmark for landmark in all_landmarks}
    anchor_pixels_by_name = {
        landmark.name: pixel for landmark, pixel in zip(all_landmarks, anchor_pixels)
    }
    for proposal in proposals:
        if not proposal.get("ready_for_tracking"):
            continue
        name = proposal["name"]
        pixel = np.array(
            [[float(proposal["pixel"]["x"]), float(proposal["pixel"]["y"])]],
            dtype=np.float32,
        )
        existing_index = next(
            (
                index
                for index, landmark in enumerate(tracked_landmarks)
                if landmark.name == name
            ),
            None,
        )
        if existing_index is not None:
            points[existing_index] = pixel
            continue
        landmark = landmarks_by_name.get(name)
        anchor_pixel = anchor_pixels_by_name.get(name)
        if landmark is None or anchor_pixel is None:
            continue
        tracked_landmarks.append(landmark)
        points = np.concatenate((points, pixel.reshape(1, 1, 2)), axis=0)
        source_anchor_points = np.concatenate(
            (
                source_anchor_points,
                np.array(anchor_pixel, dtype=np.float32).reshape(1, 1, 2),
            ),
            axis=0,
        )
    return tracked_landmarks, points, source_anchor_points


def _majority_evidence_family(votes: dict[str, str], names: tuple[str, ...]) -> dict[str, Any]:
    selected = {name: votes[name] for name in names if name in votes}
    passes = sum(value == "pass" for value in selected.values())
    failures = sum(value == "fail" for value in selected.values())
    decision = "pass" if passes > failures else "fail" if failures > passes else "inconclusive"
    return {
        "decision": decision,
        "votes": selected,
        "pass_count": passes,
        "fail_count": failures,
        "available_count": len(selected),
    }


def _axis_geometry_family(
    votes: dict[str, str],
    residual_name: str,
    ordering_name: str,
) -> dict[str, Any]:
    """Treat line distance as primary and ordering as a geometric veto."""

    selected = {
        name: votes[name]
        for name in (residual_name, ordering_name)
        if name in votes
    }
    residual = selected.get(residual_name)
    ordering = selected.get(ordering_name)
    if residual == "fail" or ordering == "fail":
        decision = "fail"
    elif residual == "pass":
        decision = "pass"
    else:
        # Ordering alone is too weak to establish line identity.
        decision = "inconclusive"
    return {
        "decision": decision,
        "votes": selected,
        "pass_count": sum(value == "pass" for value in selected.values()),
        "fail_count": sum(value == "fail" for value in selected.values()),
        "available_count": len(selected),
    }


def _apply_evidence_state_transitions(
    candidate_diagnostics: list[dict[str, Any]],
    frame_summary: dict[str, Any],
    landmark_states: dict[str, dict[str, Any]],
    *,
    frame_index: int,
    outlier_confirmation_frames: int,
    pitch_line_residual_threshold_px: float,
    pitch_grid_residual_threshold_px: float,
    minimum_evidence_votes: int,
    minimum_evidence_families: int,
    suspect_to_dormant_frames: int = 3,
    frame_step: int = 1,
) -> None:
    """Fuse evidence and apply the live Phase 3 state transitions."""

    newly_suspect: list[str] = []
    newly_dormant: list[str] = []
    interframe_reliable = bool(frame_summary.get("interframe_ransac_spatially_valid"))
    source_anchor_reliable = bool(frame_summary.get("source_anchor_ransac_spatially_valid"))
    pitch_grid_reliable = bool(frame_summary.get("pitch_grid_ransac_spatially_valid"))
    interframe_threshold = float(frame_summary["interframe_ransac_threshold_px"])
    source_anchor_threshold = float(frame_summary["source_anchor_ransac_threshold_px"])

    for diagnostic in candidate_diagnostics:
        name = diagnostic["name"]
        state = landmark_states[name]
        diagnostic["status_before"] = state["track_status"]
        diagnostic["status_changed_this_frame"] = False

        if diagnostic["track_status"] == "rejected_by_existing_klt_gate":
            if state["track_status"] in _TRUSTED_LANDMARK_STATES:
                _transition_landmark_state(
                    state,
                    "suspect",
                    frame_index=frame_index,
                    reason="klt_observation_lost",
                    evidence={"forward_backward_error_px": diagnostic.get("forward_backward_error_px")},
                )
                newly_suspect.append(name)
            if state["track_status"] == "suspect":
                _transition_landmark_state(
                    state,
                    "dormant",
                    frame_index=frame_index,
                    reason="no_trustworthy_observation",
                    evidence={"klt_gate": "rejected"},
                )
                newly_dormant.append(name)
            diagnostic["status_changed_this_frame"] = True
            diagnostic["outlier_streak"] = int(state["outlier_streak"])
            diagnostic["evidence"] = {
                "votes": {"klt_forward_backward": "fail"},
                "pass_count": 0,
                "fail_count": 1,
                "available_count": 1,
                "strict_majority_pass": False,
                "decision": "rejected",
            }
            diagnostic["model_eligible_next_frame"] = False
            diagnostic["used_to_fit_homography"] = False
            _attach_landmark_state_diagnostics(
                diagnostic,
                state,
                frame_index=frame_index,
            )
            continue

        if state["track_status"] not in _TRUSTED_LANDMARK_STATES:
            if state["track_status"] == "suspect":
                entered = state.get("state_entered_frame_index")
                age = abs(frame_index - int(entered)) if entered is not None else 0
                if age >= suspect_to_dormant_frames:
                    _transition_landmark_state(
                        state,
                        "dormant",
                        frame_index=frame_index,
                        reason="suspect_timeout_without_recovery",
                        evidence={"suspect_age_frames": age},
                    )
                    diagnostic["status_changed_this_frame"] = True
                    newly_dormant.append(name)
            elif state["track_status"] == "recovery_candidate":
                last_prediction = state.get("geometric_prediction_frame_index")
                if last_prediction != frame_index - frame_step:
                    _transition_landmark_state(
                        state,
                        "dormant",
                        frame_index=frame_index,
                        reason="geometric_recovery_prediction_stale",
                        evidence={"last_prediction_frame_index": last_prediction},
                    )
                    diagnostic["status_changed_this_frame"] = True
                    newly_dormant.append(name)
            diagnostic["outlier_streak"] = int(state["outlier_streak"])
            diagnostic["model_eligible_next_frame"] = False
            diagnostic["used_to_fit_homography"] = False
            diagnostic["evidence"] = None
            _attach_landmark_state_diagnostics(
                diagnostic,
                state,
                frame_index=frame_index,
            )
            continue

        votes: dict[str, str] = {"klt_forward_backward": "pass"}
        if interframe_reliable and diagnostic.get("interframe_motion_residual_px") is not None:
            votes["interframe_motion"] = (
                "pass"
                if float(diagnostic["interframe_motion_residual_px"]) <= interframe_threshold
                else "fail"
            )
        if source_anchor_reliable and diagnostic.get("source_anchor_motion_residual_px") is not None:
            votes["source_anchor_motion"] = (
                "pass"
                if float(diagnostic["source_anchor_motion_residual_px"]) <= source_anchor_threshold
                else "fail"
            )
        if diagnostic.get("x_line_residual_px") is not None:
            votes["x_line_collinearity"] = (
                "pass"
                if float(diagnostic["x_line_residual_px"]) <= pitch_line_residual_threshold_px
                else "fail"
            )
        if diagnostic.get("y_line_residual_px") is not None:
            votes["y_line_collinearity"] = (
                "pass"
                if float(diagnostic["y_line_residual_px"]) <= pitch_line_residual_threshold_px
                else "fail"
            )
        if diagnostic.get("x_order_valid") is not None:
            votes["x_pitch_ordering"] = "pass" if diagnostic["x_order_valid"] else "fail"
        if diagnostic.get("y_order_valid") is not None:
            votes["y_pitch_ordering"] = "pass" if diagnostic["y_order_valid"] else "fail"
        if pitch_grid_reliable and diagnostic.get("pitch_grid_residual_px") is not None:
            votes["global_pitch_grid"] = (
                "pass"
                if float(diagnostic["pitch_grid_residual_px"])
                <= pitch_grid_residual_threshold_px
                else "fail"
            )

        pass_count = sum(vote == "pass" for vote in votes.values())
        fail_count = sum(vote == "fail" for vote in votes.values())
        available_count = len(votes)
        raw_has_enough_evidence = available_count >= minimum_evidence_votes

        tracking_family = _majority_evidence_family(
            votes, ("klt_forward_backward",)
        )
        motion_family = _majority_evidence_family(
            votes, ("interframe_motion", "source_anchor_motion")
        )
        x_geometry_family = _axis_geometry_family(
            votes, "x_line_collinearity", "x_pitch_ordering"
        )
        y_geometry_family = _axis_geometry_family(
            votes, "y_line_collinearity", "y_pitch_ordering"
        )
        grid_family = _majority_evidence_family(votes, ("global_pitch_grid",))
        geometry_subfamilies = {
            "x_line": x_geometry_family,
            "y_line": y_geometry_family,
            "global_grid": grid_family,
        }
        axis_decisions = {
            name: family["decision"]
            for name, family in (
                ("x_line", x_geometry_family),
                ("y_line", y_geometry_family),
            )
            if family["decision"] in {"pass", "fail"}
        }
        geometry_decisions = dict(axis_decisions)
        if grid_family["decision"] in {"pass", "fail"}:
            geometry_decisions["global_grid"] = grid_family["decision"]
        geometry_passes = sum(value == "pass" for value in geometry_decisions.values())
        geometry_failures = sum(value == "fail" for value in geometry_decisions.values())
        if len(axis_decisions) >= 2:
            geometry_decision = (
                "pass"
                if geometry_passes > geometry_failures
                else "fail"
                if geometry_failures > geometry_passes
                else "inconclusive"
            )
        elif (
            len(axis_decisions) == 1
            and next(iter(axis_decisions.values())) == "pass"
            and grid_family["decision"] != "fail"
        ):
            # One validated named line can support a candidate when the global grid
            # does not contradict it, but incomplete geometry cannot condemn it.
            # This protects wide-angle edge points from homography/lens residual bias.
            geometry_decision = "pass"
        else:
            geometry_decision = "inconclusive"
        single_axis_lock_failure = bool(
            len(axis_decisions) == 1
            and next(iter(axis_decisions.values())) == "pass"
            and grid_family["decision"] == "fail"
            and motion_family["decision"] == "fail"
        )
        if single_axis_lock_failure:
            # A player-following KLT point can remain accidentally aligned with one
            # pitch-line group. When both camera-motion models and the global grid
            # reject it, that one-axis alignment is evidence of a false lock rather
            # than support for the intersection identity.
            geometry_decision = "fail"
        geometry_family = {
            "decision": geometry_decision,
            "decision_reason": (
                "single_axis_lock_with_global_motion_failure"
                if single_axis_lock_failure
                else None
            ),
            "subfamilies": geometry_subfamilies,
            "pass_count": geometry_passes,
            "fail_count": geometry_failures,
            "available_count": len(geometry_decisions),
        }
        families = {
            "tracking": tracking_family,
            "motion": motion_family,
            "geometry": geometry_family,
        }
        family_decisions = {
            name: family["decision"]
            for name, family in families.items()
            if family["decision"] in {"pass", "fail"}
        }
        family_pass_count = sum(value == "pass" for value in family_decisions.values())
        family_fail_count = sum(value == "fail" for value in family_decisions.values())
        available_family_count = len(family_decisions)
        has_enough_families = available_family_count >= minimum_evidence_families
        strict_majority_pass = (
            raw_has_enough_evidence
            and has_enough_families
            and family_pass_count > family_fail_count
        )
        strict_majority_fail = (
            raw_has_enough_evidence
            and has_enough_families
            and family_fail_count > family_pass_count
        )
        decision = (
            "accepted"
            if strict_majority_pass
            else "rejected"
            if strict_majority_fail
            else "inconclusive"
        )
        diagnostic["evidence"] = {
            "votes": votes,
            "pass_count": pass_count,
            "fail_count": fail_count,
            "available_count": available_count,
            "families": families,
            "family_pass_count": family_pass_count,
            "family_fail_count": family_fail_count,
            "available_family_count": available_family_count,
            "strict_majority_pass": strict_majority_pass,
            "strict_majority_fail": strict_majority_fail,
            "decision": decision,
        }

        if decision == "rejected":
            if state["last_outlier_frame_index"] == frame_index - frame_step:
                state["outlier_streak"] += 1
            else:
                state["outlier_streak"] = 1
            state["last_outlier_frame_index"] = frame_index
            state["eligible_for_models"] = False
            failed_votes = [name for name, vote in votes.items() if vote == "fail"]
            diagnostic["pending_status_reason"] = "evidence_non_majority:" + "+".join(failed_votes)
            if state["outlier_streak"] >= outlier_confirmation_frames:
                _transition_landmark_state(
                    state,
                    "suspect",
                    frame_index=frame_index,
                    reason="persistent_evidence_non_majority",
                    evidence=diagnostic["evidence"],
                )
                diagnostic["status_changed_this_frame"] = True
                newly_suspect.append(name)
        elif decision == "accepted":
            state["outlier_streak"] = 0
            state["last_outlier_frame_index"] = None
            state["eligible_for_models"] = True
            state["last_valid_frame_index"] = int(frame_index)
            state["last_valid_pixel"] = copy.deepcopy(diagnostic.get("pixel"))
            if state["track_status"] == "active":
                state["observation_provenance"] = "klt_observed"
        else:
            # A family tie is not evidence of correctness, so it cannot influence
            # either model. It also cannot accumulate a false suspect transition.
            state["outlier_streak"] = 0
            state["last_outlier_frame_index"] = None
            state["eligible_for_models"] = False

        diagnostic["outlier_streak"] = int(state["outlier_streak"])
        diagnostic["model_eligible_next_frame"] = bool(state["eligible_for_models"])
        diagnostic["used_to_fit_homography"] = (
            state["track_status"] in _TRUSTED_LANDMARK_STATES and decision == "accepted"
        )
        _attach_landmark_state_diagnostics(
            diagnostic,
            state,
            frame_index=frame_index,
        )

    frame_summary["outlier_confirmation_frames"] = int(outlier_confirmation_frames)
    frame_summary["pitch_line_residual_threshold_px"] = float(pitch_line_residual_threshold_px)
    frame_summary["pitch_grid_residual_threshold_px"] = float(pitch_grid_residual_threshold_px)
    frame_summary["minimum_evidence_votes"] = int(minimum_evidence_votes)
    frame_summary["minimum_evidence_families"] = int(minimum_evidence_families)
    frame_summary["suspect_to_dormant_frames"] = int(suspect_to_dormant_frames)
    frame_summary["newly_suspect_landmarks"] = newly_suspect
    frame_summary["newly_dormant_landmarks"] = newly_dormant
    _update_landmark_state_summary(frame_summary, landmark_states)
    frame_summary["accepted_landmark_count"] = sum(
        diagnostic.get("used_to_fit_homography") is True for diagnostic in candidate_diagnostics
    )


def _median_finite(np, values) -> float | None:
    finite = [float(value) for value in values if _finite_float(value) is not None]
    return float(np.median(finite)) if finite else None


def _directional_frame_quality(
    np,
    landmarks: list[Landmark],
    candidate_diagnostics: list[dict[str, Any]],
    frame_summary: dict[str, Any],
    *,
    internal_rms_metres: float,
    source_delta_frames: int,
) -> dict[str, Any]:
    accepted_names = {landmark.name for landmark in landmarks}
    accepted_diagnostics = [
        diagnostic
        for diagnostic in candidate_diagnostics
        if diagnostic.get("name") in accepted_names
    ]
    x_lines: set[str] = set()
    y_lines: set[str] = set()
    for landmark in landmarks:
        x_line, y_line = _landmark_line_names(landmark)
        if x_line is not None:
            x_lines.add(x_line)
        if y_line is not None:
            y_lines.add(y_line)
    return {
        "accepted_landmark_count": len(landmarks),
        "interframe_ransac_inlier_count": frame_summary.get(
            "interframe_ransac_inlier_count"
        ),
        "source_anchor_ransac_inlier_count": frame_summary.get(
            "source_anchor_ransac_inlier_count"
        ),
        "represented_x_line_count": len(x_lines),
        "represented_y_line_count": len(y_lines),
        "represented_x_lines": sorted(x_lines),
        "represented_y_lines": sorted(y_lines),
        "median_pitch_grid_residual_px": _median_finite(
            np,
            [item.get("pitch_grid_residual_px") for item in accepted_diagnostics],
        ),
        "median_symmetric_reprojection_error_px": _median_finite(
            np,
            [
                item.get("symmetric_pixel_reprojection_error_px")
                for item in accepted_diagnostics
            ],
        ),
        "internal_fit_rms_metres": float(internal_rms_metres),
        "source_delta_frames": abs(int(source_delta_frames)),
    }


def _directional_quality_key(frame: _PropagatedFrame) -> tuple[Any, ...]:
    quality = frame.quality

    def higher(value) -> float:
        finite = _finite_float(value)
        return finite if finite is not None else -math.inf

    def lower(value) -> float:
        finite = _finite_float(value)
        return -finite if finite is not None else -math.inf

    x_count = int(quality.get("represented_x_line_count") or 0)
    y_count = int(quality.get("represented_y_line_count") or 0)
    return (
        higher(quality.get("interframe_ransac_inlier_count")),
        min(x_count, y_count),
        x_count + y_count,
        lower(quality.get("median_pitch_grid_residual_px")),
        lower(quality.get("median_symmetric_reprojection_error_px")),
        lower(quality.get("internal_fit_rms_metres")),
        lower(quality.get("source_delta_frames")),
        int(quality.get("accepted_landmark_count") or 0),
        1 if frame.direction == "forward" else 0,
    )


def _bidirectional_agreement(
    np,
    forward: _PropagatedFrame,
    backward: _PropagatedFrame,
    *,
    median_threshold_px: float,
    p95_threshold_px: float,
    minimum_common_landmarks: int,
) -> dict[str, Any]:
    forward_pixels = {
        landmark.name: point
        for landmark, point in zip(forward.landmarks, forward.pixel_points)
    }
    backward_pixels = {
        landmark.name: point
        for landmark, point in zip(backward.landmarks, backward.pixel_points)
    }
    common_names = sorted(set(forward_pixels) & set(backward_pixels))
    observed_errors = [
        float(
            np.linalg.norm(
                np.asarray(forward_pixels[name], dtype=float)
                - np.asarray(backward_pixels[name], dtype=float)
            )
        )
        for name in common_names
    ]
    observed_median_error = (
        float(np.median(observed_errors)) if observed_errors else None
    )
    observed_p95_error = (
        float(np.percentile(observed_errors, 95)) if observed_errors else None
    )

    model_errors: list[float] = []
    model_pitch_points: dict[tuple[float, float], tuple[float, float]] = {}
    forward_landmarks = {landmark.name: landmark for landmark in forward.landmarks}
    if (
        len(common_names) >= minimum_common_landmarks
        and forward.pitch_to_pixel is not None
        and backward.pitch_to_pixel is not None
    ):
        # Only compare the homographies over pitch points observed by both
        # directions. Projecting a one-sided point through the other direction's
        # sparse homography measures unconstrained extrapolation, not agreement.
        for name in common_names:
            landmark = forward_landmarks[name]
            key = (round(float(landmark.pitch_x), 6), round(float(landmark.pitch_y), 6))
            model_pitch_points[key] = (float(landmark.pitch_x), float(landmark.pitch_y))
        for pitch_point in model_pitch_points.values():
            forward_projected = _project_point(np, forward.pitch_to_pixel, pitch_point)
            backward_projected = _project_point(np, backward.pitch_to_pixel, pitch_point)
            if forward_projected is None or backward_projected is None:
                continue
            model_errors.append(
                float(
                    np.linalg.norm(
                        np.asarray(forward_projected, dtype=float)
                        - np.asarray(backward_projected, dtype=float)
                    )
                )
            )
    model_median_error = float(np.median(model_errors)) if model_errors else None
    model_p95_error = float(np.percentile(model_errors, 95)) if model_errors else None
    if len(model_errors) >= minimum_common_landmarks:
        comparison_method = "projected_pitch_grid"
        comparison_count = len(model_errors)
        median_error = model_median_error
        p95_error = model_p95_error
    else:
        comparison_method = "common_observed_landmarks"
        comparison_count = len(common_names)
        median_error = observed_median_error
        p95_error = observed_p95_error
    enough_common = comparison_count >= minimum_common_landmarks
    agreed = bool(
        enough_common
        and median_error is not None
        and median_error <= median_threshold_px
        and p95_error is not None
        and p95_error <= p95_threshold_px
    )
    agreement_status = (
        "agreed" if agreed else "insufficient_overlap" if not enough_common else "disagreed"
    )
    return {
        "status": agreement_status,
        "common_landmark_count": len(common_names),
        "common_landmarks": common_names,
        "observed_median_pixel_error": observed_median_error,
        "observed_p95_pixel_error": observed_p95_error,
        "projected_pitch_point_count": len(model_errors),
        "projected_pitch_grid_median_pixel_error": model_median_error,
        "projected_pitch_grid_p95_pixel_error": model_p95_error,
        "comparison_method": comparison_method,
        "comparison_count": comparison_count,
        "median_pixel_error": median_error,
        "p95_pixel_error": p95_error,
        "median_threshold_px": float(median_threshold_px),
        "p95_threshold_px": float(p95_threshold_px),
        "minimum_common_landmarks": int(minimum_common_landmarks),
        "enough_common_landmarks": enough_common,
    }


def _select_bidirectional_frame(
    np,
    forward: _PropagatedFrame | None,
    backward: _PropagatedFrame | None,
    *,
    median_agreement_threshold_px: float,
    p95_agreement_threshold_px: float,
    minimum_common_landmarks: int,
) -> tuple[_PropagatedFrame | None, dict[str, Any]]:
    qualities = {
        "forward": copy.deepcopy(forward.quality) if forward is not None else None,
        "backward": copy.deepcopy(backward.quality) if backward is not None else None,
    }
    if forward is None and backward is None:
        return None, {
            "status": "unavailable",
            "selected_direction": None,
            "agreement": None,
            "directional_quality": qualities,
        }
    if forward is None or backward is None:
        selected = forward if forward is not None else backward
        return selected, {
            "status": "single_direction",
            "selected_direction": selected.direction,
            "agreement": None,
            "directional_quality": qualities,
        }

    agreement = _bidirectional_agreement(
        np,
        forward,
        backward,
        median_threshold_px=median_agreement_threshold_px,
        p95_threshold_px=p95_agreement_threshold_px,
        minimum_common_landmarks=minimum_common_landmarks,
    )
    if agreement["status"] != "agreed":
        return None, {
            "status": "ambiguous",
            "ambiguity_reason": agreement["status"],
            "selected_direction": None,
            "agreement": agreement,
            "directional_quality": qualities,
        }
    selected = max((forward, backward), key=_directional_quality_key)
    return selected, {
        "status": "agreed_selected",
        "selected_direction": selected.direction,
        "agreement": agreement,
        "directional_quality": qualities,
        "selection_order": [
            "interframe_ransac_inlier_count",
            "represented_pitch_line_distribution",
            "median_pitch_grid_residual_px",
            "median_symmetric_reprojection_error_px",
            "internal_fit_rms_metres",
            "source_delta_frames",
            "accepted_landmark_count",
            "forward_tie_break",
        ],
    }


def _iter_grayscale_frames_between(
    cv2,
    cap,
    start_frame: int,
    end_frame: int,
    direction: str,
    *,
    backward_chunk_frames: int = 30,
):
    """Decode an open anchor interval efficiently in the requested direction."""

    if direction == "forward":
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + 1)
        for frame_index in range(start_frame + 1, end_frame):
            ok, frame = cap.read()
            yield frame_index, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if ok else None
            if not ok:
                return
        return

    cursor = start_frame - 1
    while cursor > end_frame:
        chunk_start = max(end_frame + 1, cursor - backward_chunk_frames + 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, chunk_start)
        chunk: list[tuple[int, Any]] = []
        for frame_index in range(chunk_start, cursor + 1):
            ok, frame = cap.read()
            if not ok:
                yield frame_index, None
                return
            chunk.append((frame_index, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        yield from reversed(chunk)
        cursor = chunk_start - 1


def propagate_calibration_via_optical_flow(
    calibration_set: dict[str, Any],
    video_path: str | Path,
    *,
    frame_stride: int | None = None,
    fb_error_threshold_px: float = 2.0,
    min_tracked_points: int = 4,
    rms_error_threshold_m: float = 1.5,
    extend_beyond_anchors_seconds: float = 0.0,
    redetect_search_radius_px: float = 30.0,
    interframe_ransac_threshold_px: float = _INTERFRAME_RANSAC_THRESHOLD_PX,
    source_anchor_ransac_threshold_px: float = 5.0,
    ransac_outlier_confirmation_frames: int = 3,
    pitch_line_residual_threshold_px: float = 3.0,
    pitch_grid_residual_threshold_px: float = 6.0,
    minimum_evidence_votes: int = 3,
    minimum_evidence_families: int = 2,
    suspect_to_dormant_frames: int = 3,
    bidirectional_median_agreement_threshold_px: float = 6.0,
    bidirectional_p95_agreement_threshold_px: float = 12.0,
    bidirectional_minimum_common_landmarks: int = 4,
    dormant_prediction_agreement_threshold_px: float = 8.0,
    dormant_prediction_minimum_line_support: int = 2,
    recovery_template_patch_radius_px: int = 12,
    recovery_template_search_radius_px: int = 4,
    recovery_template_minimum_correlation: float = 0.90,
    recovery_confirmation_frames: int = 3,
    stable_confirmation_frames: int = 15,
) -> dict[str, Any]:
    """Densify a sparse, manually-clicked calibration set via optical-flow tracking.

    Returns a new calibration set (input is not mutated). For each consecutive pair of
    existing "calibrations" entries, tracks the earlier entry's clicked landmark pixels
    forward toward the later entry, emitting a new entry roughly every
    ``frame_stride`` native frames (default: ~0.25s of video) as long as tracking
    quality holds. The two original anchor entries have their own homography/landmarks/
    RMS left untouched; only their validity windows may be trimmed where propagated
    entries now cover ground they used to be stretched across.

    ``extend_beyond_anchors_seconds`` (default 0.0, disabled) opts into a second,
    higher-risk behavior: extending propagation *past* the very first and very last
    anchor in the set, where there is no upcoming human click to fall back on if
    tracking degrades. In that situation only, a lost landmark is not simply
    dropped -- automatic re-detection (`redetect_landmark_pixel`) is attempted first,
    searching a small region (``redetect_search_radius_px``) around where the
    landmark should be for the two pitch lines that cross there. This does not
    invent new points anywhere a human hasn't already established -- it only
    re-locates a specific, already-known landmark once tracking of it is lost, and
    still stops if too few points survive. Frames above the RMS limit are rejected
    individually while tracking continues in case the geometry recovers.
    """

    cv2 = _require_cv2()
    np = _np()
    if interframe_ransac_threshold_px <= 0 or source_anchor_ransac_threshold_px <= 0:
        raise ValueError("RANSAC thresholds must be positive")
    if ransac_outlier_confirmation_frames < 1:
        raise ValueError("ransac_outlier_confirmation_frames must be at least 1")
    if pitch_line_residual_threshold_px <= 0:
        raise ValueError("pitch_line_residual_threshold_px must be positive")
    if pitch_grid_residual_threshold_px <= 0:
        raise ValueError("pitch_grid_residual_threshold_px must be positive")
    if minimum_evidence_votes < 1:
        raise ValueError("minimum_evidence_votes must be at least 1")
    if minimum_evidence_families < 1:
        raise ValueError("minimum_evidence_families must be at least 1")
    if suspect_to_dormant_frames < 1:
        raise ValueError("suspect_to_dormant_frames must be at least 1")
    if (
        bidirectional_median_agreement_threshold_px <= 0
        or bidirectional_p95_agreement_threshold_px <= 0
    ):
        raise ValueError("bidirectional agreement thresholds must be positive")
    if bidirectional_minimum_common_landmarks < 1:
        raise ValueError("bidirectional_minimum_common_landmarks must be at least 1")
    if dormant_prediction_agreement_threshold_px <= 0:
        raise ValueError("dormant_prediction_agreement_threshold_px must be positive")
    if dormant_prediction_minimum_line_support < 2:
        raise ValueError("dormant_prediction_minimum_line_support must be at least 2")
    if recovery_template_patch_radius_px < 2 or recovery_template_search_radius_px < 0:
        raise ValueError("recovery template radii are outside valid ranges")
    if not 0.0 <= recovery_template_minimum_correlation <= 1.0:
        raise ValueError("recovery_template_minimum_correlation must be between 0 and 1")
    if recovery_confirmation_frames < 1 or stable_confirmation_frames < 1:
        raise ValueError("recovery confirmation thresholds must be at least 1")

    anchors = sorted(
        calibration_set.get("calibrations", []),
        key=lambda entry: (entry["start_time_seconds"], entry["end_time_seconds"]),
    )
    result = copy.deepcopy(calibration_set)
    result.pop("propagation_failures", None)
    result.pop("propagation_diagnostics", None)
    if len(anchors) < 2:
        return result

    metadata = calibration_set.get("video_metadata") or {}
    source_fps = float(metadata.get("fps") or probe_video(video_path).fps or 25.0)
    if frame_stride is None:
        frame_stride = max(1, round(source_fps * 0.25))

    result_by_frame_time = {
        (entry["frame_index"], entry["frame_time_seconds"]): entry for entry in result["calibrations"]
    }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    new_entries: list[dict[str, Any]] = []
    propagation_failures: list[dict[str, Any]] = []
    propagation_diagnostics: list[dict[str, Any]] = []
    try:
        for anchor_a, anchor_b in zip(anchors, anchors[1:]):
            pair_failures: list[dict[str, Any]] = []
            propagated = _propagate_between_anchors(
                cv2,
                np,
                cap,
                anchor_a,
                anchor_b,
                source_fps=source_fps,
                frame_stride=frame_stride,
                fb_error_threshold_px=fb_error_threshold_px,
                min_tracked_points=min_tracked_points,
                rms_error_threshold_m=rms_error_threshold_m,
                failure_diagnostics=pair_failures,
                landmark_diagnostics=propagation_diagnostics,
                interframe_ransac_threshold_px=interframe_ransac_threshold_px,
                source_anchor_ransac_threshold_px=source_anchor_ransac_threshold_px,
                ransac_outlier_confirmation_frames=ransac_outlier_confirmation_frames,
                pitch_line_residual_threshold_px=pitch_line_residual_threshold_px,
                pitch_grid_residual_threshold_px=pitch_grid_residual_threshold_px,
                minimum_evidence_votes=minimum_evidence_votes,
                minimum_evidence_families=minimum_evidence_families,
                suspect_to_dormant_frames=suspect_to_dormant_frames,
                bidirectional_median_agreement_threshold_px=(
                    bidirectional_median_agreement_threshold_px
                ),
                bidirectional_p95_agreement_threshold_px=(
                    bidirectional_p95_agreement_threshold_px
                ),
                bidirectional_minimum_common_landmarks=(
                    bidirectional_minimum_common_landmarks
                ),
                dormant_prediction_agreement_threshold_px=(
                    dormant_prediction_agreement_threshold_px
                ),
                dormant_prediction_minimum_line_support=(
                    dormant_prediction_minimum_line_support
                ),
                recovery_template_patch_radius_px=recovery_template_patch_radius_px,
                recovery_template_search_radius_px=recovery_template_search_radius_px,
                recovery_template_minimum_correlation=(
                    recovery_template_minimum_correlation
                ),
                recovery_confirmation_frames=recovery_confirmation_frames,
                stable_confirmation_frames=stable_confirmation_frames,
            )
            propagation_failures.extend(pair_failures)
            if not propagated:
                continue
            entries = _tile_entries(
                propagated,
                float(anchor_a["frame_time_seconds"]),
                float(anchor_b["frame_time_seconds"]),
                failure_times=[failure["frame_time_seconds"] for failure in pair_failures],
            )
            new_entries.extend(entries)

            # Trim the two anchors' own windows to make room for the propagated
            # entries now covering the space between them -- their homography,
            # landmarks_used, and rms_reprojection_error are untouched.
            result_anchor_a = result_by_frame_time[(anchor_a["frame_index"], anchor_a["frame_time_seconds"])]
            result_anchor_b = result_by_frame_time[(anchor_b["frame_index"], anchor_b["frame_time_seconds"])]
            result_anchor_a["end_time_seconds"] = min(
                result_anchor_a["end_time_seconds"], entries[0]["start_time_seconds"]
            )
            result_anchor_b["start_time_seconds"] = max(
                result_anchor_b["start_time_seconds"], entries[-1]["end_time_seconds"]
            )

        if extend_beyond_anchors_seconds > 0:
            video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10**9
            for anchor, direction in ((anchors[-1], "forward"), (anchors[0], "backward")):
                extension_failures: list[dict[str, Any]] = []
                propagated = _propagate_open_ended(
                    cv2,
                    np,
                    cap,
                    anchor,
                    direction,
                    video_frame_count,
                    source_fps=source_fps,
                    frame_stride=frame_stride,
                    fb_error_threshold_px=fb_error_threshold_px,
                    min_tracked_points=min_tracked_points,
                    rms_error_threshold_m=rms_error_threshold_m,
                    max_seconds=extend_beyond_anchors_seconds,
                    redetect_search_radius_px=redetect_search_radius_px,
                    failure_diagnostics=extension_failures,
                    landmark_diagnostics=propagation_diagnostics,
                    interframe_ransac_threshold_px=interframe_ransac_threshold_px,
                    source_anchor_ransac_threshold_px=source_anchor_ransac_threshold_px,
                    ransac_outlier_confirmation_frames=ransac_outlier_confirmation_frames,
                    pitch_line_residual_threshold_px=pitch_line_residual_threshold_px,
                    pitch_grid_residual_threshold_px=pitch_grid_residual_threshold_px,
                    minimum_evidence_votes=minimum_evidence_votes,
                    minimum_evidence_families=minimum_evidence_families,
                    suspect_to_dormant_frames=suspect_to_dormant_frames,
                    dormant_prediction_agreement_threshold_px=(
                        dormant_prediction_agreement_threshold_px
                    ),
                    dormant_prediction_minimum_line_support=(
                        dormant_prediction_minimum_line_support
                    ),
                    recovery_template_patch_radius_px=recovery_template_patch_radius_px,
                    recovery_template_search_radius_px=recovery_template_search_radius_px,
                    recovery_template_minimum_correlation=(
                        recovery_template_minimum_correlation
                    ),
                    recovery_confirmation_frames=recovery_confirmation_frames,
                    stable_confirmation_frames=stable_confirmation_frames,
                )
                propagation_failures.extend(extension_failures)
                if not propagated:
                    continue
                anchor_time = float(anchor["frame_time_seconds"])
                outer_time = (
                    anchor_time + extend_beyond_anchors_seconds
                    if direction == "forward"
                    else anchor_time - extend_beyond_anchors_seconds
                )
                left, right = (anchor_time, outer_time) if direction == "forward" else (outer_time, anchor_time)
                entries = _tile_entries(
                    propagated,
                    left,
                    right,
                    failure_times=[failure["frame_time_seconds"] for failure in extension_failures],
                )
                new_entries.extend(entries)

                result_anchor = result_by_frame_time[(anchor["frame_index"], anchor["frame_time_seconds"])]
                if direction == "forward":
                    result_anchor["end_time_seconds"] = min(
                        result_anchor["end_time_seconds"], entries[0]["start_time_seconds"]
                    )
                else:
                    result_anchor["start_time_seconds"] = max(
                        result_anchor["start_time_seconds"], entries[-1]["end_time_seconds"]
                    )
    finally:
        cap.release()

    for entry in new_entries:
        append_calibration_entry(result, entry)
    if propagation_failures:
        result["propagation_failures"] = sorted(
            propagation_failures,
            key=lambda failure: (failure["frame_index"], failure["stop_reason"]),
        )
    if propagation_diagnostics:
        result["propagation_diagnostics"] = sorted(
            propagation_diagnostics,
            key=lambda diagnostic: diagnostic["frame_index"],
        )
    return result


def _propagate_between_anchors(
    cv2,
    np,
    cap,
    anchor_a: dict[str, Any],
    anchor_b: dict[str, Any],
    *,
    source_fps: float,
    frame_stride: int,
    fb_error_threshold_px: float,
    min_tracked_points: int,
    rms_error_threshold_m: float,
    failure_diagnostics: list[dict[str, Any]] | None = None,
    landmark_diagnostics: list[dict[str, Any]] | None = None,
    interframe_ransac_threshold_px: float,
    source_anchor_ransac_threshold_px: float,
    ransac_outlier_confirmation_frames: int,
    pitch_line_residual_threshold_px: float,
    pitch_grid_residual_threshold_px: float,
    minimum_evidence_votes: int,
    minimum_evidence_families: int,
    suspect_to_dormant_frames: int,
    bidirectional_median_agreement_threshold_px: float,
    bidirectional_p95_agreement_threshold_px: float,
    bidirectional_minimum_common_landmarks: int,
    dormant_prediction_agreement_threshold_px: float,
    dormant_prediction_minimum_line_support: int,
    recovery_template_patch_radius_px: int,
    recovery_template_search_radius_px: int,
    recovery_template_minimum_correlation: float,
    recovery_confirmation_frames: int,
    stable_confirmation_frames: int,
) -> list[_PropagatedFrame]:
    failures = failure_diagnostics if failure_diagnostics is not None else []
    diagnostics = landmark_diagnostics if landmark_diagnostics is not None else []
    common_kwargs = {
        "source_fps": source_fps,
        "frame_stride": frame_stride,
        "fb_error_threshold_px": fb_error_threshold_px,
        "min_tracked_points": min_tracked_points,
        "rms_error_threshold_m": rms_error_threshold_m,
        "interframe_ransac_threshold_px": interframe_ransac_threshold_px,
        "source_anchor_ransac_threshold_px": source_anchor_ransac_threshold_px,
        "ransac_outlier_confirmation_frames": ransac_outlier_confirmation_frames,
        "pitch_line_residual_threshold_px": pitch_line_residual_threshold_px,
        "pitch_grid_residual_threshold_px": pitch_grid_residual_threshold_px,
        "minimum_evidence_votes": minimum_evidence_votes,
        "minimum_evidence_families": minimum_evidence_families,
        "suspect_to_dormant_frames": suspect_to_dormant_frames,
        "dormant_prediction_agreement_threshold_px": (
            dormant_prediction_agreement_threshold_px
        ),
        "dormant_prediction_minimum_line_support": (
            dormant_prediction_minimum_line_support
        ),
        "recovery_template_patch_radius_px": recovery_template_patch_radius_px,
        "recovery_template_search_radius_px": recovery_template_search_radius_px,
        "recovery_template_minimum_correlation": recovery_template_minimum_correlation,
        "recovery_confirmation_frames": recovery_confirmation_frames,
        "stable_confirmation_frames": stable_confirmation_frames,
    }
    directional_frames: dict[str, list[_PropagatedFrame]] = {}
    directional_failures: dict[str, list[dict[str, Any]]] = {}
    directional_diagnostics: dict[str, list[dict[str, Any]]] = {}
    for direction, source_anchor, target_anchor in (
        ("forward", anchor_a, anchor_b),
        ("backward", anchor_b, anchor_a),
    ):
        direction_failures: list[dict[str, Any]] = []
        direction_diagnostics: list[dict[str, Any]] = []
        directional_frames[direction] = _propagate_between_anchors_direction(
            cv2,
            np,
            cap,
            source_anchor,
            target_anchor,
            direction,
            failure_diagnostics=direction_failures,
            landmark_diagnostics=direction_diagnostics,
            **common_kwargs,
        )
        directional_failures[direction] = direction_failures
        directional_diagnostics[direction] = direction_diagnostics

    frame_maps = {
        direction: {frame.frame_index: frame for frame in frames}
        for direction, frames in directional_frames.items()
    }
    diagnostic_maps = {
        direction: {item["frame_index"]: item for item in items}
        for direction, items in directional_diagnostics.items()
    }
    selection_frame_indexes = sorted(set(frame_maps["forward"]) | set(frame_maps["backward"]))
    selected_frames: list[_PropagatedFrame] = []
    selected_frame_indexes: set[int] = set()
    ambiguous_frame_indexes: set[int] = set()
    selections: dict[int, dict[str, Any]] = {}
    for frame_index in selection_frame_indexes:
        selected, selection = _select_bidirectional_frame(
            np,
            frame_maps["forward"].get(frame_index),
            frame_maps["backward"].get(frame_index),
            median_agreement_threshold_px=bidirectional_median_agreement_threshold_px,
            p95_agreement_threshold_px=bidirectional_p95_agreement_threshold_px,
            minimum_common_landmarks=bidirectional_minimum_common_landmarks,
        )
        selections[frame_index] = selection
        if selected is not None:
            selected_frames.append(selected)
            selected_frame_indexes.add(frame_index)
        elif selection["status"] == "ambiguous":
            ambiguous_frame_indexes.add(frame_index)

    diagnostic_frame_indexes = sorted(
        set(diagnostic_maps["forward"]) | set(diagnostic_maps["backward"])
    )
    for frame_index in diagnostic_frame_indexes:
        selection = selections.get(frame_index)
        if selection is None:
            available_directions = [
                direction
                for direction in ("forward", "backward")
                if frame_index in diagnostic_maps[direction]
            ]
            diagnostic_direction = min(
                available_directions,
                key=lambda direction: (
                    abs(
                        frame_index
                        - int(
                            diagnostic_maps[direction][frame_index][
                                "source_anchor_frame_index"
                            ]
                        )
                    ),
                    0 if direction == "forward" else 1,
                ),
            )
            selection = {
                "status": "not_evaluated_at_stride",
                "selected_direction": diagnostic_direction,
                "agreement": None,
                "directional_quality": {"forward": None, "backward": None},
            }
        selected_direction = selection.get("selected_direction")
        selected_diagnostic = (
            diagnostic_maps.get(selected_direction, {}).get(frame_index)
            if selected_direction is not None
            else None
        )
        if selected_diagnostic is not None:
            combined = copy.deepcopy(selected_diagnostic)
        else:
            combined = {
                "frame_index": frame_index,
                "frame_time_seconds": float(frame_index / source_fps),
                "source_frame_index": None,
                "source_anchor_frame_index": None,
                "direction": None,
                "landmarks": [],
                "accepted_landmark_count": 0,
            }
        combined["bidirectional_selection"] = copy.deepcopy(selection)
        combined["directional_diagnostics"] = {
            direction: copy.deepcopy(diagnostic_maps[direction].get(frame_index))
            for direction in ("forward", "backward")
        }
        diagnostics.append(combined)

    for direction, items in directional_failures.items():
        for failure in items:
            frame_index = int(failure["frame_index"])
            if frame_index in selected_frame_indexes or frame_index in ambiguous_frame_indexes:
                continue
            recorded = copy.deepcopy(failure)
            recorded["direction"] = direction
            failures.append(recorded)

    for frame_index in sorted(ambiguous_frame_indexes):
        selection = selections[frame_index]
        failure = _failure_diagnostic(
            anchor_a,
            frame_index=frame_index,
            source_fps=source_fps,
            source_frame_index=None,
            stop_reason=(
                "bidirectional_insufficient_overlap"
                if selection["agreement"]["status"] == "insufficient_overlap"
                else "bidirectional_disagreement"
            ),
            tracked_landmarks=0,
            terminal=False,
        )
        failure["direction"] = None
        failure["source_anchor_frame_index"] = None
        failure["source_anchor_time_seconds"] = None
        failure["tracked_landmarks"] = None
        failure["bidirectional_selection"] = copy.deepcopy(selection)
        failures.append(failure)

    return selected_frames


def _propagate_between_anchors_direction(
    cv2,
    np,
    cap,
    source_anchor: dict[str, Any],
    target_anchor: dict[str, Any],
    direction: str,
    *,
    source_fps: float,
    frame_stride: int,
    fb_error_threshold_px: float,
    min_tracked_points: int,
    rms_error_threshold_m: float,
    failure_diagnostics: list[dict[str, Any]] | None = None,
    landmark_diagnostics: list[dict[str, Any]] | None = None,
    interframe_ransac_threshold_px: float,
    source_anchor_ransac_threshold_px: float,
    ransac_outlier_confirmation_frames: int,
    pitch_line_residual_threshold_px: float,
    pitch_grid_residual_threshold_px: float,
    minimum_evidence_votes: int,
    minimum_evidence_families: int,
    suspect_to_dormant_frames: int,
    dormant_prediction_agreement_threshold_px: float,
    dormant_prediction_minimum_line_support: int,
    recovery_template_patch_radius_px: int,
    recovery_template_search_radius_px: int,
    recovery_template_minimum_correlation: float,
    recovery_confirmation_frames: int,
    stable_confirmation_frames: int,
) -> list[_PropagatedFrame]:
    if direction not in {"forward", "backward"}:
        raise ValueError("direction must be 'forward' or 'backward'")
    failures = failure_diagnostics if failure_diagnostics is not None else []
    diagnostics = landmark_diagnostics if landmark_diagnostics is not None else []
    landmarks, pixels = _landmarks_from_entry(source_anchor)
    if len(landmarks) < min_tracked_points:
        failures.append(
            _failure_diagnostic(
                source_anchor,
                frame_index=int(source_anchor["frame_index"]),
                source_fps=source_fps,
                source_frame_index=int(source_anchor["frame_index"]),
                stop_reason="minimum_tracked_landmarks",
                tracked_landmarks=len(landmarks),
                terminal=True,
            )
        )
        return []

    start_frame = int(source_anchor["frame_index"])
    end_frame = int(target_anchor["frame_index"])
    step = 1 if direction == "forward" else -1
    if (direction == "forward" and end_frame <= start_frame) or (
        direction == "backward" and end_frame >= start_frame
    ):
        return []

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ok, prev_frame = cap.read()
    if not ok:
        failures.append(
            _failure_diagnostic(
                source_anchor,
                frame_index=start_frame,
                source_fps=source_fps,
                source_frame_index=None,
                stop_reason="video_read_failed",
                tracked_landmarks=len(landmarks),
                terminal=True,
            )
        )
        return []
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    reference_patches = _anchor_reference_patches(
        prev_gray,
        landmarks,
        pixels,
        radius=recovery_template_patch_radius_px,
    )

    points = np.array(pixels, dtype=np.float32).reshape(-1, 1, 2)
    tracked_landmarks = list(landmarks)
    landmark_states = _new_landmark_states(
        tracked_landmarks,
        frame_index=start_frame,
        pixels=points,
    )
    source_anchor_points = points.copy()

    emitted: list[_PropagatedFrame] = []
    frame_index = start_frame
    for next_frame_index, gray in _iter_grayscale_frames_between(
        cv2,
        cap,
        start_frame,
        end_frame,
        direction,
    ):
        if gray is None:
            failures.append(
                _failure_diagnostic(
                    source_anchor,
                    frame_index=next_frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index,
                    stop_reason="video_read_failed",
                    tracked_landmarks=len(tracked_landmarks),
                    terminal=True,
                )
            )
            break
        frame_index = next_frame_index

        next_points, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, points, None, **_LK_PARAMS)
        back_points, back_status, _err2 = cv2.calcOpticalFlowPyrLK(gray, prev_gray, next_points, None, **_LK_PARAMS)

        candidate_diagnostics, frame_summary = calculate_klt_candidate_diagnostics(
            cv2,
            np,
            tracked_landmarks,
            points,
            next_points,
            status,
            back_points,
            back_status,
            fb_error_threshold_px=fb_error_threshold_px,
            source_anchor_points=source_anchor_points,
            ransac_threshold_px=interframe_ransac_threshold_px,
            source_anchor_ransac_threshold_px=source_anchor_ransac_threshold_px,
            pitch_line_ransac_threshold_px=pitch_line_residual_threshold_px,
            pitch_grid_ransac_threshold_px=pitch_grid_residual_threshold_px,
            trusted_landmark_names={
                name
                for name, state in landmark_states.items()
                if state["track_status"] in _TRUSTED_LANDMARK_STATES
                and state["eligible_for_models"]
            },
        )
        _apply_evidence_state_transitions(
            candidate_diagnostics,
            frame_summary,
            landmark_states,
            frame_index=frame_index,
            outlier_confirmation_frames=ransac_outlier_confirmation_frames,
            pitch_line_residual_threshold_px=pitch_line_residual_threshold_px,
            pitch_grid_residual_threshold_px=pitch_grid_residual_threshold_px,
            minimum_evidence_votes=minimum_evidence_votes,
            minimum_evidence_families=minimum_evidence_families,
            suspect_to_dormant_frames=suspect_to_dormant_frames,
            frame_step=step,
        )
        _append_unobserved_landmark_diagnostics(
            candidate_diagnostics,
            landmark_states,
            frame_index=frame_index,
        )
        frame_diagnostic = {
            "frame_index": frame_index,
            "frame_time_seconds": float(frame_index / source_fps),
            "source_frame_index": frame_index - step,
            "source_anchor_frame_index": int(source_anchor["frame_index"]),
            "direction": direction,
            "landmarks": candidate_diagnostics,
            "recovery_candidates": [],
            **frame_summary,
        }
        diagnostics.append(frame_diagnostic)

        keep = []
        for i in range(len(points)):
            found = bool(status[i][0]) and bool(back_status[i][0])
            if found:
                fb_dist = float(np.linalg.norm(points[i][0] - back_points[i][0]))
                found = fb_dist <= fb_error_threshold_px
            keep.append(found)

        if not all(keep):
            kept_indices = [i for i, ok_i in enumerate(keep) if ok_i]
            if len(kept_indices) < min_tracked_points:
                failures.append(
                    _failure_diagnostic(
                        source_anchor,
                        frame_index=frame_index,
                        source_fps=source_fps,
                        source_frame_index=frame_index - step,
                        stop_reason="minimum_tracked_landmarks",
                        tracked_landmarks=len(kept_indices),
                        terminal=True,
                    )
                )
                break
            tracked_landmarks = [tracked_landmarks[i] for i in kept_indices]
            next_points = next_points[kept_indices]
            source_anchor_points = source_anchor_points[kept_indices]

        points = next_points
        prev_gray = gray

        trusted_state_indices = [
            index
            for index, landmark in enumerate(tracked_landmarks)
            if landmark_states[landmark.name]["track_status"] in _TRUSTED_LANDMARK_STATES
        ]
        if len(trusted_state_indices) < min_tracked_points:
            failures.append(
                _failure_diagnostic(
                    source_anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="minimum_trusted_landmarks",
                    tracked_landmarks=len(trusted_state_indices),
                    terminal=True,
                )
            )
            break

        accepted_names = {
            diagnostic["name"]
            for diagnostic in candidate_diagnostics
            if diagnostic.get("used_to_fit_homography") is True
        }
        trusted_indices = [
            index
            for index, landmark in enumerate(tracked_landmarks)
            if landmark.name in accepted_names
        ]
        if len(trusted_indices) < min_tracked_points:
            failures.append(
                _failure_diagnostic(
                    source_anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="minimum_accepted_landmarks",
                    tracked_landmarks=len(trusted_indices),
                    terminal=False,
                )
            )
            continue

        if abs(frame_index - start_frame) % frame_stride != 0:
            continue

        trusted_points = points[trusted_indices]
        trusted_landmarks = [tracked_landmarks[index] for index in trusted_indices]
        if not _landmarks_span_pitch_axes(trusted_landmarks):
            failures.append(
                _failure_diagnostic(
                    source_anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="insufficient_pitch_axis_spread",
                    tracked_landmarks=len(trusted_landmarks),
                    terminal=False,
                )
            )
            continue
        pixel_points = [(float(p[0][0]), float(p[0][1])) for p in trusted_points]
        pitch_points = [(landmark.pitch_x, landmark.pitch_y) for landmark in trusted_landmarks]
        try:
            _pix2pitch, _pitch2pix, rms = compute_homographies(pixel_points, pitch_points)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            failures.append(
                _failure_diagnostic(
                    source_anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="homography_fit_failed",
                    tracked_landmarks=len(trusted_landmarks),
                    terminal=False,
                )
            )
            continue
        if rms is None or not math.isfinite(rms) or rms > rms_error_threshold_m:
            failures.append(
                _failure_diagnostic(
                    source_anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="rms_threshold_exceeded",
                    tracked_landmarks=len(trusted_landmarks),
                    terminal=False,
                    internal_fit_rms_metres=rms,
                    rms_error_threshold_metres=rms_error_threshold_m,
                )
            )
            continue

        recovery_proposals = _record_dormant_predictions(
            cv2,
            np,
            gray,
            landmarks,
            landmark_states,
            reference_patches,
            candidate_diagnostics,
            frame_summary,
            frame_diagnostic,
            {
                landmark.name: pixel
                for landmark, pixel in zip(trusted_landmarks, pixel_points)
            },
            _pitch2pix,
            frame_index=frame_index,
            frame_size=(gray.shape[1], gray.shape[0]),
            line_ransac_threshold_px=pitch_line_residual_threshold_px,
            agreement_threshold_px=dormant_prediction_agreement_threshold_px,
            minimum_line_support=dormant_prediction_minimum_line_support,
            template_search_radius_px=recovery_template_search_radius_px,
            template_minimum_correlation=recovery_template_minimum_correlation,
            recovery_confirmation_frames=recovery_confirmation_frames,
            stable_confirmation_frames=stable_confirmation_frames,
            frame_step=step,
        )
        tracked_landmarks, points, source_anchor_points = _reseed_newly_stable_landmarks(
            np,
            recovery_proposals,
            landmarks,
            pixels,
            tracked_landmarks,
            points,
            source_anchor_points,
        )

        quality = _directional_frame_quality(
            np,
            trusted_landmarks,
            candidate_diagnostics,
            frame_summary,
            internal_rms_metres=rms,
            source_delta_frames=frame_index - start_frame,
        )
        emitted.append(
            _PropagatedFrame(
                frame_index=frame_index,
                frame_time_seconds=frame_index / source_fps,
                pixel_points=pixel_points,
                landmarks=list(trusted_landmarks),
                direction=direction,
                source_anchor_frame_index=start_frame,
                quality=quality,
                pitch_to_pixel=_pitch2pix,
                landmark_provenance={
                    landmark.name: {
                        "track_status": landmark_states[landmark.name]["track_status"],
                        "observation_provenance": landmark_states[landmark.name][
                            "observation_provenance"
                        ],
                    }
                    for landmark in trusted_landmarks
                },
            )
        )

    if direction == "backward":
        emitted.reverse()
    return emitted


def _propagate_open_ended(
    cv2,
    np,
    cap,
    anchor: dict[str, Any],
    direction: str,
    video_frame_count: int,
    *,
    source_fps: float,
    frame_stride: int,
    fb_error_threshold_px: float,
    min_tracked_points: int,
    rms_error_threshold_m: float,
    max_seconds: float,
    redetect_search_radius_px: float,
    failure_diagnostics: list[dict[str, Any]] | None = None,
    landmark_diagnostics: list[dict[str, Any]] | None = None,
    interframe_ransac_threshold_px: float,
    source_anchor_ransac_threshold_px: float,
    ransac_outlier_confirmation_frames: int,
    pitch_line_residual_threshold_px: float,
    pitch_grid_residual_threshold_px: float,
    minimum_evidence_votes: int,
    minimum_evidence_families: int,
    suspect_to_dormant_frames: int,
    dormant_prediction_agreement_threshold_px: float,
    dormant_prediction_minimum_line_support: int,
    recovery_template_patch_radius_px: int,
    recovery_template_search_radius_px: int,
    recovery_template_minimum_correlation: float,
    recovery_confirmation_frames: int,
    stable_confirmation_frames: int,
) -> list[_PropagatedFrame]:
    """Extend tracking past `anchor` in `direction` ("forward" or "backward") with no
    upcoming human anchor to resync to. When a point's KLT track is lost, attempts
    `redetect_landmark_pixel` before dropping it, since there is nothing else to fall
    back on out here. Capped at `max_seconds` past the anchor regardless of how well
    tracking is holding up, so this can't silently run into unrelated footage.
    """

    failures = failure_diagnostics if failure_diagnostics is not None else []
    diagnostics = landmark_diagnostics if landmark_diagnostics is not None else []
    landmarks, pixels = _landmarks_from_entry(anchor)
    if len(landmarks) < min_tracked_points:
        failures.append(
            _failure_diagnostic(
                anchor,
                frame_index=int(anchor["frame_index"]),
                source_fps=source_fps,
                source_frame_index=int(anchor["frame_index"]),
                stop_reason="minimum_tracked_landmarks",
                tracked_landmarks=len(landmarks),
                terminal=True,
            )
        )
        return []

    landmark_lines = {
        record["name"]: (record.get("x_line"), record.get("y_line")) for record in anchor.get("landmarks_used", [])
    }

    start_frame = int(anchor["frame_index"])
    step = 1 if direction == "forward" else -1
    max_frames = int(round(max_seconds * source_fps))
    if direction == "forward":
        end_frame = min(video_frame_count - 1, start_frame + max_frames)
        if end_frame <= start_frame:
            return []
    else:
        end_frame = max(0, start_frame - max_frames)
        if end_frame >= start_frame:
            return []

    def read_frame_at(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        return frame if ok else None

    prev_frame = read_frame_at(start_frame)
    if prev_frame is None:
        failures.append(
            _failure_diagnostic(
                anchor,
                frame_index=start_frame,
                source_fps=source_fps,
                source_frame_index=None,
                stop_reason="video_read_failed",
                tracked_landmarks=len(landmarks),
                terminal=True,
            )
        )
        return []
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    points = np.array(pixels, dtype=np.float32).reshape(-1, 1, 2)
    tracked_landmarks = list(landmarks)
    landmark_states = _new_landmark_states(
        tracked_landmarks,
        frame_index=start_frame,
        pixels=points,
    )
    source_anchor_points = points.copy()
    pitch_to_pixel = anchor["homography"]["pitch_to_pixel"]
    reference_patches = _anchor_reference_patches(
        prev_gray,
        landmarks,
        pixels,
        radius=recovery_template_patch_radius_px,
    )

    emitted: list[_PropagatedFrame] = []
    frame_index = start_frame
    while frame_index != end_frame:
        frame_index += step
        frame = read_frame_at(frame_index)
        if frame is None:
            failures.append(
                _failure_diagnostic(
                    anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="video_read_failed",
                    tracked_landmarks=len(tracked_landmarks),
                    terminal=True,
                )
            )
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        next_points, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, points, None, **_LK_PARAMS)
        back_points, back_status, _err2 = cv2.calcOpticalFlowPyrLK(gray, prev_gray, next_points, None, **_LK_PARAMS)

        candidate_diagnostics, frame_summary = calculate_klt_candidate_diagnostics(
            cv2,
            np,
            tracked_landmarks,
            points,
            next_points,
            status,
            back_points,
            back_status,
            fb_error_threshold_px=fb_error_threshold_px,
            source_anchor_points=source_anchor_points,
            ransac_threshold_px=interframe_ransac_threshold_px,
            source_anchor_ransac_threshold_px=source_anchor_ransac_threshold_px,
            pitch_line_ransac_threshold_px=pitch_line_residual_threshold_px,
            pitch_grid_ransac_threshold_px=pitch_grid_residual_threshold_px,
            trusted_landmark_names={
                name
                for name, state in landmark_states.items()
                if state["track_status"] in _TRUSTED_LANDMARK_STATES
                and state["eligible_for_models"]
            },
        )
        _apply_evidence_state_transitions(
            candidate_diagnostics,
            frame_summary,
            landmark_states,
            frame_index=frame_index,
            outlier_confirmation_frames=ransac_outlier_confirmation_frames,
            pitch_line_residual_threshold_px=pitch_line_residual_threshold_px,
            pitch_grid_residual_threshold_px=pitch_grid_residual_threshold_px,
            minimum_evidence_votes=minimum_evidence_votes,
            minimum_evidence_families=minimum_evidence_families,
            suspect_to_dormant_frames=suspect_to_dormant_frames,
            frame_step=step,
        )
        _append_unobserved_landmark_diagnostics(
            candidate_diagnostics,
            landmark_states,
            frame_index=frame_index,
        )
        frame_diagnostic = {
            "frame_index": frame_index,
            "frame_time_seconds": float(frame_index / source_fps),
            "source_frame_index": frame_index - step,
            "source_anchor_frame_index": int(anchor["frame_index"]),
            "direction": direction,
            "landmarks": candidate_diagnostics,
            "recovery_candidates": [],
            **frame_summary,
        }
        diagnostics.append(frame_diagnostic)

        new_points = []
        new_landmarks = []
        new_source_anchor_points = []
        for i in range(len(points)):
            found = bool(status[i][0]) and bool(back_status[i][0])
            if found:
                fb_dist = float(np.linalg.norm(points[i][0] - back_points[i][0]))
                found = fb_dist <= fb_error_threshold_px
            if found:
                new_points.append(next_points[i][0])
                new_landmarks.append(tracked_landmarks[i])
                new_source_anchor_points.append(source_anchor_points[i][0])
                continue

            landmark = tracked_landmarks[i]
            x_line, y_line = landmark_lines.get(landmark.name, (None, None))
            redetected = None
            if x_line and y_line:
                predicted = _predict_pixel(pitch_to_pixel, (landmark.pitch_x, landmark.pitch_y))
                redetected = redetect_landmark_pixel(
                    cv2,
                    np,
                    frame,
                    predicted,
                    x_line,
                    y_line,
                    pitch_to_pixel,
                    search_radius=redetect_search_radius_px,
                )
            if redetected is not None:
                new_points.append(np.array(redetected, dtype=np.float32))
                new_landmarks.append(landmark)
                new_source_anchor_points.append(source_anchor_points[i][0])

        if len(new_points) < min_tracked_points:
            failures.append(
                _failure_diagnostic(
                    anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="minimum_tracked_landmarks",
                    tracked_landmarks=len(new_points),
                    terminal=True,
                )
            )
            break

        points = np.array(new_points, dtype=np.float32).reshape(-1, 1, 2)
        source_anchor_points = np.array(new_source_anchor_points, dtype=np.float32).reshape(-1, 1, 2)
        tracked_landmarks = new_landmarks
        prev_gray = gray

        trusted_state_indices = [
            index
            for index, landmark in enumerate(tracked_landmarks)
            if landmark_states[landmark.name]["track_status"] in _TRUSTED_LANDMARK_STATES
        ]
        if len(trusted_state_indices) < min_tracked_points:
            failures.append(
                _failure_diagnostic(
                    anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="minimum_trusted_landmarks",
                    tracked_landmarks=len(trusted_state_indices),
                    terminal=True,
                )
            )
            break

        accepted_names = {
            diagnostic["name"]
            for diagnostic in candidate_diagnostics
            if diagnostic.get("used_to_fit_homography") is True
        }
        trusted_indices = [
            index
            for index, landmark in enumerate(tracked_landmarks)
            if landmark.name in accepted_names
        ]
        if len(trusted_indices) < min_tracked_points:
            failures.append(
                _failure_diagnostic(
                    anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="minimum_accepted_landmarks",
                    tracked_landmarks=len(trusted_indices),
                    terminal=False,
                )
            )
            continue

        if abs(frame_index - start_frame) % frame_stride != 0:
            continue

        trusted_points = points[trusted_indices]
        trusted_landmarks = [tracked_landmarks[index] for index in trusted_indices]
        if not _landmarks_span_pitch_axes(trusted_landmarks):
            failures.append(
                _failure_diagnostic(
                    anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="insufficient_pitch_axis_spread",
                    tracked_landmarks=len(trusted_landmarks),
                    terminal=False,
                )
            )
            continue
        pixel_points = [(float(p[0][0]), float(p[0][1])) for p in trusted_points]
        pitch_points = [(landmark.pitch_x, landmark.pitch_y) for landmark in trusted_landmarks]
        try:
            _pixel_to_pitch, pitch_to_pixel_new, rms = compute_homographies(pixel_points, pitch_points)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            failures.append(
                _failure_diagnostic(
                    anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="homography_fit_failed",
                    tracked_landmarks=len(trusted_landmarks),
                    terminal=False,
                )
            )
            continue
        if rms is None or not math.isfinite(rms) or rms > rms_error_threshold_m:
            failures.append(
                _failure_diagnostic(
                    anchor,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    source_frame_index=frame_index - step,
                    stop_reason="rms_threshold_exceeded",
                    tracked_landmarks=len(trusted_landmarks),
                    terminal=False,
                    internal_fit_rms_metres=rms,
                    rms_error_threshold_metres=rms_error_threshold_m,
                )
            )
            continue
        recovery_proposals = _record_dormant_predictions(
            cv2,
            np,
            gray,
            landmarks,
            landmark_states,
            reference_patches,
            candidate_diagnostics,
            frame_summary,
            frame_diagnostic,
            {
                landmark.name: pixel
                for landmark, pixel in zip(trusted_landmarks, pixel_points)
            },
            pitch_to_pixel_new,
            frame_index=frame_index,
            frame_size=(gray.shape[1], gray.shape[0]),
            line_ransac_threshold_px=pitch_line_residual_threshold_px,
            agreement_threshold_px=dormant_prediction_agreement_threshold_px,
            minimum_line_support=dormant_prediction_minimum_line_support,
            template_search_radius_px=recovery_template_search_radius_px,
            template_minimum_correlation=recovery_template_minimum_correlation,
            recovery_confirmation_frames=recovery_confirmation_frames,
            stable_confirmation_frames=stable_confirmation_frames,
            frame_step=step,
        )
        tracked_landmarks, points, source_anchor_points = _reseed_newly_stable_landmarks(
            np,
            recovery_proposals,
            landmarks,
            pixels,
            tracked_landmarks,
            points,
            source_anchor_points,
        )
        pitch_to_pixel = pitch_to_pixel_new  # keep re-detection predictions current

        emitted.append(
            _PropagatedFrame(
                frame_index=frame_index,
                frame_time_seconds=frame_index / source_fps,
                pixel_points=pixel_points,
                landmarks=list(trusted_landmarks),
                direction=direction,
                source_anchor_frame_index=start_frame,
                landmark_provenance={
                    landmark.name: {
                        "track_status": landmark_states[landmark.name]["track_status"],
                        "observation_provenance": landmark_states[landmark.name][
                            "observation_provenance"
                        ],
                    }
                    for landmark in trusted_landmarks
                },
            )
        )

    if direction == "backward":
        emitted.reverse()
    return emitted


def _predict_pixel(pitch_to_pixel, pitch_point: tuple[float, float]) -> tuple[float, float]:
    projected = apply_homography([pitch_point], pitch_to_pixel)[0]
    return (float(projected[0]), float(projected[1]))


def _expected_line_direction_px(np, pitch_to_pixel, line_name: str):
    """Unit direction a named pitch line should run in *pixel* space, derived by
    projecting its two real-world endpoints through the current best-known
    homography -- not assumed from any fixed on-screen orientation, since the
    camera may have panned/zoomed since the homography was last computed."""

    line = LINE_CATALOG.get(line_name)
    if line is None:
        return None
    p0, p1 = line.segment()
    px0, px1 = apply_homography([p0, p1], pitch_to_pixel)
    direction = np.array(px1, dtype=float) - np.array(px0, dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return None
    return direction / norm


def _line_angle_deg(np, direction) -> float:
    return float(np.degrees(np.arctan2(direction[1], direction[0])) % 180.0)


def _hough_segment_angle_deg(np, segment) -> float:
    x1, y1, x2, y2 = segment
    return float(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180.0)


def _segment_length(segment) -> float:
    x1, y1, x2, y2 = segment
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


def _line_intersection(seg_a, seg_b):
    """Intersection of the two *infinite* lines through segments a and b (real pitch
    lines extend well beyond whatever short segment Hough happened to detect), or
    None if they're (near-)parallel."""

    x1, y1, x2, y2 = seg_a
    x3, y3, x4, y4 = seg_b
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (px, py)


def redetect_landmark_pixel(
    cv2,
    np,
    frame,
    predicted_pixel: tuple[float, float],
    x_line_name: str,
    y_line_name: str,
    pitch_to_pixel,
    search_radius: float = 30.0,
    angle_tolerance_deg: float = 25.0,
):
    """Relocate one lost landmark near its predicted position by detecting the two
    pitch lines that should cross there and intersecting them.

    Only used when propagation has run past the last human anchor (or before the
    first) with no upcoming click to fall back on -- see module docstring. This is
    deliberately conservative, not general-purpose pitch-line recognition: it
    searches a small region around the prediction (not the whole frame), requires
    the two detected segments to roughly match the *expected* on-screen angle for
    each named line (derived from the current homography, not assumed), and rejects
    any intersection too far from the prediction. Returns the re-detected pixel
    position, or None if no confident match was found.
    """

    height, width = frame.shape[:2]
    cx, cy = predicted_pixel
    x0 = int(max(0, cx - search_radius))
    x1 = int(min(width, cx + search_radius))
    y0 = int(max(0, cy - search_radius))
    y1 = int(min(height, cy + search_radius))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    roi = frame[y0:y1, x0:x1]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_pitch = (hue >= 35) & (hue <= 90) & (saturation >= 45) & (value >= 35)
    # Pitch-line paint: bright and close to white (low saturation), same style as
    # the grass exclusion already used for jersey-color sampling in teams.py.
    line_mask = (~green_pitch) & (value >= 150) & (saturation <= 60)
    mask = line_mask.astype(np.uint8) * 255

    segments = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=15, minLineLength=8, maxLineGap=4)
    if segments is None:
        return None
    # cv2.HoughLinesP's output array shape has varied across OpenCV versions
    # ((N,4) vs (N,1,4)) -- reshape defensively rather than assuming one.
    segments = [tuple(int(v) for v in seg) for seg in np.asarray(segments).reshape(-1, 4)]

    x_dir = _expected_line_direction_px(np, pitch_to_pixel, x_line_name)
    y_dir = _expected_line_direction_px(np, pitch_to_pixel, y_line_name)
    if x_dir is None or y_dir is None:
        return None
    x_angle = _line_angle_deg(np, x_dir)
    y_angle = _line_angle_deg(np, y_dir)

    def best_match(target_angle):
        candidates = []
        for seg in segments:
            seg_angle = _hough_segment_angle_deg(np, seg)
            diff = min(abs(seg_angle - target_angle), 180.0 - abs(seg_angle - target_angle))
            if diff <= angle_tolerance_deg:
                candidates.append((_segment_length(seg), seg))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    x_segment = best_match(x_angle)
    y_segment = best_match(y_angle)
    if x_segment is None or y_segment is None:
        return None

    intersection = _line_intersection(x_segment, y_segment)
    if intersection is None:
        return None

    full_px, full_py = intersection[0] + x0, intersection[1] + y0
    distance = ((full_px - cx) ** 2 + (full_py - cy) ** 2) ** 0.5
    if distance > search_radius * 1.5:
        return None
    return (full_px, full_py)


def _failure_diagnostic(
    anchor: dict[str, Any],
    *,
    frame_index: int,
    source_fps: float,
    source_frame_index: int | None,
    stop_reason: str,
    tracked_landmarks: int,
    terminal: bool,
    internal_fit_rms_metres: float | None = None,
    rms_error_threshold_metres: float | None = None,
) -> dict[str, Any]:
    return {
        "frame_index": int(frame_index),
        "frame_time_seconds": float(frame_index / source_fps),
        "source_frame_index": int(source_frame_index) if source_frame_index is not None else None,
        "source_frame_time_seconds": (
            float(source_frame_index / source_fps) if source_frame_index is not None else None
        ),
        "source_anchor_frame_index": int(anchor["frame_index"]),
        "source_anchor_time_seconds": float(anchor["frame_time_seconds"]),
        "stop_reason": stop_reason,
        "tracked_landmarks": int(tracked_landmarks),
        "terminal": bool(terminal),
        "internal_fit_rms_metres": (
            float(internal_fit_rms_metres)
            if internal_fit_rms_metres is not None and math.isfinite(internal_fit_rms_metres)
            else None
        ),
        "rms_error_threshold_metres": (
            float(rms_error_threshold_metres)
            if rms_error_threshold_metres is not None
            else None
        ),
    }


def _tile_entries(
    frames: list[_PropagatedFrame],
    left_boundary_seconds: float,
    right_boundary_seconds: float,
    *,
    failure_times: list[float] | tuple[float, ...] = (),
) -> list[dict[str, Any]]:
    """Build calibration entries for `frames` (sorted by time), tiling the interval
    [left_boundary_seconds, right_boundary_seconds] at midpoints between consecutive
    frame times. Used both for propagation between two known anchors (both
    boundaries are real anchor instants) and for open-ended propagation past the
    first/last anchor (one boundary is an anchor instant, the other is wherever
    propagation was capped or stopped)."""

    if not frames:
        return []

    boundary_times = [left_boundary_seconds, *(frame.frame_time_seconds for frame in frames), right_boundary_seconds]
    sorted_failure_times = sorted(float(value) for value in failure_times)
    entries: list[dict[str, Any]] = []
    for i, frame in enumerate(frames):
        previous_good = boundary_times[i]
        current = boundary_times[i + 1]
        next_good = boundary_times[i + 2]
        previous_failures = [value for value in sorted_failure_times if previous_good < value < current]
        next_failures = [value for value in sorted_failure_times if current < value < next_good]
        previous_reference = previous_failures[-1] if previous_failures else previous_good
        next_reference = next_failures[0] if next_failures else next_good
        start = (previous_reference + current) / 2.0
        end = (current + next_reference) / 2.0
        entry = build_calibration_entry(
            frame.pixel_points,
            frame.landmarks,
            frame_index=frame.frame_index,
            frame_time_seconds=frame.frame_time_seconds,
            start_time_seconds=start,
            end_time_seconds=end,
        )
        for record in entry["landmarks_used"]:
            provenance = frame.landmark_provenance.get(record["name"])
            if provenance:
                record.update(copy.deepcopy(provenance))
        entries.append(entry)
    return entries
