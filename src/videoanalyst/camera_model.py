"""Versioned calibration contract and raw-pixel/ground-plane projections.

World axes: pitch x A->B, pitch y touch A->B, explicit z direction, metres.
Camera axes: right, down, forward. Angles are radians; pan is measured from +x
toward +y, tilt is positive downward. Roll rotates camera right/down axes.
The derived homography operates on UNDISTORTED native pixels, never raw pixels.
"""
from __future__ import annotations

import copy
import cv2
import numpy as np


def rotation(pan, tilt, roll=0., z_direction="up"):
    cp, sp, ct, st, cr, sr = np.cos(pan), np.sin(pan), np.cos(tilt), np.sin(tilt), np.cos(roll), np.sin(roll)
    if z_direction not in ("up", "down"):
        raise ValueError("world_z_direction must be up or down")
    base = (np.array([[sp, -cp, 0], [-st*cp, -st*sp, -ct], [ct*cp, ct*sp, -st]])
            if z_direction == "up" else
            np.array([[-sp, cp, 0], [-st*cp, -st*sp, ct], [ct*cp, ct*sp, st]]))
    return np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ base


def _points(points):
    value = np.asarray(points, dtype=float)
    if value.size == 0:
        return np.empty((0, 2))
    if value.ndim != 2 or value.shape[1] != 2 or not np.isfinite(value).all():
        raise ValueError("Expected finite Nx2 coordinates")
    return value


def _matrix(value):
    h = np.asarray(value, dtype=float)
    if h.shape != (3, 3) or not np.isfinite(h).all() or not np.any(h):
        raise ValueError("Invalid or singular homography")
    h = h / np.max(np.abs(h))  # Homography scale is arbitrary, including legacy inputs.
    if np.linalg.matrix_rank(h) < 3:
        raise ValueError("Invalid or singular homography")
    return h


def _project_h(points, matrix):
    p = _points(points)
    if not len(p):
        return p
    h = _matrix(matrix)
    q = np.column_stack((p, np.ones(len(p)))) @ h.T
    if np.any(np.abs(q[:, 2]) <= 1e-10 * np.maximum(1., np.linalg.norm(q, axis=1))):
        raise ValueError("Projection at the projective horizon")
    result = q[:, :2] / q[:, 2:]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite projection")
    return result


def _physical(model):
    if model.get("schema_version") != 1:
        raise ValueError("Unsupported camera contract version")
    if model.get("mode") == "free_camera":
        raise ValueError("free_camera is reserved, not implemented")
    if model.get("mode") != "fixed_position":
        raise ValueError("Expected fixed_position model")
    if model.get("status") not in ("estimated", "accepted"):
        raise ValueError("Calibration is unavailable or rejected")
    w, h = model["image_size"]
    c = np.asarray(model["camera_position_m"], dtype=float)
    pan, tilt, roll, focal = (model[k] for k in ("pan_rad", "tilt_rad", "roll_rad", "focal_length_px"))
    lens = model["lens"]
    if lens.get("model") != "radial_k1" or lens.get("zoom_dependence") != "constant_assumption_v1":
        raise ValueError("Unsupported lens parameterization")
    cx, cy = lens["principal_point_px"]
    k1 = lens["k1"]
    values = np.asarray([w, h, pan, tilt, roll, focal, cx, cy, k1], dtype=float)
    if not np.isfinite(values).all() or c.shape != (3,) or not np.isfinite(c).all():
        raise ValueError("Nonfinite camera parameters")
    direction = model["world_z_direction"]
    height = c[2] if direction == "up" else -c[2]
    if w <= 0 or h <= 0 or focal <= 0 or height <= 0 or not 0 <= cx < w or not 0 <= cy < h:
        raise ValueError("Invalid camera dimensions, focal length, centre or principal point")
    if not 0 < tilt < np.pi/2:
        raise ValueError("v1 requires a downward-looking camera")
    K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.]])
    R = rotation(pan, tilt, roll, direction)
    H = K @ np.column_stack((R[:, 0], R[:, 1], -R @ c))
    _matrix(H)
    return K, R, c, float(k1), H


def camera_frame(session, *, frame_index, timestamp_seconds, pan_rad, tilt_rad, focal_length_px, provenance):
    if session.get("schema_version") != 1 or session.get("mode") != "fixed_position" or session.get("status") not in ("estimated", "accepted"):
        raise ValueError("A usable fixed-position session is required")
    if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0 or not np.isfinite(timestamp_seconds) or timestamp_seconds < 0:
        raise ValueError("Invalid frame identity")
    model = {k: copy.deepcopy(session[k]) for k in
             ("session_id", "video_id", "pitch_model_id", "image_size", "world_z_direction", "camera_position_m", "roll_rad", "lens")}
    model.update(schema_version=1, mode="fixed_position", status="estimated", frame_index=frame_index,
                 timestamp_seconds=float(timestamp_seconds), pan_rad=float(pan_rad), tilt_rad=float(tilt_rad),
                 focal_length_px=float(focal_length_px), provenance=copy.deepcopy(provenance))
    K, _, _, _, H = _physical(model)
    H = H / np.linalg.norm(H)
    model["intrinsics"] = K.tolist()
    model["derived_homography"] = {"image_space": "undistorted_native_pixels",
        "pitch_to_image": H.tolist(), "image_to_pitch": np.linalg.inv(H).tolist()}
    return model


def legacy_homography(matrix, *, frame_index, timestamp_seconds, image_size, provenance=None):
    """Explicit legacy adapter: no fabricated camera pose or distortion estimates."""
    h = _matrix(matrix)
    return {"schema_version": 1, "mode": "legacy_homography", "status": "estimated",
            "frame_index": frame_index, "timestamp_seconds": timestamp_seconds, "image_size": list(image_size),
            "image_space": "raw_native_pixels_legacy_approximation", "pitch_to_image": h.tolist(),
            "provenance": copy.deepcopy(provenance or {})}


def _legacy(model):
    if model.get("schema_version") != 1 or model.get("status") not in ("accepted", "estimated"):
        raise ValueError("Unsupported or unusable legacy calibration")
    if model.get("image_space") != "raw_native_pixels_legacy_approximation":
        raise ValueError("Legacy pixel space must be explicit")
    return _matrix(model["pitch_to_image"])


def pitch_to_image(model, points):
    """Project pitch z=0 coordinates to RAW native-image pixels, including distortion."""
    points = _points(points)
    if model.get("mode") == "legacy_homography":
        return _project_h(points, _legacy(model))
    K, R, C, k1, _ = _physical(model)
    if not len(points):
        return points
    camera = (np.column_stack((points, np.zeros(len(points)))) - C) @ R.T
    if np.any(camera[:, 2] <= 1e-9):
        raise ValueError("Ground point at/behind camera plane")
    xy = camera[:, :2] / camera[:, 2:]
    radius2 = np.sum(xy*xy, axis=1)
    if np.any(1 + 3*k1*radius2 <= 0.05):
        raise ValueError("Nonmonotonic lens distortion at requested point")
    raw = xy * (1 + k1*radius2[:, None])
    result = raw * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite projected pixels")
    return result


def image_to_pitch(model, points):
    """Undistort raw points, then intersect their rays with the ground plane."""
    points = _points(points)
    if model.get("mode") == "legacy_homography":
        return _project_h(points, np.linalg.inv(_legacy(model)))
    K, _, _, k1, H = _physical(model)
    if not len(points):
        return points
    distortion = np.array([k1, 0., 0., 0., 0.])
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
    if hasattr(cv2, "undistortPointsIter"):
        undistorted = cv2.undistortPointsIter(points[:, None, :], K, distortion, None, K, criteria)
    else:  # OpenCV 5 merges the iterative overload into undistortPoints.
        undistorted = cv2.undistortPoints(points[:, None, :], K, distortion, P=K, criteria=criteria)
    undistorted = undistorted.reshape(-1, 2)
    result = _project_h(undistorted, np.linalg.inv(H))
    check = pitch_to_image(model, result)
    if np.max(np.linalg.norm(check-points, axis=1)) > 1e-3:
        raise ValueError("Lens inverse failed round-trip check")
    return result


def advisory_projections(model, catalog):
    """Shared raw-pixel projection for review UIs; invalid points remain unavailable."""
    result = {}
    for point in catalog:
        try:
            pixel = pitch_to_image(model, [[point["pitch"]["x"], point["pitch"]["y"]]])[0]
            result[point["name"]] = {"x": float(pixel[0]), "y": float(pixel[1])}
        except (ValueError, KeyError, TypeError, np.linalg.LinAlgError):
            result[point["name"]] = None
    return result
