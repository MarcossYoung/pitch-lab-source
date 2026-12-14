"""Opt-in shared fixed-position setup fit and three-parameter per-frame PTZ fit."""
from __future__ import annotations

import cv2
import numpy as np

from .camera_model import camera_frame, pitch_to_image, rotation


def observations(frame):
    points = frame["intersections"]
    if len(points) < 4 or len({p["name"] for p in points}) != len(points):
        raise ValueError("At least four distinct correspondences required")
    xy = np.array([[p["pitch"]["x"], p["pitch"]["y"]] for p in points], float)
    uv = np.array([[p["pixel"]["x"], p["pixel"]["y"]] for p in points], float)
    if not np.isfinite(xy).all() or not np.isfinite(uv).all() or np.linalg.matrix_rank(xy-xy.mean(0)) < 2:
        raise ValueError("Finite, non-collinear pitch evidence required")
    return xy, uv


def initial_camera(frame, image_size):
    """Physical initialization only; never label a raw homography as a solved camera."""
    xy, uv = observations(frame)
    H, _ = cv2.findHomography(xy, uv, 0)
    if H is None or not np.isfinite(H).all():
        raise ValueError("Cannot initialize from degenerate evidence")
    w, h = image_size
    cx, cy = (w-1)/2, (h-1)/2
    M = np.array([[1., 0., -cx], [0., 1., -cy], [0., 0., 1.]]) @ H
    a, b = M[:, 0], M[:, 1]
    lhs = np.array([a[0]*b[0]+a[1]*b[1], a[0]**2+a[1]**2-b[0]**2-b[1]**2])
    rhs = np.array([-a[2]*b[2], b[2]**2-a[2]**2])
    inv_f2 = float(lhs@rhs / max(lhs@lhs, 1e-30))
    focal = 1/np.sqrt(inv_f2) if inv_f2 > 0 else float(w)
    focal = float(np.clip(focal, .3*w, 8*w))
    K = np.array([[focal, 0., cx], [0., focal, cy], [0., 0., 1.]])
    B = np.linalg.solve(K, H)
    B /= .5*(np.linalg.norm(B[:, 0])+np.linalg.norm(B[:, 1]))
    if np.median(np.column_stack((xy, np.ones(len(xy)))) @ B[2]) < 0:
        B = -B
    R = np.column_stack((B[:, 0], B[:, 1], np.cross(B[:, 0], B[:, 1])))
    U, _, V = np.linalg.svd(R)
    R = U @ np.diag([1., 1., np.linalg.det(U@V)]) @ V
    C = -R.T @ B[:, 2]
    direction = "up" if C[2] > 0 else "down"
    pan = float(np.arctan2(R[2, 1], R[2, 0]))
    tilt = float(np.arcsin(np.clip(R[2, 2]*(1 if direction == "down" else -1), .01, .99)))
    mount = R @ rotation(pan, tilt, z_direction=direction).T
    roll = float(np.arctan2(mount[1, 0], mount[0, 0]))
    return C, pan, tilt, focal, roll, direction


def _raw(xy, C, pan, tilt, focal, roll, k1, size, direction):
    camera = (np.column_stack((xy, np.zeros(len(xy))))-C) @ rotation(pan, tilt, roll, direction).T
    # Finite residuals during optimization; invalid final geometry is rejected below.
    z = np.maximum(camera[:, 2], 1e-4)
    norm = np.clip(camera[:, :2]/z[:, None], -100., 100.)
    r2 = np.sum(norm*norm, axis=1)
    return norm*(1+k1*r2[:, None])*focal + (np.array(size)-1)/2


def _solve(fun, x0, bounds, max_nfev):
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise RuntimeError('Install the optional dependency: pip install -e ".[camera-calibration]"') from exc
    return least_squares(fun, x0, bounds=bounds, loss="soft_l1", f_scale=3.,
                         x_scale="jac", max_nfev=max_nfev, ftol=1e-9, xtol=1e-9, gtol=1e-9)


def _diagnostics(result, residual):
    sv = np.linalg.svd(result.jac, compute_uv=False)
    distances = np.linalg.norm(residual.reshape(-1, 2), axis=1)
    return {"converged": bool(result.success), "message": str(result.message), "nfev": int(result.nfev),
            "rms_px": float(np.sqrt(np.mean(distances**2))), "median_px": float(np.median(distances)),
            "p95_px": float(np.percentile(distances, 95)),
            "jacobian_rank": int(np.linalg.matrix_rank(result.jac)), "parameter_count": len(result.x),
            "jacobian_condition": float(sv[0]/sv[-1]) if sv[-1] > 0 else None,
            "parameters_at_bounds": np.flatnonzero(result.active_mask).tolist(),
            "robust_loss": "soft_l1", "loss_scale_px": 3.}


def fit_setup(frames, image_size, *, session_id, video_id, pitch_model_id, max_nfev=1000):
    if len(frames) < 2 or len({f["frame_index"] for f in frames}) != len(frames):
        raise ValueError("At least two distinct setup frames required")
    data = [observations(f) for f in frames]
    seeds = [initial_camera(f, image_size) for f in frames]
    directions = {s[-1] for s in seeds}
    if len(directions) != 1:
        raise ValueError("Setup frames disagree on pitch handedness; review identities/geometry")
    direction = seeds[0][-1]
    C = np.median([s[0] for s in seeds], axis=0)
    # The camera session uses signed z; positive physical height is abs(z).
    C[2] = np.clip(abs(C[2]), 1.1, 299.) * (1 if direction == "up" else -1)
    roll = float(np.clip(np.median([s[4] for s in seeds]), -.29, .29))
    x0 = np.array([*np.clip(C[:2], -999, 999), C[2], roll, 0.,
                   *[v for s in seeds for v in (s[1], s[2], np.log(s[3]))]])
    w = image_size[0]
    lower = [-1000, -1000, 1 if direction == "up" else -300, -.3, -.5] + [-4*np.pi, .005, np.log(.25*w)]*len(frames)
    upper = [1000, 1000, 300 if direction == "up" else -1, .3, .5] + [4*np.pi, 1.565, np.log(10*w)]*len(frames)
    def residual(x):
        return np.concatenate([(_raw(xy, x[:3], *x[5+3*i:7+3*i], np.exp(x[7+3*i]), x[3], x[4],
                                    image_size, direction)-uv).ravel() for i, (xy, uv) in enumerate(data)])
    fitted = _solve(residual, x0, (lower, upper), max_nfev)
    diagnostics = _diagnostics(fitted, residual(fitted.x))
    if not fitted.success or diagnostics["jacobian_rank"] < len(x0) or diagnostics["parameters_at_bounds"]:
        raise ValueError(f"Setup not identifiable/converged/interior: {diagnostics}")
    x = fitted.x
    session = {"schema_version": 1, "mode": "fixed_position", "status": "estimated", "session_id": session_id,
        "video_id": video_id, "pitch_model_id": pitch_model_id, "image_size": list(image_size),
        "world_z_direction": direction, "camera_position_m": x[:3].tolist(), "roll_rad": float(x[3]),
        "lens": {"model": "radial_k1", "k1": float(x[4]), "principal_point_px": ((np.array(image_size)-1)/2).tolist(),
                 "zoom_dependence": "constant_assumption_v1", "principal_point_policy": "fixed_image_centre",
                 "aspect_ratio": 1., "skew": 0.},
        "setup_frame_indices": [f["frame_index"] for f in frames], "setup_frames_n": len(frames),
        "setup_click_count": sum(len(xy) for xy, _ in data), "setup_time_seconds": None,
        "manual_interventions_after_setup": 0, "diagnostics": diagnostics, "setup_states": [],
        "assumptions": ["fixed optical centre approximation", "shared roll", "square pixels", "no crop/stabilization",
                        "shared k1 across zoom; validate this assumption", "planar pitch with supplied metric dimensions"]}
    for i, frame in enumerate(frames):
        state = {"frame_index": frame["frame_index"], "timestamp_seconds": frame["frame_time_seconds"],
                 "pan_rad": float(x[5+3*i]), "tilt_rad": float(x[6+3*i]), "focal_length_px": float(np.exp(x[7+3*i]))}
        model = camera_frame(session, **state, provenance={"mode": "manual_setup", "not_scored": True})
        pitch_to_image(model, data[i][0])  # Reject behind-camera/nonmonotonic final fits.
        session["setup_states"].append(state)
    session["focal_support_px"] = [min(s["focal_length_px"] for s in session["setup_states"]),
                                   max(s["focal_length_px"] for s in session["setup_states"])]
    return session


def fit_frame(session, frame, *, source_frame_index, provenance, max_nfev=300):
    """Only PTZ changes: observations must come from a declared independent producer."""
    if frame["frame_index"] in session["setup_frame_indices"]:
        raise ValueError("Setup frames are not scored/per-frame targets")
    if source_frame_index not in session["setup_frame_indices"]:
        raise ValueError("Evidence source is not an allowed setup frame")
    xy, uv = observations(frame)
    seed = next(s for s in session["setup_states"] if s["frame_index"] == source_frame_index)
    C = np.array(session["camera_position_m"])
    w = session["image_size"][0]
    def residual(x):
        return (_raw(xy, C, x[0], x[1], np.exp(x[2]), session["roll_rad"], session["lens"]["k1"],
                     session["image_size"], session["world_z_direction"])-uv).ravel()
    result = _solve(residual, [seed["pan_rad"], seed["tilt_rad"], np.log(seed["focal_length_px"])],
                    ([-4*np.pi, .005, np.log(.25*w)], [4*np.pi, 1.565, np.log(10*w)]), max_nfev)
    info = _diagnostics(result, residual(result.x))
    if not result.success or info["jacobian_rank"] != 3 or info["parameters_at_bounds"]:
        raise ValueError(f"PTZ fit rejected: {info}")
    model = camera_frame(session, frame_index=frame["frame_index"], timestamp_seconds=frame["frame_time_seconds"],
        pan_rad=result.x[0], tilt_rad=result.x[1], focal_length_px=np.exp(result.x[2]),
        provenance={**provenance, "source_frame_index": source_frame_index})
    pitch_to_image(model, xy)
    model["diagnostics"] = info
    model["diagnostics"]["outside_setup_focal_range"] = not (
        session["focal_support_px"][0] <= model["focal_length_px"] <= session["focal_support_px"][1])
    return model
