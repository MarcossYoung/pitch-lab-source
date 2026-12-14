"""Accept or refuse a frame's pitch-keypoint predictions by fitting one pitch homography to them.

The model proposes a location for every named landmark, including ones that are not in view. This keeps the
confident ones, fits pitch -> image with RANSAC, and accepts the frame only if enough of them agree on a
physically possible view. A refusal is a normal result, not an error.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .pitch_geometry import explicit_landmark_points

REFERENCE_WIDTH = 1920


@dataclass(frozen=True)
class AcceptSettings:
    min_score: float = 0.8
    ransac_px: float = 30.0  # at 1920 image width; manual clicks themselves scatter up to ~40 px
    min_inliers: int = 6
    min_inlier_fraction: float = 0.5  # of the confident candidates
    min_hull_fraction: float = 0.02  # inliers must cover this share of the image


def landmark_pitch_xy(name):
    """Pitch position in metres, or None for dead-ball corners (in-goal depth differs between grounds)."""
    if name.startswith("dead_ball_line_"):
        return None
    point = explicit_landmark_points((name,))[0]
    return (point.pitch_x, point.pitch_y)


def project(homography, points):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64)[None], homography)[0]


def _well_spread(pitch):
    """False if all points but one lie on a single pitch line (the fit would be unconstrained)."""
    for axis in (0, 1):
        values, counts = np.unique(pitch[:, axis].round(3), return_counts=True)
        if len(pitch) - counts.max() < 2:
            return False
    return True


def _physical_view(homography, pitch):
    """A camera above the ground never sees the pitch mirrored or behind itself."""
    w = (homography @ np.c_[pitch, np.ones(len(pitch))].T)[2]
    if np.any(np.abs(w) < 1e-12):
        return False
    return bool(np.all(np.linalg.det(homography) / w**3 > 0))


def accept_frame(predictions, width, height, settings=AcceptSettings()):
    """predictions: [{name, x, y, score}] in image pixels. Returns a dict with status 'accepted' or 'refused'."""
    candidates = []
    for p in predictions:
        pitch = landmark_pitch_xy(p["name"])
        if pitch is not None and p["score"] >= settings.min_score and 0 <= p["x"] < width and 0 <= p["y"] < height:
            candidates.append((p, pitch))

    def refused(reason, inliers=0):
        return {"status": "refused", "reason": reason, "candidates": len(candidates), "inliers": inliers,
                "settings": asdict(settings)}

    if len(candidates) < settings.min_inliers:
        return refused("too_few_confident_points")
    scale = width / REFERENCE_WIDTH
    pitch = np.array([c[1] for c in candidates], dtype=np.float64)
    pixels = np.array([(c[0]["x"], c[0]["y"]) for c in candidates], dtype=np.float64)
    cv2.setRNGSeed(0)
    homography, mask = cv2.findHomography(pitch, pixels, cv2.RANSAC, settings.ransac_px * scale, maxIters=5000)
    if homography is None:
        return refused("no_fit")
    inlier = mask.ravel().astype(bool)
    count = int(inlier.sum())
    if count < settings.min_inliers:
        return refused("too_few_agreeing_points", count)
    if count / len(candidates) < settings.min_inlier_fraction:
        return refused("most_confident_points_disagree", count)
    if not _well_spread(pitch[inlier]):
        return refused("points_along_one_line", count)
    hull = cv2.contourArea(cv2.convexHull(pixels[inlier].astype(np.float32)))
    if hull < settings.min_hull_fraction * width * height:
        return refused("points_bunched_together", count)
    if not _physical_view(homography, pitch[inlier]):
        return refused("impossible_view", count)
    return {"status": "accepted", "reason": None, "candidates": len(candidates), "inliers": count,
            "inlier_names": [c[0]["name"] for c, keep in zip(candidates, inlier) if keep],
            "pitch_to_pixel": homography.tolist(), "settings": asdict(settings)}


def grade_frame(result, labels, width):
    """Compare an accepted fit with manual clicks: pixel error (at 1920 width) and ground error in metres."""
    homography = np.array(result["pitch_to_pixel"])
    pitch, pixels = [], []
    for label in labels:
        position = landmark_pitch_xy(label["name"])
        if label["supervised"] and position is not None:
            pitch.append(position)
            pixels.append((label["pixel"]["x"], label["pixel"]["y"]))
    if not pitch:
        return None
    pitch, pixels = np.array(pitch), np.array(pixels)
    pixel_error = np.linalg.norm(project(homography, pitch) - pixels, axis=1) * REFERENCE_WIDTH / width
    metre_error = np.linalg.norm(project(np.linalg.inv(homography), pixels) - pitch, axis=1)
    return {"clicked_points": len(pitch), "pixel_errors": pixel_error.tolist(), "metre_errors": metre_error.tolist()}
