"""Interactive rugby pitch calibration and grid overlay rendering."""

from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

from .ingest import probe_video


PITCH_LENGTH_M = 100.0
PITCH_WIDTH_M = 70.0
VANISHING_POINT_MIN_LINE_SEPARATION_DEGREES = 8.0
OVERLAY_VISIBLE_MARGIN_FRAME_FRACTION = 0.2
OVERLAY_VISIBLE_SPAN_SAMPLE_COUNT = 501
OVERLAY_MOBIUS_DENOMINATOR_EPSILON = 0.05
OVERLAY_GEOMETRY_EPSILON = 1e-9


@dataclass(frozen=True)
class Landmark:
    name: str
    pitch_x: float
    pitch_y: float


@dataclass(frozen=True)
class DeferredLandmark:
    """A clicked landmark whose missing pitch coordinate will be derived later."""

    name: str
    x_line: str
    y_line: str
    pitch_y: float


@dataclass(frozen=True)
class _OverlayAnchor:
    pixel: tuple[float, float]
    position: float


@dataclass(frozen=True)
class _FittedOverlayLine:
    name: str
    direction: tuple[float, float]
    normal: tuple[float, float]
    offset: float

    @property
    def coefficients(self) -> tuple[float, float, float]:
        return (self.normal[0], self.normal[1], self.offset)


@dataclass(frozen=True)
class _VisibleOverlaySpan:
    t_start: float
    t_end: float
    start: tuple[float, float]
    end: tuple[float, float]


@dataclass(frozen=True)
class _OverlayMobiusMap:
    a: float
    b: float
    c: float
    method: str


@dataclass(frozen=True)
class _PlacedGridLine:
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    method: str


@dataclass(frozen=True)
class _PitchMaskDecision:
    status: str
    bbox_height_px: float | None = None
    passed_stale_mask: bool = False


@dataclass(frozen=True)
class _OverlayFamilyDiagnostics:
    axis: str
    vanishing_point: tuple[float, float, float] | None
    vanishing_source: str
    max_line_separation_degrees: float | None


DEFAULT_LANDMARKS: tuple[Landmark, ...] = (
    Landmark("left_try_top_touchline", 0.0, 0.0),
    Landmark("left_22_top_touchline", 22.0, 0.0),
    Landmark("halfway_top_touchline", 50.0, 0.0),
    Landmark("right_22_top_touchline", 78.0, 0.0),
    Landmark("right_try_top_touchline", 100.0, 0.0),
    Landmark("left_try_bottom_touchline", 0.0, 70.0),
    Landmark("left_22_bottom_touchline", 22.0, 70.0),
    Landmark("halfway_bottom_touchline", 50.0, 70.0),
    Landmark("right_22_bottom_touchline", 78.0, 70.0),
    Landmark("right_try_bottom_touchline", 100.0, 70.0),
)

DEFAULT_TEST_X_LINES = ("goal_line_a", "halfway")
DEFAULT_TEST_Y_LINES = ("touchline_a", "touchline_b")


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for interactive calibration and frame overlays. "
            "Install dependencies with `python -m pip install -e .`."
        ) from exc
    return cv2


def _np():
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError("numpy is required for homography computation.") from exc
    return np


def _pitch_geometry():
    from . import pitch_geometry

    return pitch_geometry


def load_frame(video_path: str | Path, frame_index: int = 0):
    cv2 = _require_cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
        return frame
    finally:
        cap.release()


def frame_index_for_timestamp(video_path: str | Path, timestamp_seconds: float) -> int:
    if timestamp_seconds < 0:
        raise ValueError("timestamp_seconds must be non-negative")
    metadata = probe_video(video_path)
    fps = metadata.fps or 25.0
    return int(round(timestamp_seconds * fps))


def default_test_pixel_points(
    width: int,
    height: int,
    landmarks: Sequence[Landmark] | None = None,
) -> list[tuple[float, float]]:
    """Generate projectively consistent synthetic landmarks for smoke testing."""

    target_landmarks = tuple(landmarks or DEFAULT_LANDMARKS)
    pitch_corners = [(0.0, 0.0), (100.0, 0.0), (0.0, 70.0), (100.0, 70.0)]
    pixel_corners = [
        (0.18 * width, 0.24 * height),
        (0.82 * width, 0.26 * height),
        (0.13 * width, 0.83 * height),
        (0.88 * width, 0.79 * height),
    ]
    pitch_to_pixel = _compute_homography_dlt(_np().array(pitch_corners), _np().array(pixel_corners))
    pitch = [(landmark.pitch_x, landmark.pitch_y) for landmark in target_landmarks]
    projected = apply_homography(pitch, pitch_to_pixel)
    return [(float(point[0]), float(point[1])) for point in projected]


def compute_homographies(
    pixel_points: Iterable[tuple[float, float]],
    pitch_points: Iterable[tuple[float, float]],
) -> tuple[list[list[float]], list[list[float]], float]:
    """Compute pixel-to-pitch and pitch-to-pixel homographies."""

    np = _np()
    pixel = np.array(list(pixel_points), dtype=float)
    pitch = np.array(list(pitch_points), dtype=float)
    if pixel.shape != pitch.shape or pixel.shape[0] < 4 or pixel.shape[1] != 2:
        raise ValueError("Need at least four paired 2D pixel and pitch points")

    cv2 = None
    try:
        import cv2 as cv2_module  # type: ignore

        cv2 = cv2_module
    except ImportError:
        pass

    if cv2 is not None:
        pixel_to_pitch, _mask = cv2.findHomography(pixel, pitch, method=0)
        if pixel_to_pitch is None:
            raise RuntimeError("cv2.findHomography failed")
    else:
        pixel_to_pitch = _compute_homography_dlt(pixel, pitch)

    pixel_to_pitch = pixel_to_pitch / pixel_to_pitch[2, 2]
    pitch_to_pixel = np.linalg.inv(pixel_to_pitch)
    pitch_to_pixel = pitch_to_pixel / pitch_to_pixel[2, 2]

    projected = apply_homography(pixel, pixel_to_pitch)
    error = float(np.sqrt(np.mean(np.sum((projected - pitch) ** 2, axis=1))))
    return pixel_to_pitch.tolist(), pitch_to_pixel.tolist(), error


def _compute_homography_dlt(source, destination):
    np = _np()
    rows = []
    for (x, y), (u, v) in zip(source, destination, strict=True):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _u, _s, vh = np.linalg.svd(np.array(rows, dtype=float))
    matrix = vh[-1].reshape(3, 3)
    return matrix / matrix[2, 2]


def apply_homography(points, matrix):
    np = _np()
    pts = np.array(points, dtype=float)
    h = np.array(matrix, dtype=float)
    homogeneous = np.column_stack([pts, np.ones(len(pts))])
    transformed = homogeneous @ h.T
    transformed = transformed[:, :2] / transformed[:, 2:3]
    return transformed


def landmarks_from_intersections(intersections: Sequence[Any]) -> tuple[Landmark, ...]:
    return tuple(Landmark(point.name, float(point.pitch_x), float(point.pitch_y)) for point in intersections)


def selected_landmarks(
    x_line_names: Sequence[str],
    y_line_names: Sequence[str],
    extra_point_names: Sequence[str] = (),
    *,
    in_goal_depth_a_m: float | None = None,
    in_goal_depth_b_m: float | None = None,
) -> tuple[Landmark, ...]:
    pitch_geometry = _pitch_geometry()
    intersections = pitch_geometry.intersection_points(
        tuple(x_line_names),
        tuple(y_line_names),
        in_goal_depth_a_m=in_goal_depth_a_m,
        in_goal_depth_b_m=in_goal_depth_b_m,
    )
    if extra_point_names:
        intersections = _dedupe_intersections_by_name(
            (
                *intersections,
                *pitch_geometry.explicit_landmark_points(
                    tuple(extra_point_names),
                    in_goal_depth_a_m=in_goal_depth_a_m,
                    in_goal_depth_b_m=in_goal_depth_b_m,
                ),
            )
        )
    if len(intersections) < 4:
        raise ValueError(
            "Selected lines produce fewer than 4 calibration points. "
            "Select at least 2 x-lines and 2 y-lines, or otherwise reach >=4 intersections."
        )
    return landmarks_from_intersections(intersections)


def selected_calibration_targets(
    x_line_names: Sequence[str],
    y_line_names: Sequence[str],
    extra_point_names: Sequence[str] = (),
    *,
    in_goal_depth_a_m: float | None = None,
    in_goal_depth_b_m: float | None = None,
) -> tuple[Landmark | DeferredLandmark, ...]:
    """Build click targets while allowing unresolved dead-ball endpoints.

    Dead-ball markings physically intersect the two touch-in-goal boundaries. Until
    their in-goal depth is known, those endpoints are clicked as deferred
    measurements and excluded from the homography fit.
    """

    pitch_geometry = _pitch_geometry()
    dead_ball_names = set(pitch_geometry.DEAD_BALL_X_LINE_NAMES)
    regular_x_lines = tuple(name for name in x_line_names if name not in dead_ball_names)
    unknown_x_lines = [
        name
        for name in x_line_names
        if name not in pitch_geometry.X_LINES and name not in dead_ball_names
    ]
    if unknown_x_lines:
        raise ValueError(f"unknown x-line(s): {', '.join(unknown_x_lines)}")

    targets: list[Landmark | DeferredLandmark] = list(
        landmarks_from_intersections(
            pitch_geometry.intersection_points(regular_x_lines, tuple(y_line_names))
        )
    )
    selected_touchlines = tuple(
        name for name in y_line_names if name in ("touchline_a", "touchline_b")
    )

    for dead_ball_name in (name for name in x_line_names if name in dead_ball_names):
        if not selected_touchlines:
            raise ValueError(
                f"{dead_ball_name} requires touchline_a and/or touchline_b "
                "to define a visible dead-ball endpoint"
            )
        depth = (
            in_goal_depth_a_m
            if dead_ball_name == pitch_geometry.DEAD_BALL_LINE_A
            else in_goal_depth_b_m
        )
        if depth is None:
            for y_line_name in selected_touchlines:
                targets.append(
                    DeferredLandmark(
                        name=f"{dead_ball_name}_x_{y_line_name}",
                        x_line=dead_ball_name,
                        y_line=y_line_name,
                        pitch_y=float(pitch_geometry.Y_LINES[y_line_name].coordinate),
                    )
                )
        else:
            targets.extend(
                landmarks_from_intersections(
                    pitch_geometry.intersection_points(
                        (dead_ball_name,),
                        selected_touchlines,
                        in_goal_depth_a_m=in_goal_depth_a_m,
                        in_goal_depth_b_m=in_goal_depth_b_m,
                    )
                )
            )

    for name in extra_point_names:
        if name in pitch_geometry.POINT_LANDMARKS:
            targets.extend(
                landmarks_from_intersections(pitch_geometry.explicit_landmark_points((name,)))
            )
            continue
        parsed = pitch_geometry.parse_explicit_intersection_names((name,))
        _full_name, x_line_name, y_line_name = parsed[0]
        if x_line_name in dead_ball_names and y_line_name not in ("touchline_a", "touchline_b"):
            raise ValueError(
                f"{name} is not a physical dead-ball endpoint; use touchline_a or touchline_b"
            )
        depth = (
            in_goal_depth_a_m
            if x_line_name == pitch_geometry.DEAD_BALL_LINE_A
            else in_goal_depth_b_m
            if x_line_name == pitch_geometry.DEAD_BALL_LINE_B
            else 0.0
        )
        if x_line_name in dead_ball_names and depth is None:
            targets.append(
                DeferredLandmark(
                    name=name,
                    x_line=x_line_name,
                    y_line=y_line_name,
                    pitch_y=float(pitch_geometry.Y_LINES[y_line_name].coordinate),
                )
            )
            continue
        targets.extend(
            landmarks_from_intersections(
                pitch_geometry.explicit_landmark_points(
                    (name,),
                    in_goal_depth_a_m=in_goal_depth_a_m,
                    in_goal_depth_b_m=in_goal_depth_b_m,
                )
            )
        )

    targets = list(_dedupe_intersections_by_name(targets))
    resolved_count = sum(isinstance(target, Landmark) for target in targets)
    if resolved_count < 4:
        raise ValueError(
            "Selected landmarks produce fewer than 4 known-coordinate calibration points. "
            "Deferred dead-ball observations do not count toward the homography minimum."
        )
    return tuple(targets)


def _dedupe_intersections_by_name(intersections: Sequence[Any]) -> tuple[Any, ...]:
    seen = set()
    deduped = []
    for point in intersections:
        if point.name in seen:
            continue
        seen.add(point.name)
        deduped.append(point)
    return tuple(deduped)


def coordinate_system_metadata(
    in_goal_depth_a_m: float | None = None,
    in_goal_depth_b_m: float | None = None,
) -> dict[str, Any]:
    return {
        "units": "metres",
        "origin": "goal line A / touchline A",
        "x_axis": "goal line A to goal line B",
        "y_axis": "touchline A to touchline B",
        "playing_area_length_m": PITCH_LENGTH_M,
        "playing_area_width_m": PITCH_WIDTH_M,
        "in_goal_depth_a_m": _validated_optional_in_goal_depth(in_goal_depth_a_m, "A"),
        "in_goal_depth_b_m": _validated_optional_in_goal_depth(in_goal_depth_b_m, "B"),
    }


def _validated_optional_in_goal_depth(value: float | None, side: str) -> float | None:
    if value is None:
        return None
    depth = float(value)
    if depth <= 0:
        raise ValueError(f"in_goal_depth_{side.lower()}_m must be positive")
    return depth


def new_calibration_set(
    video_path: str | Path,
    *,
    in_goal_depth_a_m: float | None = None,
    in_goal_depth_b_m: float | None = None,
) -> dict[str, Any]:
    metadata = probe_video(video_path)
    return {
        "schema_version": 2,
        "video_path": str(video_path),
        "video_metadata": asdict(metadata),
        "coordinate_system": coordinate_system_metadata(
            in_goal_depth_a_m,
            in_goal_depth_b_m,
        ),
        "calibrations": [],
    }


def _merge_in_goal_depth_metadata(
    calibration_set: dict[str, Any],
    *,
    in_goal_depth_a_m: float | None,
    in_goal_depth_b_m: float | None,
) -> None:
    coordinate_system = calibration_set.setdefault("coordinate_system", coordinate_system_metadata())
    for side, value in (("a", in_goal_depth_a_m), ("b", in_goal_depth_b_m)):
        depth = _validated_optional_in_goal_depth(value, side.upper())
        if depth is None:
            continue
        key = f"in_goal_depth_{side}_m"
        existing = coordinate_system.get(key)
        source_key = f"in_goal_depth_{side}_source"
        source = coordinate_system.get(source_key)
        if (
            existing is not None
            and not math.isclose(float(existing), depth)
            and source != "derived_from_dead_ball_observations"
        ):
            raise ValueError(
                f"{key} conflicts with existing calibration metadata: "
                f"{existing} != {depth}"
            )
        coordinate_system[key] = depth
        coordinate_system[source_key] = "explicit"


def build_calibration_entry(
    pixel_points: Sequence[tuple[float, float]],
    landmarks: Sequence[Landmark],
    *,
    frame_index: int,
    frame_time_seconds: float,
    start_time_seconds: float,
    end_time_seconds: float,
) -> dict[str, Any]:
    if end_time_seconds < start_time_seconds:
        raise ValueError("end_time_seconds must be greater than or equal to start_time_seconds")
    if len(pixel_points) != len(landmarks):
        raise ValueError(f"Expected {len(landmarks)} pixel point(s), got {len(pixel_points)}")

    pitch_points = [(landmark.pitch_x, landmark.pitch_y) for landmark in landmarks]
    pixel_to_pitch, pitch_to_pixel, error = compute_homographies(pixel_points, pitch_points)
    return {
        "start_time_seconds": float(start_time_seconds),
        "end_time_seconds": float(end_time_seconds),
        "frame_index": int(frame_index),
        "frame_time_seconds": float(frame_time_seconds),
        "homography": {
            "pixel_to_pitch": pixel_to_pitch,
            "pitch_to_pixel": pitch_to_pixel,
        },
        "landmarks_used": [
            _landmark_record(landmark, pixel)
            for landmark, pixel in zip(landmarks, pixel_points, strict=True)
        ],
        "rms_reprojection_error": error,
    }


def build_dead_ball_measurements(
    deferred_landmarks: Sequence[DeferredLandmark],
    pixel_points: Sequence[tuple[float, float]],
    pixel_to_pitch: Sequence[Sequence[float]],
) -> list[dict[str, Any]]:
    if len(deferred_landmarks) != len(pixel_points):
        raise ValueError(
            f"Expected {len(deferred_landmarks)} deferred pixel point(s), got {len(pixel_points)}"
        )
    if not deferred_landmarks:
        return []

    projected = apply_homography(pixel_points, pixel_to_pitch)
    measurements: list[dict[str, Any]] = []
    for landmark, pixel, pitch_point in zip(
        deferred_landmarks,
        pixel_points,
        projected,
        strict=True,
    ):
        projected_x = float(pitch_point[0])
        projected_y = float(pitch_point[1])
        if landmark.x_line == "dead_ball_line_a":
            depth = -projected_x
            side = "a"
        elif landmark.x_line == "dead_ball_line_b":
            depth = projected_x - PITCH_LENGTH_M
            side = "b"
        else:
            raise ValueError(f"Unsupported deferred x-line: {landmark.x_line}")
        measurements.append(
            {
                "name": landmark.name,
                "role": "depth_measurement",
                "pitch": None,
                "pixel": {"x": float(pixel[0]), "y": float(pixel[1])},
                "x_line": landmark.x_line,
                "y_line": landmark.y_line,
                "projected_pitch": {"x": projected_x, "y": projected_y},
                "expected_pitch_y": landmark.pitch_y,
                "cross_axis_error_m": projected_y - landmark.pitch_y,
                "in_goal_side": side,
                "in_goal_depth_estimate_m": depth,
                "valid_depth_estimate": bool(math.isfinite(depth) and depth > 0),
            }
        )
    return measurements


def refresh_dead_ball_depth_metadata(calibration_set: dict[str, Any]) -> None:
    estimates: dict[str, list[float]] = {"a": [], "b": []}
    for entry in calibration_set.get("calibrations", []):
        for measurement in entry.get("dead_ball_measurements", []):
            side = measurement.get("in_goal_side")
            value = measurement.get("in_goal_depth_estimate_m")
            if side not in estimates or not measurement.get("valid_depth_estimate"):
                continue
            try:
                depth = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(depth) and depth > 0:
                estimates[str(side)].append(depth)

    coordinate_system = calibration_set.setdefault("coordinate_system", coordinate_system_metadata())
    diagnostics: dict[str, Any] = {}
    for side, values in estimates.items():
        if not values:
            continue
        derived_depth = float(median(values))
        diagnostics[side] = {
            "sample_count": len(values),
            "median_depth_m": derived_depth,
            "minimum_depth_m": min(values),
            "maximum_depth_m": max(values),
        }
        source_key = f"in_goal_depth_{side}_source"
        if coordinate_system.get(source_key) != "explicit":
            coordinate_system[f"in_goal_depth_{side}_m"] = derived_depth
            coordinate_system[source_key] = "derived_from_dead_ball_observations"
    if diagnostics:
        coordinate_system["dead_ball_depth_estimates"] = diagnostics


def _landmark_record(landmark: Landmark, pixel: tuple[float, float]) -> dict[str, Any]:
    record = {
        "name": landmark.name,
        "pitch": {"x": landmark.pitch_x, "y": landmark.pitch_y},
        "pixel": {"x": float(pixel[0]), "y": float(pixel[1])},
    }
    if "_x_" in landmark.name:
        x_line, y_line = landmark.name.split("_x_", maxsplit=1)
        record["x_line"] = x_line
        record["y_line"] = y_line
    return record


def append_calibration_entry(calibration_set: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    calibration_set.setdefault("calibrations", []).append(entry)
    calibration_set["calibrations"].sort(key=lambda item: (item["start_time_seconds"], item["end_time_seconds"]))
    return calibration_set


def build_calibration(
    video_path: str | Path,
    pixel_points: list[tuple[float, float]],
    frame_index: int = 0,
    landmarks: Sequence[Landmark] | None = None,
    start_time_seconds: float = 0.0,
    end_time_seconds: float | None = None,
    frame_time_seconds: float | None = None,
    in_goal_depth_a_m: float | None = None,
    in_goal_depth_b_m: float | None = None,
) -> dict[str, Any]:
    target_landmarks = tuple(landmarks or DEFAULT_LANDMARKS)
    metadata = probe_video(video_path)
    fps = metadata.fps or 25.0
    frame_time = frame_time_seconds if frame_time_seconds is not None else frame_index / fps
    segment_end = start_time_seconds if end_time_seconds is None else end_time_seconds
    calibration_set = {
        "schema_version": 2,
        "video_path": str(video_path),
        "video_metadata": asdict(metadata),
        "coordinate_system": coordinate_system_metadata(
            in_goal_depth_a_m,
            in_goal_depth_b_m,
        ),
        "calibrations": [],
    }
    entry = build_calibration_entry(
        pixel_points,
        target_landmarks,
        frame_index=frame_index,
        frame_time_seconds=frame_time,
        start_time_seconds=start_time_seconds,
        end_time_seconds=segment_end,
    )
    return append_calibration_entry(calibration_set, entry)


def save_calibration(calibration: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return path


def load_calibration(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if "calibrations" not in data and "pixel_to_pitch_homography" in data:
        data = _legacy_calibration_to_set(data)
    return data


def _legacy_calibration_to_set(data: dict[str, Any]) -> dict[str, Any]:
    entry = {
        "start_time_seconds": float(data.get("start_time_seconds", 0.0)),
        "end_time_seconds": float(data.get("end_time_seconds", data.get("start_time_seconds", 0.0))),
        "frame_index": int(data.get("frame_index", 0)),
        "frame_time_seconds": float(data.get("frame_time_seconds", 0.0)),
        "homography": {
            "pixel_to_pitch": data["pixel_to_pitch_homography"],
            "pitch_to_pixel": data["pitch_to_pixel_homography"],
        },
        "landmarks_used": data.get("landmarks", []),
        "rms_reprojection_error": float(data.get("rms_reprojection_error_metres", math.nan)),
    }
    return {
        "schema_version": 2,
        "video_path": data.get("video_path"),
        "video_metadata": data.get("video_metadata", {}),
        "coordinate_system": data.get("coordinate_system", coordinate_system_metadata()),
        "calibrations": [entry],
    }


def lookup_calibration_entry(calibration_set: dict[str, Any], timestamp_seconds: float) -> dict[str, Any]:
    """Find the best calibration for a timestamp.

    Overlapping covering entries are ordered by landmark count first, then lowest
    finite RMS reprojection error. Stale fallback first chooses the nearest
    interval, then uses the same quality tie-break.
    """

    entries = calibration_set.get("calibrations") or []
    if not entries:
        raise ValueError("Calibration set has no entries")

    covering_entries = [
        entry
        for entry in entries
        if entry["start_time_seconds"] <= timestamp_seconds <= entry["end_time_seconds"]
    ]
    if covering_entries:
        return {
            "entry": min(covering_entries, key=_calibration_quality_sort_key),
            "is_stale": False,
            "staleness_seconds": 0.0,
        }

    def distance_to_interval(entry: dict[str, Any]) -> float:
        if timestamp_seconds < entry["start_time_seconds"]:
            return float(entry["start_time_seconds"] - timestamp_seconds)
        return float(timestamp_seconds - entry["end_time_seconds"])

    nearest = min(
        entries,
        key=lambda entry: (distance_to_interval(entry), _calibration_quality_sort_key(entry)),
    )
    return {"entry": nearest, "is_stale": True, "staleness_seconds": distance_to_interval(nearest)}


def _calibration_quality_sort_key(entry: dict[str, Any]) -> tuple[int, float]:
    return (-len(entry.get("landmarks_used", [])), _calibration_rms_sort_key(entry))


def _calibration_rms_sort_key(entry: dict[str, Any]) -> float:
    rms = entry.get("rms_reprojection_error")
    if rms is None:
        return math.inf
    try:
        value = float(rms)
    except (TypeError, ValueError):
        return math.inf
    return value if math.isfinite(value) else math.inf


def bbox_foot_point(bbox_xyxy: Iterable[float]) -> tuple[float, float]:
    x1, _y1, x2, y2 = (float(value) for value in bbox_xyxy)
    return ((x1 + x2) / 2.0, y2)


def _bbox_height_px(bbox_xyxy: Iterable[float]) -> float:
    _x1, y1, _x2, y2 = (float(value) for value in bbox_xyxy)
    return y2 - y1


def _height_stats(values: list[float]) -> dict[str, Any]:
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(finite_values),
        "min": min(finite_values),
        "max": max(finite_values),
        "mean": sum(finite_values) / len(finite_values),
    }


def pixel_in_pitch_bounds(
    pixel_point: tuple[float, float],
    pixel_to_pitch,
    margin_metres: float = 2.0,
) -> bool:
    pitch_point = apply_homography([pixel_point], pixel_to_pitch)[0]
    x = float(pitch_point[0])
    y = float(pitch_point[1])
    if not math.isfinite(x) or not math.isfinite(y):
        return False
    return (
        -margin_metres <= x <= PITCH_LENGTH_M + margin_metres
        and -margin_metres <= y <= PITCH_WIDTH_M + margin_metres
    )


def _initial_pitch_mask_diagnostics(
    margin_metres: float,
    stale_margin_metres: float,
    stale_seconds_limit: float,
    min_bbox_height_px: float,
) -> dict[str, Any]:
    return {
        "enabled": True,
        "margin_metres": float(margin_metres),
        "stale_margin_metres": float(stale_margin_metres),
        "stale_seconds_limit": float(stale_seconds_limit),
        "min_bbox_height_px": float(min_bbox_height_px),
        "total_observations": 0,
        "kept_observations": 0,
        "passed_pitch_mask": 0,
        "passed_stale_pitch_mask": 0,
        "passed_unfiltered_no_usable_calibration": 0,
        "passed_unfiltered_stale_too_old": 0,
        "dropped_observations": 0,
        "dropped_off_pitch_position": 0,
        "dropped_too_small": 0,
    }


def _classify_track_for_pitch_mask(
    track: dict[str, Any],
    calibration_set: dict[str, Any],
    margin_metres: float,
    stale_margin_metres: float,
    stale_seconds_limit: float,
    min_bbox_height_px: float,
) -> _PitchMaskDecision:
    try:
        timestamp_seconds = float(track["timestamp_seconds"])
        lookup = lookup_calibration_entry(calibration_set, timestamp_seconds)
        entry = lookup["entry"]
        pixel_to_pitch = entry["homography"]["pixel_to_pitch"]
        bbox_xyxy = track["bbox_xyxy"]
        foot_point = bbox_foot_point(bbox_xyxy)
        bbox_height_px = _bbox_height_px(bbox_xyxy)
    except (KeyError, TypeError, ValueError):
        try:
            bbox_height_px = _bbox_height_px(track["bbox_xyxy"])
        except (KeyError, TypeError, ValueError):
            bbox_height_px = None
        return _PitchMaskDecision("passed_unfiltered_no_usable_calibration", bbox_height_px)

    is_stale = bool(lookup["is_stale"])
    staleness_seconds = float(lookup["staleness_seconds"])
    if is_stale and staleness_seconds > stale_seconds_limit:
        return _PitchMaskDecision("passed_unfiltered_stale_too_old", bbox_height_px)

    active_margin = stale_margin_metres if is_stale else margin_metres
    try:
        in_bounds = pixel_in_pitch_bounds(foot_point, pixel_to_pitch, margin_metres=active_margin)
    except (TypeError, ValueError, ZeroDivisionError):
        return _PitchMaskDecision("passed_unfiltered_no_usable_calibration", bbox_height_px)

    if not in_bounds:
        return _PitchMaskDecision("dropped_off_pitch_position", bbox_height_px)

    if not math.isfinite(bbox_height_px) or bbox_height_px < min_bbox_height_px:
        return _PitchMaskDecision("dropped_too_small", bbox_height_px)

    return _PitchMaskDecision("kept", bbox_height_px, passed_stale_mask=is_stale)


def _record_pitch_mask_decision(
    diagnostics: dict[str, Any],
    decision: _PitchMaskDecision,
    kept_heights: list[float],
    dropped_heights: list[float],
) -> None:
    diagnostics["total_observations"] += 1
    if decision.status.startswith("dropped_"):
        diagnostics["dropped_observations"] += 1
        diagnostics[decision.status] += 1
        if decision.bbox_height_px is not None:
            dropped_heights.append(decision.bbox_height_px)
        return

    diagnostics["kept_observations"] += 1
    if decision.status == "kept":
        if decision.passed_stale_mask:
            diagnostics["passed_stale_pitch_mask"] += 1
        else:
            diagnostics["passed_pitch_mask"] += 1
    else:
        diagnostics[decision.status] += 1
    if decision.bbox_height_px is not None:
        kept_heights.append(decision.bbox_height_px)


def filter_tracks_by_pitch_mask(
    tracks: Iterable[dict[str, Any]],
    calibration_set: dict[str, Any],
    margin_metres: float = 2.0,
    stale_margin_metres: float = 5.0,
    stale_seconds_limit: float = 60.0,
    min_bbox_height_px: float = 55.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop observations outside the calibrated pitch or below the bbox height floor.

    Fresh calibrations use a tight 2 m margin: sideline personnel (coaches, staff,
    ball kids) typically stand well outside that distance, but a 5 m margin let them
    register as "on pitch" and contaminate downstream jersey-color team clustering.
    Stale calibrations within 60 s use a looser 5 m margin to reduce false drops from
    camera drift. Older stale calibrations are treated as too unreliable for
    filtering, so those observations pass through unchanged.
    """

    diagnostics = _initial_pitch_mask_diagnostics(
        margin_metres,
        stale_margin_metres,
        stale_seconds_limit,
        min_bbox_height_px,
    )
    filtered: list[dict[str, Any]] = []
    kept_heights: list[float] = []
    dropped_heights: list[float] = []

    for track in tracks:
        decision = _classify_track_for_pitch_mask(
            track,
            calibration_set,
            margin_metres,
            stale_margin_metres,
            stale_seconds_limit,
            min_bbox_height_px,
        )
        _record_pitch_mask_decision(diagnostics, decision, kept_heights, dropped_heights)
        if not decision.status.startswith("dropped_"):
            filtered.append(track)

    diagnostics["kept_bbox_height_px"] = _height_stats(kept_heights)
    diagnostics["dropped_bbox_height_px"] = _height_stats(dropped_heights)
    return filtered, diagnostics


def annotate_tracks_with_pitch_mask(
    tracks: Iterable[dict[str, Any]],
    calibration_set: dict[str, Any],
    margin_metres: float = 2.0,
    stale_margin_metres: float = 5.0,
    stale_seconds_limit: float = 60.0,
    min_bbox_height_px: float = 55.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return all observations with a pitch-mask status tag and diagnostics."""

    diagnostics = _initial_pitch_mask_diagnostics(
        margin_metres,
        stale_margin_metres,
        stale_seconds_limit,
        min_bbox_height_px,
    )
    annotated: list[dict[str, Any]] = []
    kept_heights: list[float] = []
    dropped_heights: list[float] = []

    for track in tracks:
        decision = _classify_track_for_pitch_mask(
            track,
            calibration_set,
            margin_metres,
            stale_margin_metres,
            stale_seconds_limit,
            min_bbox_height_px,
        )
        _record_pitch_mask_decision(diagnostics, decision, kept_heights, dropped_heights)
        annotated_track = dict(track)
        annotated_track["pitch_mask_status"] = decision.status
        annotated.append(annotated_track)

    diagnostics["kept_bbox_height_px"] = _height_stats(kept_heights)
    diagnostics["dropped_bbox_height_px"] = _height_stats(dropped_heights)
    return annotated, diagnostics


def pitch_grid_segments() -> list[tuple[tuple[float, float], tuple[float, float], str]]:
    segments = []
    for name, line in _pitch_geometry().LINE_CATALOG.items():
        start, end = line.segment()
        segments.append((start, end, name))
    return segments


def _overlay_grid_lines(
    width: int,
    height: int,
    pitch_to_pixel,
    landmarks: Sequence[dict[str, Any]],
) -> tuple[list[_PlacedGridLine], dict[str, _OverlayFamilyDiagnostics]]:
    x_catalog = _overlay_line_catalog(landmarks, "x")
    y_catalog = _overlay_line_catalog(landmarks, "y")
    x_groups = _group_overlay_landmarks(landmarks, "x", catalog=x_catalog)
    y_groups = _group_overlay_landmarks(landmarks, "y", catalog=y_catalog)
    box = _overlay_clip_box(width, height)
    lines: list[_PlacedGridLine] = []
    diagnostics: dict[str, _OverlayFamilyDiagnostics] = {}

    x_lines, x_diagnostics = _overlay_family_grid_lines(
        "x",
        x_catalog,
        x_groups,
        pitch_to_pixel,
        box,
    )
    y_lines, y_diagnostics = _overlay_family_grid_lines(
        "y",
        y_catalog,
        y_groups,
        pitch_to_pixel,
        box,
    )
    lines.extend(x_lines)
    lines.extend(y_lines)
    diagnostics["x"] = x_diagnostics
    diagnostics["y"] = y_diagnostics
    return lines, diagnostics


def _overlay_family_grid_lines(
    axis: str,
    catalog: dict[str, Any],
    groups: dict[str, list[_OverlayAnchor]],
    pitch_to_pixel,
    box: tuple[float, float, float, float],
) -> tuple[list[_PlacedGridLine], _OverlayFamilyDiagnostics]:
    fits = {
        name: _fit_overlay_line(name, anchors)
        for name, anchors in groups.items()
        if len(anchors) >= 2
    }
    if fits:
        vanishing_point, vanishing_source, max_separation = _resolve_overlay_vanishing_point(
            axis,
            fits.values(),
            pitch_to_pixel,
        )
    else:
        vanishing_point, vanishing_source, max_separation = None, "raw", None
    placed: list[_PlacedGridLine] = []

    for name, line in catalog.items():
        anchors = groups.get(name, [])
        visible_spans = _visible_overlay_spans(line, pitch_to_pixel, box)
        if not visible_spans:
            continue

        if len(anchors) >= 2 and name in fits:
            mobius_map = _fit_overlay_mobius_map(fits[name], anchors, vanishing_point)
            fitted_segments = (
                _mobius_visible_segments(fits[name], mobius_map, visible_spans, box)
                if mobius_map is not None
                else ()
            )
            for start, end in fitted_segments:
                placed.append(_PlacedGridLine(name, start, end, mobius_map.method))
        else:
            method = "raw_visible_span" if anchors else "raw_visible_span_unanchored"
            for span in visible_spans:
                segment = _clip_segment_to_box(span.start, span.end, box)
                if segment is not None:
                    placed.append(_PlacedGridLine(name, segment[0], segment[1], method))

    return placed, _OverlayFamilyDiagnostics(
        axis=axis,
        vanishing_point=vanishing_point,
        vanishing_source=vanishing_source,
        max_line_separation_degrees=max_separation,
    )


def _overlay_line_catalog(
    landmarks: Sequence[dict[str, Any]],
    axis: str,
) -> dict[str, Any]:
    pitch_geometry = _pitch_geometry()
    catalog = dict(pitch_geometry.X_LINES if axis == "x" else pitch_geometry.Y_LINES)
    if axis != "x":
        return catalog

    for landmark in landmarks:
        line_name = landmark.get("x_line")
        if line_name not in pitch_geometry.DEAD_BALL_X_LINE_NAMES:
            continue
        try:
            coordinate = float((landmark.get("pitch") or {})["x"])
        except (KeyError, TypeError, ValueError):
            continue
        catalog[str(line_name)] = pitch_geometry.PitchLine(
            str(line_name),
            "x",
            coordinate,
            "Dead-ball line A" if line_name == pitch_geometry.DEAD_BALL_LINE_A else "Dead-ball line B",
        )
    return catalog


def _group_overlay_landmarks(
    landmarks: Sequence[dict[str, Any]],
    axis: str,
    *,
    catalog: dict[str, Any] | None = None,
) -> dict[str, list[_OverlayAnchor]]:
    pitch_geometry = _pitch_geometry()
    if catalog is None:
        catalog = _overlay_line_catalog(landmarks, axis)
    line_key = "x_line" if axis == "x" else "y_line"
    position_key = "y" if axis == "x" else "x"
    groups: dict[str, list[_OverlayAnchor]] = {}

    for landmark in landmarks:
        line_name = landmark.get(line_key)
        if line_name not in catalog:
            continue
        pixel = landmark.get("pixel") or {}
        pitch = landmark.get("pitch") or {}
        try:
            point = (float(pixel["x"]), float(pixel["y"]))
            position = float(pitch[position_key])
        except (KeyError, TypeError, ValueError):
            continue
        groups.setdefault(str(line_name), []).append(_OverlayAnchor(point, position))

    return groups


def _fit_overlay_line(name: str, anchors: Sequence[_OverlayAnchor]) -> _FittedOverlayLine:
    """Fit exact two-point lines, or TLS/SVD lines for larger anchor sets."""

    np = _np()
    points = np.array([anchor.pixel for anchor in anchors], dtype=float)
    positions = np.array([anchor.position for anchor in anchors], dtype=float)
    centroid = points.mean(axis=0)

    if len(anchors) == 2:
        delta = points[1] - points[0]
        norm = float(np.linalg.norm(delta))
        if norm <= OVERLAY_GEOMETRY_EPSILON:
            raise ValueError(f"Cannot fit overlay line {name!r} from duplicate pixel points")
        direction = delta / norm
    else:
        _u, _s, vh = np.linalg.svd(points - centroid)
        direction = vh[0]

    direction_norm = float(np.linalg.norm(direction))
    if direction_norm <= OVERLAY_GEOMETRY_EPSILON:
        raise ValueError(f"Cannot fit overlay line {name!r} from degenerate pixel points")
    direction = direction / direction_norm
    normal = np.array([-direction[1], direction[0]], dtype=float)
    rho = float(centroid @ normal)
    return _FittedOverlayLine(
        name=name,
        direction=(float(direction[0]), float(direction[1])),
        normal=(float(normal[0]), float(normal[1])),
        offset=-rho,
    )


def _visible_overlay_spans(
    pitch_line: Any,
    pitch_to_pixel,
    box: tuple[float, float, float, float],
) -> list[_VisibleOverlaySpan]:
    np = _np()
    h = np.array(pitch_to_pixel, dtype=float)
    start, end = pitch_line.segment()
    extent = (start[1], end[1]) if pitch_line.axis == "x" else (start[0], end[0])
    t_values = np.linspace(float(extent[0]), float(extent[1]), OVERLAY_VISIBLE_SPAN_SAMPLE_COUNT)
    if pitch_line.axis == "x":
        pitch_points = np.column_stack([np.full(len(t_values), float(pitch_line.coordinate)), t_values])
    else:
        pitch_points = np.column_stack([t_values, np.full(len(t_values), float(pitch_line.coordinate))])
    homogeneous = np.column_stack([pitch_points, np.ones(len(t_values))])
    projected_h = homogeneous @ h.T
    denominators = projected_h[:, 2]

    spans: list[_VisibleOverlaySpan] = []
    current: list[tuple[float, tuple[float, float]]] = []
    previous_sign: int | None = None

    for idx, t_value in enumerate(t_values):
        denominator = float(denominators[idx])
        sign = _denominator_sign(denominator)
        if previous_sign is not None and (sign is None or sign != previous_sign):
            _append_visible_span(spans, current)
            current = []

        point: tuple[float, float] | None = None
        if sign is not None:
            x = float(projected_h[idx, 0] / denominator)
            y = float(projected_h[idx, 1] / denominator)
            if _finite_pixel_pair((x, y)) and _point_in_box((x, y), box):
                point = (x, y)

        if point is None:
            _append_visible_span(spans, current)
            current = []
        else:
            current.append((float(t_value), point))
        previous_sign = sign

    _append_visible_span(spans, current)
    return spans


def _append_visible_span(
    spans: list[_VisibleOverlaySpan],
    samples: Sequence[tuple[float, tuple[float, float]]],
) -> None:
    if len(samples) < 2:
        return
    spans.append(
        _VisibleOverlaySpan(
            t_start=float(samples[0][0]),
            t_end=float(samples[-1][0]),
            start=samples[0][1],
            end=samples[-1][1],
        )
    )


def _denominator_sign(value: float) -> int | None:
    if not math.isfinite(value) or abs(value) <= OVERLAY_GEOMETRY_EPSILON:
        return None
    return 1 if value > 0.0 else -1


def _fit_overlay_mobius_map(
    fit: _FittedOverlayLine,
    anchors: Sequence[_OverlayAnchor],
    vanishing_point: tuple[float, float, float] | None,
) -> _OverlayMobiusMap | None:
    if len(anchors) < 2:
        return None
    ordered = sorted(anchors, key=lambda anchor: anchor.position)
    first = ordered[0]
    last = ordered[-1]
    if abs(last.position - first.position) <= OVERLAY_GEOMETRY_EPSILON:
        return None

    direction = fit.direction
    along_1 = direction[0] * first.pixel[0] + direction[1] * first.pixel[1]
    along_2 = direction[0] * last.pixel[0] + direction[1] * last.pixel[1]
    t_1 = float(first.position)
    t_2 = float(last.position)
    vp_pixel = _homogeneous_pixel(vanishing_point)

    if vp_pixel is None:
        slope = (along_2 - along_1) / (t_2 - t_1)
        intercept = along_1 - slope * t_1
        return _OverlayMobiusMap(float(slope), float(intercept), 0.0, "fit_affine_infinite_vp")

    np = _np()
    along_inf = direction[0] * vp_pixel[0] + direction[1] * vp_pixel[1]
    matrix = np.array(
        [
            [t_1 * (along_1 - along_inf), -1.0],
            [t_2 * (along_2 - along_inf), -1.0],
        ],
        dtype=float,
    )
    rhs = np.array([-along_1, -along_2], dtype=float)
    try:
        c, b = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        return None
    a = c * along_inf
    if not all(math.isfinite(float(value)) for value in (a, b, c)):
        return None
    return _OverlayMobiusMap(float(a), float(b), float(c), "fit_mobius_vp")


def _mobius_visible_segments(
    fit: _FittedOverlayLine,
    mobius_map: _OverlayMobiusMap,
    visible_spans: Sequence[_VisibleOverlaySpan],
    box: tuple[float, float, float, float],
) -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for span in visible_spans:
        for t_start, t_end in _mobius_safe_intervals(span.t_start, span.t_end, mobius_map.c):
            start = _mobius_point_at(fit, mobius_map, t_start)
            end = _mobius_point_at(fit, mobius_map, t_end)
            if start is None or end is None:
                continue
            segment = _clip_segment_to_box(start, end, box)
            if segment is not None:
                segments.append(segment)
    return tuple(segments)


def _mobius_safe_intervals(t_start: float, t_end: float, c: float) -> tuple[tuple[float, float], ...]:
    low, high = sorted((float(t_start), float(t_end)))
    if high - low <= OVERLAY_GEOMETRY_EPSILON:
        return ()
    if abs(c) <= OVERLAY_GEOMETRY_EPSILON:
        return ((low, high),)

    pole = -1.0 / c
    guard = OVERLAY_MOBIUS_DENOMINATOR_EPSILON / abs(c)
    invalid_low = pole - guard
    invalid_high = pole + guard
    intervals: list[tuple[float, float]] = []

    left = (low, min(high, invalid_low))
    right = (max(low, invalid_high), high)
    for interval in (left, right):
        if interval[1] - interval[0] > OVERLAY_GEOMETRY_EPSILON:
            intervals.append(interval)
    if not intervals and not (low <= pole <= high):
        intervals.append((low, high))
    return tuple(intervals)


def _mobius_point_at(
    fit: _FittedOverlayLine,
    mobius_map: _OverlayMobiusMap,
    position: float,
) -> tuple[float, float] | None:
    denominator = mobius_map.c * position + 1.0
    if abs(denominator) <= OVERLAY_GEOMETRY_EPSILON:
        return None
    along = (mobius_map.a * position + mobius_map.b) / denominator
    if not math.isfinite(along):
        return None
    rho = -fit.offset
    return (
        fit.direction[0] * along + fit.normal[0] * rho,
        fit.direction[1] * along + fit.normal[1] * rho,
    )


def _resolve_overlay_vanishing_point(
    axis: str,
    fits: Iterable[_FittedOverlayLine],
    pitch_to_pixel,
) -> tuple[tuple[float, float, float], str, float | None]:
    fit_list = list(fits)
    max_separation = _max_pairwise_line_separation_degrees(fit_list)
    if len(fit_list) >= 2 and (
        max_separation is not None
        and max_separation >= VANISHING_POINT_MIN_LINE_SEPARATION_DEGREES
    ):
        np = _np()
        rows = np.array([fit.coefficients for fit in fit_list], dtype=float)
        _u, _s, vh = np.linalg.svd(rows)
        candidate = _normalize_homogeneous_point(vh[-1])
        return candidate, "data", max_separation
    return _homography_vanishing_point(axis, pitch_to_pixel), "homography", max_separation


def _max_pairwise_line_separation_degrees(fits: Sequence[_FittedOverlayLine]) -> float | None:
    if len(fits) < 2:
        return None
    max_separation = 0.0
    for idx, first in enumerate(fits[:-1]):
        first_direction = first.direction
        for second in fits[idx + 1 :]:
            dot = abs(first_direction[0] * second.direction[0] + first_direction[1] * second.direction[1])
            dot = min(1.0, max(-1.0, dot))
            max_separation = max(max_separation, math.degrees(math.acos(dot)))
    return max_separation


def _homography_vanishing_point(axis: str, pitch_to_pixel) -> tuple[float, float, float]:
    np = _np()
    h = np.array(pitch_to_pixel, dtype=float)
    direction = np.array([0.0, 1.0, 0.0] if axis == "x" else [1.0, 0.0, 0.0], dtype=float)
    return _normalize_homogeneous_point(h @ direction)


def _normalize_homogeneous_point(point) -> tuple[float, float, float]:
    np = _np()
    values = np.array(point, dtype=float).reshape(3)
    norm = float(np.linalg.norm(values))
    if norm <= OVERLAY_GEOMETRY_EPSILON:
        return (0.0, 0.0, 0.0)
    values = values / norm
    return (float(values[0]), float(values[1]), float(values[2]))


def _homogeneous_pixel(point: tuple[float, float, float] | None) -> tuple[float, float] | None:
    if point is None or abs(point[2]) <= OVERLAY_GEOMETRY_EPSILON:
        return None
    x = float(point[0] / point[2])
    y = float(point[1] / point[2])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def _overlay_clip_box(width: int, height: int) -> tuple[float, float, float, float]:
    return (
        -OVERLAY_VISIBLE_MARGIN_FRAME_FRACTION * width,
        -OVERLAY_VISIBLE_MARGIN_FRAME_FRACTION * height,
        (1.0 + OVERLAY_VISIBLE_MARGIN_FRAME_FRACTION) * width,
        (1.0 + OVERLAY_VISIBLE_MARGIN_FRAME_FRACTION) * height,
    )


def _clip_segment_to_box(
    start: tuple[float, float],
    end: tuple[float, float],
    box: tuple[float, float, float, float],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    x_min, y_min, x_max, y_max = box
    x0, y0 = start
    x1, y1 = end
    dx = x1 - x0
    dy = y1 - y0
    t0 = 0.0
    t1 = 1.0

    for p, q in (
        (-dx, x0 - x_min),
        (dx, x_max - x0),
        (-dy, y0 - y_min),
        (dy, y_max - y0),
    ):
        if abs(p) <= OVERLAY_GEOMETRY_EPSILON:
            if q < 0:
                return None
            continue
        ratio = q / p
        if p < 0:
            if ratio > t1:
                return None
            t0 = max(t0, ratio)
        else:
            if ratio < t0:
                return None
            t1 = min(t1, ratio)

    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


def _point_distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _point_in_box(point: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
    x_min, y_min, x_max, y_max = box
    return (
        x_min - OVERLAY_GEOMETRY_EPSILON <= point[0] <= x_max + OVERLAY_GEOMETRY_EPSILON
        and y_min - OVERLAY_GEOMETRY_EPSILON <= point[1] <= y_max + OVERLAY_GEOMETRY_EPSILON
    )


def _finite_pixel_pair(point) -> bool:
    return math.isfinite(float(point[0])) and math.isfinite(float(point[1]))


def _entry_for_overlay(calibration: dict[str, Any]) -> dict[str, Any] | None:
    if "homography" in calibration:
        return calibration
    entries = calibration.get("calibrations") or []
    return entries[0] if entries else None


def _pitch_to_pixel_homography(calibration: dict[str, Any]):
    entry = _entry_for_overlay(calibration)
    if entry is not None:
        return entry["homography"]["pitch_to_pixel"]
    return calibration["pitch_to_pixel_homography"]


def _overlay_landmarks(calibration: dict[str, Any]) -> list[dict[str, Any]]:
    entry = _entry_for_overlay(calibration)
    if entry is not None:
        landmarks = list(entry.get("landmarks_used", []))
        for measurement in entry.get("dead_ball_measurements", []):
            projected_pitch = measurement.get("projected_pitch") or {}
            if "x" not in projected_pitch:
                continue
            overlay_measurement = dict(measurement)
            overlay_measurement["pitch"] = {
                "x": float(projected_pitch["x"]),
                "y": float(measurement["expected_pitch_y"]),
            }
            landmarks.append(overlay_measurement)
        return landmarks
    return list(calibration.get("landmarks", []))


def draw_grid_overlay_on_frame(frame, calibration: dict[str, Any]):
    """Return a copy of frame with the projected pitch grid and landmarks drawn on it."""

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for grid overlay rendering.") from exc

    overlay = frame.copy()
    height, width = overlay.shape[:2]
    pitch_to_pixel = _pitch_to_pixel_homography(calibration)
    landmarks = _overlay_landmarks(calibration)
    grid_lines, _diagnostics = _overlay_grid_lines(width, height, pitch_to_pixel, landmarks)
    for grid_line in grid_lines:
        cv2.line(
            overlay,
            (int(round(grid_line.start[0])), int(round(grid_line.start[1]))),
            (int(round(grid_line.end[0])), int(round(grid_line.end[1]))),
            (0, 255, 255),
            3,
            cv2.LINE_AA,
        )
    for landmark in landmarks:
        pixel = landmark["pixel"]
        cv2.circle(overlay, (int(pixel["x"]), int(pixel["y"])), 5, (0, 0, 255), -1)
    return overlay


def render_grid_overlay(
    calibration: dict[str, Any],
    output_png: str | Path,
    frame=None,
    canvas_size: tuple[int, int] | None = None,
) -> Path:
    """Draw the projected pitch grid onto a frame, or a blank canvas fallback."""

    output = Path(output_png)
    output.parent.mkdir(parents=True, exist_ok=True)
    pitch_to_pixel = _pitch_to_pixel_homography(calibration)
    landmarks = _overlay_landmarks(calibration)

    try:
        import cv2  # type: ignore
    except ImportError:
        cv2 = None

    if frame is not None and cv2 is not None:
        overlay = draw_grid_overlay_on_frame(frame, calibration)
        if not cv2.imwrite(str(output), overlay):
            raise RuntimeError(f"Failed to write overlay PNG: {output}")
        return output

    if canvas_size is None:
        meta = calibration.get("video_metadata", {})
        width = int(meta.get("width") or 1280)
        height = int(meta.get("height") or 720)
    else:
        width, height = canvas_size
    _render_grid_overlay_png_fallback(width, height, pitch_to_pixel, output, landmarks)
    return output


def _render_grid_overlay_png_fallback(
    width: int,
    height: int,
    pitch_to_pixel,
    output: Path,
    landmarks: Sequence[dict[str, Any]],
) -> None:
    pixels = bytearray([36, 96, 67] * width * height)

    def put_pixel(x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < width and 0 <= y < height:
            idx = (y * width + x) * 3
            pixels[idx : idx + 3] = bytes(color)

    def draw_line(a: tuple[float, float], b: tuple[float, float], color: tuple[int, int, int]) -> None:
        x0, y0 = (int(round(a[0])), int(round(a[1])))
        x1, y1 = (int(round(b[0])), int(round(b[1])))
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            for oy in range(-2, 3):
                for ox in range(-2, 3):
                    if ox * ox + oy * oy <= 4:
                        put_pixel(x0 + ox, y0 + oy, color)
            if x0 == x1 and y0 == y1:
                break
            twice_err = 2 * err
            if twice_err >= dy:
                err += dy
                x0 += sx
            if twice_err <= dx:
                err += dx
                y0 += sy

    grid_lines, _diagnostics = _overlay_grid_lines(width, height, pitch_to_pixel, landmarks)
    for grid_line in grid_lines:
        draw_line(grid_line.start, grid_line.end, (255, 224, 64))

    _write_rgb_png(output, width, height, bytes(pixels))


def _write_rgb_png(path: Path, width: int, height: int, rgb: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    rows = [b"\x00" + rgb[y * width * 3 : (y + 1) * width * 3] for y in range(height)]
    payload = b"".join(rows)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(payload, level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _prompt_line_selection(axis_name: str, names: Sequence[str]) -> tuple[str, ...]:
    print(f"Available {axis_name}-lines:")
    for name in names:
        print(f"  {name}")
    value = input(f"Visible {axis_name}-lines, comma-separated: ").strip()
    return parse_line_names(value)


def run_interactive_calibration(
    video_path: str | Path,
    output_json: str | Path,
    overlay_png: str | Path | None,
    frame_index: int = 0,
    display_width: int = 1600,
    x_line_names: Sequence[str] | None = None,
    y_line_names: Sequence[str] | None = None,
    extra_point_names: Sequence[str] | None = None,
    start_time_seconds: float = 0.0,
    end_time_seconds: float = 0.0,
    frame_time_seconds: float | None = None,
    in_goal_depth_a_m: float | None = None,
    in_goal_depth_b_m: float | None = None,
) -> dict[str, Any]:
    pitch_geometry = _pitch_geometry()
    selected_x = tuple(x_line_names or _prompt_line_selection("x", pitch_geometry.available_line_names("x")))
    selected_y = tuple(y_line_names or _prompt_line_selection("y", pitch_geometry.available_line_names("y")))
    selected_extra = tuple(extra_point_names or ())

    output_path = Path(output_json)
    if output_path.exists():
        calibration_set = load_calibration(output_path)
    else:
        calibration_set = new_calibration_set(
            video_path,
            in_goal_depth_a_m=in_goal_depth_a_m,
            in_goal_depth_b_m=in_goal_depth_b_m,
        )
    coordinate_system = calibration_set.get("coordinate_system") or {}
    resolved_depth_a = (
        in_goal_depth_a_m
        if in_goal_depth_a_m is not None
        else coordinate_system.get("in_goal_depth_a_m")
    )
    resolved_depth_b = (
        in_goal_depth_b_m
        if in_goal_depth_b_m is not None
        else coordinate_system.get("in_goal_depth_b_m")
    )
    targets = selected_calibration_targets(
        selected_x,
        selected_y,
        selected_extra,
        in_goal_depth_a_m=resolved_depth_a,
        in_goal_depth_b_m=resolved_depth_b,
    )

    cv2 = _require_cv2()
    frame = load_frame(video_path, frame_index)
    height, width = frame.shape[:2]
    scale = min(1.0, display_width / width) if display_width else 1.0
    display_size = (int(width * scale), int(height * scale))
    clicks: list[tuple[float, float]] = []

    window_name = "videoAnalyst calibration"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(targets):
            clicks.append((x / scale, y / scale))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        display = cv2.resize(frame, display_size) if scale != 1.0 else frame.copy()
        for idx, (x, y) in enumerate(clicks):
            dx, dy = int(round(x * scale)), int(round(y * scale))
            cv2.circle(display, (dx, dy), 5, (0, 0, 255), -1)
            cv2.putText(display, str(idx + 1), (dx + 8, dy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        if len(clicks) < len(targets):
            prompt = f"{len(clicks) + 1}/{len(targets)}: {targets[len(clicks)].name}"
        else:
            prompt = "All landmarks selected. Press Enter to save, u to undo, r to reset, q to quit."
        cv2.putText(display, prompt, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(window_name, display)

        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            cv2.destroyWindow(window_name)
            raise RuntimeError("Calibration cancelled")
        if key == ord("u") and clicks:
            clicks.pop()
        if key == ord("r"):
            clicks.clear()
        if key in (13, 10) and len(clicks) == len(targets):
            break

    cv2.destroyWindow(window_name)
    if len(clicks) != len(targets):
        raise RuntimeError(f"Expected {len(targets)} landmarks, got {len(clicks)}")

    metadata = probe_video(video_path)
    fps = metadata.fps or 25.0
    frame_time = frame_time_seconds if frame_time_seconds is not None else frame_index / fps
    resolved_landmarks: list[Landmark] = []
    resolved_pixels: list[tuple[float, float]] = []
    deferred_landmarks: list[DeferredLandmark] = []
    deferred_pixels: list[tuple[float, float]] = []
    for target, pixel in zip(targets, clicks, strict=True):
        if isinstance(target, DeferredLandmark):
            deferred_landmarks.append(target)
            deferred_pixels.append(pixel)
        else:
            resolved_landmarks.append(target)
            resolved_pixels.append(pixel)

    entry = build_calibration_entry(
        resolved_pixels,
        resolved_landmarks,
        frame_index=frame_index,
        frame_time_seconds=frame_time,
        start_time_seconds=start_time_seconds,
        end_time_seconds=end_time_seconds,
    )
    entry["selected_x_lines"] = list(selected_x)
    entry["selected_y_lines"] = list(selected_y)
    if selected_extra:
        entry["extra_points"] = list(selected_extra)
    if deferred_landmarks:
        entry["dead_ball_measurements"] = build_dead_ball_measurements(
            deferred_landmarks,
            deferred_pixels,
            entry["homography"]["pixel_to_pitch"],
        )
    _merge_in_goal_depth_metadata(
        calibration_set,
        in_goal_depth_a_m=in_goal_depth_a_m,
        in_goal_depth_b_m=in_goal_depth_b_m,
    )
    append_calibration_entry(calibration_set, entry)
    refresh_dead_ball_depth_metadata(calibration_set)
    save_calibration(calibration_set, output_json)
    if overlay_png:
        render_grid_overlay(entry, overlay_png, frame=frame)
    return calibration_set


def scan_camera_motion(
    video_path: str | Path,
    *,
    sample_fps: float = 1.0,
    start_seconds: float = 0.0,
    duration_seconds: float | None = None,
    threshold: float | None = None,
    min_gap_seconds: float = 12.0,
) -> dict[str, Any]:
    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")
    if start_seconds < 0:
        raise ValueError("start_seconds must be non-negative")
    if min_gap_seconds < 0:
        raise ValueError("min_gap_seconds must be non-negative")

    cv2 = _require_cv2()
    np = _np()
    metadata = probe_video(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = metadata.fps or float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    end_seconds = start_seconds + duration_seconds if duration_seconds is not None else metadata.duration_seconds
    if end_seconds is None:
        raise ValueError("duration_seconds is required when video duration is unavailable")

    timestamps: list[float] = []
    scores: list[float] = []
    prev_gray = None
    prev_timestamp = None
    next_sample_time = start_seconds
    try:
        while next_sample_time <= end_seconds + 1e-9:
            frame_index = int(round(next_sample_time * source_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            if prev_gray is not None and prev_timestamp is not None:
                diff = cv2.absdiff(gray, prev_gray)
                score = float(np.mean(diff) / 255.0)
                timestamps.append(float(next_sample_time))
                scores.append(score)

            prev_gray = gray
            prev_timestamp = next_sample_time
            next_sample_time += 1.0 / sample_fps
    finally:
        cap.release()

    if not scores:
        return {
            "video_path": str(video_path),
            "start_seconds": start_seconds,
            "duration_seconds": duration_seconds,
            "sample_fps": sample_fps,
            "threshold": threshold if threshold is not None else 0.0,
            "candidates": [],
            "scores": [],
        }

    score_array = np.array(scores, dtype=float)
    if threshold is None:
        median = float(np.median(score_array))
        mad = float(np.median(np.abs(score_array - median)))
        threshold = max(0.06, median + 3.0 * mad)

    candidates = []
    last_selected = -math.inf
    for idx, (timestamp, score) in enumerate(zip(timestamps, scores, strict=True)):
        if score < threshold:
            continue
        prev_score = scores[idx - 1] if idx > 0 else -math.inf
        next_score = scores[idx + 1] if idx + 1 < len(scores) else -math.inf
        if score < prev_score or score < next_score:
            continue
        if timestamp - last_selected < min_gap_seconds:
            continue
        candidates.append(
            {
                "timestamp_seconds": round(timestamp, 3),
                "previous_timestamp_seconds": round(timestamp - (1.0 / sample_fps), 3),
                "motion_score": round(score, 6),
            }
        )
        last_selected = timestamp

    return {
        "video_path": str(video_path),
        "start_seconds": start_seconds,
        "duration_seconds": duration_seconds,
        "sample_fps": sample_fps,
        "threshold": round(float(threshold), 6),
        "heuristic": "mean grayscale frame-difference at 320x180, adaptive threshold, local maxima, min-gap suppression",
        "candidates": candidates,
        "scores": [
            {"timestamp_seconds": round(timestamp, 3), "motion_score": round(score, 6)}
            for timestamp, score in zip(timestamps, scores, strict=True)
        ],
    }


def parse_canvas_size(value: str) -> tuple[int, int]:
    match = value.lower().split("x", maxsplit=1)
    if len(match) != 2:
        raise argparse.ArgumentTypeError("Canvas size must be WIDTHxHEIGHT")
    width, height = (int(part) for part in match)
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("Canvas dimensions must be positive")
    return width, height


def parse_test_points(value: str) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for item in value.split(";"):
        x_text, y_text = item.split(",", maxsplit=1)
        points.append((float(x_text), float(y_text)))
    return points


def parse_line_names(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    return tuple(name.strip() for name in value.split(",") if name.strip())


def parse_intersection_names(value: str | None) -> tuple[str, ...]:
    names = parse_line_names(value)
    try:
        _pitch_geometry().explicit_intersection_points(names)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return names


def parse_landmark_names(value: str | None) -> tuple[str, ...]:
    names = parse_line_names(value)
    try:
        _pitch_geometry().validate_explicit_landmark_names(names)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return names


def default_calibration_path(video_path: Path, suffix: str = "calibration-set") -> Path:
    return video_path.with_name(f"{video_path.stem}.{suffix}.json")


def default_overlay_path(video_path: Path, suffix: str = "calibration-grid") -> Path:
    return Path("output") / "calibration" / f"{video_path.stem}.{suffix}.png"


def default_motion_path(video_path: Path) -> Path:
    return Path("output") / "calibration" / f"{video_path.stem}.camera-motion-candidates.json"


def propagate_and_save(
    calibration_path: str | Path,
    video_path: str | Path,
    output_path: str | Path | None = None,
    **propagation_kwargs: Any,
) -> Path:
    """Load a calibration set, densify it via optical-flow propagation, and save it.

    Imports `calibration_flow` locally: that module imports several names from this
    one (`Landmark`, `build_calibration_entry`, ...), so importing it back here at
    module load time would create a circular import. Deferring the import to call
    time avoids that without restructuring either module.
    """

    from . import calibration_flow

    calibration_set = load_calibration(calibration_path)
    propagated = calibration_flow.propagate_calibration_via_optical_flow(
        calibration_set, video_path, **{k: v for k, v in propagation_kwargs.items() if v is not None}
    )
    destination = Path(output_path) if output_path is not None else Path(calibration_path)
    return save_calibration(propagated, destination)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate rugby pitch homographies.")
    parser.add_argument("video", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true", help="Open the click-based calibration UI.")
    mode.add_argument("--test-mode", action="store_true", help="Use synthetic pixel landmarks for a smoke test.")
    mode.add_argument(
        "--flag-camera-motion",
        action="store_true",
        help="Scan sampled frames and output candidate timestamps for recalibration.",
    )
    mode.add_argument(
        "--propagate-optical-flow",
        action="store_true",
        help=(
            "Densify an existing calibration set by tracking its manually-clicked "
            "landmark pixels via optical flow between anchors."
        ),
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        help="Existing calibration-set JSON to densify (required with --propagate-optical-flow).",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        help="Native frames between propagated entries (default: ~0.25s of video).",
    )
    parser.add_argument("--fb-error-threshold-px", type=float, default=2.0)
    parser.add_argument("--min-tracked-points", type=int, default=4)
    parser.add_argument("--rms-error-threshold-m", type=float, default=1.5)
    parser.add_argument(
        "--extend-beyond-anchors-seconds",
        type=float,
        default=0.0,
        help=(
            "Opt in to extending propagation past the first/last anchor with no "
            "upcoming human click to fall back on, using automatic landmark "
            "re-detection when tracking is lost. 0 (default) disables this."
        ),
    )
    parser.add_argument("--redetect-search-radius-px", type=float, default=30.0)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--overlay-png", type=Path)
    parser.add_argument("--frame-index", type=int)
    parser.add_argument("--timestamp-seconds", type=float)
    parser.add_argument("--start-time-seconds", type=float)
    parser.add_argument("--end-time-seconds", type=float)
    parser.add_argument("--x-lines", help="Comma-separated visible x-line names.")
    parser.add_argument("--y-lines", help="Comma-separated visible y-line names.")
    parser.add_argument(
        "--in-goal-depth-a-m",
        type=float,
        help=(
            "Optional known in-goal depth beyond goal line A. When omitted, "
            "dead_ball_line_a endpoints are measured after fitting the homography."
        ),
    )
    parser.add_argument(
        "--in-goal-depth-b-m",
        type=float,
        help=(
            "Optional known in-goal depth beyond goal line B. When omitted, "
            "dead_ball_line_b endpoints are measured after fitting the homography."
        ),
    )
    parser.add_argument(
        "--extra-points",
        type=parse_landmark_names,
        help=(
            "Comma-separated explicit <x_line>_x_<y_line> intersections or named "
            "point landmarks to add. Goalpost options: "
            "goal_post_a, goal_post_b, goal_post_c, goal_post_d."
        ),
    )
    parser.add_argument("--display-width", type=int, default=1600)
    parser.add_argument("--canvas-size", type=parse_canvas_size)
    parser.add_argument("--test-points", type=parse_test_points)
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--motion-threshold", type=float)
    parser.add_argument("--min-gap-seconds", type=float, default=12.0)
    return parser


def _frame_args(video_path: Path, frame_index: int | None, timestamp_seconds: float | None) -> tuple[int, float]:
    if timestamp_seconds is not None:
        return frame_index_for_timestamp(video_path, timestamp_seconds), float(timestamp_seconds)
    resolved_index = 0 if frame_index is None else frame_index
    metadata = probe_video(video_path)
    fps = metadata.fps or 25.0
    return resolved_index, resolved_index / fps


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.flag_camera_motion:
        output_json = args.output_json or default_motion_path(args.video)
        result = scan_camera_motion(
            args.video,
            sample_fps=args.sample_fps,
            start_seconds=args.start_seconds,
            duration_seconds=args.duration_seconds,
            threshold=args.motion_threshold,
            min_gap_seconds=args.min_gap_seconds,
        )
        save_calibration(result, output_json)
        print(f"Saved camera-motion candidates: {output_json}")
        print(json.dumps(result["candidates"], indent=2))
        return 0

    if args.propagate_optical_flow:
        if args.calibration_json is None:
            raise SystemExit("--propagate-optical-flow requires --calibration-json")
        output_json = args.output_json or args.calibration_json
        propagate_and_save(
            args.calibration_json,
            args.video,
            output_json,
            frame_stride=args.frame_stride,
            fb_error_threshold_px=args.fb_error_threshold_px,
            min_tracked_points=args.min_tracked_points,
            rms_error_threshold_m=args.rms_error_threshold_m,
            extend_beyond_anchors_seconds=args.extend_beyond_anchors_seconds,
            redetect_search_radius_px=args.redetect_search_radius_px,
        )
        print(f"Saved densified calibration set: {output_json}")
        return 0

    output_json = args.output_json or default_calibration_path(
        args.video,
        suffix="calibration-set.test" if args.test_mode else "calibration-set",
    )
    overlay_png = args.overlay_png or default_overlay_path(
        args.video,
        suffix="calibration-grid.test" if args.test_mode else "calibration-grid",
    )
    frame_index, frame_time = _frame_args(args.video, args.frame_index, args.timestamp_seconds)
    start_time = args.start_time_seconds if args.start_time_seconds is not None else frame_time
    end_time = args.end_time_seconds if args.end_time_seconds is not None else start_time
    x_lines = parse_line_names(args.x_lines) or DEFAULT_TEST_X_LINES
    y_lines = parse_line_names(args.y_lines) or DEFAULT_TEST_Y_LINES
    extra_points = args.extra_points or ()

    if args.test_mode:
        landmarks = selected_landmarks(
            x_lines,
            y_lines,
            extra_points,
            in_goal_depth_a_m=args.in_goal_depth_a_m,
            in_goal_depth_b_m=args.in_goal_depth_b_m,
        )
        frame = None
        canvas_size = args.canvas_size
        try:
            frame = load_frame(args.video, frame_index)
            height, width = frame.shape[:2]
            canvas_size = (width, height)
            print(f"Read frame {frame_index}: {width}x{height}")
        except RuntimeError as exc:
            metadata = probe_video(args.video)
            canvas_size = canvas_size or (metadata.width or 1280, metadata.height or 720)
            print(f"Frame read unavailable; using blank {canvas_size[0]}x{canvas_size[1]} canvas. Reason: {exc}")

        pixel_points = args.test_points or default_test_pixel_points(*canvas_size, landmarks=landmarks)
        if len(pixel_points) != len(landmarks):
            raise ValueError(f"Expected {len(landmarks)} test points for selected line intersections")
        calibration = build_calibration(
            args.video,
            pixel_points,
            frame_index=frame_index,
            landmarks=landmarks,
            start_time_seconds=start_time,
            end_time_seconds=end_time,
            frame_time_seconds=frame_time,
            in_goal_depth_a_m=args.in_goal_depth_a_m,
            in_goal_depth_b_m=args.in_goal_depth_b_m,
        )
        calibration["calibrations"][0]["selected_x_lines"] = list(x_lines)
        calibration["calibrations"][0]["selected_y_lines"] = list(y_lines)
        if extra_points:
            calibration["calibrations"][0]["extra_points"] = list(extra_points)
        save_calibration(calibration, output_json)
        render_grid_overlay(calibration, overlay_png, frame=frame, canvas_size=canvas_size)
        entry = calibration["calibrations"][0]
        print(f"Saved test calibration set: {output_json}")
        print(f"Saved grid overlay: {overlay_png}")
        print(f"Landmarks used: {len(landmarks)}")
        print(f"RMS reprojection error: {entry['rms_reprojection_error']:.6f} m")
        return 0

    calibration = run_interactive_calibration(
        args.video,
        output_json,
        overlay_png,
        frame_index=frame_index,
        display_width=args.display_width,
        x_line_names=parse_line_names(args.x_lines) or None,
        y_line_names=parse_line_names(args.y_lines) or None,
        extra_point_names=extra_points,
        start_time_seconds=start_time,
        end_time_seconds=end_time,
        frame_time_seconds=frame_time,
        in_goal_depth_a_m=args.in_goal_depth_a_m,
        in_goal_depth_b_m=args.in_goal_depth_b_m,
    )
    entry = calibration["calibrations"][-1]
    print(f"Saved calibration set: {output_json}")
    print(f"Saved grid overlay: {overlay_png}")
    print(f"Landmarks used: {len(entry['landmarks_used'])}")
    print(f"RMS reprojection error: {entry['rms_reprojection_error']:.6f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
