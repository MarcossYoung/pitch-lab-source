"""Deterministic pitch-calibration benchmark runner.

The prediction stage consumes only dataset and anchor inputs. Withheld annotations
are opened only after predictions have been written, keeping benchmark truth out of
the calibration pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Sequence

from .calibration import Landmark, build_calibration_entry
from .calibration_flow import propagate_calibration_via_optical_flow
from . import pitch_geometry


EXIT_SUCCESS = 0
EXIT_INVALID_INPUT = 2
EXIT_BENCHMARK_FAILED = 3
EXIT_RUNTIME_FAILURE = 4


class BenchmarkInputError(ValueError):
    """An input cannot be evaluated without changing human-authored benchmark data."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise BenchmarkInputError(f"{label.upper()}_NOT_FOUND", f"{label} not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkInputError(
            f"{label.upper()}_INVALID_JSON",
            f"Could not read {label} as JSON: {path}: {exc}",
        ) from exc
    if not isinstance(value, dict):
        raise BenchmarkInputError(
            f"{label.upper()}_INVALID_ROOT",
            f"{label} must contain a JSON object: {path}",
        )
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_number(value: Any, *, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise BenchmarkInputError("NON_FINITE_NUMBER", f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise BenchmarkInputError("NON_FINITE_NUMBER", f"{field} must be a finite number")
    return number


def _integer(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise BenchmarkInputError("INVALID_INTEGER", f"{field} must be an integer")
    try:
        integer = int(value)
    except (TypeError, ValueError) as exc:
        raise BenchmarkInputError("INVALID_INTEGER", f"{field} must be an integer") from exc
    if isinstance(value, float) and not value.is_integer():
        raise BenchmarkInputError("INVALID_INTEGER", f"{field} must be an integer")
    return integer


def _normalised_path(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _resolve_config_path(config_path: Path, value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise BenchmarkInputError("CONFIG_PATH_MISSING", f"{field} must be a non-empty path")
    path = Path(value)
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def _resolve_project_root(config_path: Path, config: dict[str, Any]) -> Path:
    value = config.get("project_root", "../..")
    return _resolve_config_path(config_path, value, field="project_root")


def _canonical_pitch(
    name: str,
    coordinate_system: dict[str, Any],
) -> tuple[float, float]:
    try:
        point = pitch_geometry.explicit_landmark_points(
            (name,),
            in_goal_depth_a_m=coordinate_system.get("in_goal_depth_a_m"),
            in_goal_depth_b_m=coordinate_system.get("in_goal_depth_b_m"),
        )[0]
    except (ValueError, IndexError) as exc:
        raise BenchmarkInputError("UNKNOWN_LANDMARK", f"Unknown landmark name: {name}") from exc
    return float(point.pitch_x), float(point.pitch_y)


def _validate_homography(value: Any, *, context: str) -> None:
    if not isinstance(value, dict):
        raise BenchmarkInputError("HOMOGRAPHY_MISSING", f"{context} homography is required")
    for direction in ("pixel_to_pitch", "pitch_to_pixel"):
        matrix = value.get(direction)
        if (
            not isinstance(matrix, list)
            or len(matrix) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in matrix)
        ):
            raise BenchmarkInputError(
                "HOMOGRAPHY_SHAPE_INVALID",
                f"{context} {direction} homography must be a 3x3 matrix",
            )
        for row_index, row in enumerate(matrix):
            for column_index, number in enumerate(row):
                _finite_number(
                    number,
                    field=f"{context}.homography.{direction}[{row_index}][{column_index}]",
                )


def _validate_landmarks(
    records: Any,
    *,
    context: str,
    coordinate_system: dict[str, Any],
    minimum_count: int,
) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        raise BenchmarkInputError("LANDMARKS_NOT_LIST", f"{context} landmarks must be a list")
    if len(records) < minimum_count:
        raise BenchmarkInputError(
            "TOO_FEW_LANDMARKS",
            f"{context} requires at least {minimum_count} landmarks; found {len(records)}",
        )

    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for offset, record in enumerate(records):
        if not isinstance(record, dict):
            raise BenchmarkInputError("INVALID_LANDMARK", f"{context}[{offset}] must be an object")
        name = record.get("name")
        if not isinstance(name, str) or not name:
            raise BenchmarkInputError("LANDMARK_NAME_MISSING", f"{context}[{offset}] has no landmark name")
        if name in seen:
            raise BenchmarkInputError("DUPLICATE_LANDMARK", f"{context} repeats landmark {name}")
        seen.add(name)

        pixel = record.get("pixel")
        pitch = record.get("pitch")
        if not isinstance(pixel, dict) or not isinstance(pitch, dict):
            raise BenchmarkInputError(
                "LANDMARK_COORDINATES_MISSING",
                f"{context} landmark {name} requires pixel and pitch coordinates",
            )
        _finite_number(pixel.get("x"), field=f"{context}.{name}.pixel.x")
        _finite_number(pixel.get("y"), field=f"{context}.{name}.pixel.y")
        pitch_x = _finite_number(pitch.get("x"), field=f"{context}.{name}.pitch.x")
        pitch_y = _finite_number(pitch.get("y"), field=f"{context}.{name}.pitch.y")
        expected_x, expected_y = _canonical_pitch(name, coordinate_system)
        if not math.isclose(pitch_x, expected_x, abs_tol=1e-6) or not math.isclose(
            pitch_y, expected_y, abs_tol=1e-6
        ):
            raise BenchmarkInputError(
                "LANDMARK_PITCH_MISMATCH",
                f"{context} landmark {name} has pitch ({pitch_x}, {pitch_y}); "
                f"expected ({expected_x}, {expected_y})",
            )
        if "_x_" in name:
            x_line, y_line = name.split("_x_", maxsplit=1)
            if record.get("x_line", x_line) != x_line or record.get("y_line", y_line) != y_line:
                raise BenchmarkInputError(
                    "LANDMARK_LINE_MISMATCH",
                    f"{context} landmark {name} has inconsistent x_line/y_line fields",
                )
        validated.append(record)
    return validated


def validate_dataset(dataset: dict[str, Any], *, project_root: Path) -> dict[str, Any]:
    clip_id = dataset.get("clip_id")
    if not isinstance(clip_id, str) or not clip_id:
        raise BenchmarkInputError("DATASET_CLIP_ID_MISSING", "dataset.clip_id is required")
    start = _finite_number(dataset.get("start_seconds"), field="dataset.start_seconds")
    end = _finite_number(dataset.get("end_seconds"), field="dataset.end_seconds")
    fps = _finite_number(dataset.get("source_fps"), field="dataset.source_fps")
    if start < 0 or end <= start:
        raise BenchmarkInputError("DATASET_INTERVAL_INVALID", "dataset interval must have 0 <= start < end")
    if fps <= 0:
        raise BenchmarkInputError("DATASET_FPS_INVALID", "dataset.source_fps must be positive")
    video_value = dataset.get("video_path")
    if not isinstance(video_value, str) or not video_value:
        raise BenchmarkInputError("DATASET_VIDEO_MISSING", "dataset.video_path is required")
    video_path = Path(video_value)
    if not video_path.is_absolute():
        video_path = project_root / video_path
    video_path = video_path.resolve()
    if not video_path.is_file():
        raise BenchmarkInputError("VIDEO_NOT_FOUND", f"dataset video not found: {video_path}")
    return {
        "clip_id": clip_id,
        "start_seconds": start,
        "end_seconds": end,
        "source_fps": fps,
        "video_path": video_path,
    }


def validate_full_match_anchors(
    data: dict[str, Any],
    *,
    dataset: dict[str, Any],
    project_root: Path,
    expected_frames: int,
    maximum_rms: float,
    required_landmarks: Sequence[str],
) -> dict[str, Any]:
    entries = data.get("calibrations")
    if not isinstance(entries, list):
        raise BenchmarkInputError("FULL_ANCHORS_MISSING", "full-match anchors require calibrations[]")
    if len(entries) != expected_frames:
        raise BenchmarkInputError(
            "FULL_ANCHOR_COUNT_MISMATCH",
            f"expected {expected_frames} full-match anchors; found {len(entries)}",
        )
    video_value = data.get("video_path")
    if not isinstance(video_value, str) or not video_value:
        raise BenchmarkInputError("FULL_ANCHOR_VIDEO_MISSING", "full-match anchors require video_path")
    video_path = Path(video_value)
    if not video_path.is_absolute():
        video_path = project_root / video_path
    if _normalised_path(video_path) != _normalised_path(dataset["video_path"]):
        raise BenchmarkInputError(
            "ANCHOR_VIDEO_MISMATCH",
            "full-match anchors and dataset reference different videos",
        )

    coordinate_system = data.get("coordinate_system")
    if not isinstance(coordinate_system, dict):
        raise BenchmarkInputError("COORDINATE_SYSTEM_MISSING", "full-match coordinate_system is required")
    seen_frames: set[int] = set()
    union: set[str] = set()
    for offset, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise BenchmarkInputError("INVALID_FULL_ANCHOR", f"full anchor {offset} must be an object")
        frame_index = _integer(entry.get("frame_index"), field=f"full anchor {offset}.frame_index")
        if frame_index in seen_frames:
            raise BenchmarkInputError("DUPLICATE_ANCHOR_FRAME", f"duplicate full anchor frame {frame_index}")
        seen_frames.add(frame_index)
        frame_time = _finite_number(
            entry.get("frame_time_seconds"), field=f"full anchor {offset}.frame_time_seconds"
        )
        if not math.isclose(
            frame_time,
            frame_index / dataset["source_fps"],
            abs_tol=0.5 / dataset["source_fps"],
        ):
            raise BenchmarkInputError(
                "ANCHOR_TIME_MISMATCH",
                f"full anchor frame {frame_index} time does not match source FPS",
            )
        _validate_homography(entry.get("homography"), context=f"full anchor frame {frame_index}")
        rms = _finite_number(entry.get("rms_reprojection_error"), field=f"full anchor {offset}.rms")
        if rms > maximum_rms:
            raise BenchmarkInputError(
                "ANCHOR_RMS_EXCEEDED",
                f"full anchor frame {frame_index} RMS {rms:.6f} m exceeds {maximum_rms:.6f} m",
            )
        landmarks = _validate_landmarks(
            entry.get("landmarks_used"),
            context=f"full anchor frame {frame_index}",
            coordinate_system=coordinate_system,
            minimum_count=4,
        )
        union.update(record["name"] for record in landmarks)

    missing = sorted(set(required_landmarks) - union)
    if missing:
        raise BenchmarkInputError(
            "REQUIRED_ANCHORS_MISSING",
            "full-match anchors are missing required landmarks: " + ", ".join(missing),
        )
    return {"coordinate_system": coordinate_system, "entries": entries}


def validate_segment_anchors(
    data: dict[str, Any],
    *,
    dataset: dict[str, Any],
    coordinate_system: dict[str, Any],
) -> list[dict[str, Any]]:
    if data.get("clip_id") != dataset["clip_id"]:
        raise BenchmarkInputError("SEGMENT_CLIP_MISMATCH", "segment anchors clip_id does not match dataset")
    embedded = data.get("annotations")
    if embedded not in (None, []):
        raise BenchmarkInputError(
            "ANNOTATION_LEAKAGE",
            "segment anchor file contains benchmark annotations; move them to benchmark/annotations",
        )
    anchors = data.get("anchors")
    if not isinstance(anchors, list) or len(anchors) < 2:
        raise BenchmarkInputError("SEGMENT_ANCHORS_MISSING", "segment anchors require at least two anchors")

    seen_frames: set[int] = set()
    validated: list[dict[str, Any]] = []
    for offset, anchor in enumerate(anchors):
        if not isinstance(anchor, dict):
            raise BenchmarkInputError("INVALID_SEGMENT_ANCHOR", f"segment anchor {offset} must be an object")
        frame_index = _integer(anchor.get("frame_index"), field=f"segment anchor {offset}.frame_index")
        if frame_index in seen_frames:
            raise BenchmarkInputError("DUPLICATE_ANCHOR_FRAME", f"duplicate segment anchor frame {frame_index}")
        seen_frames.add(frame_index)
        frame_time = _finite_number(
            anchor.get("frame_time_seconds"), field=f"segment anchor {offset}.frame_time_seconds"
        )
        if not math.isclose(
            frame_time,
            frame_index / dataset["source_fps"],
            abs_tol=0.5 / dataset["source_fps"],
        ):
            raise BenchmarkInputError(
                "ANCHOR_TIME_MISMATCH",
                f"segment anchor frame {frame_index} time does not match source FPS",
            )
        landmarks = _validate_landmarks(
            anchor.get("intersections"),
            context=f"segment anchor frame {frame_index}",
            coordinate_system=coordinate_system,
            minimum_count=4,
        )
        validated.append(
            {
                "frame_index": frame_index,
                "frame_time_seconds": frame_time,
                "landmarks": landmarks,
            }
        )

    validated.sort(key=lambda anchor: anchor["frame_index"])
    if validated[0]["frame_time_seconds"] > dataset["start_seconds"] or validated[-1][
        "frame_time_seconds"
    ] < dataset["end_seconds"]:
        raise BenchmarkInputError(
            "SEGMENT_NOT_BRACKETED",
            "segment anchors must bracket the complete dataset interval",
        )
    return validated


def select_anchor_corpus_inputs(
    corpus: dict[str, Any],
    *,
    full_match_frame_indexes: Sequence[int],
    segment_frame_indexes: Sequence[int],
    clip_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Adapt one canonical manual-anchor corpus to the two legacy validator inputs."""

    anchors = corpus.get("anchors")
    if not isinstance(anchors, list):
        raise BenchmarkInputError("ANCHOR_CORPUS_MISSING", "anchor corpus requires anchors[]")
    source_video = corpus.get("source_video")
    coordinate_system = corpus.get("coordinate_system")
    if not isinstance(source_video, str) or not source_video:
        raise BenchmarkInputError(
            "ANCHOR_CORPUS_VIDEO_MISSING", "anchor corpus requires source_video"
        )
    if not isinstance(coordinate_system, dict):
        raise BenchmarkInputError(
            "COORDINATE_SYSTEM_MISSING", "anchor corpus requires coordinate_system"
        )

    by_frame: dict[int, dict[str, Any]] = {}
    for offset, anchor in enumerate(anchors):
        if not isinstance(anchor, dict):
            raise BenchmarkInputError(
                "INVALID_CORPUS_ANCHOR", f"anchor corpus record {offset} must be an object"
            )
        frame_index = _integer(
            anchor.get("frame_index"), field=f"anchor corpus record {offset}.frame_index"
        )
        if frame_index in by_frame:
            raise BenchmarkInputError(
                "DUPLICATE_ANCHOR_FRAME", f"duplicate corpus anchor frame {frame_index}"
            )
        by_frame[frame_index] = anchor

    def selected(frame_indexes: Sequence[int], *, role: str) -> list[dict[str, Any]]:
        if not isinstance(frame_indexes, list) or not frame_indexes:
            raise BenchmarkInputError(
                "ANCHOR_CORPUS_SELECTION_MISSING",
                f"inputs.{role}_anchor_frames must be a non-empty list",
            )
        result = []
        seen: set[int] = set()
        for value in frame_indexes:
            frame_index = _integer(value, field=f"inputs.{role}_anchor_frames")
            if frame_index in seen:
                raise BenchmarkInputError(
                    "DUPLICATE_ANCHOR_FRAME",
                    f"inputs.{role}_anchor_frames repeats frame {frame_index}",
                )
            seen.add(frame_index)
            anchor = by_frame.get(frame_index)
            if anchor is None:
                raise BenchmarkInputError(
                    "ANCHOR_CORPUS_FRAME_MISSING",
                    f"anchor corpus does not contain selected {role} frame {frame_index}",
                )
            result.append(anchor)
        return result

    full_records = selected(full_match_frame_indexes, role="full_match")
    segment_records = selected(segment_frame_indexes, role="segment")
    full_data = {
        "schema_version": 2,
        "video_path": source_video,
        "video_metadata": deepcopy(corpus.get("video_metadata") or {}),
        "coordinate_system": deepcopy(coordinate_system),
        "calibrations": [
            {
                "start_time_seconds": float(anchor["frame_time_seconds"]),
                "end_time_seconds": float(anchor["frame_time_seconds"]),
                "frame_index": int(anchor["frame_index"]),
                "frame_time_seconds": float(anchor["frame_time_seconds"]),
                "homography": deepcopy(anchor.get("homography")),
                "landmarks_used": deepcopy(anchor.get("intersections")),
                "rms_reprojection_error": anchor.get("internal_fit_rms_metres"),
            }
            for anchor in full_records
        ],
    }
    segment_data = {
        "schema_version": 1,
        "clip_id": clip_id,
        "camera_state": "wide",
        "anchors": [
            {
                "frame_index": int(anchor["frame_index"]),
                "frame_time_seconds": float(anchor["frame_time_seconds"]),
                "intersections": deepcopy(anchor.get("intersections")),
                "selected_x_lines": deepcopy(anchor.get("selected_x_lines") or []),
                "selected_y_lines": deepcopy(anchor.get("selected_y_lines") or []),
                "extra_points": deepcopy(anchor.get("extra_points") or []),
            }
            for anchor in segment_records
        ],
        "annotations": [],
    }
    return full_data, segment_data


def _segment_calibration_set(
    full_data: dict[str, Any],
    segment_anchors: Sequence[dict[str, Any]],
    dataset: dict[str, Any],
) -> dict[str, Any]:
    calibration_set = {
        "schema_version": 2,
        "video_path": str(dataset["video_path"]),
        "video_metadata": deepcopy(full_data.get("video_metadata") or {}),
        "coordinate_system": deepcopy(full_data["coordinate_system"]),
        "calibrations": [],
    }
    calibration_set["video_metadata"]["fps"] = dataset["source_fps"]
    for anchor in segment_anchors:
        landmarks = [
            Landmark(
                name=record["name"],
                pitch_x=float(record["pitch"]["x"]),
                pitch_y=float(record["pitch"]["y"]),
            )
            for record in anchor["landmarks"]
        ]
        pixels = [
            (float(record["pixel"]["x"]), float(record["pixel"]["y"]))
            for record in anchor["landmarks"]
        ]
        entry = build_calibration_entry(
            pixels,
            landmarks,
            frame_index=anchor["frame_index"],
            frame_time_seconds=anchor["frame_time_seconds"],
            start_time_seconds=anchor["frame_time_seconds"],
            end_time_seconds=anchor["frame_time_seconds"],
        )
        calibration_set["calibrations"].append(entry)
    return calibration_set


def _source_anchor_for_frame(
    segment_anchors: Sequence[dict[str, Any]], frame_index: int
) -> dict[str, Any] | None:
    previous = [anchor for anchor in segment_anchors if anchor["frame_index"] <= frame_index]
    return previous[-1] if previous else None


def produce_predictions(
    *,
    benchmark_id: str,
    pipeline_id: str,
    full_anchor_data: dict[str, Any],
    segment_anchors: Sequence[dict[str, Any]],
    dataset: dict[str, Any],
    prediction_config: dict[str, Any],
) -> dict[str, Any]:
    frame_stride = _integer(prediction_config.get("frame_stride", 1), field="prediction.frame_stride")
    if frame_stride != 1:
        raise BenchmarkInputError(
            "BENCHMARK_STRIDE_INVALID",
            "prediction.frame_stride must be 1 so annotation frames cannot be skipped",
        )
    fb_threshold = _finite_number(
        prediction_config.get("forward_backward_error_threshold_px", 2.0),
        field="prediction.forward_backward_error_threshold_px",
    )
    minimum_points = _integer(
        prediction_config.get("minimum_tracked_landmarks", 4),
        field="prediction.minimum_tracked_landmarks",
    )
    rms_threshold = _finite_number(
        prediction_config.get("maximum_internal_rms_metres", 1.0),
        field="prediction.maximum_internal_rms_metres",
    )
    interframe_ransac_threshold = _finite_number(
        prediction_config.get("interframe_ransac_threshold_px", 3.0),
        field="prediction.interframe_ransac_threshold_px",
    )
    source_anchor_ransac_threshold = _finite_number(
        prediction_config.get("source_anchor_ransac_threshold_px", 5.0),
        field="prediction.source_anchor_ransac_threshold_px",
    )
    ransac_outlier_confirmation_frames = _integer(
        prediction_config.get("ransac_outlier_confirmation_frames", 3),
        field="prediction.ransac_outlier_confirmation_frames",
    )
    pitch_line_residual_threshold = _finite_number(
        prediction_config.get("pitch_line_residual_threshold_px", 3.0),
        field="prediction.pitch_line_residual_threshold_px",
    )
    pitch_grid_residual_threshold = _finite_number(
        prediction_config.get("pitch_grid_residual_threshold_px", 6.0),
        field="prediction.pitch_grid_residual_threshold_px",
    )
    minimum_evidence_votes = _integer(
        prediction_config.get("minimum_evidence_votes", 3),
        field="prediction.minimum_evidence_votes",
    )
    minimum_evidence_families = _integer(
        prediction_config.get("minimum_evidence_families", 2),
        field="prediction.minimum_evidence_families",
    )
    suspect_to_dormant_frames = _integer(
        prediction_config.get("suspect_to_dormant_frames", 3),
        field="prediction.suspect_to_dormant_frames",
    )
    bidirectional_median_agreement_threshold = _finite_number(
        prediction_config.get("bidirectional_median_agreement_threshold_px", 6.0),
        field="prediction.bidirectional_median_agreement_threshold_px",
    )
    bidirectional_p95_agreement_threshold = _finite_number(
        prediction_config.get("bidirectional_p95_agreement_threshold_px", 12.0),
        field="prediction.bidirectional_p95_agreement_threshold_px",
    )
    bidirectional_minimum_common_landmarks = _integer(
        prediction_config.get("bidirectional_minimum_common_landmarks", 4),
        field="prediction.bidirectional_minimum_common_landmarks",
    )
    dormant_prediction_agreement_threshold = _finite_number(
        prediction_config.get("dormant_prediction_agreement_threshold_px", 8.0),
        field="prediction.dormant_prediction_agreement_threshold_px",
    )
    dormant_prediction_minimum_line_support = _integer(
        prediction_config.get("dormant_prediction_minimum_line_support", 2),
        field="prediction.dormant_prediction_minimum_line_support",
    )
    recovery_template_patch_radius = _integer(
        prediction_config.get("recovery_template_patch_radius_px", 12),
        field="prediction.recovery_template_patch_radius_px",
    )
    recovery_template_search_radius = _integer(
        prediction_config.get("recovery_template_search_radius_px", 4),
        field="prediction.recovery_template_search_radius_px",
    )
    recovery_template_minimum_correlation = _finite_number(
        prediction_config.get("recovery_template_minimum_correlation", 0.90),
        field="prediction.recovery_template_minimum_correlation",
    )
    recovery_confirmation_frames = _integer(
        prediction_config.get("recovery_confirmation_frames", 3),
        field="prediction.recovery_confirmation_frames",
    )
    stable_confirmation_frames = _integer(
        prediction_config.get("stable_confirmation_frames", 15),
        field="prediction.stable_confirmation_frames",
    )
    if (
        fb_threshold <= 0
        or minimum_points < 4
        or rms_threshold < 0
        or interframe_ransac_threshold <= 0
        or source_anchor_ransac_threshold <= 0
        or ransac_outlier_confirmation_frames < 1
        or pitch_line_residual_threshold <= 0
        or pitch_grid_residual_threshold <= 0
        or minimum_evidence_votes < 1
        or minimum_evidence_families < 1
        or suspect_to_dormant_frames < 1
        or bidirectional_median_agreement_threshold <= 0
        or bidirectional_p95_agreement_threshold <= 0
        or bidirectional_minimum_common_landmarks < 1
        or dormant_prediction_agreement_threshold <= 0
        or dormant_prediction_minimum_line_support < 2
        or recovery_template_patch_radius < 2
        or recovery_template_search_radius < 0
        or not 0.0 <= recovery_template_minimum_correlation <= 1.0
        or recovery_confirmation_frames < 1
        or stable_confirmation_frames < 1
    ):
        raise BenchmarkInputError("PREDICTION_CONFIG_INVALID", "prediction thresholds are outside valid ranges")

    sparse = _segment_calibration_set(full_anchor_data, segment_anchors, dataset)
    for entry in sparse["calibrations"]:
        rms = float(entry["rms_reprojection_error"])
        if not math.isfinite(rms) or rms > rms_threshold:
            raise BenchmarkInputError(
                "SEGMENT_ANCHOR_RMS_EXCEEDED",
                f"segment anchor frame {entry['frame_index']} RMS {rms:.6f} m "
                f"exceeds {rms_threshold:.6f} m",
            )
    dense = propagate_calibration_via_optical_flow(
        sparse,
        dataset["video_path"],
        frame_stride=1,
        fb_error_threshold_px=fb_threshold,
        min_tracked_points=minimum_points,
        rms_error_threshold_m=rms_threshold,
        interframe_ransac_threshold_px=interframe_ransac_threshold,
        source_anchor_ransac_threshold_px=source_anchor_ransac_threshold,
        ransac_outlier_confirmation_frames=ransac_outlier_confirmation_frames,
        pitch_line_residual_threshold_px=pitch_line_residual_threshold,
        pitch_grid_residual_threshold_px=pitch_grid_residual_threshold,
        minimum_evidence_votes=minimum_evidence_votes,
        minimum_evidence_families=minimum_evidence_families,
        suspect_to_dormant_frames=suspect_to_dormant_frames,
        bidirectional_median_agreement_threshold_px=(
            bidirectional_median_agreement_threshold
        ),
        bidirectional_p95_agreement_threshold_px=bidirectional_p95_agreement_threshold,
        bidirectional_minimum_common_landmarks=bidirectional_minimum_common_landmarks,
        dormant_prediction_agreement_threshold_px=dormant_prediction_agreement_threshold,
        dormant_prediction_minimum_line_support=dormant_prediction_minimum_line_support,
        recovery_template_patch_radius_px=recovery_template_patch_radius,
        recovery_template_search_radius_px=recovery_template_search_radius,
        recovery_template_minimum_correlation=recovery_template_minimum_correlation,
        recovery_confirmation_frames=recovery_confirmation_frames,
        stable_confirmation_frames=stable_confirmation_frames,
    )
    entries_by_frame = {int(entry["frame_index"]): entry for entry in dense.get("calibrations", [])}
    propagation_failures = [
        failure
        for failure in dense.get("propagation_failures", [])
        if isinstance(failure, dict) and isinstance(failure.get("frame_index"), int)
    ]
    diagnostics_by_frame = {
        int(diagnostic["frame_index"]): diagnostic
        for diagnostic in dense.get("propagation_diagnostics", [])
        if isinstance(diagnostic, dict) and isinstance(diagnostic.get("frame_index"), int)
    }
    failures_by_frame = {int(failure["frame_index"]): failure for failure in propagation_failures}
    anchor_frames = {anchor["frame_index"] for anchor in segment_anchors}
    fps = dataset["source_fps"]
    first_frame = int(round(dataset["start_seconds"] * fps))
    last_frame = int(round(dataset["end_seconds"] * fps))

    frames: list[dict[str, Any]] = []
    anchors_by_frame = {int(anchor["frame_index"]): anchor for anchor in segment_anchors}
    for frame_index in range(first_frame, last_frame + 1):
        frame_time = frame_index / fps
        entry = entries_by_frame.get(frame_index)
        frame_diagnostics = deepcopy(diagnostics_by_frame.get(frame_index))
        selected_source_anchor_index = (
            frame_diagnostics.get("source_anchor_frame_index")
            if isinstance(frame_diagnostics, dict)
            else None
        )
        source_anchor = anchors_by_frame.get(selected_source_anchor_index)
        if source_anchor is None:
            source_anchor = _source_anchor_for_frame(segment_anchors, frame_index)
        source_anchor_time = source_anchor["frame_time_seconds"] if source_anchor else None
        if entry is None:
            failure = failures_by_frame.get(frame_index)
            failure_origin_frame_index = frame_index if failure is not None else None
            if failure is None and source_anchor is not None:
                terminal_failures = [
                    candidate
                    for candidate in propagation_failures
                    if candidate.get("terminal") is True
                    and candidate.get("source_anchor_frame_index") == source_anchor["frame_index"]
                    and int(candidate["frame_index"]) <= frame_index
                ]
                if terminal_failures:
                    failure = max(terminal_failures, key=lambda candidate: int(candidate["frame_index"]))
                    failure_origin_frame_index = int(failure["frame_index"])

            stop_reason = "prediction_unavailable"
            source_frame_index = None
            source_frame_time = None
            if failure is not None:
                stop_reason = str(failure.get("stop_reason") or stop_reason)
                if failure_origin_frame_index != frame_index:
                    stop_reason = f"propagation_terminated_after_{stop_reason}"
                source_frame_index = failure.get("source_frame_index")
                source_frame_time = failure.get("source_frame_time_seconds")
            provenance_anchor_time = (
                failure.get("source_anchor_time_seconds")
                if failure is not None
                else source_anchor_time
            )

            frames.append(
                {
                    "frame_time_seconds": frame_time,
                    "frame_index": frame_index,
                    "intersections": [],
                    "predicted_intersections": [],
                    "provenance": {
                        "mode": "prediction_failed",
                        "source_frame_time_seconds": source_frame_time,
                        "source_frame_index": source_frame_index,
                        "source_anchor_time_seconds": provenance_anchor_time,
                        "source_anchor_frame_index": (
                            failure.get("source_anchor_frame_index") if failure is not None else None
                        ),
                        "source_delta_seconds": (
                            frame_time - provenance_anchor_time
                            if provenance_anchor_time is not None
                            else None
                        ),
                        "propagated_to_target": False,
                        "stop_reason": stop_reason,
                        "failure_origin_frame_index": failure_origin_frame_index,
                        "failure_terminal": failure.get("terminal") if failure is not None else None,
                        "tracked_landmarks": (
                            failure.get("tracked_landmarks") if failure is not None else None
                        ),
                    },
                    "quality": {
                        "internal_fit_rms_metres": (
                            failure.get("internal_fit_rms_metres") if failure is not None else None
                        ),
                        "rms_error_threshold_metres": (
                            failure.get("rms_error_threshold_metres") if failure is not None else None
                        ),
                    },
                    "diagnostics": frame_diagnostics,
                }
            )
            continue

        is_anchor = frame_index in anchor_frames
        source_frame_index = (
            frame_index
            if is_anchor
            else frame_diagnostics.get("source_frame_index")
            if isinstance(frame_diagnostics, dict)
            else frame_index - 1
        )
        propagation_direction = (
            frame_diagnostics.get("direction")
            if isinstance(frame_diagnostics, dict) and not is_anchor
            else None
        )
        bidirectional_selection = (
            deepcopy(frame_diagnostics.get("bidirectional_selection"))
            if isinstance(frame_diagnostics, dict) and not is_anchor
            else None
        )
        predicted_intersections = (
            deepcopy(frame_diagnostics.get("recovery_candidates") or [])
            if isinstance(frame_diagnostics, dict) and not is_anchor
            else []
        )
        frames.append(
            {
                "frame_time_seconds": frame_time,
                "frame_index": frame_index,
                "intersections": deepcopy(entry.get("landmarks_used") or []),
                "predicted_intersections": predicted_intersections,
                "provenance": {
                    "mode": "manual_anchor" if is_anchor else "klt_propagated",
                    "source_frame_time_seconds": source_frame_index / fps,
                    "source_frame_index": source_frame_index,
                    "source_anchor_time_seconds": source_anchor_time,
                    "source_anchor_frame_index": (
                        source_anchor.get("frame_index") if source_anchor is not None else None
                    ),
                    "source_delta_seconds": (
                        frame_time - source_anchor_time if source_anchor_time is not None else None
                    ),
                    "propagated_to_target": True,
                    "stop_reason": None,
                    "propagation_direction": propagation_direction,
                    "bidirectional_selection": bidirectional_selection,
                },
                "quality": {
                    "internal_fit_rms_metres": entry.get("rms_reprojection_error"),
                },
                "diagnostics": frame_diagnostics,
            }
        )

    return {
        "schema_version": 1,
        "benchmark_id": benchmark_id,
        "pipeline_id": pipeline_id,
        "clip_id": dataset["clip_id"],
        "frames": frames,
    }


def write_propagation_diagnostics_video(
    video_path: str | Path,
    predictions: dict[str, Any],
    output_path: str | Path,
    *,
    start_seconds: float,
    end_seconds: float,
    source_fps: float,
    output_fps: float | None = None,
) -> None:
    """Render candidate-level propagation states without using annotations."""

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to write propagation diagnostic videos") from exc

    if start_seconds < 0 or end_seconds < start_seconds:
        raise BenchmarkInputError(
            "DIAGNOSTIC_INTERVAL_INVALID",
            "diagnostics visualization requires 0 <= start_seconds <= end_seconds",
        )
    render_fps = source_fps if output_fps is None else output_fps
    if render_fps <= 0:
        raise BenchmarkInputError("DIAGNOSTIC_FPS_INVALID", "diagnostics output_fps must be positive")

    frames_by_index = {
        int(frame["frame_index"]): frame
        for frame in predictions.get("frames", [])
        if isinstance(frame, dict) and isinstance(frame.get("frame_index"), int)
    }
    first_frame = int(round(start_seconds * source_fps))
    last_frame = int(round(end_seconds * source_fps))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for diagnostics: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    ok, first_image = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"Could not read diagnostic start frame {first_frame}")

    height, width = first_image.shape[:2]
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(render_fps),
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open diagnostic video writer: {destination}")

    def compact_number(value: Any) -> str:
        return "-" if value is None else f"{float(value):.1f}"

    try:
        image = first_image
        for frame_index in range(first_frame, last_frame + 1):
            if frame_index != first_frame:
                ok, image = cap.read()
                if not ok:
                    break
            canvas = image.copy()
            prediction = frames_by_index.get(frame_index, {})
            diagnostic = prediction.get("diagnostics") or {}
            candidates = diagnostic.get("landmarks") or []
            selection = diagnostic.get("bidirectional_selection") or {}
            agreement = selection.get("agreement") or {}
            cv2.rectangle(canvas, (0, 0), (width, 102), (20, 20, 20), -1)
            cv2.putText(
                canvas,
                f"Phase 6 | frame {frame_index} | t={frame_index / source_fps:.3f}s | "
                f"active={diagnostic.get('active_landmark_count')} | "
                f"stable={diagnostic.get('stable_landmark_count')} | "
                f"accepted={diagnostic.get('accepted_landmark_count')} | "
                f"predicted={diagnostic.get('predicted_only_landmark_count')} | "
                f"recovered={diagnostic.get('recovered_landmark_count')} | "
                f"suspect={diagnostic.get('suspect_landmark_count')} | "
                f"dormant={diagnostic.get('dormant_landmark_count')}",
                (14, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"selection={selection.get('status')} | direction={selection.get('selected_direction')} | "
                f"agreement median={compact_number(agreement.get('median_pixel_error'))}px "
                f"p95={compact_number(agreement.get('p95_pixel_error'))}px",
                (14, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "green=trusted  orange=pending  red=suspect  blue=dormant  cyan=recovery  purple=recovered",
                (14, 79),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            for candidate in candidates:
                geometric_prediction = candidate.get("geometric_recovery_prediction")
                pixel = (
                    geometric_prediction.get("pixel")
                    if isinstance(geometric_prediction, dict)
                    else candidate.get("pixel")
                )
                if not isinstance(pixel, dict):
                    continue
                x = int(round(float(pixel["x"])))
                y = int(round(float(pixel["y"])))
                state = candidate.get("track_status")
                if state == "suspect":
                    colour = (0, 0, 255)
                elif state == "dormant":
                    colour = (255, 128, 0)
                elif state == "recovery_candidate":
                    colour = (255, 220, 0)
                elif state == "recovered":
                    colour = (180, 0, 180)
                elif int(candidate.get("outlier_streak") or 0) > 0:
                    colour = (0, 165, 255)
                elif state in {"active", "stable"}:
                    colour = (0, 220, 0)
                else:
                    colour = (0, 220, 255)
                cv2.circle(canvas, (x, y), 6, colour, 2, cv2.LINE_AA)
                label = (
                    f"{candidate.get('name')} "
                    f"[{state}] "
                    f"P:{compact_number((geometric_prediction or {}).get('agreement_error_px'))} "
                    f"T:{compact_number(((geometric_prediction or {}).get('visual_validation') or {}).get('correlation'))} "
                    f"M:{compact_number(candidate.get('interframe_motion_residual_px'))} "
                    f"A:{compact_number(candidate.get('source_anchor_motion_residual_px'))} "
                    f"S:{candidate.get('outlier_streak', 0)} "
                    f"V:{(candidate.get('evidence') or {}).get('pass_count', '-')}/"
                    f"{(candidate.get('evidence') or {}).get('fail_count', '-')} "
                    f"F:{(candidate.get('evidence') or {}).get('family_pass_count', '-')}/"
                    f"{(candidate.get('evidence') or {}).get('family_fail_count', '-')} "
                    f"X:{compact_number(candidate.get('x_line_residual_px'))} "
                    f"Y:{compact_number(candidate.get('y_line_residual_px'))} "
                    f"G:{compact_number(candidate.get('pitch_grid_residual_px'))}"
                )
                label_y = max(112, min(height - 8, y - 9))
                cv2.putText(
                    canvas,
                    label,
                    (max(2, min(width - 520, x + 8)), label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    colour,
                    1,
                    cv2.LINE_AA,
                )
            writer.write(canvas)
    finally:
        writer.release()
        cap.release()


def validate_annotations(
    data: dict[str, Any],
    *,
    dataset: dict[str, Any],
    coordinate_system: dict[str, Any],
    anchor_frame_indexes: set[int],
) -> list[dict[str, Any]]:
    if data.get("clip_id") != dataset["clip_id"]:
        raise BenchmarkInputError("ANNOTATION_CLIP_MISMATCH", "annotations clip_id does not match dataset")
    frames = data.get("frames")
    if not isinstance(frames, list) or not frames:
        raise BenchmarkInputError("ANNOTATION_FRAMES_MISSING", "annotations require at least one frame")
    seen_frames: set[int] = set()
    validated: list[dict[str, Any]] = []
    fps = dataset["source_fps"]
    for offset, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise BenchmarkInputError("INVALID_ANNOTATION_FRAME", f"annotation frame {offset} must be an object")
        frame_index = _integer(frame.get("frame_index"), field=f"annotation frame {offset}.frame_index")
        if frame_index in seen_frames:
            raise BenchmarkInputError("DUPLICATE_ANNOTATION_FRAME", f"duplicate annotation frame {frame_index}")
        if frame_index in anchor_frame_indexes:
            raise BenchmarkInputError(
                "ANNOTATION_OVERLAPS_ANCHOR",
                f"annotation frame {frame_index} is also a pipeline anchor",
            )
        seen_frames.add(frame_index)
        frame_time = _finite_number(
            frame.get("frame_time_seconds"), field=f"annotation frame {offset}.frame_time_seconds"
        )
        if not math.isclose(frame_time, frame_index / fps, abs_tol=0.5 / fps):
            raise BenchmarkInputError(
                "ANNOTATION_TIME_MISMATCH",
                f"annotation frame {frame_index} time {frame_time} does not match source FPS {fps}",
            )
        if not (dataset["start_seconds"] <= frame_time <= dataset["end_seconds"]):
            raise BenchmarkInputError(
                "ANNOTATION_OUTSIDE_DATASET",
                f"annotation frame {frame_index} is outside the dataset interval",
            )
        provenance = frame.get("provenance")
        if not isinstance(provenance, dict) or provenance.get("mode") != "manual":
            raise BenchmarkInputError(
                "ANNOTATION_NOT_MANUAL",
                f"annotation frame {frame_index} must have provenance.mode=manual",
            )
        if provenance.get("prediction_visible_during_annotation") is not False:
            raise BenchmarkInputError(
                "ANNOTATION_PREDICTION_VISIBLE",
                f"annotation frame {frame_index} must state prediction_visible_during_annotation=false",
            )
        records = frame.get("intersections")
        if not isinstance(records, list) or not records:
            raise BenchmarkInputError(
                "ANNOTATION_LANDMARKS_MISSING",
                f"annotation frame {frame_index} requires at least one intersection",
            )
        for record in records:
            if not isinstance(record, dict):
                raise BenchmarkInputError(
                    "INVALID_LANDMARK",
                    f"annotation frame {frame_index} intersections must contain objects",
                )
            visibility = record.get("visibility", "visible")
            if visibility not in ("visible", "occluded", "out_of_frame"):
                raise BenchmarkInputError(
                    "ANNOTATION_VISIBILITY_INVALID",
                    f"annotation frame {frame_index} landmark visibility is invalid: {visibility}",
                )
        visible_records = [record for record in records if record.get("visibility", "visible") == "visible"]
        validated_records = _validate_landmarks(
            visible_records,
            context=f"annotation frame {frame_index}",
            coordinate_system=coordinate_system,
            minimum_count=1,
        )
        validated.append(
            {
                "frame_index": frame_index,
                "frame_time_seconds": frame_time,
                "intersections": validated_records,
            }
        )
    validated.sort(key=lambda frame: frame["frame_index"])
    return validated


def normalise_annotation_document(
    data: dict[str, Any],
    *,
    expected_clip_id: str,
) -> tuple[dict[str, Any], str]:
    """Accept the native annotation schema or manual calibration-UI output.

    The compatibility path is intentionally read-only and carries across only clicked
    landmark records. Annotation homographies and internal RMS values are ignored.
    """

    if isinstance(data.get("frames"), list):
        return data, "pitch_landmark_pixels"

    calibrations = data.get("calibrations")
    if not isinstance(calibrations, list):
        return data, "unknown"
    frames: list[dict[str, Any]] = []
    for offset, entry in enumerate(calibrations):
        if not isinstance(entry, dict):
            raise BenchmarkInputError(
                "INVALID_ANNOTATION_CALIBRATION",
                f"annotation calibration {offset} must be an object",
            )
        # Interactive manual entries retain the selected line fields; propagated
        # calibration entries do not and must never be promoted to ground truth.
        if "selected_x_lines" not in entry or "selected_y_lines" not in entry:
            raise BenchmarkInputError(
                "ANNOTATION_NOT_MANUAL",
                f"annotation calibration {offset} is not identifiable as a manual click entry",
            )
        frames.append(
            {
                "frame_index": entry.get("frame_index"),
                "frame_time_seconds": entry.get("frame_time_seconds"),
                "intersections": deepcopy(entry.get("landmarks_used")),
                "provenance": {
                    "mode": "manual",
                    "prediction_visible_during_annotation": False,
                    "source_format": "interactive_calibration_ui",
                },
            }
        )
    return {
        "schema_version": 1,
        "clip_id": expected_clip_id,
        "annotation_type": "pitch_landmark_pixels",
        "frames": frames,
    }, "calibration_set_adapter"


def _percentile(values: Sequence[float], proportion: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * proportion
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summary(values: Sequence[float]) -> dict[str, float | None]:
    return {
        "median_pixel_error": _percentile(values, 0.5),
        "p95_pixel_error": _percentile(values, 0.95),
        "maximum_pixel_error": max(values) if values else None,
    }


def score_predictions(
    predictions: dict[str, Any],
    annotations: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    predicted_frames = {
        int(frame["frame_index"]): frame
        for frame in predictions.get("frames", [])
        if isinstance(frame, dict) and "frame_index" in frame
    }
    all_errors: list[float] = []
    all_active_observed_errors: list[float] = []
    all_stable_recovered_errors: list[float] = []
    all_predicted_only_errors: list[float] = []
    total_annotated = 0
    total_matched = 0
    total_active_observed_matched = 0
    total_stable_recovered_matched = 0
    total_predicted_only_matched = 0
    frame_reports: list[dict[str, Any]] = []

    for annotation in annotations:
        frame_index = annotation["frame_index"]
        predicted_frame = predicted_frames.get(frame_index)
        predicted_records = {
            record["name"]: record
            for record in (predicted_frame or {}).get("intersections", [])
            if isinstance(record, dict) and isinstance(record.get("name"), str)
        }
        predicted_only_records = {
            record["name"]: record
            for record in (predicted_frame or {}).get("predicted_intersections", [])
            if isinstance(record, dict) and isinstance(record.get("name"), str)
        }
        errors: list[float] = []
        active_observed_errors: list[float] = []
        stable_recovered_errors: list[float] = []
        predicted_only_errors: list[float] = []
        missing: list[str] = []
        annotated_names: set[str] = set()
        for truth in annotation["intersections"]:
            name = truth["name"]
            annotated_names.add(name)
            total_annotated += 1
            predicted = predicted_records.get(name)
            if predicted is None:
                missing.append(name)
            else:
                truth_pixel = truth["pixel"]
                predicted_pixel = predicted["pixel"]
                error = math.hypot(
                    float(predicted_pixel["x"]) - float(truth_pixel["x"]),
                    float(predicted_pixel["y"]) - float(truth_pixel["y"]),
                )
                errors.append(error)
                all_errors.append(error)
                total_matched += 1
                if predicted.get("observation_provenance") == "recovered_stable":
                    stable_recovered_errors.append(error)
                    all_stable_recovered_errors.append(error)
                    total_stable_recovered_matched += 1
                else:
                    active_observed_errors.append(error)
                    all_active_observed_errors.append(error)
                    total_active_observed_matched += 1
            predicted_only = predicted_only_records.get(name)
            if predicted_only is not None:
                truth_pixel = truth["pixel"]
                candidate_pixel = predicted_only["pixel"]
                candidate_error = math.hypot(
                    float(candidate_pixel["x"]) - float(truth_pixel["x"]),
                    float(candidate_pixel["y"]) - float(truth_pixel["y"]),
                )
                predicted_only_errors.append(candidate_error)
                all_predicted_only_errors.append(candidate_error)
                total_predicted_only_matched += 1
        annotated_count = len(annotation["intersections"])
        combined_names = set(predicted_records) | set(predicted_only_records)
        frame_reports.append(
            {
                "frame_index": frame_index,
                "frame_time_seconds": annotation["frame_time_seconds"],
                "annotated_landmarks": annotated_count,
                "matched_landmarks": len(errors),
                "coverage": len(errors) / annotated_count if annotated_count else 0.0,
                "missing_landmarks": sorted(missing),
                "extra_predictions": sorted(set(predicted_records) - annotated_names),
                "active_observed": {
                    "matched_landmarks": len(active_observed_errors),
                    "coverage": (
                        len(active_observed_errors) / annotated_count
                        if annotated_count
                        else 0.0
                    ),
                    **_summary(active_observed_errors),
                },
                "stable_recovered": {
                    "matched_landmarks": len(stable_recovered_errors),
                    "coverage": (
                        len(stable_recovered_errors) / annotated_count
                        if annotated_count
                        else 0.0
                    ),
                    **_summary(stable_recovered_errors),
                },
                "predicted_only": {
                    "matched_landmarks": len(predicted_only_errors),
                    "coverage": (
                        len(predicted_only_errors) / annotated_count
                        if annotated_count
                        else 0.0
                    ),
                    "extra_predictions": sorted(
                        set(predicted_only_records) - annotated_names
                    ),
                    **_summary(predicted_only_errors),
                },
                "combined_observed_and_predicted_coverage": (
                    len(combined_names & annotated_names) / annotated_count
                    if annotated_count
                    else 0.0
                ),
                **_summary(errors),
            }
        )

    aggregate = {
        "annotated_landmarks": total_annotated,
        "matched_landmarks": total_matched,
        "coverage": total_matched / total_annotated if total_annotated else 0.0,
        **_summary(all_errors),
    }
    active_observed_aggregate = {
        "annotated_landmarks": total_annotated,
        "matched_landmarks": total_active_observed_matched,
        "coverage": (
            total_active_observed_matched / total_annotated if total_annotated else 0.0
        ),
        **_summary(all_active_observed_errors),
    }
    stable_recovered_aggregate = {
        "annotated_landmarks": total_annotated,
        "matched_landmarks": total_stable_recovered_matched,
        "coverage": (
            total_stable_recovered_matched / total_annotated if total_annotated else 0.0
        ),
        **_summary(all_stable_recovered_errors),
    }
    predicted_only_aggregate = {
        "annotated_landmarks": total_annotated,
        "matched_landmarks": total_predicted_only_matched,
        "coverage": (
            total_predicted_only_matched / total_annotated if total_annotated else 0.0
        ),
        **_summary(all_predicted_only_errors),
    }
    combined_matched = total_matched + total_predicted_only_matched
    combined_aggregate = {
        "annotated_landmarks": total_annotated,
        "matched_landmarks": combined_matched,
        "coverage": combined_matched / total_annotated if total_annotated else 0.0,
        **_summary([*all_errors, *all_predicted_only_errors]),
    }
    return {
        "aggregate": aggregate,
        "active_observed": active_observed_aggregate,
        "stable_recovered": stable_recovered_aggregate,
        "predicted_only": predicted_only_aggregate,
        "combined_observed_and_predicted": combined_aggregate,
        "frames": frame_reports,
    }


def evaluate_quality_gates(metrics: dict[str, Any], gates: dict[str, Any]) -> dict[str, Any]:
    definitions = (
        ("minimum_landmark_coverage", "coverage", "minimum"),
        ("maximum_median_pixel_error", "median_pixel_error", "maximum"),
        ("maximum_p95_pixel_error", "p95_pixel_error", "maximum"),
    )
    aggregate = metrics["aggregate"]
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for config_name, metric_name, direction in definitions:
        configured = gates.get(config_name)
        if configured is None:
            results.append(
                {
                    "name": config_name,
                    "metric": metric_name,
                    "configured": False,
                    "passed": None,
                }
            )
            continue
        threshold = _finite_number(configured, field=f"quality_gates.{config_name}")
        if direction == "minimum" and not 0.0 <= threshold <= 1.0:
            raise BenchmarkInputError(
                "QUALITY_GATE_INVALID",
                f"quality_gates.{config_name} must be between 0 and 1",
            )
        if direction == "maximum" and threshold < 0:
            raise BenchmarkInputError(
                "QUALITY_GATE_INVALID",
                f"quality_gates.{config_name} must be non-negative",
            )
        actual = aggregate.get(metric_name)
        passed = actual is not None and (
            actual >= threshold if direction == "minimum" else actual <= threshold
        )
        result = {
            "name": config_name,
            "metric": metric_name,
            "configured": True,
            "threshold": threshold,
            "actual": actual,
            "passed": passed,
        }
        results.append(result)
        if not passed:
            failures.append(
                {
                    "code": f"{metric_name.upper()}_GATE_FAILED",
                    "metric": metric_name,
                    "actual": actual,
                    "required": threshold,
                    "direction": direction,
                }
            )
    configured_count = sum(1 for result in results if result["configured"])
    return {
        "status": (
            "not_configured"
            if configured_count == 0
            else "failed"
            if failures
            else "passed"
        ),
        "configured_gate_count": configured_count,
        "results": results,
        "failures": failures,
    }


def _config_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)
    if not isinstance(value, dict):
        raise BenchmarkInputError("CONFIG_SECTION_MISSING", f"config.{name} must be an object")
    return value


def run_benchmark(config_path: str | Path) -> tuple[int, dict[str, Any]]:
    resolved_config = Path(config_path).resolve()
    config = _read_json(resolved_config, label="config")
    project_root = _resolve_project_root(resolved_config, config)
    benchmark_id = config.get("benchmark_id")
    if not isinstance(benchmark_id, str) or not benchmark_id:
        raise BenchmarkInputError("BENCHMARK_ID_MISSING", "config.benchmark_id is required")
    pipeline_id = config.get("pipeline_id", "current-pipeline")
    if not isinstance(pipeline_id, str) or not pipeline_id:
        raise BenchmarkInputError("PIPELINE_ID_MISSING", "config.pipeline_id must be a string")

    inputs = _config_section(config, "inputs")
    outputs = _config_section(config, "outputs")
    prediction_config = _config_section(config, "prediction")
    quality_gates = _config_section(config, "quality_gates")
    anchor_policy = _config_section(config, "anchor_policy")
    dataset_path = _resolve_config_path(resolved_config, config.get("dataset"), field="dataset")
    anchor_corpus_path = None
    full_anchor_path = None
    segment_anchor_path = None
    if inputs.get("anchor_corpus") is not None:
        anchor_corpus_path = _resolve_config_path(
            resolved_config, inputs.get("anchor_corpus"), field="inputs.anchor_corpus"
        )
    else:
        full_anchor_path = _resolve_config_path(
            resolved_config, inputs.get("full_match_anchors"), field="inputs.full_match_anchors"
        )
        segment_anchor_path = _resolve_config_path(
            resolved_config, inputs.get("segment_anchors"), field="inputs.segment_anchors"
        )
    annotation_path = _resolve_config_path(
        resolved_config, config.get("ground_truth"), field="ground_truth"
    )
    prediction_path = _resolve_config_path(
        resolved_config, outputs.get("predictions"), field="outputs.predictions"
    )
    report_path = _resolve_config_path(resolved_config, outputs.get("report"), field="outputs.report")
    diagnostic_video_path = None
    if outputs.get("diagnostics_visualization") is not None:
        diagnostic_video_path = _resolve_config_path(
            resolved_config,
            outputs.get("diagnostics_visualization"),
            field="outputs.diagnostics_visualization",
        )

    dataset_data = _read_json(dataset_path, label="dataset")
    dataset = validate_dataset(dataset_data, project_root=project_root)
    if anchor_corpus_path is not None:
        anchor_corpus_data = _read_json(anchor_corpus_path, label="anchor_corpus")
        full_anchor_data, segment_anchor_data = select_anchor_corpus_inputs(
            anchor_corpus_data,
            full_match_frame_indexes=inputs.get("full_match_anchor_frames"),
            segment_frame_indexes=inputs.get("segment_anchor_frames"),
            clip_id=dataset["clip_id"],
        )
    else:
        assert full_anchor_path is not None and segment_anchor_path is not None
        full_anchor_data = _read_json(full_anchor_path, label="full_anchors")
        segment_anchor_data = _read_json(segment_anchor_path, label="segment_anchors")
    diagnostic_start = None
    diagnostic_end = None
    diagnostic_output_fps = None
    if diagnostic_video_path is not None:
        diagnostics_config = config.get("diagnostics")
        if not isinstance(diagnostics_config, dict):
            raise BenchmarkInputError(
                "DIAGNOSTICS_CONFIG_MISSING",
                "config.diagnostics must be an object when a diagnostics visualization is requested",
            )
        diagnostic_start = _finite_number(
            diagnostics_config.get("visualization_start_seconds"),
            field="diagnostics.visualization_start_seconds",
        )
        diagnostic_end = _finite_number(
            diagnostics_config.get("visualization_end_seconds"),
            field="diagnostics.visualization_end_seconds",
        )
        diagnostic_output_fps = _finite_number(
            diagnostics_config.get("output_fps", dataset["source_fps"]),
            field="diagnostics.output_fps",
        )
        if diagnostic_start < dataset["start_seconds"] or diagnostic_end > dataset["end_seconds"]:
            raise BenchmarkInputError(
                "DIAGNOSTIC_INTERVAL_OUTSIDE_DATASET",
                "diagnostics visualization interval must be inside the dataset interval",
            )
    maximum_rms = _finite_number(
        prediction_config.get("maximum_internal_rms_metres", 1.0),
        field="prediction.maximum_internal_rms_metres",
    )
    expected_frames = _integer(
        anchor_policy.get("expected_full_match_anchor_frames"),
        field="anchor_policy.expected_full_match_anchor_frames",
    )
    required = anchor_policy.get("required_goal_line_intersections")
    if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
        raise BenchmarkInputError(
            "REQUIRED_GOAL_LINES_INVALID",
            "anchor_policy.required_goal_line_intersections must be a list of names",
        )
    full = validate_full_match_anchors(
        full_anchor_data,
        dataset=dataset,
        project_root=project_root,
        expected_frames=expected_frames,
        maximum_rms=maximum_rms,
        required_landmarks=required,
    )
    segment_anchors = validate_segment_anchors(
        segment_anchor_data,
        dataset=dataset,
        coordinate_system=full["coordinate_system"],
    )
    if not annotation_path.is_file():
        raise BenchmarkInputError("ANNOTATIONS_NOT_FOUND", f"annotations not found: {annotation_path}")

    # Annotation contents are deliberately not opened until prediction is complete.
    predictions = produce_predictions(
        benchmark_id=benchmark_id,
        pipeline_id=pipeline_id,
        full_anchor_data={**full_anchor_data, "coordinate_system": full["coordinate_system"]},
        segment_anchors=segment_anchors,
        dataset=dataset,
        prediction_config=prediction_config,
    )
    _write_json_atomic(prediction_path, predictions)
    if diagnostic_video_path is not None:
        assert diagnostic_start is not None and diagnostic_end is not None
        assert diagnostic_output_fps is not None
        write_propagation_diagnostics_video(
            dataset["video_path"],
            predictions,
            diagnostic_video_path,
            start_seconds=diagnostic_start,
            end_seconds=diagnostic_end,
            source_fps=dataset["source_fps"],
            output_fps=diagnostic_output_fps,
        )

    annotation_source = _read_json(annotation_path, label="annotations")
    annotation_data, annotation_format = normalise_annotation_document(
        annotation_source,
        expected_clip_id=dataset["clip_id"],
    )
    anchor_frame_indexes = {
        *(int(entry["frame_index"]) for entry in full["entries"]),
        *(anchor["frame_index"] for anchor in segment_anchors),
    }
    annotations = validate_annotations(
        annotation_data,
        dataset=dataset,
        coordinate_system=full["coordinate_system"],
        anchor_frame_indexes=anchor_frame_indexes,
    )
    metrics = score_predictions(predictions, annotations)
    gates = evaluate_quality_gates(metrics, quality_gates)
    status = (
        "scored_ungraded"
        if gates["status"] == "not_configured"
        else "benchmark_failed"
        if gates["status"] == "failed"
        else "passed"
    )
    exit_code = EXIT_BENCHMARK_FAILED if status == "benchmark_failed" else EXIT_SUCCESS
    report = {
        "schema_version": 1,
        "benchmark_id": benchmark_id,
        "pipeline_id": pipeline_id,
        "clip_id": dataset["clip_id"],
        "status": status,
        "inputs": {
            "dataset": str(dataset_path),
            "anchor_corpus": (
                str(anchor_corpus_path) if anchor_corpus_path is not None else None
            ),
            "full_match_anchors": (
                str(full_anchor_path) if full_anchor_path is not None else None
            ),
            "segment_anchors": (
                str(segment_anchor_path) if segment_anchor_path is not None else None
            ),
            "full_match_anchor_frames": inputs.get("full_match_anchor_frames"),
            "segment_anchor_frames": inputs.get("segment_anchor_frames"),
            "annotations": str(annotation_path),
            "annotation_format": annotation_format,
            "sha256": {
                "dataset": _sha256(dataset_path),
                "anchor_corpus": (
                    _sha256(anchor_corpus_path) if anchor_corpus_path is not None else None
                ),
                "full_match_anchors": (
                    _sha256(full_anchor_path) if full_anchor_path is not None else None
                ),
                "segment_anchors": (
                    _sha256(segment_anchor_path) if segment_anchor_path is not None else None
                ),
                "annotations": _sha256(annotation_path),
            },
        },
        "predictions": str(prediction_path),
        "diagnostics_visualization": (
            str(diagnostic_video_path) if diagnostic_video_path is not None else None
        ),
        "metrics": metrics,
        "quality_gates": gates,
    }
    _write_json_atomic(report_path, report)
    return exit_code, {
        "status": status,
        "exit_code": exit_code,
        "benchmark_id": benchmark_id,
        "predictions": str(prediction_path),
        "report": str(report_path),
        "diagnostics_visualization": (
            str(diagnostic_video_path) if diagnostic_video_path is not None else None
        ),
        "failures": gates["failures"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run deterministic videoAnalyst benchmarks.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Predict, score, report, and apply quality gates.")
    run_parser.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        exit_code, result = run_benchmark(args.config)
    except BenchmarkInputError as exc:
        exit_code = EXIT_INVALID_INPUT
        result = {
            "status": "invalid_input",
            "exit_code": exit_code,
            "failures": [{"code": exc.code, "message": str(exc), "repairable": False}],
        }
    except Exception as exc:  # pragma: no cover - final machine-readable CLI boundary
        exit_code = EXIT_RUNTIME_FAILURE
        result = {
            "status": "runtime_failure",
            "exit_code": exit_code,
            "failures": [
                {
                    "code": "RUNTIME_FAILURE",
                    "message": str(exc),
                    "error_type": type(exc).__name__,
                    "repairable": True,
                }
            ],
        }
    print(json.dumps(result, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
