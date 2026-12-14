"""Annotated overlay video rendering for M2 player tracking review."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from .calibration import (
    annotate_tracks_with_pitch_mask,
    draw_grid_overlay_on_frame,
    load_calibration,
    lookup_calibration_entry,
)
from .detection import DEFAULT_MODEL
from .ingest import sample_frames
from .teams import (
    REFEREE,
    TEAM_A,
    TEAM_B,
    UNKNOWN,
    apply_team_assignments,
    assignment_color_centroids,
    cluster_team_colors,
    summarize_assignments,
    track_color_features,
)
from .tracking import track_video_segment_for_manifest


TEAM_DRAW_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    TEAM_A: (50, 80, 255),
    TEAM_B: (255, 190, 40),
    REFEREE: (0, 230, 255),
    UNKNOWN: (240, 240, 240),
}
PITCH_MASK_DROPPED_COLOR_BGR = (150, 150, 150)
PITCH_MASK_DROPPED_THICKNESS_PX = 1
PITCH_MASK_KEPT_STATUSES = {
    "kept",
    "passed_unfiltered_no_usable_calibration",
    "passed_unfiltered_stale_too_old",
}


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for overlay rendering. "
            "Install dependencies with `python -m pip install -e .`."
        ) from exc
    return cv2


def _np():
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError("numpy is required for overlay rendering.") from exc
    return np


def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg  # type: ignore
    except ImportError as exc:
        raise RuntimeError("imageio-ffmpeg is required for MP4 encoding.") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def render_overlay_frame(frame, tracks: Iterable[dict[str, Any]]):
    cv2 = _require_cv2()
    overlay = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = (int(round(float(value))) for value in track["bbox_xyxy"])
        track_id = int(track["track_id"])
        pitch_mask_status = track.get("pitch_mask_status")
        if pitch_mask_status is not None and pitch_mask_status != "kept":
            color = PITCH_MASK_DROPPED_COLOR_BGR
            label_reason = _pitch_mask_status_label(str(pitch_mask_status))
            label = f"{track_id} {label_reason}" if track_id >= 0 else label_reason
            thickness = PITCH_MASK_DROPPED_THICKNESS_PX
            label_text_color = (255, 255, 255)
        else:
            team = str(track.get("team") or UNKNOWN)
            color = TEAM_DRAW_COLORS_BGR.get(team, TEAM_DRAW_COLORS_BGR[UNKNOWN])
            label = f"{track_id} {team.replace('_', ' ')}" if track_id >= 0 else team.replace("_", " ")
            thickness = 2
            label_text_color = (0, 0, 0)

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        label_y1 = max(0, y1 - text_height - baseline - 6)
        label_y2 = label_y1 + text_height + baseline + 6
        label_x2 = min(overlay.shape[1] - 1, x1 + text_width + 8)
        cv2.rectangle(overlay, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            overlay,
            label,
            (x1 + 4, label_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            label_text_color,
            1,
            cv2.LINE_AA,
        )
    return overlay


def _pitch_mask_status_label(status: str) -> str:
    labels = {
        "dropped_off_pitch_position": "off-pitch",
        "dropped_too_small": "too-small",
        "passed_unfiltered_no_usable_calibration": "unfiltered",
        "passed_unfiltered_stale_too_old": "stale",
    }
    return labels.get(status, status.replace("dropped_", "").replace("_", "-"))


def write_overlay_video(
    manifest: dict[str, Any],
    tracks: Iterable[dict[str, Any]],
    output_video: str | Path,
    output_fps: float,
    calibration_set: dict[str, Any] | None = None,
    draw_grid: bool = True,
) -> int:
    cv2 = _require_cv2()
    frames = list(manifest.get("frames", []))
    tracks_by_frame: dict[int, list[dict[str, Any]]] = {}
    for track in tracks:
        tracks_by_frame.setdefault(int(track["frame_index"]), []).append(track)

    if not frames:
        raise RuntimeError("No sampled frames available for overlay rendering")

    first = cv2.imread(frames[0]["path"])
    if first is None:
        raise RuntimeError(f"Could not read frame: {frames[0]['path']}")
    height, width = first.shape[:2]
    output = Path(output_video)
    output.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = _ffmpeg_exe()
    command = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        f"{output_fps:.6f}",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    written = 0
    try:
        for frame_info in frames:
            frame = first if written == 0 else cv2.imread(frame_info["path"])
            if frame is None:
                raise RuntimeError(f"Could not read frame: {frame_info['path']}")
            if calibration_set is not None and draw_grid:
                lookup = lookup_calibration_entry(calibration_set, float(frame_info["timestamp_seconds"]))
                frame = draw_grid_overlay_on_frame(frame, lookup["entry"])
            annotated = render_overlay_frame(frame, tracks_by_frame.get(int(frame_info["sample_index"]), []))
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            proc.stdin.write(rgb.tobytes())
            written += 1
    finally:
        proc.stdin.close()
    _stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while writing {output}: {stderr.decode('utf-8', 'replace')}")
    return written


def run_tracking_for_manifest(
    manifest: dict[str, Any],
    model_name: str = DEFAULT_MODEL,
    confidence: float = 0.25,
    image_size: int = 960,
    device: str = "cpu",
    tracker_config: str = "bytetrack.yaml",
    tracker_stride: int = 1,
) -> list[dict[str, Any]]:
    return track_video_segment_for_manifest(
        manifest,
        model_name=model_name,
        confidence=confidence,
        image_size=image_size,
        device=device,
        tracker_config=tracker_config,
        tracker_stride=tracker_stride,
    )


def build_team_assignments_for_manifest(
    manifest: dict[str, Any],
    tracks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, Any]]:
    cv2 = _require_cv2()
    frames_by_index = {}
    for frame_info in manifest.get("frames", []):
        frame = cv2.imread(frame_info["path"])
        if frame is None:
            raise RuntimeError(f"Could not read frame: {frame_info['path']}")
        frames_by_index[int(frame_info["sample_index"])] = frame
    features = track_color_features(frames_by_index, tracks)
    assignments = cluster_team_colors(features)
    return apply_team_assignments(tracks, assignments), assignments


def frame_track_stats(tracks: Iterable[dict[str, Any]], frame_count: int) -> dict[str, Any]:
    np = _np()
    counts = [0] * frame_count
    track_ids: set[int] = set()
    observations_by_track: dict[int, set[int]] = {}
    for track in tracks:
        frame_index = int(track["frame_index"])
        if 0 <= frame_index < frame_count:
            counts[frame_index] += 1
        track_id = int(track["track_id"])
        if track_id >= 0:
            track_ids.add(track_id)
            observations_by_track.setdefault(track_id, set()).add(frame_index)
    values = np.array(counts, dtype=float)
    track_lengths = np.array([len(frames) for frames in observations_by_track.values()], dtype=float)
    return {
        "frame_count": frame_count,
        "track_observations": int(values.sum()),
        "unique_track_ids": len(track_ids),
        "tracks_per_frame_min": int(values.min()) if frame_count else 0,
        "tracks_per_frame_mean": float(values.mean()) if frame_count else 0.0,
        "tracks_per_frame_max": int(values.max()) if frame_count else 0,
        "track_length_frames_mean": float(track_lengths.mean()) if len(track_lengths) else 0.0,
        "track_length_frames_max": int(track_lengths.max()) if len(track_lengths) else 0,
    }


def run_overlay_checkpoint(
    video_path: str | Path,
    output_video: str | Path,
    sample_fps: float = 5.0,
    start_seconds: float = 420.0,
    duration_seconds: float = 45.0,
    frames_dir: str | Path | None = None,
    model_name: str = DEFAULT_MODEL,
    confidence: float = 0.25,
    image_size: int = 960,
    device: str = "cpu",
    tracker_config: str = "bytetrack.yaml",
    tracker_stride: int = 1,
    calibration_set_path: str | Path | None = None,
    min_detection_height_px: float = 55.0,
    draw_grid: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    video = Path(video_path)
    output = Path(output_video)
    frames_output = Path(frames_dir) if frames_dir else Path("output") / "frames" / f"{video.stem}-m2-checkpoint"
    manifest = sample_frames(
        video,
        frames_output,
        sample_fps=sample_fps,
        start_seconds=start_seconds,
        duration_seconds=duration_seconds,
    )

    tracks = run_tracking_for_manifest(
        manifest,
        model_name=model_name,
        confidence=confidence,
        image_size=image_size,
        device=device,
        tracker_config=tracker_config,
        tracker_stride=tracker_stride,
    )
    calibration_set: dict[str, Any] | None = None
    pitch_mask_diagnostics: dict[str, Any] = {"enabled": False}
    display_tracks = tracks
    assignment_source_tracks = tracks
    if calibration_set_path is not None:
        calibration_set = load_calibration(calibration_set_path)
        display_tracks, pitch_mask_diagnostics = annotate_tracks_with_pitch_mask(
            tracks,
            calibration_set,
            min_bbox_height_px=min_detection_height_px,
        )
        assignment_source_tracks = [
            track
            for track in display_tracks
            if track.get("pitch_mask_status") in PITCH_MASK_KEPT_STATUSES
        ]
    enriched_assignment_tracks, assignments = build_team_assignments_for_manifest(manifest, assignment_source_tracks)
    enriched_tracks = apply_team_assignments(display_tracks, assignments)
    centroids = assignment_color_centroids(assignments)
    print("Team color centroids:")
    print(json.dumps(centroids, indent=2))
    written_frames = write_overlay_video(
        manifest,
        enriched_tracks,
        output,
        output_fps=sample_fps,
        calibration_set=calibration_set,
        draw_grid=draw_grid,
    )

    summary = {
        "video": str(video),
        "output_video": str(output),
        "frames_dir": str(frames_output),
        "sample_fps": sample_fps,
        "start_seconds": start_seconds,
        "duration_seconds": duration_seconds,
        "model": model_name,
        "confidence": confidence,
        "image_size": image_size,
        "device": device,
        "tracker_config": tracker_config,
        "tracker_stride": tracker_stride,
        "written_frames": written_frames,
        "runtime_seconds": time.perf_counter() - started,
        "pitch_mask": pitch_mask_diagnostics,
        "tracking": frame_track_stats(enriched_assignment_tracks, len(manifest.get("frames", []))),
        "teams": summarize_assignments(assignments),
        "team_color_centroids": centroids,
    }

    tracks_json = output.parent / f"{output.stem}.tracks.json"
    teams_json = output.parent / f"{output.stem}.teams.json"
    summary_json = output.parent / f"{output.stem}.summary.json"
    tracks_json.write_text(
        json.dumps(
            {
                "manifest": str(frames_output / "manifest.json"),
                "tracks": enriched_tracks,
                "tracker_stride": tracker_stride,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    teams_json.write_text(
        json.dumps(
            {
                "assignments": [asdict(assignments[track_id]) for track_id in sorted(assignments)],
                "summary": summary["teams"],
                "centroids": centroids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def default_overlay_path(video_path: Path) -> Path:
    return Path("output") / "overlay" / f"{video_path.stem}-m2-checkpoint.mp4"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render an M2 detection/tracking/team overlay video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output-video", type=Path)
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--start-seconds", type=float, default=420.0)
    parser.add_argument("--duration-seconds", type=float, default=45.0)
    parser.add_argument("--frames-dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tracker-config", default="bytetrack.yaml")
    parser.add_argument("--calibration-set", type=Path, default=None)
    parser.add_argument("--min-detection-height-px", type=float, default=55.0)
    parser.add_argument(
        "--hide-grid-overlay",
        action="store_true",
        help="Do not draw the calibration grid on the checkpoint video when --calibration-set is provided.",
    )
    parser.add_argument(
        "--tracker-stride",
        type=int,
        default=1,
        help="Native video frame stride used to update the tracker before subsampling output observations.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    output_video = args.output_video or default_overlay_path(args.video)
    summary = run_overlay_checkpoint(
        args.video,
        output_video,
        sample_fps=args.sample_fps,
        start_seconds=args.start_seconds,
        duration_seconds=args.duration_seconds,
        frames_dir=args.frames_dir,
        model_name=args.model,
        confidence=args.confidence,
        image_size=args.image_size,
        device=args.device,
        tracker_config=args.tracker_config,
        tracker_stride=args.tracker_stride,
        calibration_set_path=args.calibration_set,
        min_detection_height_px=args.min_detection_height_px,
        draw_grid=not args.hide_grid_overlay,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
