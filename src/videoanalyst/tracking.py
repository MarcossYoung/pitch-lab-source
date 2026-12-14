"""ByteTrack-based player tracking for rugby video segments."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from .detection import DEFAULT_MODEL, PERSON_CLASS_ID
from .ingest import probe_video
from .video_source import open_video


@dataclass(frozen=True)
class PlayerTrack:
    frame_index: int
    timestamp_seconds: float
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for frame reading. "
            "Install dependencies with `python -m pip install -e .`."
        ) from exc
    return cv2


def _require_yolo():
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required for player tracking. "
            "Install dependencies with `python -m pip install -e .`."
        ) from exc
    return YOLO


class PlayerTracker:
    """Sequential ByteTrack wrapper using Ultralytics' persistent tracker state."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        confidence: float = 0.25,
        image_size: int = 960,
        device: str = "cpu",
        tracker_config: str = "bytetrack.yaml",
        classes: tuple[int, ...] = (PERSON_CLASS_ID,),
        agnostic_nms: bool = False,
    ) -> None:
        self.classes = tuple(classes)
        self.agnostic_nms = agnostic_nms
        self.model_name = model_name
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.tracker_config = tracker_config
        self.model = _require_yolo()(model_name)

    def track_frame(
        self,
        frame,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[PlayerTrack]:
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            classes=list(self.classes),
            agnostic_nms=self.agnostic_nms,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        return tracks_from_result(results[0], frame_index, timestamp_seconds, keep_classes=self.classes)


def tracks_from_result(result: Any, frame_index: int, timestamp_seconds: float, keep_classes: tuple[int, ...] = (PERSON_CLASS_ID,)) -> list[PlayerTrack]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    names = getattr(result, "names", {}) or {}
    tracks: list[PlayerTrack] = []
    for box_index, box in enumerate(boxes):
        class_id = int(box.cls.item()) if box.cls is not None else PERSON_CLASS_ID
        if class_id not in keep_classes:
            continue
        raw_track_id = getattr(boxes, "id", None)
        if raw_track_id is not None and raw_track_id[box_index] is not None:
            track_id = int(raw_track_id[box_index].item())
        else:
            track_id = -(box_index + 1)
        xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
        confidence = float(box.conf.item()) if box.conf is not None else 0.0
        tracks.append(
            PlayerTrack(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                track_id=track_id,
                bbox_xyxy=xyxy,  # type: ignore[arg-type]
                confidence=confidence,
                class_id=class_id,
                class_name=str(names.get(class_id, "person")),
            )
        )
    return tracks


def run_tracking_on_manifest(
    manifest_path: str | Path,
    output_json: str | Path,
    model_name: str = DEFAULT_MODEL,
    confidence: float = 0.25,
    image_size: int = 960,
    device: str = "cpu",
    tracker_config: str = "bytetrack.yaml",
    tracker_stride: int = 1,
    classes: tuple[int, ...] = (PERSON_CLASS_ID,),
    agnostic_nms: bool = False,
) -> dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    tracks = track_video_segment_for_manifest(
        manifest,
        model_name=model_name,
        confidence=confidence,
        image_size=image_size,
        device=device,
        tracker_config=tracker_config,
        tracker_stride=tracker_stride,
        classes=classes,
        agnostic_nms=agnostic_nms,
    )

    result = {
        "manifest": str(manifest_path),
        "model": model_name,
        "confidence": confidence,
        "image_size": image_size,
        "device": device,
        "tracker_config": tracker_config,
        "tracker_stride": tracker_stride,
        "classes": list(classes),
        "agnostic_nms": agnostic_nms,
        "tracks": tracks,
    }
    path = Path(output_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def track_video_segment_for_manifest(
    manifest: dict[str, Any],
    model_name: str = DEFAULT_MODEL,
    confidence: float = 0.25,
    image_size: int = 960,
    device: str = "cpu",
    tracker_config: str = "bytetrack.yaml",
    tracker_stride: int = 1,
    classes: tuple[int, ...] = (PERSON_CLASS_ID,),
    agnostic_nms: bool = False,
) -> list[dict[str, Any]]:
    """Track the source video at native cadence, recording sampled-frame observations.

    The ingest manifest is still the render contract, but it is no longer the tracker input.
    ByteTrack sees intervening native frames so its motion model is not forced to associate
    players across the larger time gaps introduced by the checkpoint output sampling rate.
    """

    if tracker_stride <= 0:
        raise ValueError("tracker_stride must be positive")

    frames = list(manifest.get("frames", []))
    if not frames:
        return []

    video_path = manifest.get("video")
    if not video_path:
        return track_sampled_frames_from_manifest(
            manifest,
            model_name=model_name,
            confidence=confidence,
            image_size=image_size,
            device=device,
            tracker_config=tracker_config,
        )

    targets_by_source_frame = {
        int(frame_info["source_frame_index"]): frame_info
        for frame_info in frames
        if "source_frame_index" in frame_info
    }
    if not targets_by_source_frame:
        return track_sampled_frames_from_manifest(
            manifest,
            model_name=model_name,
            confidence=confidence,
            image_size=image_size,
            device=device,
            tracker_config=tracker_config,
        )

    cv2 = _require_cv2()
    tracker = PlayerTracker(
        model_name=model_name,
        confidence=confidence,
        image_size=image_size,
        device=device,
        tracker_config=tracker_config,
        classes=classes,
        agnostic_nms=agnostic_nms,
    )
    metadata = manifest.get("metadata") or {}
    source_fps = float(metadata.get("fps") or probe_video(video_path).fps or 25.0)
    start_source_frame = min(targets_by_source_frame)
    end_source_frame = max(targets_by_source_frame)

    cap = open_video(cv2, video_path, int(manifest.get("video_first_frame", 0)))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    tracks: list[dict[str, Any]] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_source_frame)
    source_frame_index = start_source_frame
    try:
        while source_frame_index <= end_source_frame:
            ok, frame = cap.read()
            if not ok:
                break
            frame_info = targets_by_source_frame.get(source_frame_index)
            should_update_tracker = frame_info is not None or (
                (source_frame_index - start_source_frame) % tracker_stride == 0
            )
            if should_update_tracker:
                timestamp_seconds = source_frame_index / source_fps
                frame_index = source_frame_index
                if frame_info is not None:
                    timestamp_seconds = float(frame_info["timestamp_seconds"])
                    frame_index = int(frame_info["sample_index"])
                frame_tracks = tracker.track_frame(frame, frame_index=frame_index, timestamp_seconds=timestamp_seconds)
                if frame_info is not None:
                    tracks.extend(asdict(track) for track in frame_tracks)
            source_frame_index += 1
    finally:
        cap.release()

    return compact_track_ids(tracks)


def track_sampled_frames_from_manifest(
    manifest: dict[str, Any],
    model_name: str = DEFAULT_MODEL,
    confidence: float = 0.25,
    image_size: int = 960,
    device: str = "cpu",
    tracker_config: str = "bytetrack.yaml",
) -> list[dict[str, Any]]:
    """Compatibility path for manifests that do not point back to source frames."""

    cv2 = _require_cv2()
    tracker = PlayerTracker(
        model_name=model_name,
        confidence=confidence,
        image_size=image_size,
        device=device,
        tracker_config=tracker_config,
    )
    tracks: list[dict[str, Any]] = []
    for frame_info in manifest.get("frames", []):
        frame = cv2.imread(frame_info["path"])
        if frame is None:
            raise RuntimeError(f"Could not read frame: {frame_info['path']}")
        frame_tracks = tracker.track_frame(
            frame,
            frame_index=int(frame_info["sample_index"]),
            timestamp_seconds=float(frame_info["timestamp_seconds"]),
        )
        tracks.extend(asdict(track) for track in frame_tracks)
    return compact_track_ids(tracks)


def track_count_by_frame(tracks: Iterable[PlayerTrack]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for track in tracks:
        counts[track.frame_index] = counts.get(track.frame_index, 0) + 1
    return counts


def compact_track_ids(tracks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remap positive tracker IDs to first-seen consecutive IDs for readable overlays."""

    id_map: dict[int, int] = {}
    next_id = 1
    compacted: list[dict[str, Any]] = []
    for track in tracks:
        item = dict(track)
        raw_id = int(item["track_id"])
        item["raw_track_id"] = raw_id
        if raw_id >= 0:
            if raw_id not in id_map:
                id_map[raw_id] = next_id
                next_id += 1
            item["track_id"] = id_map[raw_id]
        compacted.append(item)
    return compacted


RUGBY_TRACKER_CONFIG = str(Path(__file__).with_name("trackers") / "botsort_gmc_loose.yaml")
# CLI defaults = the provisional rugby preset. Python function defaults (used by visualize.py and tests) are unchanged:
# pass tracker_config="bytetrack.yaml", confidence=0.25, tracker_stride=1 explicitly to reproduce the old behaviour.
CLI_DEFAULTS = {"confidence": 0.10, "tracker_stride": 3, "tracker_config": RUGBY_TRACKER_CONFIG, "agnostic_nms": True}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run YOLO player tracking (default: BoT-SORT with camera-motion compensation, rugby preset) on a frame manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--confidence", type=float, default=CLI_DEFAULTS["confidence"], help="Detector confidence cut; the tracker needs low-confidence detections for its second association pass.")
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tracker-config", default=CLI_DEFAULTS["tracker_config"], help="Ultralytics tracker yaml; use bytetrack.yaml for the old behaviour.")
    parser.add_argument(
        "--tracker-stride",
        type=int,
        default=CLI_DEFAULTS["tracker_stride"],
        help="Native video frame stride used to update the tracker before subsampling output observations (default 3 = 10 fps at 30 fps video).",
    )
    parser.add_argument("--classes", type=int, nargs="+", default=[PERSON_CLASS_ID], help="Class ids to track (fine-tuned model: 0 player, 1 referee).")
    parser.add_argument("--agnostic-nms", action=argparse.BooleanOptionalAction, default=CLI_DEFAULTS["agnostic_nms"], help="Merge overlapping boxes across classes (avoids player+referee boxes on one person). Use --no-agnostic-nms to disable.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_tracking_on_manifest(
        args.manifest,
        args.output_json,
        model_name=args.model,
        confidence=args.confidence,
        image_size=args.image_size,
        device=args.device,
        tracker_config=args.tracker_config,
        tracker_stride=args.tracker_stride,
        classes=tuple(args.classes),
        agnostic_nms=args.agnostic_nms,
    )
    print(f"Wrote {len(result['tracks'])} track observation(s) to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
