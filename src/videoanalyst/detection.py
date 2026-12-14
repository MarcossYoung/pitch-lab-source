"""YOLO person detection helpers for sampled rugby frames."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


PERSON_CLASS_ID = 0
DEFAULT_MODEL = "yolov8n.pt"


@dataclass(frozen=True)
class Detection:
    frame_index: int
    timestamp_seconds: float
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
            "ultralytics is required for player detection. "
            "Install dependencies with `python -m pip install -e .`."
        ) from exc
    return YOLO


class PersonDetector:
    """Small YOLO wrapper tuned for CPU-friendly person detection."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        confidence: float = 0.25,
        image_size: int = 960,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.model = _require_yolo()(model_name)

    def detect_frame(
        self,
        frame,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[Detection]:
        results = self.model.predict(
            source=frame,
            classes=[PERSON_CLASS_ID],
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        return detections_from_result(results[0], frame_index, timestamp_seconds)


def detections_from_result(result: Any, frame_index: int, timestamp_seconds: float) -> list[Detection]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    names = getattr(result, "names", {}) or {}
    detections: list[Detection] = []
    for box in boxes:
        class_id = int(box.cls.item()) if box.cls is not None else PERSON_CLASS_ID
        if class_id != PERSON_CLASS_ID:
            continue
        xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
        confidence = float(box.conf.item()) if box.conf is not None else 0.0
        detections.append(
            Detection(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                bbox_xyxy=xyxy,  # type: ignore[arg-type]
                confidence=confidence,
                class_id=class_id,
                class_name=str(names.get(class_id, "person")),
            )
        )
    return detections


def load_manifest_frames(manifest_path: str | Path) -> list[dict[str, Any]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return list(manifest.get("frames", []))


def run_detection_on_manifest(
    manifest_path: str | Path,
    output_json: str | Path,
    model_name: str = DEFAULT_MODEL,
    confidence: float = 0.25,
    image_size: int = 960,
    device: str = "cpu",
) -> dict[str, Any]:
    cv2 = _require_cv2()
    detector = PersonDetector(
        model_name=model_name,
        confidence=confidence,
        image_size=image_size,
        device=device,
    )
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    detections: list[dict[str, Any]] = []
    for frame_info in manifest.get("frames", []):
        frame = cv2.imread(frame_info["path"])
        if frame is None:
            raise RuntimeError(f"Could not read frame: {frame_info['path']}")
        frame_detections = detector.detect_frame(
            frame,
            frame_index=int(frame_info["sample_index"]),
            timestamp_seconds=float(frame_info["timestamp_seconds"]),
        )
        detections.extend(asdict(detection) for detection in frame_detections)

    result = {
        "manifest": str(manifest_path),
        "model": model_name,
        "confidence": confidence,
        "image_size": image_size,
        "device": device,
        "detections": detections,
    }
    path = Path(output_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def detection_count_by_frame(detections: Iterable[Detection]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for detection in detections:
        counts[detection.frame_index] = counts.get(detection.frame_index, 0) + 1
    return counts


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run YOLO person detection on a sampled-frame manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_detection_on_manifest(
        args.manifest,
        args.output_json,
        model_name=args.model,
        confidence=args.confidence,
        image_size=args.image_size,
        device=args.device,
    )
    print(f"Wrote {len(result['detections'])} detection(s) to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
