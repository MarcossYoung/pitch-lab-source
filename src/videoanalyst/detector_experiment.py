"""Controlled person-detector / pose comparison on the reviewed positioning frames.

Same native images, same reviewed players, same one-to-one IoU matching policy and the same
provisional manual reference as R1. Nothing here trains, tunes on, or reads labels at inference time;
labels are used only afterwards to score. Pretrained weights are used as downloaded.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from .auto_calibration import _read_json, _write_json_atomic
from .camera_model import image_to_pitch
from .pitch_reference_validation import stats
from .positioning_r1 import MATCHING, box_iou, match_boxes
from .positioning_review import file_hash

LEFT_ANKLE, RIGHT_ANKLE = 15, 16
OVERLAP_FRACTION = 0.25      # reviewed box covered >= this by another reviewed box -> "overlapped"
DUPLICATE_IOU = 0.70         # two detections this similar -> duplicate pair

CONFIGS = [
    {"id": "yolov8n-960-c25", "weights": "yolov8n.pt", "imgsz": 960, "conf": .25, "note": "baseline (R1)"},
    {"id": "yolov8n-960-c10", "weights": "yolov8n.pt", "imgsz": 960, "conf": .10, "note": "baseline, lower confidence"},
    {"id": "yolov8m-960-c25", "weights": "yolov8m.pt", "imgsz": 960, "conf": .25},
    {"id": "yolov8m-1280-c25", "weights": "yolov8m.pt", "imgsz": 1280, "conf": .25},
    {"id": "yolov8x-960-c25", "weights": "yolov8x.pt", "imgsz": 960, "conf": .25},
    {"id": "yolo11m-960-c25", "weights": "yolo11m.pt", "imgsz": 960, "conf": .25},
    {"id": "yolo26s-960-c25", "weights": "yolo26s.pt", "imgsz": 960, "conf": .25},
    {"id": "yolo26m-960-c25", "weights": "yolo26m.pt", "imgsz": 960, "conf": .25},
    {"id": "yolov8m-pose-960-c25", "weights": "yolov8m-pose.pt", "imgsz": 960, "conf": .25, "pose": True, "note": "pose model as detector"},
    {"id": "yolo26m-pose-960-c25", "weights": "yolo26m-pose.pt", "imgsz": 960, "conf": .25, "pose": True, "note": "pose model as detector"},
    {"id": "yolov8m-pose-1280-c05", "weights": "yolov8m-pose.pt", "imgsz": 1280, "conf": .05, "pose": True, "note": "pose as detector, low confidence + high res"},
    {"id": "yolov8m+pose-crops", "weights": "yolov8m.pt", "imgsz": 960, "conf": .25, "pose": True, "pose_weights": "yolov8m-pose.pt", "note": "box detector, then pose on upscaled crops"},
    {"id": "ft-pilot-960-c25", "weights": "output/finetune/pilot-subset-v1/weights/best.pt", "imgsz": 960, "conf": .25, "classes": [0, 1], "note": "pilot fine-tune (player+referee classes)"},
    {"id": "ft-pilot-960-c10", "weights": "output/finetune/pilot-subset-v1/weights/best.pt", "imgsz": 960, "conf": .10, "classes": [0, 1], "note": "pilot fine-tune, lower confidence"},
    {"id": "ft-pilot-1280-c10", "weights": "output/finetune/pilot-subset-v1/weights/best.pt", "imgsz": 1280, "conf": .10, "classes": [0, 1], "note": "pilot fine-tune at higher inference resolution"},
    {"id": "e1-1280-c25", "weights": "output/finetune/e1-v8s-1280/best.pt", "imgsz": 1280, "conf": .25, "classes": [0, 1], "note": "Kaggle e1: YOLOv8s, 1280, 100 epochs, pilot-v3"},
    {"id": "e1-1280-c10", "weights": "output/finetune/e1-v8s-1280/best.pt", "imgsz": 1280, "conf": .10, "classes": [0, 1], "note": "e1, lower confidence"},
    {"id": "e1-960-c25", "weights": "output/finetune/e1-v8s-1280/best.pt", "imgsz": 960, "conf": .25, "classes": [0, 1], "note": "e1 at 960 (faster)"},
    {"id": "e1-1280-c25-ag", "weights": "output/finetune/e1-v8s-1280/best.pt", "imgsz": 1280, "conf": .25, "classes": [0, 1], "agnostic": True, "note": "e1, class-agnostic NMS"},
    {"id": "e1-1280-c10-ag", "weights": "output/finetune/e1-v8s-1280/best.pt", "imgsz": 1280, "conf": .10, "classes": [0, 1], "agnostic": True, "note": "e1, class-agnostic NMS, lower confidence"},
    {"id": "e1-960-c25-ag", "weights": "output/finetune/e1-v8s-1280/best.pt", "imgsz": 960, "conf": .25, "classes": [0, 1], "agnostic": True, "note": "e1 at 960, class-agnostic NMS"},
    {"id": "yolov8m+yolo26pose-crops", "weights": "yolov8m.pt", "imgsz": 960, "conf": .25, "pose": True, "pose_weights": "yolo26m-pose.pt", "note": "box detector, then pose on upscaled crops"},
]
CROP_HEIGHT = 320


def overlap_flags(boxes):
    """True where another reviewed box covers >= OVERLAP_FRACTION of this box's area."""
    flags = []
    for i, a in enumerate(boxes):
        area = max(1e-9, (a[2]-a[0])*(a[3]-a[1]))
        covered = 0.
        for j, b in enumerate(boxes):
            if i != j:
                inter = max(0., min(a[2], b[2])-max(a[0], b[0]))*max(0., min(a[3], b[3])-max(a[1], b[1]))
                covered = max(covered, inter/area)
        flags.append(covered >= OVERLAP_FRACTION)
    return flags


def duplicate_pairs(detections):
    return sum(box_iou(a["bbox_xyxy"], b["bbox_xyxy"]) >= DUPLICATE_IOU
               for i, a in enumerate(detections) for b in detections[i+1:])


def foot_pixel(detection, min_confidence=.3):
    """Mean of confident ankle keypoints; None when pose gives no usable foot."""
    pts = [kp for kp in (detection.get("keypoints") or [])[LEFT_ANKLE:RIGHT_ANKLE+1] if kp[2] >= min_confidence]
    return {"x": float(np.mean([p[0] for p in pts])), "y": float(np.mean([p[1] for p in pts]))} if pts else None


def _load(weights_dir, name):
    from ultralytics import YOLO
    path = Path(weights_dir)/name
    return YOLO(str(path) if path.is_file() else name)


def pose_on_crops(pose_model, image, detections, margin=.15):
    """Second stage: upscale each detected person crop and read its ankle keypoints (mapped back to the full frame)."""
    h, w = image.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        mx, my = (x2-x1)*margin, (y2-y1)*margin
        cx1, cy1, cx2, cy2 = max(0, int(x1-mx)), max(0, int(y1-my)), min(w, int(x2+mx)+1), min(h, int(y2+my)+1)
        crop = image[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        scale = CROP_HEIGHT/crop.shape[0]
        big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        result = pose_model.predict(big, conf=.1, imgsz=CROP_HEIGHT, device="cpu", verbose=False)[0]
        if result.keypoints is None or not len(result.boxes):
            continue
        # The person whose box centre is closest to the crop centre is the target.
        centres = result.boxes.xywh[:, :2].numpy()
        k = int(np.argmin(np.hypot(centres[:, 0]-big.shape[1]/2, centres[:, 1]-big.shape[0]/2)))
        kp = np.concatenate([result.keypoints.xy[k].numpy(), result.keypoints.conf[k].numpy()[:, None]], axis=1)
        kp[:, 0] = kp[:, 0]/scale+cx1
        kp[:, 1] = kp[:, 1]/scale+cy1
        det["keypoints"] = kp.tolist()


def infer(config, weights_dir, frames, manifest_path):
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = _load(weights_dir, config["weights"])
    pose_model = _load(weights_dir, config["pose_weights"]) if config.get("pose_weights") else None
    out = []
    for f in frames:
        image = cv2.imread(str(manifest_path.parent/f["image"]))
        start = time.perf_counter()
        result = model.predict(image, conf=config["conf"], imgsz=config["imgsz"], classes=config.get("classes", [0]), agnostic_nms=config.get("agnostic", False), device="cpu", verbose=False)[0]
        elapsed = time.perf_counter()-start
        rows = []
        boxes = result.boxes
        for k in range(len(boxes)):
            row = {"bbox_xyxy": [float(v) for v in boxes.xyxy[k].tolist()], "confidence": float(boxes.conf[k]), "class_id": int(boxes.cls[k])}
            if config.get("pose") and not pose_model and result.keypoints is not None:
                row["keypoints"] = np.concatenate([result.keypoints.xy[k].numpy(), result.keypoints.conf[k].numpy()[:, None]], axis=1).tolist()
            rows.append(row)
        rows.sort(key=lambda r: (*r["bbox_xyxy"], -r["confidence"]))
        for i, r in enumerate(rows):
            r["detection_id"] = f"f{f['frame_index']}-d{i+1}"
        if pose_model:
            pose_on_crops(pose_model, image, rows)
            elapsed = time.perf_counter()-start
        out.append({"frame_index": f["frame_index"], "inference_seconds": elapsed, "detections": rows})
    return out


def score(config, detections_by_frame, frames):
    """Score one configuration against reviewed observations; labels never reach inference."""
    per = {k: [] for k in ("recall_all", "recall_overlapped", "recall_isolated", "recall_eligible")}
    counts = dict(players=0, matched=0, over=0, over_m=0, iso=0, iso_m=0, elig=0, elig_m=0, dets=0, unmatched_dets=0, dups=0)
    px_bbox, px_foot, m_bbox, m_foot, fallbacks, timings = [], [], [], [], 0, []
    for frame, found in zip(frames, detections_by_frame):
        players = frame["players"]
        dets = found["detections"]
        timings.append(found["inference_seconds"])
        pairs, _, unmatched_d = match_boxes(players, dets, MATCHING)
        matched = {p["observation_index"]: p for p in pairs}
        flags = overlap_flags([p["bbox_xyxy"] for p in players])
        counts["dets"] += len(dets); counts["unmatched_dets"] += len(unmatched_d); counts["dups"] += duplicate_pairs(dets)
        model = frame["reference"]["fits"].get("fixed_position", {}).get("model")
        for i, p in enumerate(players):
            if p["role"] != "player":
                continue
            hit = i in matched
            counts["players"] += 1; counts["matched"] += hit
            counts["over" if flags[i] else "iso"] += 1
            counts["over_m" if flags[i] else "iso_m"] += hit
            if p["map_eligible"]:
                counts["elig"] += 1; counts["elig_m"] += hit
            if not (hit and p["map_eligible"]):
                continue
            det = dets[matched[i]["detection_index"]]
            truth = p["ground_pixel"]
            bottom = {"x": (det["bbox_xyxy"][0]+det["bbox_xyxy"][2])/2, "y": det["bbox_xyxy"][3]}
            foot = foot_pixel(det)
            if config.get("pose") and foot is None:
                fallbacks += 1
            use = foot if foot else bottom
            px_bbox.append(float(np.hypot(bottom["x"]-truth["x"], bottom["y"]-truth["y"])))
            px_foot.append(float(np.hypot(use["x"]-truth["x"], use["y"]-truth["y"])))
            ref = p["positions"].get("fixed_position", {})
            if model and ref.get("status") == "projected_provisional":
                for pixel, bucket in ((bottom, m_bbox), (use, m_foot)):
                    xy = image_to_pitch(model, [[pixel["x"], pixel["y"]]])[0]
                    bucket.append(float(np.hypot(xy[0]-ref["x_m"], xy[1]-ref["y_m"])))
    rate = lambda a, b: (a/b if b else None)
    result = {"id": config["id"], "weights": config["weights"], "imgsz": config["imgsz"], "conf": config["conf"],
              "reviewed_players": counts["players"],
              "recall_all": rate(counts["matched"], counts["players"]),
              "recall_overlapped": rate(counts["over_m"], counts["over"]), "overlapped_players": counts["over"],
              "recall_isolated": rate(counts["iso_m"], counts["iso"]), "isolated_players": counts["iso"],
              "recall_eligible": rate(counts["elig_m"], counts["elig"]), "eligible_players": counts["elig"],
              "detections": counts["dets"], "unmatched_detections": counts["unmatched_dets"], "duplicate_pairs": counts["dups"],
              "ground_px_bbox_bottom": stats(px_bbox), "ground_metres_bbox_bottom": stats(m_bbox),
              "seconds_per_frame_median": float(np.median(timings[1:] or timings))}
    if config.get("pose"):
        result.update(ground_px_pose_feet=stats(px_foot), ground_metres_pose_feet=stats(m_foot), pose_foot_fallbacks_to_bbox=fallbacks)
    return result


def referee_heights(frames):
    return [{"frame": f["frame_index"], "height_px": round(p["bbox_xyxy"][3]-p["bbox_xyxy"][1]), "ground_status": p["ground_status"]}
            for f in frames for p in f["players"] if p["role"] == "referee" and p["bbox_xyxy"]]


def run(comparison_path, manifest_path, output, weights_dir, only=None):
    if output.exists():
        raise ValueError("Use a fresh output directory")
    comparison = _read_json(comparison_path, "R1 comparison")
    manifest = _read_json(manifest_path, "manifest")
    if comparison["provenance"]["manifest_sha256"] != file_hash(manifest_path):
        raise ValueError("Comparison does not match manifest")
    src = {f["frame_index"]: f for f in manifest["frames"]}
    frames = comparison["frames"]
    for f in frames:
        if file_hash(manifest_path.parent/src[f["frame_index"]]["image"]) != f["image_sha256"]:
            raise ValueError("Source image changed")
    image_frames = [src[f["frame_index"]] for f in frames]
    output.mkdir(parents=True)
    results = []
    for config in CONFIGS:
        if only and config["id"] not in only:
            continue
        found = infer(config, weights_dir, image_frames, manifest_path)
        _write_json_atomic(output/f"detections-{config['id']}.json", {"config": config, "frames": found})
        result = score(config, found, frames)
        result["note"] = config.get("note", "")
        results.append(result)
        print(json.dumps({k: result[k] for k in ("id", "recall_all", "recall_overlapped", "seconds_per_frame_median")}), flush=True)
    payload = {"schema_version": 1, "kind": "detector_pose_experiment", "status": "completed_not_quality_approved",
               "matching": MATCHING, "overlap_definition": f"reviewed box >= {OVERLAP_FRACTION} covered by another reviewed box",
               "duplicate_definition": f"detection pair IoU >= {DUPLICATE_IOU}", "frames": [f["frame_index"] for f in frames],
               "results": results, "referee_heights_px": referee_heights(frames),
               "limitations": ["Pretrained weights, no fine-tuning; COCO person class only", "Six sparse frames; small counts, wide uncertainty",
                               "Same provisional manual reference as R1; metres are disagreement not accuracy",
                               "Unmatched detections include spectators, officials and unannotated players",
                               "CPU, one thread; timings are indicative only"],
               "provenance": {"comparison_sha256": file_hash(comparison_path), "manifest_sha256": file_hash(manifest_path),
                              "implementation_sha256": file_hash(__file__), "platform": platform.platform()}}
    _write_json_atomic(output/"results.json", payload)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("comparison", "manifest", "output-dir", "weights-dir"):
        p.add_argument("--"+n, type=Path, required=True)
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    try:
        run(a.comparison, a.manifest, a.output_dir, a.weights_dir, a.only)
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
