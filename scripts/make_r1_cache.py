"""Convert detector_experiment detections into a positioning_r1 replay cache.
R1 requires class_id == 0 (person). Player and referee model classes are folded into person; the model's own class is kept as model_class_id.
Usage: make_r1_cache.py <base_cache.json (same manifest)> <detections-<id>.json> <checkpoint.pt> <out.json>"""
import hashlib, json, sys
from pathlib import Path

base = json.load(open(sys.argv[1])); run = json.load(open(sys.argv[2])); ckpt = Path(sys.argv[3]); out = Path(sys.argv[4])
cfg = run["config"]; frames = {f["frame_index"]: f for f in run["frames"]}
cache = {k: v for k, v in base.items() if k != "frames"}
cache["detector"] = {"checkpoint": str(ckpt.resolve()), "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(), "confidence": cfg["conf"],
                     "image_size": cfg["imgsz"], "device": "cpu", "classes": cfg.get("classes", [0]), "agnostic_nms": cfg.get("agnostic", False),
                     "note": "model classes player+referee folded into person (class_id 0) for positioning; original class in model_class_id"}
cache["postfilter"] = "none_after_detector_confidence_and_builtin_nms"
cache["frames"] = []
for bf in base["frames"]:
    f = frames[bf["frame_index"]]; rows = []
    for d in f["detections"]:
        rows.append({"frame_index": bf["frame_index"], "timestamp_seconds": bf["timestamp_seconds"], "bbox_xyxy": d["bbox_xyxy"],
                     "confidence": d["confidence"], "class_id": 0, "class_name": "person", "model_class_id": d.get("class_id", 0), "detection_id": d["detection_id"]})
    cache["frames"].append({"frame_index": bf["frame_index"], "timestamp_seconds": bf["timestamp_seconds"], "image_sha256": bf["image_sha256"],
                            "inference_seconds": f["inference_seconds"], "detections": rows})
out.write_text(json.dumps(cache, indent=1)); print(out, sum(len(f["detections"]) for f in cache["frames"]), "detections")
