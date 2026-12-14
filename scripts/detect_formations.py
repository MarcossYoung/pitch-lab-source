"""Run a formation-capable detector over a frames manifest and save every detection >= conf. Usage: detect_formations.py <manifest> <model.pt> <out.json> [conf]"""
import json, sys
from ultralytics import YOLO
man = json.load(open(sys.argv[1], encoding="utf-8")); conf = float(sys.argv[4]) if len(sys.argv) > 4 else 0.15
m = YOLO(sys.argv[2]); out = []
for i, f in enumerate(man["frames"]):
    r = m.predict(f["path"], imgsz=1280, conf=conf, device="cpu", agnostic_nms=False, verbose=False)[0]
    for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        out.append({"frame_index": i, "timestamp_seconds": f["timestamp_seconds"], "class_id": int(k), "class_name": m.names[int(k)], "confidence": c, "bbox_xyxy": b})
json.dump({"model": sys.argv[2], "conf": conf, "detections": out}, open(sys.argv[3], "w")); print("DONE", len(out))
