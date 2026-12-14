"""Run the formation detector on zoomed tiles of each labelled frame and score against the owner's labels.
Usage: tile_formations.py <labels.json> <model.pt> <out.json> <tile_w> <tile_h> [conf] [imgsz]
Tiles overlap by half; boxes are mapped back to full-frame pixels and merged with class-wise NMS. Scores: a label is found if a same-class
box has IoU >= 0.3 (labels are loose); precision counts detections that match no label of that class."""
import json, sys
from pathlib import Path
import cv2, torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

def tiles(w, h, tw, th):
    xs = list(range(0, max(1, w - tw + 1), tw // 2)); ys = list(range(0, max(1, h - th + 1), th // 2))
    if xs[-1] + tw < w: xs.append(w - tw)
    if ys[-1] + th < h: ys.append(h - th)
    return [(x, y) for y in ys for x in xs]

def main():
    labels = json.load(open(sys.argv[1], encoding="utf-8")); base = Path(sys.argv[1]).parent
    model = YOLO(sys.argv[2]); tw, th = int(sys.argv[4]), int(sys.argv[5])
    conf = float(sys.argv[6]) if len(sys.argv) > 6 else 0.05; imgsz = int(sys.argv[7]) if len(sys.argv) > 7 else 1280
    names = {v: k for k, v in model.names.items()}
    out = []; found = {}; total = {}; fp = {}; ndet = {}
    for fi, fr in enumerate(labels["frames"]):
        if not fr["reviewed"]: continue
        img = cv2.imread(str((base / fr["src"]).resolve())); h, w = img.shape[:2]
        boxes, scores, cls = [], [], []
        for x, y in tiles(w, h, tw, th):
            r = model.predict(img[y:y+th, x:x+tw], imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
            for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                if model.names[int(k)] in ("ruck", "maul", "scrum", "lineout"):
                    boxes.append([b[0]+x, b[1]+y, b[2]+x, b[3]+y]); scores.append(c); cls.append(int(k))
        dets = []
        if boxes:
            keep = batched_nms(torch.tensor(boxes), torch.tensor(scores), torch.tensor(cls), 0.5).tolist()
            dets = [(boxes[i], scores[i], model.names[cls[i]]) for i in keep]
        for b, c, n in dets:
            out.append({"frame_index": fi, "timestamp_seconds": fr["t"], "class_id": names[n], "class_name": n, "confidence": c, "bbox_xyxy": b})
            ndet[n] = ndet.get(n, 0) + 1
            if not any(g["cls"] == n and iou(b, g["box"]) >= 0.3 for g in fr["boxes"]): fp[n] = fp.get(n, 0) + 1
        for g in fr["boxes"]:
            total[g["cls"]] = total.get(g["cls"], 0) + 1
            if any(n == g["cls"] and iou(b, g["box"]) >= 0.3 for b, c, n in dets): found[g["cls"]] = found.get(g["cls"], 0) + 1
    json.dump({"model": sys.argv[2], "tile": [tw, th], "conf": conf, "detections": out}, open(sys.argv[3], "w"))
    print(json.dumps({"tile": [tw, th], "conf": conf, "labels": total, "found": found, "detections": ndet, "unmatched_detections": fp}))

main()
