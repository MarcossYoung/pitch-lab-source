"""Compare stock yolov8n vs fine-tuned model on pilot-v2 valid (429 imgs, 3 sources). Recall/precision at IoU 0.5, conf 0.10, imgsz 960.
person = player+referee. Fine-tuned also scored per class. Usage: eval_pilot.py <out.json> <best.pt>"""
import json, sys, time
from pathlib import Path
from ultralytics import YOLO

V = Path("output/training_sets/pilot-v2/valid"); OUT = Path(sys.argv[1]); FT = sys.argv[2]
BINS = [("<20px", 0, 20), ("20-40px", 20, 40), (">=40px", 40, 1e9)]

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, x2-x1)*max(0, y2-y1)
    u = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i; return i/u if u > 0 else 0

def score(gts, preds):
    used, tp = set(), 0
    for pb in sorted(preds, key=lambda t: -t[4]):
        best, bj = 0.5, None
        for j, g in enumerate(gts):
            if j not in used and iou(pb, g) >= best: best, bj = iou(pb, g), j
        if bj is not None: used.add(bj); tp += 1
    return used, tp

def new(): return {"gt": 0, "found": 0, "pred": 0, "tp": 0, "bins": {b[0]: [0, 0] for b in BINS}}
def add(acc, gts, preds):
    used, tp = score(gts, preds); acc["gt"] += len(gts); acc["found"] += len(used); acc["pred"] += len(preds); acc["tp"] += tp
    for j, g in enumerate(gts):
        h = g[3]-g[1]
        for n, lo, hi in BINS:
            if lo <= h < hi: acc["bins"][n][0] += 1; acc["bins"][n][1] += j in used
def fin(a): return {"gt": a["gt"], "recall": a["found"]/a["gt"] if a["gt"] else None, "precision": a["tp"]/a["pred"] if a["pred"] else None,
                    "recall_by_height": {n: (v[1]/v[0] if v[0] else None, v[0]) for n, v in a["bins"].items()}}

models = {"stock-yolov8n": YOLO("yolov8n.pt"), "finetuned": YOLO(FT)}
acc = {}
for im in sorted((V/"images").glob("*.jpg")):
    src = im.name.split("_")[0]; W = H = 640
    gt = {"person": [], "referee": [], "ball": []}
    for l in (V/"labels"/(im.stem+".txt")).read_text().splitlines():
        c, cx, cy, w, h = l.split(); c = int(c); cx, cy, w, h = (float(v)*640 for v in (cx, cy, w, h))
        box = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
        if c in (0, 1): gt["person"].append(box)
        if c == 1: gt["referee"].append(box)
        if c == 2: gt["ball"].append(box)
    for mname, m in models.items():
        r = m.predict(str(im), imgsz=960, conf=0.10, verbose=False, device="cpu")[0]; sx, sy = 640/r.orig_shape[1], 640/r.orig_shape[0]
        det = [(int(b.cls[0]), (b.xyxy[0][0].item()*sx, b.xyxy[0][1].item()*sy, b.xyxy[0][2].item()*sx, b.xyxy[0][3].item()*sy, float(b.conf[0]))) for b in r.boxes]
        if mname.startswith("stock"): p = {"person": [d for c, d in det if c == 0], "ball": [d for c, d in det if c == 32]}
        else: p = {"person": [d for c, d in det if c in (0, 1)], "referee": [d for c, d in det if c == 1], "ball": [d for c, d in det if c == 2]}
        for key in p:
            for scope in ("all", src):
                add(acc.setdefault((mname, scope, key), new()), gt[key], p[key])
res = {f"{m}|{s}|{k}": fin(a) for (m, s, k), a in acc.items()}
OUT.write_text(json.dumps(res, indent=1))
for k, v in sorted(res.items()):
    if k.split("|")[1] == "all": print(k, v["gt"], "R", round(v["recall"], 3) if v["recall"] is not None else None, "P", round(v["precision"], 3) if v["precision"] is not None else None, {n: (round(x[0], 2) if x[0] is not None else None) for n, x in v["recall_by_height"].items()})
