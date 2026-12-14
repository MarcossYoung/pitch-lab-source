"""Run COCO-pretrained YOLO detectors on external dataset valid splits (YOLO-format labels).
GT person = player+referee; GT ball = ball. Pred person=COCO 0, ball=COCO 32. IoU>=0.5 greedy match by confidence."""
import json, sys, time
from pathlib import Path
import numpy as np, yaml
from ultralytics import YOLO

ROOT = Path("output/external_datasets"); W = Path("output/detector_experiment/weights")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
ONLY_CFG = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
ONLY_DS = sys.argv[3].split(",") if len(sys.argv) > 3 else None
DATASETS = ["ana-workspace__rugby-9wam6", "university-of-tokyo-eqewd__rugby-model"]
CONFIGS = [("yolov8m-640", "yolov8m.pt", 640), ("yolov8x-640", "yolov8x.pt", 640), ("yolo11m-640", "yolo11m.pt", 640), ("yolov8m-1280", "yolov8m.pt", 1280)]
CONF = 0.10
BINS = [("<20px", 0, 20), ("20-40px", 20, 40), (">=40px", 40, 1e9)]  # box height in 640px frame

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2-x1)*max(0, y2-y1); u = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i
    return i/u if u > 0 else 0

def gt_boxes(label, names, size):
    out = {"person": [], "ball": []}
    for line in label.read_text().splitlines():
        p = line.split()
        if len(p) < 5: continue
        n = names[int(p[0])]; cx, cy, w, h = (float(v) for v in p[1:5])
        key = "person" if n in ("player", "referee") else "ball" if n == "ball" else None
        if key: out[key].append(((cx-w/2)*size, (cy-h/2)*size, (cx+w/2)*size, (cy+h/2)*size, n))
    return out

def match(gts, preds):
    used, tp_pred = set(), []
    for pi, pb in sorted(enumerate(preds), key=lambda t: -t[1][4]):
        best, bj = 0.5, None
        for j, g in enumerate(gts):
            if j in used: continue
            v = iou(pb[:4], g[:4])
            if v >= best: best, bj = v, j
        if bj is not None: used.add(bj); tp_pred.append(pi)
    return used, len(tp_pred)

results = {}
for ds in (ONLY_DS or DATASETS):
    names = yaml.safe_load((ROOT/ds/"data.yaml").read_text())["names"]
    imgs = sorted((ROOT/ds/"valid"/"images").glob("*.jpg"))
    for cname, wt, sz in CONFIGS:
        if ONLY_CFG and cname not in ONLY_CFG: continue
        model = YOLO(str(W/wt)); t0 = time.time()
        acc = {k: {"gt": 0, "found": 0, "pred": 0, "tp": 0, "bins": {b[0]: [0, 0] for b in BINS}, "cls": {}} for k in ("person", "ball")}
        for im in imgs:
            lab = ROOT/ds/"valid"/"labels"/(im.stem+".txt")
            if not lab.exists(): continue
            r = model.predict(str(im), imgsz=sz, conf=CONF, classes=[0, 32], verbose=False, device="cpu")[0]
            H, Wd = r.orig_shape; scale = 640/Wd
            g = gt_boxes(lab, names, 640)
            for key, coco in (("person", 0), ("ball", 32)):
                preds = [(*(b*scale if i % 2 == 0 else b*(640/H) for i, b in enumerate(box.xyxy[0].tolist())), float(box.conf[0])) for box in r.boxes if int(box.cls[0]) == coco]
                used, tp = match(g[key], preds)
                a = acc[key]; a["gt"] += len(g[key]); a["found"] += len(used); a["pred"] += len(preds); a["tp"] += tp
                for j, gb in enumerate(g[key]):
                    h = gb[3]-gb[1]
                    for bn, lo, hi in BINS:
                        if lo <= h < hi: a["bins"][bn][0] += 1; a["bins"][bn][1] += j in used
                    c = a["cls"].setdefault(gb[4], [0, 0]); c[0] += 1; c[1] += j in used
        sec = (time.time()-t0)/max(1, len(imgs))
        entry = {"images": len(imgs), "sec_per_image": round(sec, 3)}
        for k, a in acc.items():
            entry[k] = {"gt": a["gt"], "recall": a["found"]/a["gt"] if a["gt"] else None, "precision": a["tp"]/a["pred"] if a["pred"] else None,
                        "recall_by_height": {b: (v[1]/v[0] if v[0] else None, v[0]) for b, v in a["bins"].items()},
                        "recall_by_class": {c: (v[1]/v[0], v[0]) for c, v in a["cls"].items()}}
        results[f"{ds}|{cname}"] = entry
        print(ds, cname, json.dumps({k: (round(entry[k]["recall"], 3) if entry[k]["recall"] is not None else None) for k in ("person", "ball")}), entry["sec_per_image"], "s/img", flush=True)
        (OUT/"results.json").write_text(json.dumps({"conf": CONF, "iou": 0.5, "split": "valid", "results": results}, indent=1))
