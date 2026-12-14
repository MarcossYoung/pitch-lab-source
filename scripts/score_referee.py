"""Referee scoring on reviewed frames from detector_experiment outputs. Usage: score_referee.py <comparison.json> <run_dir> <config_id>...
For each reviewed referee box: found_any (any detection IoU>=0.30), found_as_referee (class 1 detection IoU>=0.30).
Also counts reviewed PLAYERS matched by a class-1 detection (referee false alarms on players). Needs 'class_id' in saved detections."""
import json, sys
from pathlib import Path

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, x2-x1)*max(0, y2-y1)
    u = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i; return i/u if u > 0 else 0

comp = json.load(open(sys.argv[1])); run = Path(sys.argv[2])
for cid in sys.argv[3:]:
    det = {f["frame_index"]: f["detections"] for f in json.load(open(run/f"detections-{cid}.json"))["frames"]}
    n = any_ = ref = fa = refdets = 0
    for fr in comp["frames"]:
        ds = det[fr["frame_index"]]; refdets += sum(d.get("class_id") == 1 for d in ds)
        for p in fr["players"]:
            hits = [d for d in ds if iou(p["bbox_xyxy"], d["bbox_xyxy"]) >= 0.30]
            if p["role"] == "referee":
                n += 1; any_ += bool(hits); ref += any(d.get("class_id") == 1 for d in hits)
            else:
                fa += any(d.get("class_id") == 1 for d in hits)
    print(f"{cid}: referees {n} found_any {any_} found_as_referee {ref} | class-1 detections total {refdets}, reviewed players hit by a class-1 box {fa}")
