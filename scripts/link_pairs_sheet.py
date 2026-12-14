"""One tile pair per proposed link: last crop of the entering segment | first crop of the exiting segment. Usage: link_pairs_sheet.py <links.json> <teams.json> <manifest> <out.jpg> [cross-id-only]"""
import json, sys
import cv2, numpy as np
L = json.load(open(sys.argv[1], encoding="utf-8")); rows = json.load(open(sys.argv[2], encoding="utf-8"))["tracks"]
man = json.load(open(sys.argv[3], encoding="utf-8")); fr = {i: f["path"] for i, f in enumerate(man["frames"])}
by = {}
for r in rows:
    if r.get("segment_id"): by.setdefault(r["segment_id"], []).append(r)
def crop(sid, first, label):
    v = sorted(by[sid], key=lambda r: r["frame_index"]); r = v[0] if first else v[-1]
    im = cv2.imread(fr[r["frame_index"]]); x1, y1, x2, y2 = (int(x) for x in r["bbox_xyxy"])
    c = cv2.resize(im[max(0,y1-6):y2+6, max(0,x1-6):x2+6], (84, 150)); cv2.putText(c, f"{label} {sid}", (2, 12), 0, 0.36, (0,255,255), 1); return c
links = [l for l in L["links"] if not (len(sys.argv) > 5 and l["same_tracker_id"])]
pairs = []
for l in links:
    t = np.hstack([crop(l["from"], False, "out"), crop(l["to"], True, "in")])
    cv2.putText(t, f"c{l['cost']:.2f}{'' if l['same_tracker_id'] else ' X-ID'}", (2, 146), 0, 0.36, (0,0,255), 1); pairs.append(t)
per = 8; blank = np.zeros_like(pairs[0])
rows_img = [np.hstack(pairs[i:i+per] + [blank]*(per-len(pairs[i:i+per]))) for i in range(0, len(pairs), per)]
cv2.imwrite(sys.argv[4], np.vstack(rows_img)); print(len(pairs), "pairs")
