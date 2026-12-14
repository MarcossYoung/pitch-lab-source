"""Before/after crops per contact episode: entering segments (last crop) | exiting segments (first crop); proposed links share a coloured border.
Usage: link_sheet.py <links.json> <teams.json> <manifest> <out.jpg>"""
import json, sys
import cv2, numpy as np
L = json.load(open(sys.argv[1], encoding="utf-8")); rows = json.load(open(sys.argv[2], encoding="utf-8"))["tracks"]
man = json.load(open(sys.argv[3], encoding="utf-8")); fr = {i: f["path"] for i, f in enumerate(man["frames"])}
by_seg = {}
for r in rows:
    if r.get("segment_id"): by_seg.setdefault(r["segment_id"], []).append(r)
PAL = [(0,0,255),(0,200,0),(255,120,0),(0,200,255),(255,0,255),(200,200,0),(0,128,255),(180,0,120)]
link_color = {}
for n, l in enumerate(L["links"]):
    link_color[l["from"]] = link_color[l["to"]] = PAL[n % len(PAL)]
W, H = 84, 150
def tile(sid, first):
    v = sorted(by_seg[sid], key=lambda r: r["frame_index"]); r = v[0] if first else v[-1]
    im = cv2.imread(fr[r["frame_index"]]); x1, y1, x2, y2 = (int(x) for x in r["bbox_xyxy"])
    c = cv2.resize(im[max(0,y1-6):y2+6, max(0,x1-6):x2+6], (W, H))
    col = link_color.get(sid, (90, 90, 90)); cv2.rectangle(c, (0,0), (W-1,H-1), col, 3 if sid in link_color else 1)
    tm = L["segments"][sid]["team"]
    cv2.putText(c, f"{sid} T{'-' if tm is None else tm}", (2, 12), 0, 0.38, (0,255,255), 1); return c
out = []
for e in L["episodes"]:
    if not e["entering"] and not e["exiting"]: continue
    ent = [tile(s, False) for s in e["entering"][:8]]; ex = [tile(s, True) for s in e["exiting"][:8]]
    blank = np.zeros((H, W, 3), np.uint8)
    ent += [blank]*(8-len(ent)); ex += [blank]*(8-len(ex))
    row = np.hstack(ent + [np.full((H, 12, 3), 255, np.uint8)] + ex)
    cv2.putText(row, f"episode {e['id']}  samples {e['frames'][0]}-{e['frames'][1]}  tracks {e['tracks'][:8]}", (4, H-6), 0, 0.42, (0,0,255), 1)
    out.append(row)
cv2.imwrite(sys.argv[4], np.vstack(out)); print(len(out), "episodes drawn")
