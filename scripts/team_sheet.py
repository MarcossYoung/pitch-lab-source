"""Contact sheet of one crop per track grouped by team cluster, for owner verification. Usage: team_sheet.py <teams.json> <frames manifest> <out.jpg>"""
import json, sys
import cv2, numpy as np
d = json.load(open(sys.argv[1], encoding="utf-8")); man = json.load(open(sys.argv[2], encoding="utf-8"))
frames = {i: f["path"] for i, f in enumerate(man["frames"])}
by = {}
for r in d["tracks"]:
    if r["team_kind"] is None or r.get("identity_state") == "contact": continue
    h = r["bbox_xyxy"][3] - r["bbox_xyxy"][1]
    if r["track_id"] not in by or h > by[r["track_id"]][0]: by[r["track_id"]] = (h, r)
ref = {r["track_id"] for r in d["tracks"] if r.get("role_hint") == "referee"}
TW, TH = 70, 130
rows = []
key = lambda r: r["team"] if r["team"] is not None else 9
for c in sorted({key(v[1]) for v in by.values()}):
    tiles = []
    for t, (h, r) in sorted(by.items()):
        if key(r) != c: continue
        im = cv2.imread(frames[r["frame_index"]]); x1, y1, x2, y2 = (int(v) for v in r["bbox_xyxy"])
        crop = cv2.resize(im[max(0,y1):y2, max(0,x1):x2], (TW, TH))
        cv2.putText(crop, f"{t}{'R' if t in ref else ''}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1)
        tiles.append(crop)
    per = 18
    for i in range(0, len(tiles), per):
        row = tiles[i:i+per]; row += [np.zeros((TH, TW, 3), np.uint8)] * (per - len(row))
        strip = np.hstack(row); cv2.putText(strip, f"{'OTHER' if c == 9 else 'team ' + str(c)} ({len(tiles)} tracks)", (4, TH - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
        rows.append(strip)
cv2.imwrite(sys.argv[3], np.vstack(rows)); print(sys.argv[3], len(rows), "rows")
