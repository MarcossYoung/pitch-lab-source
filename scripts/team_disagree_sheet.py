"""Crops of observations whose per-observation team differs from their track's team. Usage: team_disagree_sheet.py <teams.json> <manifest> <out.jpg> [track ids...]"""
import json, sys, collections
import cv2, numpy as np
d = json.load(open(sys.argv[1], encoding="utf-8"))["tracks"]; man = json.load(open(sys.argv[2], encoding="utf-8"))
fr = {i: f["path"] for i, f in enumerate(man["frames"])}
want = {int(x) for x in sys.argv[4:]}
by = collections.defaultdict(list)
for r in d:
    if r["team"] is not None and r["team_track"] is not None and r["team"] != r["team_track"] and (not want or r["track_id"] in want):
        by[r["track_id"]].append(r)
rows = []
for t, v in sorted(by.items()):
    pick = [v[int(i)] for i in np.linspace(0, len(v) - 1, min(10, len(v)))]
    tiles = []
    for r in pick:
        im = cv2.imread(fr[r["frame_index"]]); x1, y1, x2, y2 = (int(x) for x in r["bbox_xyxy"])
        c = cv2.resize(im[max(0, y1 - 8):y2 + 8, max(0, x1 - 8):x2 + 8], (80, 150))
        cv2.putText(c, f"t{t} obs{r['team']} trk{r['team_track']}", (1, 10), 0, 0.33, (0, 255, 255), 1); tiles.append(c)
    tiles += [np.zeros((150, 80, 3), np.uint8)] * (10 - len(tiles)); rows.append(np.hstack(tiles))
cv2.imwrite(sys.argv[3], np.vstack(rows)); print(len(rows), "tracks")
