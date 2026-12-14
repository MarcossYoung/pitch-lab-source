"""Owner check of what the pre-filter removes. Draws boxes and the ESTIMATED pitch lines only, never any team output.

Usage (repo root, PYTHONPATH=src): python scripts/pitch_prefilter_sheets.py <clip output folder> [...]
Reads <clip>/09_pitch_filter/ and writes removed-frames.jpg (full frames: removed red, kept green, estimate lines yellow = touchlines/goal
lines, cyan = 22 m/halfway, magenta = the filter boundary) and removed-crops.jpg (tallest removed, closest to the boundary, and an even
spread over time).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from videoanalyst.pitch_prefilter import metres_outside, pixel_to_ground

PANELS = 10
CROP_CELLS = 16        # per group


def draw_lines(image, matrix, orientation, margins):
    det = np.linalg.det(matrix)

    def polyline(a, b, colour, width):
        pts = np.linspace(a, b, 400)
        h = np.column_stack([pts, np.ones(len(pts))]) @ matrix.T
        front = np.sign(det * h[:, 2]) == orientation
        for i in range(len(pts) - 1):
            if front[i] and front[i + 1]:
                p, q = h[i, :2] / h[i, 2], h[i + 1, :2] / h[i + 1, 2]
                if max(abs(p).max(), abs(q).max()) < 20000:
                    cv2.line(image, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, width, cv2.LINE_AA)

    for y in (0, 70):
        polyline((0, y), (100, y), (0, 255, 255), 1)
    for x in (0, 100):
        polyline((x, 0), (x, 70), (0, 255, 255), 1)
    for x in (22, 50, 78):
        polyline((x, 0), (x, 70), (255, 255, 0), 1)
    t, g = margins
    for a, b in (((-g, -t), (100 + g, -t)), ((-g, 70 + t), (100 + g, 70 + t)), ((-g, -t), (-g, 70 + t)), ((100 + g, -t), (100 + g, 70 + t))):
        polyline(a, b, (255, 0, 255), 1)


def text(image, s, at, scale=0.6):
    cv2.putText(image, s, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, s, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def main(clip):
    root = Path(clip)
    folder = root / "09_pitch_filter"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    est = json.loads((folder / "estimates.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "frames/manifest.json").read_text(encoding="utf-8"))["frames"]
    rows = json.loads((root / "02_contact_cut/tracks-contact.json").read_text(encoding="utf-8"))["tracks"]
    gone = {(r["frame_index"], r["track_id"]) for r in json.loads((folder / "removed.json").read_text(encoding="utf-8"))}
    margins = (summary["touch_margin_m"], summary["goal_margin_m_in_goal_assumed"])
    orientation = est["ground_orientation"]
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame_index"], []).append(r)
    info = [est["frames"].get(str(f["source_frame_index"])) for f in manifest]
    distance = [(e or {}).get("seconds_from_anchor") or 0.0 for e in info]

    n = len(manifest)
    chosen = {0, n - 1, int(np.argmax(distance))}
    # furthest from an anchor inside each third of the clip, then an even spread
    for part in np.array_split(np.arange(n), 3):
        chosen.add(int(part[np.argmax([distance[i] for i in part])]))
    for i in np.linspace(0, n - 1, 25).astype(int):
        if len(chosen) >= PANELS:
            break
        if min(abs(int(i) - c) for c in chosen) >= n // 14:
            chosen.add(int(i))
    panels = []
    for i in sorted(chosen):
        image = cv2.imread(manifest[i]["path"])
        e = info[i]
        usable = e is not None and e["pitch_to_pixel"] is not None
        if usable:
            draw_lines(image, np.array(e["pitch_to_pixel"], float), orientation, margins)
        removed = 0
        for r in sorted(by_frame.get(i, []), key=lambda r: (r["frame_index"], r["track_id"]) in gone):
            x1, y1, x2, y2 = (int(round(v)) for v in r["bbox_xyxy"])
            out = (i, r["track_id"]) in gone
            removed += out
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255) if out else (0, 220, 0), 2 if out else 1)
        status = "no estimate (all kept)" if not usable else e["status"]
        away = "-" if e is None or e["seconds_from_anchor"] is None else f"{e['seconds_from_anchor']:.1f}s from anchor"
        text(image, f"t={manifest[i]['timestamp_seconds']:.1f}  {status}  {away}  removed {removed}/{len(by_frame.get(i, []))}", (10, 24), 0.7)
        panels.append(image)
    if len(panels) % 2:
        panels.append(np.zeros_like(panels[0]))
    grid = np.vstack([np.hstack([panels[k], np.full((panels[k].shape[0], 8, 3), 255, np.uint8), panels[k + 1]]) for k in range(0, len(panels), 2)])
    cv2.imwrite(str(folder / "removed-frames.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])

    items = []
    for r in rows:
        if (r["frame_index"], r["track_id"]) not in gone:
            continue
        e = info[r["frame_index"]]
        b = r["bbox_xyxy"]
        out = metres_outside(pixel_to_ground(np.array(e["pitch_to_pixel"], float), ((b[0] + b[2]) / 2, b[3]), orientation), *margins)
        items.append({"row": r, "height": b[3] - b[1], "outside": out, "estimate": e})

    def take(order, count, used):
        """One box per track first, so a group is not 16 pictures of one person."""
        picked, tracks = [], set()
        for it in order:
            key = (it["row"]["frame_index"], it["row"]["track_id"])
            if key not in used and it["row"]["track_id"] not in tracks:
                picked.append(it)
                used.add(key)
                tracks.add(it["row"]["track_id"])
            if len(picked) == count:
                break
        return picked

    used = set()
    ordered = sorted(items, key=lambda it: (it["row"]["frame_index"], it["row"]["track_id"]))
    spread = [ordered[i] for i in np.linspace(0, len(ordered) - 1, min(len(ordered), CROP_CELLS)).astype(int)] if ordered else []
    used |= {(it["row"]["frame_index"], it["row"]["track_id"]) for it in spread}
    groups = [("TALLEST removed", take(sorted(items, key=lambda it: -it["height"]), CROP_CELLS, used)),
              ("CLOSEST to the boundary", take(sorted(items, key=lambda it: it["outside"]), CROP_CELLS, used)),
              ("EVEN SPREAD over time", spread)]
    cw, ch, cols = 320, 300, 8
    blocks = []
    for title, group in groups:
        header = np.zeros((34, cw * cols, 3), np.uint8)
        text(header, f"{title} ({len(group)} of {len(items)} removed boxes)", (8, 25), 0.8)
        blocks.append(header)
        cells = []
        for it in group:
            r = it["row"]
            image = cv2.imread(manifest[r["frame_index"]]["path"])
            x1, y1, x2, y2 = (int(round(v)) for v in r["bbox_xyxy"])
            half_h = max(60, int((y2 - y1) * 1.3))
            half_w = int(half_h * cw / (ch - 20))
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            draw_lines(image, np.array(it["estimate"]["pitch_to_pixel"], float), orientation, margins)
            cv2.rectangle(image, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (0, 0, 255), 1)
            padded = cv2.copyMakeBorder(image, half_h, half_h, half_w, half_w, cv2.BORDER_CONSTANT)
            crop = padded[cy:cy + 2 * half_h, cx:cx + 2 * half_w]
            cell = np.zeros((ch, cw, 3), np.uint8)
            cell[20:] = cv2.resize(crop, (cw, ch - 20), interpolation=cv2.INTER_CUBIC)
            out = "above horizon" if not np.isfinite(it["outside"]) else f"{it['outside']:.1f}m out"
            text(cell, f"t{r['timestamp_seconds']:.1f} id{r['track_id']} h{it['height']:.0f} {out}{'' if r.get('segment_id') else ' CONTACT'}",
                 (4, 15), 0.43)
            cv2.rectangle(cell, (0, 0), (cw - 1, ch - 1), (255, 255, 255), 1)
            cells.append(cell)
        while len(cells) % cols or not cells:
            cells.append(np.zeros((ch, cw, 3), np.uint8))
        blocks += [np.hstack(cells[k:k + cols]) for k in range(0, len(cells), cols)]
    cv2.imwrite(str(folder / "removed-crops.jpg"), np.vstack(blocks), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(clip, "frames", [round(manifest[i]["timestamp_seconds"], 1) for i in sorted(chosen)], "removed", len(items),
          "removed tracks", len({it["row"]["track_id"] for it in items}))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        main(path)
