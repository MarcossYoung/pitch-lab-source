"""Identity spot-check for tracker output: a human judges crops, nothing is inferred.

build: pick a window (default 10 s) with the least player overlap, then write a standalone page with
  A. one strip of crops per track ("same player throughout?" / "changes player"), measuring swaps/merges;
  B. one pair of crops for each probable broken link ("same player?"), measuring whether the fragmentation proxy is real.
score: read the exported review JSON and report swap rate and broken-link precision.
Crops are cut from the source video at the tracker's own boxes; the review never changes the tracks.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .tracking_proxy import broken_link_pairs

CROP_HEIGHT = 150
CROP_STEP_S = 0.5
MIN_TRACK_S = 1.5
MAX_CROPS = 8
MARGIN = 0.12
OVERLAP_FRACTION = 0.25      # box covered >= this by another box counts as overlapped
MIN_LONG_TRACKS = 10


def load_rows(tracks_path, clip_start_t, first_frame, fps):
    data = json.loads(Path(tracks_path).read_text(encoding="utf-8"))
    rows = []
    for t in data["tracks"]:
        rel = t["timestamp_seconds"] - clip_start_t
        rows.append({"t": rel, "id": int(t["track_id"]), "bbox": [float(v) for v in t["bbox_xyxy"]], "cls": int(t["class_id"]),
                     "conf": float(t["confidence"]), "frame": first_frame + int(round(rel * fps))})
    return rows


def _overlapped_share(boxes):
    if len(boxes) < 2:
        return 0.
    count = 0
    for i, a in enumerate(boxes):
        area = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
        for j, b in enumerate(boxes):
            if i != j:
                inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
                if inter / area >= OVERLAP_FRACTION:
                    count += 1
                    break
    return count / len(boxes)


def choose_window(rows, length_s=10.0, step_s=1.0, clip_len_s=None):
    """Start time with the lowest mean overlapped-box share among windows holding >= MIN_LONG_TRACKS tracks of >= 3 s inside the window."""
    clip_len_s = clip_len_s if clip_len_s is not None else max(r["t"] for r in rows)
    by_time = {}
    for r in rows:
        by_time.setdefault(round(r["t"], 3), []).append(r)
    best, scored = None, []
    start = 0.0
    while start + length_s <= clip_len_s + 1e-6:
        inside = [r for r in rows if start <= r["t"] < start + length_s]
        times = sorted({round(r["t"], 3) for r in inside})
        share = float(np.mean([_overlapped_share([r["bbox"] for r in by_time[t]]) for t in times])) if times else 1.
        spans = {}
        for r in inside:
            lo, hi = spans.get(r["id"], (r["t"], r["t"]))
            spans[r["id"]] = (min(lo, r["t"]), max(hi, r["t"]))
        long_tracks = sum(hi - lo >= 3.0 for lo, hi in spans.values())
        scored.append({"start": round(start, 2), "overlap_share": round(share, 3), "long_tracks": long_tracks})
        if long_tracks >= MIN_LONG_TRACKS and (best is None or share < best[0]):
            best = (share, start)
        start += step_s
    if best is None:
        raise ValueError("No window has enough long tracks; pass --window-start")
    return best[1], scored


def window_tracks(rows, w0, w1):
    tracks = {}
    for r in sorted((r for r in rows if w0 <= r["t"] < w1), key=lambda r: (r["id"], r["t"])):
        tracks.setdefault(r["id"], []).append(r)
    return tracks


def pick_crop_rows(track, max_crops=MAX_CROPS, step_s=CROP_STEP_S):
    """Observations spread evenly over the track (about one per CROP_STEP_S, at most max_crops, at least 3 when available)."""
    duration = track[-1]["t"] - track[0]["t"]
    n = int(min(max_crops, max(3, round(duration / step_s) + 1)))
    n = min(n, len(track))
    picks = sorted({int(round(i)) for i in np.linspace(0, len(track) - 1, n)})
    return [track[i] for i in picks]


def _crop(image, bbox):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
    x1, y1, x2, y2 = int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(w, x2 + mx)), int(min(h, y2 + my))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    patch = image[y1:y2, x1:x2]
    scale = CROP_HEIGHT / patch.shape[0]
    patch = cv2.resize(patch, (max(8, int(patch.shape[1] * scale)), CROP_HEIGHT), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def build_review(tracks_path, video, output_dir, clip_start_t, first_frame, window_start=None, window_len=10.0):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError("Use a fresh output directory")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    rows = load_rows(tracks_path, clip_start_t, first_frame, fps)
    scored = None
    if window_start is None:
        window_start, scored = choose_window(rows, window_len)
    w0, w1 = float(window_start), float(window_start) + window_len
    tracks = window_tracks(rows, w0, w1)
    shown = {i: t for i, t in tracks.items() if t[-1]["t"] - t[0]["t"] >= MIN_TRACK_S}
    picks = {i: pick_crop_rows(t) for i, t in shown.items()}
    all_tracks = window_tracks(rows, -1.0, 1e9)      # links are judged over the whole clip, strips only inside the window
    pairs = [(a, b) for a, b in broken_link_pairs(all_tracks, 0.0)]
    wanted = {}   # frame -> [(key, bbox)]
    for i, rs in picks.items():
        for k, r in enumerate(rs):
            wanted.setdefault(r["frame"], []).append((("t", i, k), r["bbox"]))
    for a, b in pairs:
        wanted.setdefault(all_tracks[a][-1]["frame"], []).append((("la", a, b), all_tracks[a][-1]["bbox"]))
        wanted.setdefault(all_tracks[b][0]["frame"], []).append((("lb", a, b), all_tracks[b][0]["bbox"]))
    crops = {}
    for frame in sorted(wanted):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            continue
        for key, bbox in wanted[frame]:
            crops[key] = _crop(image, bbox)
    cap.release()
    track_cards = []
    for i in sorted(picks, key=lambda i: shown[i][0]["t"]):
        strip = [{"t": round(r["t"], 2), "img": crops.get(("t", i, k))} for k, r in enumerate(picks[i])]
        classes = sorted({r["cls"] for r in shown[i]})
        track_cards.append({"id": i, "classes": classes, "t0": round(shown[i][0]["t"], 2), "t1": round(shown[i][-1]["t"], 2),
                            "observations": len(shown[i]), "crops": [c for c in strip if c["img"]]})
    link_cards = []
    for a, b in pairs:
        ca, cb = crops.get(("la", a, b)), crops.get(("lb", a, b))
        if ca and cb:
            link_cards.append({"a": a, "b": b, "a_end_t": round(all_tracks[a][-1]["t"], 2), "b_start_t": round(all_tracks[b][0]["t"], 2),
                               "gap_s": round(all_tracks[b][0]["t"] - all_tracks[a][-1]["t"], 2), "img_a": ca, "img_b": cb})
    meta = {"tracks_file": str(tracks_path), "tracks_sha256": hashlib.sha256(Path(tracks_path).read_bytes()).hexdigest(),
            "video": str(video), "clip_start_seconds": clip_start_t, "window_seconds": [w0, w1], "fps": fps,
            "window_selection": "lowest mean overlapped-box share" if scored else "given", "min_track_seconds": MIN_TRACK_S,
            "tracks_shown": len(track_cards), "links_shown": len(link_cards), "links_scope": "whole clip"}
    payload = {"meta": meta, "tracks": track_cards, "links": link_cards}
    template = Path(__file__).with_name("track_review.html").read_text(encoding="utf-8")
    output_dir.mkdir(parents=True)
    (output_dir / "index.html").write_text(template.replace("__REVIEW_DATA__", json.dumps(payload).replace("<", "\\u003c")), encoding="utf-8")
    (output_dir / "meta.json").write_text(json.dumps({**meta, "window_scores": scored}, indent=1), encoding="utf-8")
    return meta


def score_review(review):
    """Summarise an exported review. Verdicts: tracks same|different|unusable; links same|different|unsure."""
    if review.get("kind") != "track_identity_review":
        raise ValueError("Not a track identity review")
    tv = [v["verdict"] for v in review["tracks"].values() if v.get("verdict")]
    lv = [v["verdict"] for v in review["links"].values() if v.get("verdict")]
    judged = tv.count("same") + tv.count("different")
    links_judged = lv.count("same") + lv.count("different")
    return {"tracks_expected": review["tracks_expected"], "tracks_reviewed": len(tv), "same": tv.count("same"), "different": tv.count("different"),
            "unusable": tv.count("unusable"), "swap_rate": tv.count("different") / judged if judged else None,
            "links_expected": review["links_expected"], "links_reviewed": len(lv), "link_same": lv.count("same"), "link_different": lv.count("different"),
            "link_unsure": lv.count("unsure"), "link_precision": lv.count("same") / links_judged if links_judged else None,
            "complete": len(tv) == review["tracks_expected"] and len(lv) == review["links_expected"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tracks", type=Path, required=True); b.add_argument("--video", type=Path, required=True)
    b.add_argument("--output-dir", type=Path, required=True)
    b.add_argument("--clip-start-seconds", type=float, required=True); b.add_argument("--first-frame", type=int, required=True)
    b.add_argument("--window-start", type=float); b.add_argument("--window-length", type=float, default=10.0)
    s = sub.add_parser("score")
    s.add_argument("review", type=Path)
    a = p.parse_args()
    if a.cmd == "build":
        print(json.dumps(build_review(a.tracks, a.video, a.output_dir, a.clip_start_seconds, a.first_frame, a.window_start, a.window_length)))
    else:
        print(json.dumps(score_review(json.loads(a.review.read_text(encoding="utf-8"))), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
