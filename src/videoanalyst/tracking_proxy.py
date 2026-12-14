"""Offline tracker comparison with proxy metrics (no identity ground truth).

Detect once on native frames, cache the boxes, then run different tracker settings over identical detections.
Proxy metrics only flag *probable* problems; they are not identity accuracy:
- broken_link_starts: track starts (after the clip start) that have a plausible predecessor that ended <= max_gap_s earlier,
  close in space and similar in size (probable fragmentation of one player into several IDs).
- implausible_jumps: consecutive observations within one track that move farther than a player plausibly can (probable ID swap/merge).
- duplicate_track_frames: frames where two different tracks cover almost the same box (probable duplicate tracks).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

MAX_GAP_S = 1.0
LINK_DISTANCE_HEIGHTS = 1.0     # centre distance allowed, in box heights of the earlier track
LINK_SIZE_RATIO = (0.7, 1.4)
MAX_SPEED_HEIGHTS_PER_S = 5.0   # ~10 m/s for a 2 m tall box; camera motion is NOT removed, so this is a loose bound
JUMP_MARGIN_HEIGHTS = 0.5
DUPLICATE_IOU = 0.7
LONG_TRACK_S = 3.0


class _Det:
    """Minimal Results-like object for Ultralytics trackers (conf, xywh, cls, boolean indexing)."""

    def __init__(self, conf, xywh, cls):
        self.conf, self.xywh, self.cls = conf, xywh, cls
        half = xywh[:, 2:4] / 2 if len(xywh) else np.zeros((0, 2))
        self.xyxy = np.concatenate([xywh[:, :2] - half, xywh[:, :2] + half], axis=1) if len(xywh) else np.zeros((0, 4))  # BoT-SORT motion compensation needs boxes

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return _Det(self.conf[index], self.xywh[index], self.cls[index])


def cache_detections(video, first_frame, last_frame, model_path, imgsz, conf, classes, agnostic, output, step=1, device="cpu",
                     video_first_frame=0):
    """With step > 1 only frames first_frame, first_frame + step, ... are detected (enough to mask a camera chain with that step)."""
    import cv2
    from ultralytics import YOLO

    from .video_source import open_video
    cap = open_video(cv2, video, video_first_frame)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    model = YOLO(str(model_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    frames = []
    start = time.perf_counter()
    for n in range(first_frame, last_frame + 1):
        ok, image = cap.read()
        if not ok:
            break
        if (n - first_frame) % step:
            continue
        r = model.predict(image, imgsz=imgsz, conf=conf, classes=classes, agnostic_nms=agnostic, device=device, verbose=False)[0]
        rows = [[*[float(v) for v in b.xyxy[0].tolist()], float(b.conf[0]), int(b.cls[0])] for b in r.boxes]
        frames.append({"f": n, "b": rows})
        if (n - first_frame) % 50 == 0:
            print(json.dumps({"frame": n, "elapsed_s": round(time.perf_counter() - start)}), flush=True)
    cap.release()
    payload = {"video": str(video), "fps": fps, "first_frame": first_frame, "last_frame": last_frame, "step": step, "device": device,
               "detector": {"model": str(model_path), "imgsz": imgsz, "conf": conf, "classes": classes, "agnostic_nms": agnostic},
               "frames": frames}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _tracker_args(kind, overrides):
    from ultralytics.utils import IterableSimpleNamespace, YAML
    import ultralytics
    cfg = Path(ultralytics.__file__).parent / "cfg" / "trackers" / ("botsort.yaml" if kind == "botsort" else "bytetrack.yaml")
    data = dict(YAML.load(str(cfg)))
    data.update(overrides)
    return IterableSimpleNamespace(**data)


def run_tracker(cache, kind, overrides=None, stride=1, min_det_conf=0.10, video=None, buffer_seconds=3.0):
    """Run ByteTrack or BoT-SORT (camera-motion compensation, no ReID) over cached detections at every `stride`-th native frame."""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    fps = cache["fps"]
    overrides = dict(overrides or {})
    overrides.setdefault("track_buffer", max(1, int(round(buffer_seconds * fps / stride))))
    if kind == "botsort":
        overrides.setdefault("with_reid", False)
    args = _tracker_args(kind, overrides)
    tracker = (BOTSORT if kind == "botsort" else BYTETracker)(args)
    cap = None
    if kind == "botsort":
        import cv2
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, cache["first_frame"])
    rows = []
    for index, frame in enumerate(cache["frames"]):
        image = None
        if cap is not None:
            ok, image = cap.read()
            if not ok:
                break
        if index % stride:
            continue
        boxes = np.asarray([b for b in frame["b"] if b[4] >= min_det_conf], float).reshape(-1, 6)
        xywh = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2, boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], axis=1) if len(boxes) else np.zeros((0, 4))
        out = tracker.update(_Det(boxes[:, 4].copy(), xywh, boxes[:, 5].copy()), image)
        for o in np.asarray(out).reshape(-1, 8):
            rows.append({"frame": frame["f"], "t": (frame["f"] - cache["first_frame"]) / fps, "id": int(o[4]),
                         "bbox": [float(v) for v in o[:4]], "conf": float(o[5]), "cls": int(o[6])})
    if cap is not None:
        cap.release()
    return rows


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.


def _centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _height(b):
    return max(1e-6, b[3] - b[1])


def broken_link_pairs(tracks, clip_start_t=0.0):
    """(earlier_id, later_id) for each track start (after the clip start) with a plausible predecessor: ended <= MAX_GAP_S earlier,
    within LINK_DISTANCE_HEIGHTS box heights, similar size. `tracks` maps id -> time-sorted rows. First matching predecessor wins."""
    pairs = []
    for i, t in tracks.items():
        start_t = t[0]["t"]
        if start_t <= clip_start_t + 1e-6:
            continue
        cx, cy = _centre(t[0]["bbox"]); h0 = _height(t[0]["bbox"])
        for j, u in tracks.items():
            if i == j:
                continue
            gap = start_t - u[-1]["t"]
            if not 0 < gap <= MAX_GAP_S:
                continue
            ux, uy = _centre(u[-1]["bbox"]); uh = _height(u[-1]["bbox"])
            if np.hypot(cx - ux, cy - uy) <= LINK_DISTANCE_HEIGHTS * uh and LINK_SIZE_RATIO[0] <= h0 / uh <= LINK_SIZE_RATIO[1]:
                pairs.append((j, i))
                break
    return pairs


def proxy_metrics(rows, clip_start_t=0.0, clip_end_t=None):
    """Proxy fragmentation / jump / duplicate metrics for tracker rows [{frame,t,id,bbox}]."""
    tracks = {}
    for r in sorted(rows, key=lambda r: (r["id"], r["t"])):
        tracks.setdefault(r["id"], []).append(r)
    if not tracks:
        return {"ids": 0, "observations": 0}
    clip_end_t = clip_end_t if clip_end_t is not None else max(r["t"] for r in rows)
    spans = {i: (t[0]["t"], t[-1]["t"]) for i, t in tracks.items()}
    lengths = sorted(e - s for s, e in spans.values())
    centre, height = _centre, _height
    broken = len(broken_link_pairs(tracks, clip_start_t))
    # implausible jumps within a track; "cam_comp" subtracts the median box motion between consecutive sampled frames (camera pan)
    by_t = {}
    for r in rows:
        by_t.setdefault(r["frame"], {})[r["id"]] = r
    order = sorted(by_t)
    prev_of, shift = {}, {}
    for a, b in zip(order, order[1:]):
        prev_of[b] = a
        common = set(by_t[a]) & set(by_t[b])
        if len(common) >= 3:
            moves = np.array([np.subtract(centre(by_t[b][i]["bbox"]), centre(by_t[a][i]["bbox"])) for i in common])
            shift[b] = np.median(moves, axis=0)
    jumps = jumps_comp = 0
    for t in tracks.values():
        for a, b in zip(t, t[1:]):
            dt = b["t"] - a["t"]
            h = (height(a["bbox"]) + height(b["bbox"])) / 2
            move = np.subtract(centre(b["bbox"]), centre(a["bbox"]))
            limit = MAX_SPEED_HEIGHTS_PER_S * dt + JUMP_MARGIN_HEIGHTS
            jumps += np.hypot(*move) / h > limit
            comp = shift.get(b["frame"]) if prev_of.get(b["frame"]) == a["frame"] else None
            jumps_comp += np.hypot(*(move - (comp if comp is not None else 0))) / h > limit
    # duplicate tracks in the same frame
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    dup = 0
    for fr in by_frame.values():
        found = False
        for a in range(len(fr)):
            for b in range(a + 1, len(fr)):
                if fr[a]["id"] != fr[b]["id"] and _iou(fr[a]["bbox"], fr[b]["bbox"]) >= DUPLICATE_IOU:
                    found = True
        dup += found
    long_obs = sum(len(t) for t in tracks.values() if spans[t[0]["id"]][1] - spans[t[0]["id"]][0] >= LONG_TRACK_S)
    return {"ids": len(tracks), "observations": len(rows), "observations_per_frame": round(len(rows) / len(by_frame), 2),
            "median_track_s": round(float(np.median(lengths)), 2), "tracks_under_1s": int(sum(l < 1.0 for l in lengths)),
            "tracks_3s_or_more": int(sum(l >= LONG_TRACK_S for l in lengths)), "share_obs_in_3s_tracks": round(long_obs / len(rows), 3),
            "broken_link_starts": broken, "implausible_jumps": int(jumps), "implausible_jumps_cam_comp": int(jumps_comp), "duplicate_track_frames": dup}


GRID = [
    {"id": "bt-s3-conf25", "kind": "bytetrack", "stride": 3, "min_det_conf": .25, "overrides": {}, "note": "approximates the current pipeline (high-confidence detections only)"},
    {"id": "bt-s3-conf10", "kind": "bytetrack", "stride": 3, "min_det_conf": .10, "overrides": {}, "note": "ByteTrack with its low-confidence second pass"},
    {"id": "bt-s1-conf10", "kind": "bytetrack", "stride": 1, "min_det_conf": .10, "overrides": {}, "note": "native frame rate"},
    {"id": "bt-s2-conf10", "kind": "bytetrack", "stride": 2, "min_det_conf": .10, "overrides": {}},
    {"id": "bt-s6-conf10", "kind": "bytetrack", "stride": 6, "min_det_conf": .10, "overrides": {}},
    {"id": "bt-s3-conf10-buf6", "kind": "bytetrack", "stride": 3, "min_det_conf": .10, "overrides": {}, "buffer_seconds": 6.0, "note": "keep lost tracks 6 s"},
    {"id": "bt-s3-conf10-loose", "kind": "bytetrack", "stride": 3, "min_det_conf": .10, "overrides": {"match_thresh": .9}, "note": "looser association"},
    {"id": "bt-s3-conf10-loose95", "kind": "bytetrack", "stride": 3, "min_det_conf": .10, "overrides": {"match_thresh": .95}, "note": "even looser association"},
    {"id": "bt-s6-conf10-loose", "kind": "bytetrack", "stride": 6, "min_det_conf": .10, "overrides": {"match_thresh": .9}},
    {"id": "bt-s3-conf10-loose-buf6", "kind": "bytetrack", "stride": 3, "min_det_conf": .10, "overrides": {"match_thresh": .9}, "buffer_seconds": 6.0},
    {"id": "bs-s3-conf10-loose", "kind": "botsort", "stride": 3, "min_det_conf": .10, "overrides": {"match_thresh": .9}, "note": "BoT-SORT + looser association"},
    {"id": "bs-s3-conf10", "kind": "botsort", "stride": 3, "min_det_conf": .10, "overrides": {}, "note": "BoT-SORT with camera-motion compensation, no ReID"},
    {"id": "bs-s2-conf10", "kind": "botsort", "stride": 2, "min_det_conf": .10, "overrides": {}},
    {"id": "bs-s1-conf10", "kind": "botsort", "stride": 1, "min_det_conf": .10, "overrides": {}},
]


def run_grid(cache_path, video, output_dir, only=None):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError("Use a fresh output directory")
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True)
    results = []
    for cfg in GRID:
        if only and cfg["id"] not in only:
            continue
        start = time.perf_counter()
        rows = run_tracker(cache, cfg["kind"], cfg["overrides"], cfg["stride"], cfg["min_det_conf"], video, cfg.get("buffer_seconds", 3.0))
        m = proxy_metrics(rows, 0.0, (cache["last_frame"] - cache["first_frame"]) / cache["fps"])
        m.update(id=cfg["id"], kind=cfg["kind"], stride=cfg["stride"], min_det_conf=cfg["min_det_conf"], note=cfg.get("note", ""),
                 seconds=round(time.perf_counter() - start, 1))
        (output_dir / f"tracks-{cfg['id']}.json").write_text(json.dumps(rows), encoding="utf-8")
        results.append(m)
        print(json.dumps(m), flush=True)
    (output_dir / "results.json").write_text(json.dumps({"cache": str(cache_path), "detector": cache["detector"],
        "metrics_are_proxies": True, "thresholds": {"max_gap_s": MAX_GAP_S, "link_distance_heights": LINK_DISTANCE_HEIGHTS,
        "max_speed_heights_per_s": MAX_SPEED_HEIGHTS_PER_S, "jump_margin_heights": JUMP_MARGIN_HEIGHTS, "duplicate_iou": DUPLICATE_IOU},
        "results": results}, indent=1), encoding="utf-8")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--video", type=Path, required=True); c.add_argument("--first-frame", type=int, required=True)
    c.add_argument("--last-frame", type=int, required=True); c.add_argument("--model", type=Path, required=True)
    c.add_argument("--imgsz", type=int, default=1280); c.add_argument("--conf", type=float, default=.10)
    c.add_argument("--classes", type=int, nargs="+", default=[0, 1]); c.add_argument("--agnostic-nms", action="store_true")
    c.add_argument("--output", type=Path, required=True); c.add_argument("--device", default="cpu")
    g = sub.add_parser("grid")
    g.add_argument("--cache", type=Path, required=True); g.add_argument("--video", type=Path, required=True)
    g.add_argument("--output-dir", type=Path, required=True); g.add_argument("--only", nargs="*")
    a = p.parse_args()
    if a.cmd == "cache":
        if a.output.exists():
            raise SystemExit("Output exists; choose a new path")
        cache_detections(a.video, a.first_frame, a.last_frame, a.model, a.imgsz, a.conf, a.classes, a.agnostic_nms, a.output, device=a.device)
    else:
        run_grid(a.cache, a.video, a.output_dir, a.only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
