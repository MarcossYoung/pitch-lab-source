"""Detection test set (docs/SCORING_GRID.md "Detector gates"): exhaustive person / ball boxes on frames of both matches.

These frames are for SCORING ONLY and must never be used for training, nor may any frame within
`training_exclusion_seconds` of one. Scoring is in detector_score.py.

select:  pick frames (seeded, one per time bin of the play periods), write native PNGs and the manifest.
sheet:   contact sheet of the current selection, to reject frames with no rugby play by looking.
suggest: run the e1 detector on the PNGs (offline). Suggestions are shown in the page, never exported as labels.
build:   write the self-contained labeling page next to the PNGs.
export:  validate the page's exported JSON and write ground truth, open and sealed in separate files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

MANIFEST_SCHEMA = "detection-testset-manifest-v1"
LABELS_SCHEMA = "detection-testset-labels-v1"
TRUTH_SCHEMA = "detection-testset-ground-truth-v1"
SUGGEST_SCHEMA = "detection-testset-suggestions-v1"
CLASSES = ("player", "referee", "substitute", "ball")
ORIGINS = ("suggestion_accepted", "suggestion_edited", "drawn")
ACCEPT_METHODS = ("single", "bulk")
MIN_BOX_PX = 2.0
SAME_BOX_TOLERANCE = 0.05  # px; "accepted unchanged" means the suggestion's own coordinates
CANDIDATES_PER_BIN = 400
PREROLL_FRAMES = 150
TEMPLATE = Path(__file__).with_name("detection_testset.html")
E1_WEIGHTS = "output/finetune/e1-v8s-1280/best.pt"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(path):
    """Hash of a text file with LF line endings, so a Git checkout with CRLF keeps the same hash."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=1) + "\n").encode("utf-8"))  # LF, so the hash is stable


def guard_other_testset(path, testset_id):
    """Each test set has its own files; never replace one set's file with another's (labels depend on its hash)."""
    if Path(path).is_file() and _read(path).get("testset_id") != testset_id:
        raise ValueError(f"{path} belongs to another test set; nothing was written")


# ---------------------------------------------------------------- selection

def exclusion_intervals(video_cfg, root, pad):
    """Padded [start, end, source] intervals: every labelled/tuning window plus every anchor-corpus time."""
    out = [[w["start"] - pad, w["end"] + pad, w["source"]] for w in video_cfg["used_windows"]]
    if video_cfg.get("anchor_corpus"):
        for a in _read(Path(root) / video_cfg["anchor_corpus"])["anchors"]:
            t = float(a["frame_time_seconds"])
            out.append([t - pad, t + pad, "pitch anchor"])
    return sorted(out)


def is_excluded(t, intervals):
    return any(a <= t <= b for a, b, *_ in intervals)


def eligible_periods(periods, intervals):
    """Play periods with the excluded intervals cut out."""
    out = []
    for start, end in periods:
        for a, b, *_ in sorted(intervals):
            if b <= start or a >= end:
                continue
            if a > start:
                out.append([start, a])
            start = max(start, b)
        if end > start:
            out.append([start, end])
    return out


def bin_to_time(position, periods):
    """Map a position on the concatenated periods back to source video seconds."""
    for start, end in periods:
        if position <= end - start:
            return start + position
        position -= end - start
    return periods[-1][1]


def select_times(video_id, count, periods, fps, intervals, rejected, seed, min_gap):
    """One frame per equal-length bin of eligible play time. A rejected frame is replaced by the bin's next seeded
    candidate, so a rejection never moves the other bins (except to keep the minimum gap)."""
    periods = eligible_periods(periods, intervals)
    total = sum(b - a for a, b in periods)
    rejected = {int(r) for r in rejected}
    chosen, replaced = [], []
    for k in range(count):
        rng = random.Random(f"{seed}:{video_id}:bin{k}")
        waiting = []
        for _ in range(CANDIDATES_PER_BIN):
            t = bin_to_time((k + rng.random()) * total / count, periods)
            frame = int(round(t * fps))
            t = frame / fps
            if is_excluded(t, intervals) or any(abs(t - c["seconds"]) < min_gap for c in chosen):
                continue
            if frame in rejected:
                waiting.append(frame)
                continue
            chosen.append({"bin": k, "frame_index": frame, "seconds": t})
            replaced += [{"bin": k, "frame_index": r, "replaced_by": frame} for r in waiting]
            break
        else:
            raise ValueError(f"{video_id}: bin {k} has no usable candidate")
    return chosen, replaced


def split_sealed(video_id, frame_ids_in_time_order, n_sealed, seed):
    """Seeded and spread in time: one sealed frame from each of n_sealed consecutive groups."""
    rng = random.Random(f"{seed}:{video_id}:sealed")
    n = len(frame_ids_in_time_order)
    return {rng.choice(frame_ids_in_time_order[i * n // n_sealed:(i + 1) * n // n_sealed]) for i in range(n_sealed)}


def plan_selection(config, root, fps_by_video):
    plan, replaced = [], []
    for vid, v in config["videos"].items():
        intervals = exclusion_intervals(v, root, config["exclusion_pad_seconds"])
        rejects = {r["frame_index"]: r["reason"] for r in v.get("rejected", [])}
        chosen, swaps = select_times(vid, v["count"], v["play_periods"], fps_by_video[vid], intervals, rejects,
                                     config["seed"], config["minimum_gap_seconds"])
        unused = set(rejects) - {s["frame_index"] for s in swaps}
        if unused:
            raise ValueError(f"{vid}: rejected frames {sorted(unused)} are never drawn; the rejection list is stale")
        ids = [f"{vid}-f{c['frame_index']:06d}" for c in chosen]
        sealed = split_sealed(vid, ids, v["sealed"], config["seed"])
        for fid, c in zip(ids, chosen):
            plan.append({"id": fid, "video": vid, **c, "split": "sealed" if fid in sealed else "open"})
        replaced += [{"video": vid, **s, "seconds": round(s["frame_index"] / fps_by_video[vid], 3),
                      "reason": rejects[s["frame_index"]]} for s in swaps]
    return plan, replaced


def _video_info(cv2, path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    return cap, {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                 "fps": cap.get(cv2.CAP_PROP_FPS), "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}


def read_direct(cv2, cap, frame_index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, image = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index}")
    return image, cap.get(cv2.CAP_PROP_POS_MSEC)


def read_forward(cv2, cap, frame_index, preroll=PREROLL_FRAMES):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index - preroll))
    image = None
    for _ in range(min(preroll, frame_index) + 1):
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read forward to frame {frame_index}")
    return image


def run_select(config_path, manifest_path, root="."):
    import cv2
    import numpy as np

    root = Path(root)
    config = _read(config_path)
    guard_other_testset(manifest_path, config["testset_id"])
    caps, infos = {}, {}
    for vid, v in config["videos"].items():
        caps[vid], infos[vid] = _video_info(cv2, root / v["path"])
    plan, replaced = plan_selection(config, root, {k: i["fps"] for k, i in infos.items()})
    images = root / config["images_dir"]
    images.mkdir(parents=True, exist_ok=True)
    old = _read(manifest_path) if Path(manifest_path).is_file() else {}
    old_videos = old.get("videos", {})
    frames = []
    for p in plan:
        cap, info = caps[p["video"]], infos[p["video"]]
        image, msec = read_direct(cv2, cap, p["frame_index"])
        forward = read_forward(cv2, cap, p["frame_index"])
        name = f"{p['id']}.png"
        if not cv2.imwrite(str(images / name), image):
            raise RuntimeError(f"Could not write {name}")
        frames.append({
            "id": p["id"], "video": p["video"], "split": p["split"], "bin": p["bin"],
            "requested_seconds": round(p["seconds"], 4), "frame_index": p["frame_index"],
            "read": {"method": "opencv-direct-seek (CAP_PROP_POS_FRAMES = frame_index, one read)",
                     "opencv": cv2.__version__, "backend": cap.getBackendName(), "pos_msec_after_read": round(msec, 3)},
            "read_forward_check": {"preroll_frames": PREROLL_FRAMES, "identical": bool(np.array_equal(image, forward)),
                                   "mean_abs_diff": round(float(np.mean(cv2.absdiff(image, forward))), 3)},
            "situation": config.get("situations", {}).get(p["id"], ""),
            "image": name, "sha256": sha256_file(images / name), "width": image.shape[1], "height": image.shape[0]})
    videos = {}
    for vid, v in config["videos"].items():
        cap = caps[vid]
        cap.release()
        size = (root / v["path"]).stat().st_size
        prev = old_videos.get(vid, {})
        digest = prev["sha256"] if prev.get("size_bytes") == size and prev.get("path") == v["path"] else sha256_file(root / v["path"])
        videos[vid] = {"path": v["path"], "size_bytes": size, "sha256": digest, **infos[vid],
                       "play_periods": v["play_periods"],
                       "excluded_intervals": [[round(a, 2), round(b, 2), s] for a, b, s in
                                              exclusion_intervals(v, root, config["exclusion_pad_seconds"])]}
    manifest = {"schema": MANIFEST_SCHEMA, "testset_id": config["testset_id"],
                "purpose": "SCORING ONLY. Never train on these frames or on frames within training_exclusion_seconds of them.",
                "training_exclusion_seconds": config["exclusion_pad_seconds"], "seed": config["seed"],
                "minimum_gap_seconds": config["minimum_gap_seconds"], "images_dir": config["images_dir"],
                "videos": videos, "frames": frames, "rejected_and_replaced": replaced}
    _write(manifest_path, manifest)
    return manifest


def run_sheet(manifest_path, output, root=".", only_video=None, tile_width=640, columns=4):
    import cv2
    import numpy as np

    m = _read(manifest_path)
    tiles = []
    for f in m["frames"]:
        if only_video and f["video"] != only_video:
            continue
        image = cv2.imread(str(Path(root) / m["images_dir"] / f["image"]))
        tile = cv2.resize(image, (tile_width, tile_width * 9 // 16), interpolation=cv2.INTER_AREA)
        label = f"{f['id']}  {f['requested_seconds']:.1f}s"
        cv2.rectangle(tile, (0, 0), (len(label) * 11 + 8, 24), (0, 0, 0), -1)
        cv2.putText(tile, label, (4, 17), 0, 0.55, (0, 255, 255), 1)
        tiles.append(tile)
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


# ---------------------------------------------------------------- suggestions and page

def offline_yolo(weights):
    """Load a YOLO model with downloads and telemetry off."""
    os.environ["YOLO_OFFLINE"] = "True"  # nothing is downloaded or sent anywhere
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    if SETTINGS.get("sync"):
        SETTINGS.update({"sync": False})
    return YOLO(str(weights))


def run_suggest(manifest_path, output, root=".", weights=E1_WEIGHTS, conf=0.10, imgsz=1280):
    root = Path(root)
    m = _read(manifest_path)
    guard_other_testset(output, m["testset_id"])
    model = offline_yolo(root / weights)
    frames = {}
    for f in m["frames"]:
        r = model.predict(str(root / m["images_dir"] / f["image"]), conf=conf, imgsz=imgsz, classes=[0, 1],
                          agnostic_nms=True, device="cpu", verbose=False)[0]
        rows = []
        for k in range(len(r.boxes)):
            x1, y1, x2, y2 = r.boxes.xyxy[k].tolist()
            box = [round(max(0.0, x1), 1), round(max(0.0, y1), 1), round(min(f["width"], x2), 1), round(min(f["height"], y2), 1)]
            rows.append({"cls": {0: "player", 1: "referee"}[int(r.boxes.cls[k])], "box": box,
                         "conf": round(float(r.boxes.conf[k]), 3)})
        rows.sort(key=lambda s: (s["box"], -s["conf"]))
        for i, s in enumerate(rows):
            s["id"] = f"s{i + 1}"
        frames[f["id"]] = {"image_sha256": f["sha256"], "suggestions": rows}
    data = {"schema": SUGGEST_SCHEMA, "testset_id": m["testset_id"],
            "model": {"weights": weights, "sha256": sha256_file(root / weights), "conf": conf, "imgsz": imgsz,
                      "agnostic_nms": True}, "frames": frames}
    _write(output, data)
    return data


def build_page(manifest_path, suggestions_path, output=None, root="."):
    root = Path(root)
    m = _read(manifest_path)
    sugg = _read(suggestions_path) if suggestions_path else None
    images = root / m["images_dir"]
    page = Path(output) if output else images.parent / "index.html"
    frames = []
    for f in m["frames"]:
        if sha256_file(images / f["image"]) != f["sha256"]:
            raise ValueError(f"{f['image']} does not match the manifest hash")
        rows = []
        if sugg:
            entry = sugg["frames"][f["id"]]
            if entry["image_sha256"] != f["sha256"]:
                raise ValueError(f"suggestions for {f['id']} were made on a different image")
            rows = entry["suggestions"]
        # The page does not show the split: both are labelled the same way.
        frames.append({"id": f["id"], "src": Path(os.path.relpath(images / f["image"], page.parent)).as_posix(),
                       "sha256": f["sha256"], "w": f["width"], "h": f["height"], "video": f["video"],
                       "t": f["requested_seconds"], "suggest": rows})
    payload = {"testset_id": m["testset_id"], "manifest_sha256": sha256_text(manifest_path),
               "suggestions_sha256": sha256_text(suggestions_path) if sugg else None,
               "classes": list(CLASSES), "min_box_px": MIN_BOX_PX, "frames": frames}
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(payload).replace("</", "<\\/")),
                    encoding="utf-8")
    return page


# ---------------------------------------------------------------- validate and export

def _box_errors(box, width, height):
    if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                           and v == v for v in box)):
        return "box is not four numbers"
    x1, y1, x2, y2 = box
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        return "box is outside the image"
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return f"box is smaller than {MIN_BOX_PX:g} px or inverted"
    return None


def covered_fraction(box, region):
    w = max(0.0, min(box[2], region[2]) - max(box[0], region[0]))
    h = max(0.0, min(box[3], region[3]) - max(box[1], region[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return w * h / area if area > 0 else 0.0


def validate_labels(manifest, manifest_sha, labels, suggestions=None, suggestions_sha=None, images_dir=None,
                    allow_partial=False):
    """Return (errors, warnings). Any error blocks the export."""
    errors, warnings = [], []
    if labels.get("schema") != LABELS_SCHEMA:
        return [f"labels schema must be {LABELS_SCHEMA}"], warnings
    if labels.get("testset_id") != manifest["testset_id"]:
        errors.append("testset_id does not match the manifest")
    if labels.get("manifest_sha256") != manifest_sha:
        errors.append("labels were made against a different manifest (manifest_sha256)")
    if labels.get("suggestions_sha256") != suggestions_sha:
        errors.append("suggestions_sha256 does not match the suggestions file given")
    if not str(labels.get("reviewer") or "").strip():
        errors.append("reviewer name is empty")
    by_id = {f["id"]: f for f in manifest["frames"]}
    seen = [f.get("id") for f in labels.get("frames", [])]
    if len(set(seen)) != len(seen):
        errors.append("a frame appears twice")
    for fid in sorted(set(seen) - set(by_id), key=str):
        errors.append(f"{fid}: not in the manifest")
    for fid in sorted(set(by_id) - set(seen)):
        errors.append(f"{fid}: missing from the labels")
    if images_dir is not None:
        for fid, f in by_id.items():
            path = Path(images_dir) / f["image"]
            if not path.is_file():
                errors.append(f"{fid}: image file is missing")
            elif sha256_file(path) != f["sha256"]:
                errors.append(f"{fid}: image file does not match the manifest hash")
    for fr in labels.get("frames", []):
        fid = fr.get("id")
        ref = by_id.get(fid)
        if ref is None:
            continue
        if fr.get("image_sha256") != ref["sha256"]:
            errors.append(f"{fid}: image_sha256 differs from the manifest")
        if fr.get("width") != ref["width"] or fr.get("height") != ref["height"]:
            errors.append(f"{fid}: image size differs from the manifest")
        if not fr.get("complete"):
            if not allow_partial:
                errors.append(f"{fid}: not marked complete")
            continue
        boxes, regions = fr.get("boxes", []), fr.get("ignore_regions", [])
        n_balls = sum(b.get("cls") == "ball" for b in boxes)
        status = fr.get("ball_status")
        if status not in ("boxed", "no_ball_visible"):
            errors.append(f"{fid}: complete frame needs ball_status 'boxed' or 'no_ball_visible'")
        elif (status == "boxed") != (n_balls > 0):
            errors.append(f"{fid}: ball_status '{status}' contradicts {n_balls} ball box(es)")
        known = {}
        if suggestions:
            known = {s["id"]: s for s in suggestions["frames"].get(fid, {}).get("suggestions", [])}
        used = []
        for i, b in enumerate(boxes):
            where = f"{fid} box {i + 1}"
            if b.get("cls") not in CLASSES:
                errors.append(f"{where}: unknown class {b.get('cls')!r}")
                continue
            problem = _box_errors(b.get("box"), ref["width"], ref["height"])
            if problem:
                errors.append(f"{where}: {problem}")
                continue
            origin, sid = b.get("origin"), b.get("suggestion_id")
            if origin not in ORIGINS:
                errors.append(f"{where}: unknown origin {origin!r}")
            elif origin == "drawn":
                if sid is not None:
                    errors.append(f"{where}: a drawn box cannot carry a suggestion_id")
            elif sid not in known:
                errors.append(f"{where}: suggestion_id {sid!r} is not a suggestion of this frame")
            else:
                used.append(sid)
                s = known[sid]
                same = s["cls"] == b["cls"] and all(abs(p - q) <= SAME_BOX_TOLERANCE for p, q in zip(s["box"], b["box"]))
                if same != (origin == "suggestion_accepted"):
                    errors.append(f"{where}: origin {origin!r} does not match the suggestion (unchanged = {same})")
                if b.get("accept_method") not in ACCEPT_METHODS:
                    errors.append(f"{where}: accept_method must be one of {ACCEPT_METHODS}")
            if b["cls"] != "ball" and any(covered_fraction(b["box"], r.get("box") or [0, 0, 0, 0]) > 0.5 for r in regions):
                warnings.append(f"{where}: a labelled {b['cls']} is more than half inside an ignore region")
        if len(set(used)) != len(used):
            errors.append(f"{fid}: one suggestion was used for two boxes")
        if set(used) & set(fr.get("rejected_suggestion_ids", [])):
            errors.append(f"{fid}: a suggestion is both accepted and rejected")
        for i, r in enumerate(regions):
            problem = _box_errors(r.get("box"), ref["width"], ref["height"])
            if problem:
                errors.append(f"{fid} ignore region {i + 1}: {problem}")
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                if a.get("box") == b.get("box"):
                    warnings.append(f"{fid}: two boxes have identical coordinates")
        if not any(b.get("cls") == "player" for b in boxes):
            warnings.append(f"{fid}: no player box")
    return errors, warnings


def ground_truth(manifest, manifest_sha, labels, split, labels_sha):
    by_id = {f["id"]: f for f in labels["frames"]}
    frames = []
    for f in manifest["frames"]:
        if f["split"] != split or not by_id[f["id"]].get("complete"):
            continue
        fr = by_id[f["id"]]
        frames.append({"id": f["id"], "video": f["video"], "frame_index": f["frame_index"],
                       "requested_seconds": f["requested_seconds"], "image": f["image"], "image_sha256": f["sha256"],
                       "width": f["width"], "height": f["height"], "ball_status": fr["ball_status"],
                       "boxes": [{k: b.get(k) for k in ("cls", "box", "origin", "suggestion_id", "accept_method")}
                                 for b in fr["boxes"]],
                       "ignore_regions": [r["box"] for r in fr["ignore_regions"]]})
    expected = sum(f["split"] == split for f in manifest["frames"])
    counts = {c: sum(b["cls"] == c for f in frames for b in f["boxes"]) for c in CLASSES}
    origins = {o: sum(b["origin"] == o for f in frames for b in f["boxes"]) for o in ORIGINS}
    return {"schema": TRUTH_SCHEMA, "testset_id": manifest["testset_id"], "split": split,
            "purpose": manifest["purpose"], "manifest_sha256": manifest_sha, "labels_sha256": labels_sha,
            "suggestions_sha256": labels.get("suggestions_sha256"), "reviewer": labels["reviewer"].strip(),
            "images_dir": manifest["images_dir"], "complete": len(frames) == expected,
            "frames_expected": expected, "counts": counts, "origin_counts": origins, "frames": frames}


def run_export(labels_path, output_dir, manifest_path, suggestions_path, root=".", allow_partial=False):
    manifest, labels = _read(manifest_path), _read(labels_path)
    manifest_sha = sha256_text(manifest_path)
    suggestions = _read(suggestions_path) if suggestions_path else None
    errors, warnings = validate_labels(
        manifest, manifest_sha, labels, suggestions, sha256_text(suggestions_path) if suggestions_path else None,
        Path(root) / manifest["images_dir"], allow_partial)
    if errors:
        return errors, warnings, []
    out = Path(output_dir)
    targets = {s: out / f"ground-truth-{s}.json" for s in ("open", "sealed")}
    if any(p.exists() for p in targets.values()):
        return [f"{out} already holds ground truth; use a new directory (nothing was overwritten)"], warnings, []
    labels_sha = sha256_file(labels_path)
    for split, path in targets.items():
        _write(path, ground_truth(manifest, manifest_sha, labels, split, labels_sha))
    return [], warnings, [str(p) for p in targets.values()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    base = "benchmark/detection_testset/"
    for name in ("select", "sheet", "suggest", "build", "export"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", default=base + "manifest.json")
        p.add_argument("--root", default=".")
        if name == "select":
            p.add_argument("--config", help="default: selection.json next to the manifest")
        if name == "sheet":
            p.add_argument("output")
            p.add_argument("--video")
        if name in ("suggest", "build", "export"):
            p.add_argument("--suggestions", help="default: suggestions-e1.json next to the manifest")
        if name == "export":
            p.add_argument("labels_json")
            p.add_argument("output_dir")
            p.add_argument("--allow-partial", action="store_true", help="export only the frames marked complete")
    a = ap.parse_args(argv)
    beside = Path(a.manifest).parent
    if a.cmd == "select" and not a.config:
        a.config = str(beside / "selection.json")
    if a.cmd in ("suggest", "build", "export") and not a.suggestions:
        a.suggestions = str(beside / "suggestions-e1.json")
    try:
        if a.cmd == "select":
            m = run_select(a.config, a.manifest, a.root)
            print(f"{len(m['frames'])} frames, {len(m['rejected_and_replaced'])} rejected and replaced -> {a.manifest}")
        elif a.cmd == "sheet":
            run_sheet(a.manifest, a.output, a.root, a.video)
            print(a.output)
        elif a.cmd == "suggest":
            d = run_suggest(a.manifest, a.suggestions, a.root)
            n = sorted(len(f["suggestions"]) for f in d["frames"].values())
            print(f"suggestions per frame: min {n[0]}, median {n[len(n) // 2]}, max {n[-1]}, total {sum(n)}")
        elif a.cmd == "build":
            print(build_page(a.manifest, a.suggestions, root=a.root))
        else:
            errors, warnings, written = run_export(a.labels_json, a.output_dir, a.manifest, a.suggestions,
                                                   a.root, a.allow_partial)
            for w in warnings:
                print("warning:", w)
            for e in errors:
                print("error:", e, file=sys.stderr)
            if errors:
                return 2
            print("\n".join(written))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
