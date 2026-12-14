"""Detector scorer for the detection test sets (docs/SCORING_GRID.md "Detector gates").

predict: run one weights file on a test set's native PNGs and save the raw boxes (low confidence floor, for AP).
score:   saved predictions + ground truth -> report.json (stable schema, read by tools) and report.md.

The sealed split is never predicted or scored unless --use-sealed is given, and the two splits are never mixed.
Every report is PRELIMINARY / UNFILTERED and gives no PASS/FAIL verdict. Nothing is downloaded or sent anywhere.

Matching: per frame, one-to-one, greedy by confidence, IoU >= 0.5. A detection with no free ground-truth box of its
class is neutral (neither TP nor FP) when it matches a free `substitute` box (the grid does not define substitutes;
each substitute absorbs at most one detection per evaluation) or when more than half of it lies in an ignore region.
Otherwise it is a false positive. The ball evaluation does not use substitute boxes.
"""
from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from .detection_testset import (SUGGEST_SCHEMA, TRUTH_SCHEMA, _read, _write, covered_fraction, offline_yolo, sha256_file,
                                sha256_text)

PREDICTIONS_SCHEMA = "detector-predictions-v1"
REPORT_SCHEMA = "detector-score-report-v1"
DEFAULT_TESTSETS = ("benchmark/detection_testset", "benchmark/detection_testset_oldglory")
TARGETS = ("player", "referee", "ball")
PERSON_TARGETS = ("player", "referee")
# Native class names of the rugby fine-tunes. Formation classes are not people and are not scored.
RUGBY_CLASSES = {"player": "player", "referee": "referee", "ball": "ball", "ruck": None, "maul": None, "scrum": None,
                 "lineout": None}
COCO_CLASSES = {"person": "player", "sports ball": "ball"}
COCO_CLASS_COUNT = 80
FIXED_CONF = 0.25
CONF_FLOOR = 0.001      # AP floor, docs/DETECTOR_RUBRIC.md section 2
NMS_IOU = 0.7
MAX_DET = 300           # docs/DETECTOR_RUBRIC.md section 2; frames that reach it are reported (hit_max_det)
MATCH_IOU = 0.5
IGNORE_COVER = 0.5      # share of a detection's area inside one ignore region above which an unmatched detection is dropped
HEIGHT_BANDS = (("lt25", 0.0, 25.0), ("25to39", 25.0, 40.0), ("ge40", 40.0, float("inf")))
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261127
STATUS = "PRELIMINARY / UNFILTERED"
SEALED_WARNING = "WARNING: SEALED SPLIT. It is used only to confirm a final choice, never to tune, compare or select."


# ---------------------------------------------------------------- class mapping

def map_classes(names):
    """{native class id: native name} -> ({native id: player|referee|ball}, [ignored native names]).
    Mapping is by NAME. Unknown or ambiguous class lists are refused."""
    names = {int(k): str(v) for k, v in dict(names).items()}
    lowered = [v.strip().lower() for v in names.values()]
    if len(set(lowered)) != len(lowered):
        raise ValueError(f"ambiguous model classes: a class name appears twice in {sorted(lowered)}")
    if "player" in lowered and "person" in lowered:
        raise ValueError("ambiguous model classes: both 'player' and 'person' exist")
    if "player" in lowered:
        table = RUGBY_CLASSES
        unknown = sorted(set(lowered) - set(table))
        if unknown:
            raise ValueError(f"unknown model classes {unknown}; add them to RUGBY_CLASSES only after checking what they mean")
    elif "person" in lowered and (lowered == ["person"] or (len(lowered) == COCO_CLASS_COUNT and "sports ball" in lowered)):
        table = COCO_CLASSES
    else:
        raise ValueError(f"unknown class list (neither the rugby classes nor stock COCO): {sorted(lowered)[:10]}")
    mapping, ignored = {}, []
    for class_id, name in sorted(names.items()):
        target = table.get(name.strip().lower())
        if target is None:
            ignored.append(name)
        else:
            mapping[class_id] = target
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("ambiguous model classes: two native classes map to the same target")
    return mapping, ignored


# ---------------------------------------------------------------- predict

def training_provenance(train_args, testset_dirs, root="."):
    """What can be told about training on or near the test frames. A file-name check cannot prove anything, so the
    status is always 'unverified'; the evidence is recorded."""
    data = str((train_args or {}).get("data") or "")
    out = {"status": "unverified", "training_data_in_checkpoint": data or None, "local_training_set": None,
           "local_files_checked": 0, "names_matching_test_videos": [],
           "note": "File names only: image content and footage/match overlap were not checked."}
    parts = data.replace("\\", "/").split("/")
    if len(parts) < 2:
        return out
    local = Path(root) / "output" / "training_sets" / parts[-2]
    if not local.is_dir():
        return out
    needles = set()
    for directory in testset_dirs:
        manifest = _read(Path(root) / directory / "manifest.json")
        needles |= {v.lower() for v in manifest.get("videos", {})}
        needles |= {Path(v["path"]).stem.lower() for v in manifest.get("videos", {}).values()}
    files = [p.name.lower() for p in local.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    out.update(local_training_set=local.as_posix(), local_files_checked=len(files),
               names_matching_test_videos=sorted({f for f in files if any(n in f for n in needles)})[:20])
    out["note"] += " The local training set is assumed, not proven, to be the one the checkpoint was trained on."
    return out


def select_frames(frames, use_sealed=False):
    """Open frames only, or sealed frames only when explicitly asked. Never both."""
    split = "sealed" if use_sealed else "open"
    return [f for f in frames if f["split"] == split]


def run_predict(testset_dir, weights, output, root=".", imgsz=1280, conf_floor=CONF_FLOOR, nms_iou=NMS_IOU,
                agnostic_nms=True, max_det=MAX_DET, use_sealed=False, limit=None, model=None):
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError(f"{output} exists; choose a new path")
    manifest_path = root / testset_dir / "manifest.json"
    manifest = _read(manifest_path)
    frames = select_frames(manifest["frames"], use_sealed)[:limit]
    if not frames:
        raise ValueError("no frames to predict")
    weights_path = root / weights
    if not weights_path.is_file():
        raise ValueError(f"weights file not found: {weights_path} (nothing is downloaded)")
    images = root / manifest["images_dir"]
    for f in frames:
        if sha256_file(images / f["image"]) != f["sha256"]:
            raise ValueError(f"{f['image']} does not match the manifest hash")
    if model is None:
        model = offline_yolo(weights_path)
    mapping, ignored = map_classes(model.names)
    train_args = (getattr(model, "ckpt", None) or {}).get("train_args", {})
    found = {}
    for f in frames:
        result = model.predict(str(images / f["image"]), conf=conf_floor, iou=nms_iou, imgsz=imgsz, classes=sorted(mapping),
                               agnostic_nms=agnostic_nms, max_det=max_det, augment=False, device="cpu", verbose=False)[0]
        boxes = []
        for k in range(len(result.boxes)):
            x1, y1, x2, y2 = (float(v) for v in result.boxes.xyxy[k].tolist())
            class_id = int(result.boxes.cls[k])
            boxes.append({"cls": mapping[class_id], "native_cls": str(model.names[class_id]),
                          "box": [round(max(0.0, x1), 2), round(max(0.0, y1), 2),
                                  round(min(float(f["width"]), x2), 2), round(min(float(f["height"]), y2), 2)],
                          "conf": round(float(result.boxes.conf[k]), 5)})
        found[f["id"]] = {"video": f["video"], "split": f["split"], "image_sha256": f["sha256"],
                          "hit_max_det": len(boxes) >= max_det, "boxes": boxes}
    from importlib.metadata import version

    import cv2
    import torch

    data = {"schema": PREDICTIONS_SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "testset_id": manifest["testset_id"], "manifest_sha256": sha256_text(manifest_path),
            "split": "sealed" if use_sealed else "open",
            "partial": len(frames) != len(select_frames(manifest["frames"], use_sealed)),
            "model": {"weights": Path(weights).as_posix(), "sha256": sha256_file(weights_path),
                      "class_names": {str(k): str(v) for k, v in dict(model.names).items()},
                      "class_map": {str(model.names[k]): v for k, v in mapping.items()}, "ignored_classes": ignored,
                      "supported": sorted(set(mapping.values())),
                      "training": training_provenance(train_args, sorted(
                          {Path(testset_dir).as_posix(), *(d for d in DEFAULT_TESTSETS if (root / d / "manifest.json").is_file())}),
                          root)},
            "settings": {"conf_floor": conf_floor, "imgsz": imgsz, "nms_iou": nms_iou, "agnostic_nms": agnostic_nms,
                         "max_det": max_det, "augment": False, "device": "cpu", "torch_threads": torch.get_num_threads()},
            "versions": {**{name: version(name) for name in ("ultralytics", "torch", "torchvision", "numpy")},
                         "opencv": cv2.__version__},
            "frames": found}
    _write(output, data)
    return data


# ---------------------------------------------------------------- matching and metrics

def greedy_match(detections, truths, min_iou=MATCH_IOU, neutral=(), ignore_regions=()):
    """One frame, one class. detections: [{box, conf}]; truths, neutral: [box].
    Returns one row per detection in confidence order: (detection index, 'tp'|'fp'|'substitute'|'ignored', truth or
    neutral index or None)."""
    from .positioning_r1 import box_iou  # that module imports scipy

    def best(box, candidates, taken):
        score, index = max(((box_iou(box, c), -i) for i, c in enumerate(candidates) if i not in taken), default=(0.0, None))
        return -index if index is not None and score >= min_iou else None

    taken, taken_neutral, rows = set(), set(), []
    order = sorted(range(len(detections)), key=lambda i: (-detections[i]["conf"], detections[i]["box"]))
    for d in order:
        box = detections[d]["box"]
        hit = best(box, truths, taken)
        if hit is not None:
            taken.add(hit)
            rows.append((d, "tp", hit))
            continue
        spare = best(box, neutral, taken_neutral)
        if spare is not None:
            taken_neutral.add(spare)
            rows.append((d, "substitute", spare))
        elif any(covered_fraction(box, r) > IGNORE_COVER for r in ignore_regions):
            rows.append((d, "ignored", None))
        else:
            rows.append((d, "fp", None))
    return rows


def average_precision(scored, n_truth):
    """All-point interpolated AP: area under the precision envelope. scored: [(confidence, is_true_positive)] with
    neutral detections already removed. None when there is no ground truth."""
    if not n_truth:
        return None
    tp = fp = 0
    points = []
    ordered = sorted(scored, key=lambda s: -s[0])
    for i, (conf, hit) in enumerate(ordered):
        tp, fp = tp + bool(hit), fp + (not hit)
        if i + 1 < len(ordered) and ordered[i + 1][0] == conf:
            continue  # tied confidences form one operating point, so their order cannot change the result
        points.append((tp / n_truth, tp / (tp + fp)))
    envelope, area = 0.0, 0.0
    for i in range(len(points) - 1, -1, -1):
        envelope = max(envelope, points[i][1])
        area += (points[i][0] - (points[i - 1][0] if i else 0.0)) * envelope
    return area


def _counts(rows, n_truth):
    tally = {k: sum(r[1] == k for r in rows) for k in ("tp", "fp", "substitute", "ignored")}
    return {"n_truth": n_truth, "tp": tally["tp"], "fp": tally["fp"], "fn": n_truth - tally["tp"],
            "on_substitute": tally["substitute"], "in_ignore_region": tally["ignored"]}


def evaluate_frame(truth, boxes, supported, fixed_conf):
    """All per-frame facts needed for any grouping of frames."""
    by_cls = {c: [b["box"] for b in truth["boxes"] if b["cls"] == c] for c in ("player", "referee", "substitute", "ball")}
    regions = truth.get("ignore_regions", [])
    fixed = [b for b in boxes if b["conf"] >= fixed_conf]
    out = {"id": truth["id"], "video": truth["video"], "n_substitute": len(by_cls["substitute"]),
           "detections_at_fixed_conf": {c: sum(b["cls"] == c for b in fixed) for c in TARGETS}, "classes": {}, "ap": {}}
    for cls in TARGETS:
        if cls not in supported:
            continue
        neutral = by_cls["substitute"] if cls in PERSON_TARGETS else []
        mine = [b for b in boxes if b["cls"] == cls]
        at_fixed = greedy_match([b for b in mine if b["conf"] >= fixed_conf], by_cls[cls], MATCH_IOU, neutral, regions)
        out["classes"][cls] = _counts(at_fixed, len(by_cls[cls]))
        if cls == "player":
            hit = {r[2] for r in at_fixed if r[1] == "tp"}
            out["player_heights"] = {
                name: {"n_truth": len(inside), "tp": sum(i in hit for i in inside)}
                for name, low, high in HEIGHT_BANDS
                for inside in [[i for i, b in enumerate(by_cls["player"]) if low <= b[3] - b[1] < high]]}
        if cls in ("player", "ball"):
            out["ap"][cls] = {"n_truth": len(by_cls[cls]), "scored": [
                (mine[d]["conf"], kind == "tp")
                for d, kind, _ in greedy_match(mine, by_cls[cls], MATCH_IOU, neutral, regions) if kind in ("tp", "fp")]}
    # Class-agnostic: any person detection against any player or referee box. Also shows which class each person got.
    people = [b for b in fixed if b["cls"] in PERSON_TARGETS]
    persons = [(c, box) for c in PERSON_TARGETS for box in by_cls[c]]
    rows = greedy_match(people, [box for _, box in persons], MATCH_IOU, by_cls["substitute"], regions)
    out["agnostic"] = _counts(rows, len(persons))
    confusion = {t: {"player": 0, "referee": 0, "missed": 0} for t in ("player", "referee")}
    on_substitute = {"player": 0, "referee": 0}
    for d, kind, index in rows:
        if kind == "tp":
            confusion[persons[index][0]][people[d]["cls"]] += 1
        elif kind == "substitute":
            on_substitute[people[d]["cls"]] += 1
    for cls in confusion:
        confusion[cls]["missed"] = len(by_cls[cls]) - confusion[cls]["player"] - confusion[cls]["referee"]
    out["confusion"], out["agnostic_on_substitute_by_detected_class"] = confusion, on_substitute
    return out


def _total(dicts):
    out = {}
    for d in dicts:
        for key, value in d.items():
            out[key] = _total([out.get(key, {}), value]) if isinstance(value, dict) else out.get(key, 0) + value
    return out


def _rates(counts):
    n_det = counts["tp"] + counts["fp"]
    return {**counts, "recall": counts["tp"] / counts["n_truth"] if counts["n_truth"] else None,
            "precision": counts["tp"] / n_det if n_det else None}


def _headline(frames, supported):
    """The numbers that get bootstrap intervals."""
    out = {}
    blocks = {c: [f["classes"][c] for f in frames] for c in PERSON_TARGETS if c in supported}
    blocks["class_agnostic_person"] = [f["agnostic"] for f in frames]
    for name, rows in blocks.items():
        rate = _rates(_total(rows))
        out[f"{name}_recall"], out[f"{name}_precision"] = rate["recall"], rate["precision"]
    for cls in ("player", "ball"):
        if cls in supported:
            out[f"{cls}_ap50"] = average_precision([s for f in frames for s in f["ap"][cls]["scored"]],
                                                   sum(f["ap"][cls]["n_truth"] for f in frames))
    return out


def bootstrap_intervals(frames, supported, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
    """95% percentile intervals from resampling FRAMES with replacement."""
    rng = random.Random(seed)
    values = {}
    for _ in range(samples):
        for key, value in _headline([frames[rng.randrange(len(frames))] for _ in frames], supported).items():
            values.setdefault(key, []).append(value)

    def quantile(ordered, q):
        at = q * (len(ordered) - 1)
        low = int(at)
        return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (at - low)

    out = {}
    for key, rows in values.items():
        ordered = sorted(v for v in rows if v is not None)
        out[key] = ({"low": quantile(ordered, 0.025), "high": quantile(ordered, 0.975), "valid_samples": len(ordered)}
                    if ordered else None)
    return out


def summarize_group(frames, supported, bootstrap_samples=0):
    out = {"n_frames": len(frames), "classes": {}}
    for cls in TARGETS:
        if cls not in supported:
            out["classes"][cls] = {"supported": False}
            continue
        block = {"supported": True, **_rates(_total(f["classes"][cls] for f in frames))}
        detected = sum(f["detections_at_fixed_conf"][cls] for f in frames)
        block.update(detections_at_fixed_conf=detected, zero_detections=detected == 0)
        if cls in ("player", "ball"):
            scored = [s for f in frames for s in f["ap"][cls]["scored"]]
            block.update(ap50=average_precision(scored, block["n_truth"]), ap_detections_scored=len(scored))
        out["classes"][cls] = block
    out["class_agnostic_person"] = _rates(_total(f["agnostic"] for f in frames))
    out["class_given_to_truth"] = _total(f["confusion"] for f in frames)
    out["substitutes"] = {
        "n_truth": sum(f["n_substitute"] for f in frames),
        "detections_on_substitutes": {
            **{f"{c}_evaluation": out["classes"][c]["on_substitute"] for c in PERSON_TARGETS if c in supported},
            "class_agnostic": out["class_agnostic_person"]["on_substitute"],
            "class_agnostic_by_detected_class": _total(f["agnostic_on_substitute_by_detected_class"] for f in frames)}}
    if "player" in supported:
        bands = _total(f["player_heights"] for f in frames)
        out["player_recall_by_height_px"] = {
            name: {**bands[name], "recall": bands[name]["tp"] / bands[name]["n_truth"] if bands[name]["n_truth"] else None}
            for name, _, _ in HEIGHT_BANDS}
    out["frames_without_any_detection_at_fixed_conf"] = [
        f["id"] for f in frames if not any(f["detections_at_fixed_conf"].values())]
    if bootstrap_samples:
        out["bootstrap_95"] = bootstrap_intervals(frames, supported, bootstrap_samples)
    return out


def label_bias(truth_frames):
    boxes = [b for f in truth_frames for b in f["boxes"]]

    def share(rows):
        accepted = sum(b["origin"] == "suggestion_accepted" for b in rows)
        return {"boxes": len(rows), "suggestion_accepted": accepted, "share": accepted / len(rows) if rows else None}

    return {"all": share(boxes), **{c: share([b for b in boxes if b["cls"] == c])
                                    for c in ("player", "referee", "substitute", "ball")}}


# ---------------------------------------------------------------- score

def _load_testsets(testset_dirs, root):
    out = {}
    for directory in testset_dirs:
        path = Path(root) / directory / "manifest.json"
        manifest = _read(path)
        out[manifest["testset_id"]] = {"dir": Path(root) / directory, "manifest": manifest, "sha": sha256_text(path)}
    return out


def score(prediction_paths, testset_dirs=DEFAULT_TESTSETS, root=".", fixed_conf=FIXED_CONF, use_sealed=False,
          bootstrap_samples=BOOTSTRAP_SAMPLES):
    split = "sealed" if use_sealed else "open"
    testsets = _load_testsets(testset_dirs, root)
    loaded = [(Path(p), _read(p)) for p in prediction_paths]
    if not loaded:
        raise ValueError("no predictions given")
    first = loaded[0][1]
    frames, truth_frames, inputs, seen, suggested_by, capped = [], [], [], set(), [], []
    for path, pred in loaded:
        if pred.get("schema") != PREDICTIONS_SCHEMA:
            raise ValueError(f"{path}: schema must be {PREDICTIONS_SCHEMA}")
        if pred["model"]["sha256"] != first["model"]["sha256"] or pred["settings"] != first["settings"] \
                or pred["model"]["class_map"] != first["model"]["class_map"]:
            raise ValueError("pooled predictions must come from the same weights, class map and settings")
        if pred["split"] != split:
            raise ValueError(f"{path} holds the {pred['split']} split but the {split} split was asked for"
                             + ("" if use_sealed else " (the sealed split needs --use-sealed)"))
        if pred["settings"]["conf_floor"] > fixed_conf:
            raise ValueError("fixed confidence is below the predictions' confidence floor")
        tid = pred["testset_id"]
        if tid not in testsets:
            raise ValueError(f"{path}: no manifest for test set {tid}")
        if tid in seen:
            raise ValueError(f"test set {tid} was given twice")
        seen.add(tid)
        ts = testsets[tid]
        truth_path = ts["dir"] / "ground_truth" / f"ground-truth-{split}.json"
        truth = _read(truth_path)
        if truth.get("schema") != TRUTH_SCHEMA or truth["testset_id"] != tid or truth["split"] != split:
            raise ValueError(f"{truth_path}: not the {split} ground truth of {tid}")
        if not truth["complete"]:
            raise ValueError(f"{truth_path} is incomplete")
        if not (pred["manifest_sha256"] == ts["sha"] == truth["manifest_sha256"]):
            raise ValueError(f"{tid}: predictions, ground truth and manifest do not share one manifest hash")
        # Only a --limit smoke run may leave frames out; it is marked partial all through the report.
        scored = [t for t in truth["frames"] if t["id"] in pred["frames"] or not pred.get("partial")]
        for t in scored:
            entry = pred["frames"].get(t["id"])
            if entry is None:  # missing is not the same as zero detections
                raise ValueError(f"{path}: no predictions entry for frame {t['id']}")
            if entry["image_sha256"] != t["image_sha256"] or entry["split"] != split:
                raise ValueError(f"{path}: frame {t['id']} was predicted on a different image or split")
            row = evaluate_frame(t, entry["boxes"], pred["model"]["supported"], fixed_conf)
            row["testset_id"] = tid
            frames.append(row)
            if entry.get("hit_max_det"):
                capped.append(t["id"])
        truth_frames += [{**t, "testset_id": tid} for t in scored]
        suggestions = ts["dir"] / "suggestions-e1.json"
        if suggestions.is_file():
            data = _read(suggestions)
            if data.get("schema") == SUGGEST_SCHEMA and data["model"]["sha256"] == pred["model"]["sha256"]:
                suggested_by.append(tid)
        inputs.append({"testset_id": tid, "predictions": path.as_posix(), "predictions_sha256": sha256_file(path),
                       "ground_truth": truth_path.as_posix(), "ground_truth_sha256": sha256_text(truth_path),
                       "manifest_sha256": ts["sha"], "frames_scored": len(scored),
                       "training": pred["model"]["training"]})
    if not frames:
        raise ValueError("no frames to score")
    supported = first["model"]["supported"]

    def grouped(key):
        names = sorted({f[key] for f in frames})
        return {n: summarize_group([f for f in frames if f[key] == n], supported, bootstrap_samples) for n in names}

    bias = {"pooled": label_bias(truth_frames),
            "by_testset": {tid: label_bias([t for t in truth_frames if t["testset_id"] == tid]) for tid in sorted(seen)},
            "scored_model_made_the_label_suggestions_for": suggested_by,
            "statement": "Labels started from e1 suggestions, so e1 is favoured, especially on box fit."}
    videos = sorted({f["video"] for f in frames})
    caveats = [
        "PRELIMINARY / UNFILTERED: the on-pitch filter is not built for these test sets, so detections of people off the "
        "pitch count as false positives. No PASS/FAIL verdict.",
        bias["statement"],
        f"The 95% intervals resample FRAMES. The scoring grid asks for resampling by clip; there are only {len(videos)} "
        f"video(s) here ({', '.join(videos)}), so these intervals are likely too narrow.",
        "Substitute boxes are not defined by the grid: a detection matching one is neither true nor false positive.",
        "Whether the model was trained on or near any test frame is unverified."]
    if first["settings"]["agnostic_nms"] is False:
        caveats.append("Without class-agnostic NMS one person can carry a player and a referee box; the spare one is a false positive.")
    if capped:
        caveats.append(f"{len(capped)} frame(s) reached max_det, so AP may be cut short: {', '.join(capped)}.")
    partial = [p.as_posix() for p, d in loaded if d.get("partial")]
    if partial:
        caveats.insert(0, f"PARTIAL (smoke test): only some frames of the split are scored: {', '.join(partial)}.")
    if use_sealed:
        caveats.insert(0, SEALED_WARNING)
    return {
        "schema": REPORT_SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": STATUS, "preliminary": True, "on_pitch_filter_applied": False, "verdict": None, "split": split, "partial": bool(partial),
        "caveats": caveats,
        "model": {k: first["model"][k] for k in ("weights", "sha256", "class_map", "ignored_classes", "supported")},
        "unsupported": {c: "not supported" for c in TARGETS if c not in supported},
        "settings": {"fixed_conf": fixed_conf, "match_iou": MATCH_IOU, "matching": "one-to-one, greedy by confidence",
                     "ap": "all-point interpolated AP at IoU 0.5 down to conf_floor", "ignore_cover": IGNORE_COVER,
                     "substitute_policy": "neutral", "height_bands_px": [n for n, _, _ in HEIGHT_BANDS],
                     "bootstrap": {"unit": "frame", "samples": bootstrap_samples, "seed": BOOTSTRAP_SEED},
                     "predict": first["settings"]},
        "inputs": inputs, "label_bias": bias,
        "pooled": summarize_group(frames, supported, bootstrap_samples),
        "by_testset": grouped("testset_id"), "by_video": grouped("video"),
        "by_frame": {f["id"]: {"testset_id": f["testset_id"], "video": f["video"], **summarize_group([f], supported)}
                     for f in frames}}


def _fmt(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def markdown(report):
    pooled = report["pooled"]
    lines = [f"# Detector score: {report['status']} ({report['split']} split)", "",
             f"Weights `{report['model']['weights']}` (sha256 {report['model']['sha256'][:16]}). Fixed confidence "
             f"{report['settings']['fixed_conf']}, IoU {report['settings']['match_iou']}, imgsz "
             f"{report['settings']['predict']['imgsz']}, NMS IoU {report['settings']['predict']['nms_iou']}, "
             f"class-agnostic NMS {report['settings']['predict']['agnostic_nms']}. **No PASS/FAIL verdict.**", ""]
    lines += [f"- {c}" for c in report["caveats"]]
    bias = report["label_bias"]
    lines.append(f"- Boxes accepted unchanged from e1 suggestions: {_fmt(bias['pooled']['all']['share'])} "
                 f"(n={bias['pooled']['all']['boxes']}); " + "; ".join(
                     f"{t} {_fmt(v['all']['share'])} (n={v['all']['boxes']})" for t, v in bias["by_testset"].items()) + ".")
    if bias["scored_model_made_the_label_suggestions_for"]:
        lines.append("- **These weights are the ones that made the label suggestions.**")
    groups = [("pooled", pooled)] + [(f"set {k}", v) for k, v in report["by_testset"].items()] \
        + [(f"video {k}", v) for k, v in report["by_video"].items()]
    lines += ["", "| group | frames | class | n truth | recall | precision | AP50 |", "|---|---|---|---|---|---|---|"]
    for name, g in groups:
        for cls, c in g["classes"].items():
            if not c["supported"]:
                lines.append(f"| {name} | {g['n_frames']} | {cls} | | not supported | not supported | |")
                continue
            zero = " **ZERO DETECTIONS**" if c["zero_detections"] else ""
            ap = _fmt(c["ap50"]) if "ap50" in c else ""
            lines.append(f"| {name} | {g['n_frames']} | {cls}{zero} | {c['n_truth']} | {_fmt(c['recall'])} "
                         f"({c['tp']}/{c['n_truth']}) | {_fmt(c['precision'])} ({c['tp']}/{c['tp'] + c['fp']}) | {ap} |")
        a = g["class_agnostic_person"]
        lines.append(f"| {name} | {g['n_frames']} | any person | {a['n_truth']} | {_fmt(a['recall'])} | {_fmt(a['precision'])} | |")
    if pooled.get("bootstrap_95"):
        lines += ["", "95% intervals (frames resampled), pooled:", ""]
        lines += [f"- {k}: " + ("n/a" if v is None else f"{_fmt(v['low'])} to {_fmt(v['high'])}")
                  for k, v in pooled["bootstrap_95"].items()]
    lines += ["", "Player recall by box height (pooled):", ""]
    if "player_recall_by_height_px" in pooled:
        lines += [f"- {k}: {_fmt(v['recall'])} ({v['tp']}/{v['n_truth']})"
                  for k, v in pooled["player_recall_by_height_px"].items()]
    lines += ["", "Class the detector gave each ground-truth person (class-agnostic matching, pooled):", "",
              "| truth | given player | given referee | missed |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['player']} | {v['referee']} | {v['missed']} |" for k, v in pooled["class_given_to_truth"].items()]
    subs = pooled["substitutes"]
    lines += ["", f"Substitutes: {subs['n_truth']} boxes; detections landing on them (neutral): "
                  f"{subs['detections_on_substitutes']}.",
              "", f"Frames with no detection at all at the fixed confidence: "
                  f"{pooled['frames_without_any_detection_at_fixed_conf'] or 'none'}.",
              "", "Per-frame results: `report.json` -> `by_frame`.", "", "Training overlap:", ""]
    lines += [f"- {i['testset_id']}: {i['training']['status']}; checkpoint data `{i['training']['training_data_in_checkpoint']}`; "
              f"{i['training']['local_files_checked']} local training file names checked, "
              f"{len(i['training']['names_matching_test_videos'])} match a test video name."
              for i in report["inputs"]]
    return "\n".join(lines) + "\n"


def run_score(prediction_paths, output_dir, **kwargs):
    out = Path(output_dir)
    if (out / "report.json").exists() or (out / "report.md").exists():
        raise ValueError(f"{out} already holds a report; use a new directory")
    report = score(prediction_paths, **kwargs)
    _write(out / "report.json", report)
    (out / "report.md").write_text(markdown(report), encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="run one weights file on one test set")
    p.add_argument("--testset", required=True, help="test set directory (holds manifest.json)")
    p.add_argument("--weights", required=True)
    p.add_argument("--output", required=True, help="new predictions JSON")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf-floor", type=float, default=CONF_FLOOR)
    p.add_argument("--nms-iou", type=float, default=NMS_IOU)
    p.add_argument("--agnostic-nms", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-det", type=int, default=MAX_DET)
    p.add_argument("--limit", type=int, help="smoke test: only the first N frames (the report marks it partial)")
    s = sub.add_parser("score", help="score saved predictions against ground truth")
    s.add_argument("--predictions", nargs="+", required=True, help="one file per test set; same weights and settings")
    s.add_argument("--testsets", nargs="+", default=list(DEFAULT_TESTSETS))
    s.add_argument("--output-dir", required=True)
    s.add_argument("--fixed-conf", type=float, default=FIXED_CONF)
    s.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    for command in (p, s):
        command.add_argument("--root", default=".")
        command.add_argument("--use-sealed", action="store_true",
                             help="use the SEALED split instead of the open one; only to confirm a final choice")
    a = ap.parse_args(argv)
    if a.use_sealed:
        print(SEALED_WARNING, file=sys.stderr)
    try:
        if a.cmd == "predict":
            d = run_predict(a.testset, a.weights, a.output, a.root, a.imgsz, a.conf_floor, a.nms_iou, a.agnostic_nms,
                            a.max_det, a.use_sealed, a.limit)
            n = sum(len(f["boxes"]) for f in d["frames"].values())
            empty = [k for k, f in d["frames"].items() if not f["boxes"]]
            print(f"{len(d['frames'])} {d['split']} frame(s), {n} boxes at conf >= {a.conf_floor}; "
                  f"supported: {', '.join(d['model']['supported'])}; frames with zero detections: {empty or 'none'} -> {a.output}")
        else:
            report = run_score(a.predictions, a.output_dir, testset_dirs=a.testsets, root=a.root,
                               fixed_conf=a.fixed_conf, use_sealed=a.use_sealed, bootstrap_samples=a.bootstrap_samples)
            for cls, c in report["pooled"]["classes"].items():
                if not c["supported"]:
                    print(f"{cls}: not supported")
                elif c["zero_detections"]:
                    print(f"{cls}: ZERO DETECTIONS at conf {a.fixed_conf} (n truth {c['n_truth']})")
                else:
                    print(f"{cls}: recall {_fmt(c['recall'])}, precision {_fmt(c['precision'])}, n truth {c['n_truth']}")
            print(f"{STATUS} -> {Path(a.output_dir) / 'report.md'}")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
