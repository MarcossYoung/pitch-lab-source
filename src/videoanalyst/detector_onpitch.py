"""On-pitch filter for scoring the detection test frames (docs/PROTOTYPE_RUBRIC.md section 3.4, DRAFT).

Input: ONE fixed per-frame calibration file, made independently of the graded detector, checked by sha256.
Match first, then filter pairs: a matched pair takes its status from the truth box; an unmatched detection uses its own
foot point (bottom centre). The ball is not filtered. "Neutral" and "outside" boxes are removed from truth AND
detections, and counted. The result goes to detector_score.evaluate_frame unchanged.

The band half-width, the cut-off-box rule and its pixel margin, unmatched detections in the band and the handling of
uncalibrated frames are undecided owner decisions: all are required, none has a default. There is no "unfiltered" mode.
pitch_filter.classify_detection is not used (advisory, two-fit consensus, built-in margins).

Calibration file:
{"schema": "detector-test-calibration-v1",
 "pitches": {id: {playing_area_length_m, playing_area_width_m, in_goal_depth_a_m, in_goal_depth_b_m, depth_source}},
 "frames": {frame id: {"status": "calibrated", image_sha256, width, height, pitch_id, model (camera_model contract)}
                   or {"status": "uncalibrated", image_sha256, reason}}}
Note: a legacy_homography model cannot tell that an image point is above the horizon; a fixed_position model can.
"""
from __future__ import annotations

import hashlib
import json
import math

import cv2
import numpy as np

from .camera_model import image_to_pitch
from .detection_testset import CLASSES, _read, sha256_text
from .detector_score import MATCH_IOU, PERSON_TARGETS, TARGETS, greedy_match
from .pitch_filter import pitch_bounds, region

CALIBRATION_SCHEMA = "detector-test-calibration-v1"
REPORT_SCHEMA = "detector-onpitch-report-v1"
# Image edges at which a box counts as cut off. "keep" = no box is neutral for being cut off.
CUT_OFF_RULES = {"neutral_if_touches_bottom": ("bottom",),
                 "neutral_if_touches_bottom_or_sides": ("bottom", "left", "right"),
                 "keep": ()}
UNMATCHED_IN_BAND = ("neutral", "keep_as_detection")
UNCALIBRATED_FRAMES = ("refuse_run", "exclude_frame_and_report")
KEPT = "kept"
STATUSES = (KEPT, "neutral_band", "neutral_cut_off", "removed_outside")


class FilterRefused(ValueError):
    pass


def load_filter_calibration(path, expected_sha256):
    """-> {"sha256", "pitches": {id: bounds}, "frames"}. Missing file, hash or in-goal depth is a refusal."""
    if not expected_sha256:
        raise FilterRefused("the expected sha256 of the calibration file is required")
    try:
        digest = sha256_text(path)
        if digest != expected_sha256:
            raise FilterRefused(f"calibration file hash {digest[:16]} does not match {expected_sha256[:16]}")
        data = _read(path)
    except OSError as exc:
        raise FilterRefused(f"no calibration file, so nothing is scored: {exc}") from exc
    if data.get("schema") != CALIBRATION_SCHEMA or not data.get("frames") or not data.get("pitches"):
        raise FilterRefused(f"calibration file must be {CALIBRATION_SCHEMA} with pitches and frames")
    bounds = {}
    for name, pitch in data["pitches"].items():
        try:
            bounds[name] = pitch_bounds(pitch)  # both in-goal depths must be given; none is assumed
        except (KeyError, TypeError, ValueError) as exc:
            raise FilterRefused(f"pitch {name}: dimensions or in-goal depths are missing or invalid ({exc!r})") from exc
        if not str(pitch.get("depth_source") or "").strip():
            raise FilterRefused(f"pitch {name}: depth_source (how the in-goal depths were obtained) is required")
    return {"sha256": digest, "pitches": bounds, "frames": data["frames"]}


def _frame_calibration(frame, calibration):
    """-> entry, or None for an explicit 'uncalibrated' record. A frame the file does not mention is refused."""
    fid = frame["id"]
    entry = calibration["frames"].get(fid)
    if entry is None:
        raise FilterRefused(f"{fid}: the calibration file has no record for this frame")
    if entry.get("image_sha256") != frame["image_sha256"]:
        raise FilterRefused(f"{fid}: the calibration was made for a different image")
    if entry.get("status") == "uncalibrated":
        if not str(entry.get("reason") or "").strip():
            raise FilterRefused(f"{fid}: an uncalibrated frame needs a reason")
        return None
    if entry.get("status") != "calibrated":
        raise FilterRefused(f"{fid}: status must be calibrated or uncalibrated")
    model = entry.get("model") or {}
    size = [frame["width"], frame["height"]]
    if [entry.get("width"), entry.get("height")] != size or list(model.get("image_size", [])) != size:
        raise FilterRefused(f"{fid}: calibration image size differs from the frame")
    if model.get("frame_index") is not None and "frame_index" in frame and model["frame_index"] != frame["frame_index"]:
        raise FilterRefused(f"{fid}: the camera model names another frame")
    provenance = model.get("provenance") or {}
    if provenance.get("mode") in ("held_previous", "held", "rejected") or provenance.get("propagated_to_target") is False:
        raise FilterRefused(f"{fid}: held or unreached calibrations are not usable")
    if entry.get("pitch_id") not in calibration["pitches"]:
        raise FilterRefused(f"{fid}: unknown pitch_id")
    return entry


def _check_settings(band_half_width_m, cut_off_rule, cut_off_margin_px, unmatched_in_band, uncalibrated_frames,
                    filter_version):
    for name, value in (("band_half_width_m", band_half_width_m), ("cut_off_margin_px", cut_off_margin_px)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise FilterRefused(f"{name} must be a finite number >= 0")
    for name, value, allowed in (("cut_off_rule", cut_off_rule, tuple(CUT_OFF_RULES)),
                                 ("unmatched_in_band", unmatched_in_band, UNMATCHED_IN_BAND),
                                 ("uncalibrated_frames", uncalibrated_frames, UNCALIBRATED_FRAMES)):
        if value not in allowed:
            raise FilterRefused(f"{name} must be one of {allowed}")
    if not str(filter_version or "").strip():
        raise FilterRefused("filter_version is required")


def box_status(box, frame, entry, bounds, band_half_width_m, cut_off_rule, cut_off_margin_px):
    """Status of one person box from its own bottom centre."""
    x1, y1, x2, y2 = (float(v) for v in box)
    if not (all(math.isfinite(v) for v in (x1, y1, x2, y2)) and x1 < x2 and y1 < y2):
        raise FilterRefused(f"{frame['id']}: invalid box {box}")
    touches = {"bottom": y2 >= frame["height"] - cut_off_margin_px, "left": x1 <= cut_off_margin_px,
               "right": x2 >= frame["width"] - cut_off_margin_px}
    if any(touches[edge] for edge in CUT_OFF_RULES[cut_off_rule]):
        return "neutral_cut_off"
    try:
        point = image_to_pitch(entry["model"], [[(x1 + x2) / 2, y2]])[0]
        state, _ = region(point, bounds, band_half_width_m)
    except (KeyError, TypeError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        raise FilterRefused(f"{frame['id']}: the foot point of {box} cannot be projected: {exc}") from exc
    return {"inside": KEPT, "near_boundary": "neutral_band", "outside": "removed_outside"}[state]


def _matches(truth_boxes, detections, regions):
    """The scorer's own per-class matching: {class: [(detection, kind, truth box or None)]}."""
    substitutes = [b for b in truth_boxes if b["cls"] == "substitute"]
    out = {}
    for cls in PERSON_TARGETS:
        truths = [b for b in truth_boxes if b["cls"] == cls]
        mine = [d for d in detections if d["cls"] == cls]
        rows = greedy_match(mine, [b["box"] for b in truths], MATCH_IOU, [b["box"] for b in substitutes], regions)
        out[cls] = [(mine[d], kind, truths[i] if kind == "tp" else substitutes[i] if kind == "substitute" else None)
                    for d, kind, i in rows]
    return out


def filter_frame(frame, detections, calibration, *, band_half_width_m, cut_off_rule, cut_off_margin_px,
                 unmatched_in_band):
    """One calibrated frame -> (filtered truth frame, filtered detections, truth statuses, detection statuses).
    Statuses are lists parallel to the inputs."""
    entry = _frame_calibration(frame, calibration)
    if entry is None:
        raise FilterRefused(f"{frame['id']}: uncalibrated")
    bounds = calibration["pitches"][entry["pitch_id"]]
    rule = (band_half_width_m, cut_off_rule, cut_off_margin_px)
    truths = frame["boxes"]
    unknown = {b["cls"] for b in truths} - set(CLASSES) | {d["cls"] for d in detections} - set(TARGETS)
    if unknown:
        raise FilterRefused(f"{frame['id']}: unknown classes {sorted(unknown)}")
    truth_status = [KEPT if b["cls"] == "ball" else box_status(b["box"], frame, entry, bounds, *rule) for b in truths]
    status_of_truth = {id(b): s for b, s in zip(truths, truth_status)}

    original = _matches(truths, detections, frame.get("ignore_regions", []))
    status_of_detection = {}
    for rows in original.values():
        for detection, _, truth in rows:
            if truth is not None:
                status = status_of_truth[id(truth)]
            else:
                status = box_status(detection["box"], frame, entry, bounds, *rule)
                if status == "neutral_band" and unmatched_in_band == "keep_as_detection":
                    status = KEPT
            status_of_detection[id(detection)] = status
    detection_status = [KEPT if d["cls"] == "ball" else status_of_detection[id(d)] for d in detections]

    kept_truths = [b for b, s in zip(truths, truth_status) if s == KEPT]
    kept_detections = [d for d, s in zip(detections, detection_status) if s == KEPT]
    # Re-matching what is left must give the pairs found before filtering, or the scorer would pair differently.
    again = _matches(kept_truths, kept_detections, frame.get("ignore_regions", []))
    for cls in PERSON_TARGETS:
        def pairs(rows):
            return [(id(d), kind, None if t is None else id(t)) for d, kind, t in rows]

        survivors = [r for r in original[cls] if status_of_detection[id(r[0])] == KEPT]
        if pairs(survivors) != pairs(again[cls]):
            raise FilterRefused(f"{frame['id']}: filtering changed the {cls} matching")
    return {**frame, "boxes": kept_truths}, kept_detections, truth_status, detection_status


def _empty_counts(classes):
    return {c: {"total": 0, **{s: 0 for s in STATUSES}} for c in classes}


def _new_group():
    return {"truth": _empty_counts(CLASSES), "detections_all": _empty_counts(TARGETS),
            "detections_at_count_conf": _empty_counts(TARGETS)}


def _count(block, cls, status):
    block[cls]["total"] += 1
    block[cls][status] += 1


def filter_testset(truth_frames, predicted_boxes, calibration, *, band_half_width_m, cut_off_rule, cut_off_margin_px,
                   unmatched_in_band, uncalibrated_frames, filter_version, count_conf):
    """predicted_boxes: {frame id: [{cls, box, conf, ...}]} (an empty list is zero detections; a missing frame is an
    error). -> (filtered truth frames, {frame id: filtered boxes}, report). Inputs are not changed.
    The report's counts are of boxes: total, kept, neutral_band, neutral_cut_off, removed_outside."""
    _check_settings(band_half_width_m, cut_off_rule, cut_off_margin_px, unmatched_in_band, uncalibrated_frames,
                    filter_version)
    ids = [f["id"] for f in truth_frames]
    if not ids or len(set(ids)) != len(ids):
        raise FilterRefused("truth frames are empty or a frame appears twice")
    missing, extra = sorted(set(ids) - set(predicted_boxes)), sorted(set(predicted_boxes) - set(ids))
    if missing or extra:
        raise FilterRefused(f"predictions and truth frames differ: missing {missing}, extra {extra}")
    entries = {f["id"]: _frame_calibration(f, calibration) for f in truth_frames}  # check all before any filtering
    uncalibrated = [{"id": fid, "reason": calibration["frames"][fid]["reason"]} for fid, e in entries.items() if e is None]
    if uncalibrated and uncalibrated_frames == "refuse_run":
        raise FilterRefused(f"frames without a usable calibration: {[f['id'] for f in uncalibrated]}")
    pooled, by_video, out_truth, out_boxes = _new_group(), {}, [], {}
    for frame in truth_frames:
        if entries[frame["id"]] is None:
            continue
        detections = predicted_boxes[frame["id"]]
        truth, boxes, truth_status, detection_status = filter_frame(
            frame, detections, calibration, band_half_width_m=band_half_width_m, cut_off_rule=cut_off_rule,
            cut_off_margin_px=cut_off_margin_px, unmatched_in_band=unmatched_in_band)
        out_truth.append(truth)
        out_boxes[frame["id"]] = boxes
        for group in (pooled, by_video.setdefault(frame["video"], _new_group())):
            for box, status in zip(frame["boxes"], truth_status):
                _count(group["truth"], box["cls"], status)
            for detection, status in zip(detections, detection_status):
                _count(group["detections_all"], detection["cls"], status)
                if detection["conf"] >= count_conf:
                    _count(group["detections_at_count_conf"], detection["cls"], status)
    if not out_truth:
        raise FilterRefused("no calibrated frame is left to score")
    canonical = json.dumps(sorted(out_truth, key=lambda f: f["id"]), sort_keys=True, separators=(",", ":"))
    report = {"schema": REPORT_SCHEMA, "filter_version": filter_version, "calibration_sha256": calibration["sha256"],
              "config": {"band_half_width_m": band_half_width_m, "cut_off_rule": cut_off_rule,
                         "cut_off_margin_px": cut_off_margin_px, "unmatched_in_band": unmatched_in_band,
                         "uncalibrated_frames": uncalibrated_frames, "count_conf": count_conf,
                         "ground_point": "bbox_bottom_centre", "ball_filtered": False},
              "frame_ids": sorted(f["id"] for f in out_truth),
              "filtered_truth_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
              "uncalibrated_excluded": uncalibrated, "counts": {"pooled": pooled, "by_video": by_video}}
    return out_truth, out_boxes, report


def truth_counts_by_width(truth_frames, calibration, half_widths_m, *, cut_off_rule, cut_off_margin_px,
                          uncalibrated_frames):
    """TRUTH only (no detections), to choose and then freeze one band width (section 3.4 requirement 5)."""
    rows = []
    for width in half_widths_m:
        _, _, report = filter_testset(
            truth_frames, {f["id"]: [] for f in truth_frames}, calibration, band_half_width_m=width,
            cut_off_rule=cut_off_rule, cut_off_margin_px=cut_off_margin_px, unmatched_in_band="neutral",
            uncalibrated_frames=uncalibrated_frames, filter_version="truth-only-width-table", count_conf=0.0)
        rows.append({"band_half_width_m": width, "truth": report["counts"]["pooled"]["truth"],
                     "uncalibrated_excluded": report["uncalibrated_excluded"]})
    return rows
