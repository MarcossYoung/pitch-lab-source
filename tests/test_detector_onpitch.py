"""Synthetic data only: a made-up flat calibration (10 px per metre) and made-up boxes."""
import inspect
import json
import random

import pytest

from videoanalyst import detector_onpitch as op
from videoanalyst.detection_testset import sha256_text
from videoanalyst.detector_score import evaluate_frame

# Pitch x -10..110 (in-goals included) is pixel x 100..1300; pitch y 0..70 is pixel y 100..800.
HOMOGRAPHY = [[10, 0, 200], [0, 10, 100], [0, 0, 1]]
PITCH = {"playing_area_length_m": 100, "playing_area_width_m": 70, "in_goal_depth_a_m": 10, "in_goal_depth_b_m": 10,
         "depth_source": "synthetic"}
SETTINGS = {"band_half_width_m": 1.0, "cut_off_rule": "neutral_if_touches_bottom_or_sides", "cut_off_margin_px": 1.0,
            "unmatched_in_band": "neutral", "uncalibrated_frames": "refuse_run", "filter_version": "synthetic-1",
            "count_conf": 0.25}


def box(x, foot_y, width=20, height=40):
    return [x - width / 2, foot_y - height, x + width / 2, foot_y]


INSIDE, OUTSIDE, BAND = box(500, 400), box(500, 900), box(500, 805)


def frame(boxes, fid="v-f1", video="v"):
    return {"id": fid, "video": video, "image_sha256": "image-" + fid, "width": 1920, "height": 1080,
            "boxes": [{"cls": c, "box": b, "origin": "drawn"} for c, b in boxes], "ignore_regions": []}


def det(b, cls="player", conf=0.9):
    return {"cls": cls, "box": b, "conf": conf}


def entry(fid):
    return {"status": "calibrated", "image_sha256": "image-" + fid, "width": 1920, "height": 1080, "pitch_id": "ground",
            "model": {"schema_version": 1, "mode": "legacy_homography", "status": "estimated",
                      "image_size": [1920, 1080], "image_space": "raw_native_pixels_legacy_approximation",
                      "pitch_to_image": HOMOGRAPHY}}


def calibration(tmp_path, frames=("v-f1",), pitch=PITCH, overrides=None, name="cal.json"):
    path = tmp_path / name
    data = {"schema": op.CALIBRATION_SCHEMA, "pitches": {"ground": pitch},
            "frames": {**{f: entry(f) for f in frames}, **(overrides or {})}}
    path.write_text(json.dumps(data), encoding="utf-8")
    return op.load_filter_calibration(path, sha256_text(path))


def run(tmp_path, truth_boxes, detections, **changes):
    cal = calibration(tmp_path)
    truth, boxes, report = op.filter_testset([frame(truth_boxes)], {"v-f1": detections}, cal, **{**SETTINGS, **changes})
    return truth[0], boxes["v-f1"], report


def test_undecided_settings_have_no_defaults():
    parameters = inspect.signature(op.filter_testset).parameters
    for name in SETTINGS:
        assert parameters[name].default is inspect.Parameter.empty, name
    for function in (op.filter_frame, op.truth_counts_by_width, op.box_status, op.load_filter_calibration):
        assert all(p.default is inspect.Parameter.empty for p in inspect.signature(function).parameters.values())


@pytest.mark.parametrize("change", [
    {"band_half_width_m": None}, {"band_half_width_m": -1}, {"band_half_width_m": float("nan")},
    {"cut_off_margin_px": None}, {"cut_off_rule": None}, {"cut_off_rule": "default"}, {"unmatched_in_band": ""},
    {"uncalibrated_frames": "unfiltered"}, {"filter_version": ""}])
def test_bad_settings_are_refused(tmp_path, change):
    with pytest.raises(op.FilterRefused):
        run(tmp_path, [("player", INSIDE)], [], **change)


def test_matched_pair_takes_the_truth_status(tmp_path):
    # Feet on either side of the line (band 0): truth inside by 0.5 m, detection outside by 0.5 m, IoU high.
    inside, outside = box(500, 795, height=100), box(500, 805, height=100)
    truth, boxes, _ = run(tmp_path, [("player", inside)], [det(outside)], band_half_width_m=0.0)
    assert len(truth["boxes"]) == 1 and len(boxes) == 1
    truth, boxes, report = run(tmp_path, [("player", outside)], [det(inside)], band_half_width_m=0.0)
    assert truth["boxes"] == [] and boxes == []
    counts = report["counts"]["pooled"]
    assert counts["truth"]["player"]["removed_outside"] == counts["detections_all"]["player"]["removed_outside"] == 1


def test_unmatched_detections_use_their_own_foot_point(tmp_path):
    truth, boxes, report = run(tmp_path, [("player", INSIDE)],
                               [det(box(900, 400)), det(box(900, 900)), det(box(900, 805))])
    assert [b["box"] for b in boxes] == [box(900, 400)]
    counts = report["counts"]["pooled"]["detections_all"]["player"]
    assert counts == {"total": 3, "kept": 1, "neutral_band": 1, "neutral_cut_off": 0, "removed_outside": 1}
    _, boxes, _ = run(tmp_path, [("player", INSIDE)], [det(box(900, 805))], unmatched_in_band="keep_as_detection")
    assert len(boxes) == 1


def test_truth_in_the_band_and_its_match_are_neutral_even_when_kept_for_unmatched(tmp_path):
    truth, boxes, report = run(tmp_path, [("player", BAND), ("referee", box(900, 795))],
                               [det(BAND), det(box(900, 795), "referee")], unmatched_in_band="keep_as_detection")
    assert truth["boxes"] == [] and boxes == []
    assert report["counts"]["pooled"]["truth"]["player"]["neutral_band"] == 1


@pytest.mark.parametrize("edge_box,rule,status", [
    (box(500, 1080), "neutral_if_touches_bottom", "neutral_cut_off"),
    (box(10, 400), "neutral_if_touches_bottom", "removed_outside"),
    (box(10, 400), "neutral_if_touches_bottom_or_sides", "neutral_cut_off"),
    (box(1910, 400), "neutral_if_touches_bottom_or_sides", "neutral_cut_off"),
    (box(500, 1080), "keep", "removed_outside")])
def test_cut_off_rules(tmp_path, edge_box, rule, status):
    _, boxes, report = run(tmp_path, [("player", edge_box)], [det(edge_box)], cut_off_rule=rule)
    counts = report["counts"]["pooled"]
    assert boxes == [] and counts["truth"]["player"][status] == 1 and counts["detections_all"]["player"][status] == 1


def test_cut_off_margin_is_used(tmp_path):
    near = box(500, 1070)
    assert run(tmp_path, [("player", near)], [], cut_off_margin_px=10)[2]["counts"]["pooled"]["truth"]["player"][
        "neutral_cut_off"] == 1
    assert run(tmp_path, [("player", near)], [], cut_off_margin_px=9)[2]["counts"]["pooled"]["truth"]["player"][
        "neutral_cut_off"] == 0


def test_ball_is_not_filtered(tmp_path):
    truth, boxes, report = run(tmp_path, [("ball", OUTSIDE)], [det(OUTSIDE, "ball"), det(box(10, 1080), "ball")])
    assert len(truth["boxes"]) == 1 and len(boxes) == 2
    assert report["counts"]["pooled"]["detections_all"]["ball"]["kept"] == 2 and not report["config"]["ball_filtered"]


def test_substitutes_follow_the_pair_rule_and_stay_neutral_for_the_scorer(tmp_path):
    truth, boxes, _ = run(tmp_path, [("substitute", INSIDE), ("substitute", OUTSIDE)],
                          [det(INSIDE), det(OUTSIDE), det(OUTSIDE, "referee")])
    assert [b["box"] for b in truth["boxes"]] == [INSIDE] and [b["box"] for b in boxes] == [INSIDE]
    row = evaluate_frame(truth, boxes, ["player", "referee", "ball"], 0.25)
    assert row["classes"]["player"]["on_substitute"] == 1 and row["classes"]["player"]["fp"] == 0


def test_fixed_confidence_and_ap_views_agree_and_counts_split_by_confidence(tmp_path):
    truth, boxes, report = run(tmp_path, [("player", INSIDE), ("player", box(900, 900))],
                               [det(INSIDE, conf=0.1), det(box(900, 900), conf=0.05), det(box(700, 900), conf=0.5)])
    assert len(truth["boxes"]) == 1 and [b["conf"] for b in boxes] == [0.1]
    row = evaluate_frame(truth, boxes, ["player", "referee", "ball"], 0.25)
    assert row["ap"]["player"] == {"n_truth": 1, "scored": [(0.1, True)]} and row["classes"]["player"]["fn"] == 1
    pooled = report["counts"]["pooled"]
    assert pooled["detections_all"]["player"]["total"] == 3 and pooled["detections_at_count_conf"]["player"]["total"] == 1


def test_random_scenes_never_change_the_matching_and_truth_ignores_detections(tmp_path):
    cal = calibration(tmp_path)
    rng = random.Random(1)
    truth = [(rng.choice(["player", "referee", "substitute"]), box(rng.randrange(0, 1900, 15), rng.randrange(780, 830, 5)))
             for _ in range(40)]
    hashes = set()
    for _ in range(30):
        detections = [det([b[0] + rng.randrange(-8, 9), b[1] + rng.randrange(-8, 9), b[2] + 9, b[3] + 9],
                          rng.choice(["player", "referee"]), rng.random()) for _, b in truth for _ in range(rng.randrange(3))]
        _, _, report = op.filter_testset([frame(truth)], {"v-f1": detections}, cal, **SETTINGS)
        hashes.add(report["filtered_truth_sha256"])
    assert len(hashes) == 1


def test_inputs_are_not_changed_and_a_missing_prediction_is_not_zero(tmp_path):
    cal = calibration(tmp_path)
    truth, predictions = [frame([("player", OUTSIDE)])], {"v-f1": [det(OUTSIDE)]}
    op.filter_testset(truth, predictions, cal, **SETTINGS)
    assert len(truth[0]["boxes"]) == 1 and len(predictions["v-f1"]) == 1
    for bad in ({}, {"v-f1": [], "other": []}):
        with pytest.raises(op.FilterRefused, match="differ"):
            op.filter_testset(truth, bad, cal, **SETTINGS)


def test_calibration_file_refusals(tmp_path):
    with pytest.raises(op.FilterRefused, match="nothing is scored"):
        op.load_filter_calibration(tmp_path / "absent.json", "0" * 64)
    calibration(tmp_path)
    for expected in ("0" * 64, None):
        with pytest.raises(op.FilterRefused):
            op.load_filter_calibration(tmp_path / "cal.json", expected)
    for key in ("in_goal_depth_a_m", "in_goal_depth_b_m", "depth_source"):
        for pitch in ({k: v for k, v in PITCH.items() if k != key}, {**PITCH, key: None}):
            with pytest.raises(op.FilterRefused):
                calibration(tmp_path, pitch=pitch)


@pytest.mark.parametrize("change", [
    {"image_sha256": "other"}, {"width": 1280}, {"status": "held"}, {"pitch_id": "x"},
    {"model": {**entry("v-f1")["model"], "status": "rejected"}},
    {"model": {**entry("v-f1")["model"], "provenance": {"mode": "held_previous"}}},
    {"model": {**entry("v-f1")["model"], "image_size": [1280, 720]}}])
def test_unusable_frame_calibration_is_refused(tmp_path, change):
    cal = calibration(tmp_path, overrides={"v-f1": {**entry("v-f1"), **change}})
    with pytest.raises(op.FilterRefused):
        op.filter_testset([frame([("player", INSIDE)])], {"v-f1": []}, cal, **SETTINGS)


@pytest.mark.parametrize("policy", op.UNCALIBRATED_FRAMES)
def test_frame_absent_from_the_file_is_always_refused(tmp_path, policy):
    cal = calibration(tmp_path, frames=("v-f2",))
    with pytest.raises(op.FilterRefused, match="no record"):
        op.filter_testset([frame([])], {"v-f1": []}, cal, **{**SETTINGS, "uncalibrated_frames": policy})


def test_explicitly_uncalibrated_frames_follow_the_required_policy(tmp_path):
    cal = calibration(tmp_path, overrides={
        "v-f2": {"status": "uncalibrated", "image_sha256": "image-v-f2", "reason": "too few lines"}})
    frames = [frame([("player", INSIDE)]), frame([("player", INSIDE)], "v-f2")]
    predictions = {"v-f1": [det(INSIDE)], "v-f2": [det(INSIDE)]}
    with pytest.raises(op.FilterRefused, match="without a usable calibration"):
        op.filter_testset(frames, predictions, cal, **SETTINGS)
    truth, boxes, report = op.filter_testset(frames, predictions, cal,
                                             **{**SETTINGS, "uncalibrated_frames": "exclude_frame_and_report"})
    assert [f["id"] for f in truth] == ["v-f1"] and list(boxes) == ["v-f1"]
    assert report["uncalibrated_excluded"] == [{"id": "v-f2", "reason": "too few lines"}]
    with pytest.raises(op.FilterRefused, match="no calibrated frame"):
        op.filter_testset(frames[1:], {"v-f2": []}, cal,
                          **{**SETTINGS, "uncalibrated_frames": "exclude_frame_and_report"})


def test_truth_only_counts_for_several_widths(tmp_path):
    rows = op.truth_counts_by_width([frame([("player", BAND), ("player", INSIDE)])], calibration(tmp_path), [0.0, 1.0],
                                    cut_off_rule="keep", cut_off_margin_px=0, uncalibrated_frames="refuse_run")
    assert [r["truth"]["player"]["neutral_band"] for r in rows] == [0, 1]
    assert [r["truth"]["player"]["removed_outside"] for r in rows] == [1, 0]
