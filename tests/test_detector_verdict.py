"""Dry runs of verdict steps 1-8 on MADE-UP records (rubric section 7 item 9). Every limit below is invented."""
import copy
import hashlib
import inspect
import json

import pytest

from videoanalyst import detector_ledger as dl
from videoanalyst import detector_noise as dn
from videoanalyst import detector_onpitch as op
from videoanalyst import detector_verdict as dv
from videoanalyst.detection_testset import sha256_text
from videoanalyst.detector_score import evaluate_frame

MATCHES = ("m1", "m2", "m3")
FRAMES = [(m, f"{m}-f{i}") for m in MATCHES for i in range(4)]   # per match: 40 players, 20 referees, 4 balls
SCORING = {"match_iou": 0.5, "fixed_conf": 0.25, "ap_conf_floor": 0.001, "max_det": 300}
NOISE = {"draws": 100, "seed": 7, "std_ddof": 1, "undefined_draws": "drop", "gain_floor_pt": 3.0,
         "drop_floor_pt": 1.0, "match_drop_floor_pt": 2.0}


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def box(column, foot_y):
    return [250 + 40 * column, foot_y - 40, 270 + 40 * column, foot_y]


def model_output(players=7, referees=4, player_false=1, referee_false=0, ball=1):
    """What one made-up model finds in one frame."""
    return dict(players=players, referees=referees, player_false=player_false, referee_false=referee_false, ball=ball)


def boxes_of(spec):
    found = [("player", box(i, 300)) for i in range(spec["players"])]
    found += [("player", box(i, 700)) for i in range(spec["player_false"])]
    found += [("referee", box(i, 450)) for i in range(spec["referees"])]
    found += [("referee", box(i, 750)) for i in range(spec["referee_false"])]
    found += [("ball", box(0, 600))] * spec["ball"]
    return [{"cls": c, "box": b, "conf": 0.9} for c, b in found]


def scored(tmp_path, specs):
    """specs: {frame id: model_output} -> (rows, filter report), through the real filter and per-frame scorer."""
    truth = [{"id": fid, "video": video, "image_sha256": fid, "width": 1920, "height": 1080, "ignore_regions": [],
              "boxes": [{"cls": "player", "box": box(i, 300)} for i in range(10)]
              + [{"cls": "referee", "box": box(i, 450)} for i in range(5)] + [{"cls": "ball", "box": box(0, 600)}]}
             for video, fid in FRAMES]
    model = {"schema_version": 1, "mode": "legacy_homography", "status": "estimated", "image_size": [1920, 1080],
             "image_space": "raw_native_pixels_legacy_approximation",
             "pitch_to_image": [[10, 0, 200], [0, 10, 100], [0, 0, 1]]}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({
        "schema": op.CALIBRATION_SCHEMA,
        "pitches": {"g": {"playing_area_length_m": 100, "playing_area_width_m": 70, "in_goal_depth_a_m": 10,
                          "in_goal_depth_b_m": 10, "depth_source": "made up"}},
        "frames": {fid: {"status": "calibrated", "image_sha256": fid, "width": 1920, "height": 1080, "pitch_id": "g",
                         "model": model} for _, fid in FRAMES}}), encoding="utf-8")
    calibration = op.load_filter_calibration(path, sha256_text(path))
    kept, found, report = op.filter_testset(
        truth, {fid: boxes_of(specs[fid]) for _, fid in FRAMES}, calibration, band_half_width_m=0.5,
        cut_off_rule="keep", cut_off_margin_px=0, unmatched_in_band="neutral", uncalibrated_frames="refuse_run",
        filter_version="made-up", count_conf=0.25)
    return [evaluate_frame(t, found[t["id"]], ["player", "referee", "ball"], 0.25) for t in kept], report


def everywhere(**changes):
    return {fid: model_output(**changes) for _, fid in FRAMES}


def limits_from(rows, filter_report, primary="player_ap50", **changes):
    """A made-up limits file built from made-up baseline numbers."""
    noise = dn.compute_noise(rows, primary=primary, **NOISE)
    limits = {
        "schema": dv.LIMITS_SCHEMA, "data_kind": "synthetic", "rubric_version": "draft", "grid_version": "made-up",
        "owner_approval_reference": "synthetic test, not an approval", "primary_measure": primary,
        "baseline": {"baseline_id": "base", "weights_sha256": h("base"), "record_sha256": h("record")},
        "noise": {"resample_unit": "frame_within_match", **NOISE}, "paired_interval": {"level": 0.95},
        "minimum_n": {"pooled": 50, "per_match": 20}, "m_baseline_undefined": "skip_and_list",
        "speed": {"ratio_floor": 1.10, "spread_multiplier": 3, "baseline_spread_v": 0.02,
                  "spread_definition": "made up", "baseline_timing_runs": 3, "min_timing_runs": 3},
        "scoring_settings": dict(SCORING),
        "filter": copy.deepcopy({k: filter_report[k] for k in ("filter_version", "calibration_sha256", "config")}),
        "pooled": {m: {k: noise["pooled"][m][k] for k in (("s", "H", "G") if m == primary else ("s", "H"))}
                   for m in dv.gated_measures(primary)},
        "per_match": {v: {m: {k: noise["per_match"][v][m][k] for k in ("s_m", "H_m")}
                          for m in dv.match_measures(primary)} for v in MATCHES}}
    limits.update(changes)
    return limits


def write_limits(tmp_path, limits):
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(limits), encoding="utf-8")
    return path, sha256_text(path)


def made_up_run(tmp_path, base=None, challenger=None):
    base = base or everywhere()
    challenger = challenger or everywhere(players=9)
    base_rows, base_report = scored(tmp_path, base)
    rows, report = scored(tmp_path, challenger)
    return {
        "data_kind": "synthetic", "split": "open", "preliminary": False, "loop_id": "dry", "round": 1, "attempt": 1,
        "challenger_id": "chal", "baseline_id": "base", "challenger_weights_sha256": h("chal"),
        "baseline_weights_sha256": h("base"), "baseline_record_sha256": h("record"), "change": "made up | change",
        "checks": {f"P{i}": {"status": "pass", "evidence": "made up"} for i in range(1, 13)},
        "scoring_settings": dict(SCORING), "missing_detection_files": [], "scorer_errors": [],
        "filter": {"baseline": base_report, "challenger": report, "frozen": True, "calibration_c2_c3_reported": True},
        "rows": {"baseline": base_rows, "challenger": rows},
        "timing": {"baseline_median_seconds_per_frame": 1.0, "challenger_median_seconds_per_frame": 1.05,
                   "conditions": {c: True for c in dv.TIMING_CONDITIONS}}}


def limits_for(run, **changes):
    return limits_from(run["rows"]["baseline"], run["filter"]["baseline"], **changes)


def judge(tmp_path, run, limits=None, **changes):
    limits = limits or limits_for(run, **changes)
    return dv.evaluate_verdict(run, *write_limits(tmp_path, limits))


def decided(outcome, verdict, step, code):
    assert (outcome["verdict"], outcome["decision_step"], outcome["decision_reason"]) == (verdict, step, code), \
        outcome["reasons"]


def codes(outcome, step):
    return [r["detail"] for r in outcome["reasons"] if r["step"] == step]


def gate(outcome, name, measure_name=None, match=None):
    return next(g for g in outcome["gates"] if g["gate"] == name and g["match"] == match
                and (measure_name is None or g["measure"] == measure_name))


def test_step7_pass_and_everything_is_reported(tmp_path):
    outcome = judge(tmp_path, made_up_run(tmp_path))
    decided(outcome, "PASS", 7, "pass")
    assert outcome["action"].startswith("keep as sealed candidate") and outcome["headroom"] is True
    assert outcome["paired_interval"]["low"] > 0 and set(outcome["leave_one_match_out"]) == set(MATCHES)
    assert gate(outcome, "R1")["delta"] == pytest.approx(20.0) and gate(outcome, "R1")["limit"] < 0
    player = outcome["models"]["challenger"]["by_match"]["m2"]["classes"]["player"]
    assert (player["n_truth"], player["tp"], player["fp"], player["fn"], player["detections"]) == (40, 36, 4, 4, 40)
    assert outcome["models"]["baseline"]["pooled"]["classes"]["ball"]["detections"] == 12
    assert [g["status"] for g in outcome["gates"] if g["gate"] in ("M", "S")] == ["pass"] * 10
    assert not outcome["claim_working_blocked"]


def test_step8_no_harm_for_an_identical_challenger(tmp_path):
    outcome = judge(tmp_path, made_up_run(tmp_path, challenger=everywhere()))
    decided(outcome, "NO HARM", 8, "no_harm")
    assert gate(outcome, "A")["status"] == "fail" and outcome["paired_interval"]["low"] == 0


def test_step8_gain_with_an_interval_that_reaches_zero_is_not_a_pass(tmp_path):
    challenger = everywhere()
    challenger["m1-f0"] = model_output(players=10, player_false=0)
    run = made_up_run(tmp_path, challenger=challenger)
    outcome = judge(tmp_path, run, primary="player_recall")
    assert gate(outcome, "A")["delta"] == pytest.approx(2.5)
    limits = limits_for(run, primary="player_recall")
    limits["noise"]["gain_floor_pt"] = limits["pooled"]["player_recall"]["G"] = 2.5
    outcome = judge(tmp_path, run, limits)
    decided(outcome, "NO HARM", 8, "no_harm")
    assert outcome["paired_interval"]["low"] == 0 and gate(outcome, "A")["status"] == "fail"


def test_step8_no_headroom(tmp_path):
    outcome = judge(tmp_path, made_up_run(tmp_path, base=everywhere(players=10, player_false=0),
                                          challenger=everywhere(players=10, player_false=0)))
    decided(outcome, "NO HARM", 8, "no_harm")
    assert outcome["headroom"] is False and "PASS impossible" in codes(outcome, 8)[0]


def test_equality_passes_gain_and_drop_gates(tmp_path):
    run = made_up_run(tmp_path)                      # recall +20 pt in every frame
    limits = limits_for(run, primary="player_recall")
    limits["pooled"]["player_recall"]["G"] = 20.0
    decided(judge(tmp_path, run, limits), "PASS", 7, "pass")
    challenger = everywhere()
    challenger["m1-f0"] = model_output(players=5)    # m1 recall 70 -> 65, pooled -1.666..
    run = made_up_run(tmp_path, challenger=challenger)
    limits = limits_for(run, primary="player_recall")
    limits["per_match"]["m1"]["player_recall"]["H_m"] = 5.0
    limits["per_match"]["m1"]["player_precision"]["H_m"] = 20.0
    for name in ("player_recall", "player_precision"):
        limits["pooled"][name]["H"] = 20.0
    outcome = judge(tmp_path, run, limits)
    assert gate(outcome, "M", "player_recall", "m1")["status"] == "pass"
    decided(outcome, "NO HARM", 8, "no_harm")


def test_step1_disqualified_beats_everything_and_all_reasons_are_recorded(tmp_path):
    run = made_up_run(tmp_path, challenger=everywhere(players=3))
    run["checks"]["P3"] = {"status": "disqualified", "evidence": "training image 2 s from a test frame"}
    outcome = judge(tmp_path, run)
    decided(outcome, "FAIL", 1, "disqualified")
    assert outcome["action"].startswith("discard") and codes(outcome, 5)
    run["preliminary"] = True
    outcome = judge(tmp_path, run)
    decided(outcome, "FAIL", 1, "disqualified")
    assert codes(outcome, 2) and not codes(outcome, 5)


def test_step2_preliminary_shows_deltas_but_no_gate_passes_or_fails(tmp_path):
    run = made_up_run(tmp_path)
    run["preliminary"] = True
    outcome = judge(tmp_path, run)
    decided(outcome, "NOT MEASURABLE", 2, "invalid_run")
    assert {g["status"] for g in outcome["gates"]} == {"report"} and outcome["deltas_pt"]["player_recall"] > 0


@pytest.mark.parametrize("check", [f"P{i}" for i in range(1, 13) if i != 11])
@pytest.mark.parametrize("how", ["absent", "not_run", "pass_without_evidence"])
def test_step2_a_missing_check_is_never_a_pass(tmp_path, check, how):
    run = made_up_run(tmp_path)
    if how == "absent":
        del run["checks"][check]
    else:
        run["checks"][check] = {"status": "not_run" if how == "not_run" else "pass", "evidence": ""}
    decided(judge(tmp_path, run), "NOT MEASURABLE", 2, "invalid_run")


def test_check_statuses_follow_the_rubric_types_and_p11_only_blocks_the_claim(tmp_path):
    run = made_up_run(tmp_path)
    run["checks"]["P11"] = {"status": "claim_blocked", "evidence": "no own-footage evaluation"}
    outcome = judge(tmp_path, run)
    decided(outcome, "PASS", 7, "pass")
    assert outcome["claim_working_blocked"]
    run["checks"]["P2"] = {"status": "disqualified", "evidence": "x"}
    with pytest.raises(ValueError, match="not allowed"):
        judge(tmp_path, run)


def break_run(run, what):
    if what == "filter not frozen":
        run["filter"]["frozen"] = False
    elif what == "no c2 c3":
        run["filter"]["calibration_c2_c3_reported"] = False
    elif what == "no filter":
        run["filter"] = None
    elif what == "other band":
        run["filter"]["challenger"]["config"] = {**run["filter"]["challenger"]["config"], "band_half_width_m": 9}
    elif what == "unfiltered rows":
        for model in ("baseline", "challenger"):
            run["rows"][model][0]["detections_at_fixed_conf"]["player"] += 1
    elif what == "uncalibrated frame":
        for model in ("baseline", "challenger"):
            run["filter"][model]["uncalibrated_excluded"] = [{"id": "m9-f0", "reason": "no lines"}]
    elif what == "missing detection file":
        run["missing_detection_files"] = ["predictions-set2.json"]
    elif what == "scorer error":
        run["scorer_errors"] = ["boom"]
    elif what == "truth differs":
        run["rows"]["challenger"][0]["classes"]["player"]["n_truth"] += 1
    elif what == "frame missing":
        run["rows"]["challenger"].pop()
    elif what == "no rows":
        run["rows"] = {"baseline": [], "challenger": []}
    elif what == "class missing":
        del run["rows"]["challenger"][0]["classes"]["referee"]
    elif what == "settings":
        run["scoring_settings"]["max_det"] = 1000
    elif what == "filter unlike limits":
        for model in ("baseline", "challenger"):
            run["filter"][model]["filter_version"] = "made-up-2"
    elif what == "baseline weights":
        run["baseline_weights_sha256"] = h("another")


@pytest.mark.parametrize("what", [
    "filter not frozen", "no c2 c3", "no filter", "other band", "unfiltered rows", "uncalibrated frame",
    "missing detection file", "scorer error", "truth differs", "frame missing", "no rows", "class missing", "settings",
    "baseline weights", "filter unlike limits"])
def test_step2_invalid_run_reasons(tmp_path, what):
    run = made_up_run(tmp_path)
    limits = limits_for(run)
    break_run(run, what)
    outcome = judge(tmp_path, run, limits)
    decided(outcome, "NOT MEASURABLE", 2, "invalid_run")
    assert not any(g["status"] in ("pass", "fail") for g in outcome["gates"])


def test_limits_file_is_required_hash_checked_and_complete(tmp_path):
    parameters = inspect.signature(dv.evaluate_verdict).parameters
    assert all(p.default is inspect.Parameter.empty for p in parameters.values())
    run = made_up_run(tmp_path)
    good = limits_for(run)
    path, digest = write_limits(tmp_path, good)
    for arguments in ((path, h("edited")), (tmp_path / "absent.json", digest), (path, None)):
        outcome = dv.evaluate_verdict(run, *arguments)
        decided(outcome, "NOT MEASURABLE", 2, "invalid_run")
        assert outcome["checks"]["P12"]["status"] == "invalid" and outcome["gates"] == []
    for key in dv.LIMITS_FIELDS:                              # nothing falls back to a default
        broken = {k: v for k, v in good.items() if k != key}
        with pytest.raises(dv.LimitsError):
            dv.load_limits(*write_limits(tmp_path, broken))
    for key, nested in dv.LIMITS_FIELDS.items():
        for name in nested or ():
            broken = copy.deepcopy(good)
            del broken[key][name]
            with pytest.raises(dv.LimitsError):
                dv.load_limits(*write_limits(tmp_path, broken))


@pytest.mark.parametrize("path_,value", [
    (("pooled", "player_recall", "H"), 1.2), (("pooled", "player_ap50", "G"), 2.0),
    (("pooled", "player_recall", "H"), None), (("per_match", "m1", "player_recall", "H_m"), 0.5),
    (("primary_measure",), "referee_ap50"), (("noise", "resample_unit"), "frame"), (("owner_approval_reference",), "")])
def test_inconsistent_limits_are_refused(tmp_path, path_, value):
    limits = limits_from(*scored(tmp_path, everywhere()))
    target = limits
    for key in path_[:-1]:
        target = target[key]
    target[path_[-1]] = value
    with pytest.raises(dv.LimitsError):
        dv.load_limits(*write_limits(tmp_path, limits))


def test_a_null_limit_for_a_measurable_gate_is_a_scorer_error(tmp_path):
    run = made_up_run(tmp_path)
    limits = limits_for(run)
    limits["pooled"]["referee_recall"] = {"s": None, "H": None}
    decided(judge(tmp_path, run, limits), "NOT MEASURABLE", 2, "invalid_run")


def test_limits_are_read_not_recomputed(tmp_path):
    run = made_up_run(tmp_path)
    limits = limits_for(run)
    limits["pooled"]["player_ap50"]["G"] = 90.0
    outcome = judge(tmp_path, run, limits)
    assert gate(outcome, "A")["limit"] == 90.0
    decided(outcome, "NO HARM", 8, "no_harm")


def test_real_data_can_never_get_a_verdict(tmp_path):
    run = made_up_run(tmp_path)
    limits = limits_for(run)
    for kind in ("real", None):
        with pytest.raises(dv.RealVerdictRefused):
            judge(tmp_path, {**run, "data_kind": kind}, limits)
    with pytest.raises(dv.RealVerdictRefused):
        judge(tmp_path, run, {**limits, "data_kind": "real"})
    with pytest.raises(ValueError, match="sealed"):
        judge(tmp_path, {**run, "split": "sealed"}, limits)


@pytest.mark.parametrize("cls", ["player", "referee"])
def test_step3_zero_detections_fail_even_below_minimum_n(tmp_path, cls):
    challenger = everywhere(players=9)
    for fid in challenger:
        if fid.startswith("m2"):
            zero = {"players": 0, "player_false": 0} if cls == "player" else {"referees": 0}
            challenger[fid] = model_output(**{**{"players": 9}, **zero})
    run = made_up_run(tmp_path, challenger=challenger)
    outcome = judge(tmp_path, run, minimum_n={"pooled": 1000, "per_match": 1000})
    decided(outcome, "FAIL", 3, "zero_detections")
    assert codes(outcome, 4)
    assert {"match": "m2", "class": cls, "n_truth": 40 if cls == "player" else 20, "gating": True} \
        in outcome["zero_detections"]
    if cls == "player":  # precision in m2 is undefined for the challenger but defined for the baseline
        outcome = judge(tmp_path, run)
        assert gate(outcome, "M", "player_precision", "m2")["status"] == "fail" and codes(outcome, 5)


def test_zero_ball_detections_are_report_only(tmp_path):
    outcome = judge(tmp_path, made_up_run(tmp_path, challenger=everywhere(players=9, ball=0)))
    decided(outcome, "PASS", 7, "pass")
    assert [z["gating"] for z in outcome["zero_detections"]] == [False] * 3


def test_step4_below_pooled_minimum_comes_before_a_regression(tmp_path):
    run = made_up_run(tmp_path, challenger=everywhere(players=3))
    outcome = judge(tmp_path, run, minimum_n={"pooled": 70, "per_match": 20})   # 60 referees
    decided(outcome, "NOT MEASURABLE", 4, "not_measurable")
    assert len(codes(outcome, 4)) == 2 and codes(outcome, 5)
    assert gate(outcome, "F1")["status"] == gate(outcome, "F2")["status"] == "not_measurable"


def test_step4_baseline_without_referee_detections(tmp_path):
    outcome = judge(tmp_path, made_up_run(tmp_path, base=everywhere(referees=0),
                                          challenger=everywhere(players=9)))
    decided(outcome, "NOT MEASURABLE", 4, "not_measurable")
    assert codes(outcome, 4) == ["F2 referee_precision: the baseline value is undefined"]


def test_step4_m_skips_are_listed_and_all_skipped_is_not_measurable(tmp_path):
    run = made_up_run(tmp_path)
    outcome = judge(tmp_path, run, minimum_n={"pooled": 50, "per_match": 41})
    decided(outcome, "NOT MEASURABLE", 4, "not_measurable")
    assert len(outcome["m_skipped"]) == 9 and codes(outcome, 4) == ["M: every match/measure was skipped"]
    # Primary referee recall: 20 referees per match are below 21, so only those are skipped.
    run = made_up_run(tmp_path, challenger=everywhere(referees=5))
    outcome = judge(tmp_path, run, primary="referee_recall", minimum_n={"pooled": 50, "per_match": 21})
    decided(outcome, "PASS", 7, "pass")
    assert [s["measure"] for s in outcome["m_skipped"]] == ["referee_recall"] * 3


@pytest.mark.parametrize("choice,verdict", [("skip_and_list", "PASS"), ("not_measurable", "NOT MEASURABLE")])
def test_step4_m_with_an_undefined_baseline_value_follows_the_limits_file(tmp_path, choice, verdict):
    base = {fid: model_output(**({"players": 0, "player_false": 0} if v == "m1" else {})) for v, fid in FRAMES}
    outcome = judge(tmp_path, made_up_run(tmp_path, base=base), m_baseline_undefined=choice)
    assert outcome["verdict"] == verdict and any(s["match"] == "m1" for s in outcome["m_skipped"])


@pytest.mark.parametrize("challenger,failed", [
    (dict(players=5), "R1"), (dict(players=9, player_false=8), "R2"), (dict(players=9, referees=3), "F1"),
    (dict(players=9, referee_false=3), "F2")])
def test_step5_each_guard(tmp_path, challenger, failed):
    outcome = judge(tmp_path, made_up_run(tmp_path, challenger=everywhere(**challenger)))
    decided(outcome, "FAIL", 5, "regression")
    assert gate(outcome, failed)["status"] == "fail"


def test_step5_one_bad_match_fails_although_pooled_improves_and_beats_missing_timing(tmp_path):
    challenger = {fid: model_output(players=5 if v == "m3" else 10) for v, fid in FRAMES}
    run = made_up_run(tmp_path, challenger=challenger)
    run["timing"] = None
    outcome = judge(tmp_path, run)
    decided(outcome, "FAIL", 5, "regression")
    assert gate(outcome, "R1")["status"] == "pass" and gate(outcome, "M", "player_recall", "m3")["status"] == "fail"
    assert codes(outcome, 6)


@pytest.mark.parametrize("what", ["none", "not alone", "zero median", "too few runs"])
def test_step6_no_valid_timing(tmp_path, what):
    run = made_up_run(tmp_path)
    limits = limits_for(run)
    if what == "none":
        run["timing"] = None
    elif what == "not alone":
        run["timing"]["conditions"]["timed_alone"] = False
    elif what == "zero median":
        run["timing"]["baseline_median_seconds_per_frame"] = 0
    else:
        limits["speed"]["baseline_timing_runs"] = 2
    decided(judge(tmp_path, run, limits), "NOT MEASURABLE", 6, "no_valid_timing")


@pytest.mark.parametrize("spread,seconds,verdict", [
    (0.02, 1.10, "PASS"), (0.02, 1.1001, "FAIL"), (0.1, 1.3, "PASS"), (0.1, 1.301, "FAIL")])
def test_step6_speed_limit_from_the_limits_file(tmp_path, spread, seconds, verdict):
    run = made_up_run(tmp_path)
    limits = limits_for(run)
    limits["speed"]["baseline_spread_v"] = spread
    run["timing"]["challenger_median_seconds_per_frame"] = seconds
    outcome = judge(tmp_path, run, limits)
    assert outcome["verdict"] == verdict
    if verdict == "FAIL":
        decided(outcome, "FAIL", 6, "too_slow")


def test_result_record_and_leaderboard_row(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    run = made_up_run(tmp_path)
    call = {k: run[k] for k in dl.CALL_FIELDS if k in run}
    with dl.scoring_call(ledger, {**call, "input_hashes": {"limits": h("l")}}) as handle:
        outcome = judge(tmp_path, run)
        handle.verdict = outcome["verdict"]
    record = dv.build_result_record(
        run, outcome, call_seq=handle.seq, code_commit="abc123", input_hashes={"limits": h("l")},
        cumulative_open_scoring=dl.open_scoring_counts(dl.read_entries(ledger)), sealed_use=None)
    dl.append_result_record(ledger, record)
    stored = dl.read_entries(ledger)[-1]["data"]
    assert stored["raw_timings"] == run["timing"] and stored["cumulative_open_scoring"] == {"calls": 1, "challengers": 1}
    assert stored["limits"]["per_match"]["m1"]["player_recall"]["s_m"] is not None and "rows" not in stored
    row = dv.leaderboard_row(record)
    assert "\n" not in row and "made up \\| change" in row and "SYNTHETIC DRY RUN: PASS" in row
    assert row.replace("\\|", "").count("|") == len(dv.LEADERBOARD_COLUMNS) + 1
    assert len(dv.leaderboard_header().split("\n")) == 2 and h("chal")[:16] in row


def test_leaderboard_row_for_a_run_without_rows_or_limits(tmp_path):
    run = made_up_run(tmp_path)
    run["rows"] = {"baseline": [], "challenger": []}
    outcome = dv.evaluate_verdict(run, tmp_path / "absent.json", h("x"))
    record = dv.build_result_record(run, outcome, call_seq=1, code_commit="abc", input_hashes={"a": h("a")},
                                    cumulative_open_scoring={"calls": 1, "challengers": 1}, sealed_use=None)
    row = dv.leaderboard_row(record)
    assert "NOT MEASURABLE, step 2 invalid_run" in row and "n/a" in row


# ---------------------------------------------------------------- noise

@pytest.mark.parametrize("value,expected", [
    (3.0, 3.0), (3.0000000001, 3.0), (3.01, 3.5), (3 * (100 / 120), 2.5), (3 * (100 / 24), 12.5), (0.1 * 3 / 0.6, 0.5),
    (2.999, 3.0), (100 / 96, 1.5), (0.0, 0.0)])
def test_round_up_to_half(value, expected):
    assert dn.round_up_half(value) == expected


def test_noise_follows_the_three_formulas(tmp_path):
    rows, _ = scored(tmp_path, everywhere())          # identical frames: s = 0, so floors and truth boxes decide
    noise = dn.compute_noise(rows, primary="player_recall", **NOISE)
    first = noise["pooled"]["player_recall"]
    assert first["s"] == pytest.approx(0) and first["truth_box_pt"] == pytest.approx(100 / 120)
    assert (first["G"], first["H"]) == (3.0, 1.0)
    precision = noise["pooled"]["player_precision"]   # one truth box = one of the 96 baseline detections
    assert precision["truth_box_pt"] == pytest.approx(100 / 96) and precision["H"] == 1.5
    assert noise["per_match"]["m1"]["player_recall"]["H_m"] == 5.0
    assert noise["per_match"]["m1"]["referee_recall"]["H_m"] == 10.0
    assert "G" not in precision and noise["headroom"] is True and "not a limits file" in noise["status"]


def test_noise_is_seeded_order_independent_and_resamples_within_match(tmp_path):
    specs = {fid: model_output(players=6 + i % 4) for i, (_, fid) in enumerate(FRAMES)}
    rows, _ = scored(tmp_path, specs)
    one = dn.compute_noise(rows, primary="player_ap50", **NOISE)
    assert one == dn.compute_noise(rows[::-1], primary="player_ap50", **NOISE) and one["pooled"]["player_recall"]["s"] > 0
    # Matches that differ from each other but not inside: resampling within a match gives no spread at all.
    rows, _ = scored(tmp_path, {fid: model_output(players=5 + int(v[1])) for v, fid in FRAMES})
    noise = dn.compute_noise(rows, primary="player_ap50", **NOISE)
    assert noise["pooled"]["player_recall"]["s"] == pytest.approx(0)


def test_noise_settings_are_required_and_undefined_draws_follow_the_policy(tmp_path):
    for function in (dn.compute_noise, dn.paired_interval):
        assert all(p.default is inspect.Parameter.empty for p in inspect.signature(function).parameters.values())
    specs = everywhere()
    for fid in specs:
        if fid not in ("m1-f0",):
            specs[fid] = model_output(referees=0)     # referee precision exists in one frame only
    rows, _ = scored(tmp_path, specs)
    noise = dn.compute_noise(rows, primary="player_ap50", **NOISE)
    assert 0 < noise["pooled"]["referee_precision"]["valid_draws"] < NOISE["draws"]
    with pytest.raises(ValueError, match="undefined"):
        dn.compute_noise(rows, primary="player_ap50", **{**NOISE, "undefined_draws": "refuse"})


def test_paired_interval_uses_the_same_draws_and_leave_one_match_out(tmp_path):
    specs = {fid: model_output(players=3 + i % 7) for i, (_, fid) in enumerate(FRAMES)}
    better = {fid: model_output(players=spec["players"] + 1) for fid, spec in specs.items()}
    base, other = scored(tmp_path, specs)[0], scored(tmp_path, better)[0]
    interval = dn.paired_interval(base, other, "player_recall", draws=200, seed=1, level=0.95, undefined_draws="refuse")
    assert interval["low"] == pytest.approx(10) and interval["high"] == pytest.approx(10)   # unpaired would spread
    out = dn.leave_one_match_out(base, other)
    assert out["m1"]["player_recall"]["n_truth"] == 80 and out["m1"]["player_recall"]["delta"] == pytest.approx(10)
    with pytest.raises(ValueError, match="differ"):
        dn.paired_interval(base, other[:-1], "player_recall", draws=10, seed=1, level=0.95, undefined_draws="drop")
