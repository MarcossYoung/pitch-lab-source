"""Limits file, verdict steps 1-8, result record and leaderboard row (docs/DETECTOR_RUBRIC.md sections 2, 3, 5).

The rubric is a DRAFT: nothing here may pass, fail or promote a model on real data. Both the run and the limits file
must say data_kind "synthetic", otherwise nothing is evaluated (REFUSED, no verdict). That is a label check, not proof.

Every limit and every PROPOSED number comes from the limits file, whose path and sha256 are required arguments. The
verdict computes only deltas, the paired interval and the leave-one-match-out totals; it never recomputes a limit.
Only the open-split rule is here; the sealed confirmation rule is not built.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .detection_testset import _read, sha256_text
from .detector_noise import (EPS, MEASURES, ROUND_STEP, UNDEFINED_DRAW_POLICIES, by_match, check_paired, difference,
                             leave_one_match_out, measure, paired_interval, round_up_half)
from .detector_score import average_precision

LIMITS_SCHEMA = "detector-limits-v1"
RECORD_SCHEMA = "detector-result-record-v1"
ENABLED_DATA_KIND = "synthetic"   # do not widen while the rubric is a draft (section 7 not done)
CLASSES = ("player", "referee", "ball")
GUARDS = (("R1", "player_recall"), ("R2", "player_precision"), ("F1", "referee_recall"), ("F2", "referee_precision"))
PASS, FAIL, NOT_MEASURABLE, NO_HARM = "PASS", "FAIL", "NOT MEASURABLE", "NO HARM"
ACTIONS = {PASS: "keep as sealed candidate. This is not a promotion",
           NO_HARM: "does not replace e1 on accuracy; owner may retain it for a named reason such as speed",
           FAIL: "discard as a candidate; keep the record and hashes",
           NOT_MEASURABLE: "hold; fix the cause and rescore the same weights. Changed weights or settings = new challenger"}
# Allowed result of each precondition, besides "pass" and "not_run" (rubric section 1, column "type").
CHECK_TYPES = {"P1": ("disqualified", "invalid"), "P2": ("invalid",), "P3": ("disqualified",),
               "P4": ("disqualified", "invalid"), "P5": ("invalid",), "P6": ("disqualified",), "P7": ("disqualified",),
               "P8": ("disqualified",), "P9": ("disqualified",), "P10": ("invalid",), "P11": ("claim_blocked",),
               "P12": ("invalid",)}
SCORING_SETTINGS = ("match_iou", "fixed_conf", "ap_conf_floor", "max_det")
TIMING_CONDITIONS = ("timed_alone", "same_session", "runs_alternated", "load_and_warmup_excluded",
                     "same_frames_and_settings")
LIMITS_FIELDS = {
    "schema": None, "data_kind": None, "rubric_version": None, "grid_version": None, "owner_approval_reference": None,
    "primary_measure": None, "baseline": ("baseline_id", "weights_sha256", "record_sha256"),
    "noise": ("resample_unit", "draws", "seed", "std_ddof", "undefined_draws", "gain_floor_pt", "drop_floor_pt",
              "match_drop_floor_pt"),
    "paired_interval": ("level",), "minimum_n": ("pooled", "per_match"), "m_baseline_undefined": None,
    "speed": ("ratio_floor", "spread_multiplier", "baseline_spread_v", "spread_definition", "baseline_timing_runs",
              "min_timing_runs"),
    "scoring_settings": SCORING_SETTINGS,
    # The filter the baseline was measured under: another filter needs new limits (PROTOTYPE_RUBRIC 3.4 requirement 7).
    "filter": ("filter_version", "calibration_sha256", "config"), "pooled": None, "per_match": None}


class LimitsError(ValueError):
    pass


class RealVerdictRefused(ValueError):
    pass


# ---------------------------------------------------------------- limits file

def gated_measures(primary):
    return list(dict.fromkeys([primary, *(m for _, m in GUARDS)]))


def match_measures(primary):
    return list(dict.fromkeys(["player_recall", "player_precision", primary]))


def _number(value, name, minimum=0.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= minimum or value == float("inf"):
        raise LimitsError(f"{name} must be a number >= {minimum}")
    return value


def _exact_keys(value, keys, where):
    if not isinstance(value, dict) or set(value) != set(keys):
        found = set(value) if isinstance(value, dict) else set()
        raise LimitsError(f"{where}: missing {sorted(set(keys) - found)}, unknown {sorted(found - set(keys))}")


def _limit(block, sd_key, limit_key, floor, sd_factor, where):
    """A frozen limit may be null only together with its spread (baseline undefined). It is never filled in."""
    s, value = block[sd_key], block[limit_key]
    if s is None and value is None:
        return
    _number(s, f"{where}.{sd_key}")
    _number(value, f"{where}.{limit_key}")
    if abs(value / ROUND_STEP - round(value / ROUND_STEP)) > EPS:
        raise LimitsError(f"{where}.{limit_key} is not a multiple of {ROUND_STEP}")
    if value < round_up_half(max(sd_factor * s, floor)) - EPS:
        raise LimitsError(f"{where}.{limit_key} is below max({sd_factor} x {sd_key}, floor) rounded up")


def load_limits(path, expected_sha256):
    """Read and check a frozen limits file. A missing key is a refusal; nothing has a default."""
    if not expected_sha256:
        raise LimitsError("the expected sha256 of the limits file is required")
    try:
        digest = sha256_text(path)
        if digest != expected_sha256:
            raise LimitsError(f"limits file hash {digest[:16]} does not match the expected {expected_sha256[:16]}")
        limits = _read(path)
    except OSError as exc:
        raise LimitsError(f"limits file cannot be read: {exc}") from exc
    except ValueError as exc:
        raise exc if isinstance(exc, LimitsError) else LimitsError(f"limits file is not JSON: {exc}") from exc
    _exact_keys(limits, LIMITS_FIELDS, "limits")
    for key, nested in LIMITS_FIELDS.items():
        if nested is not None:
            _exact_keys(limits[key], nested, f"limits.{key}")
    if limits["schema"] != LIMITS_SCHEMA:
        raise LimitsError(f"limits schema must be {LIMITS_SCHEMA}")
    if not str(limits["owner_approval_reference"] or "").strip():
        raise LimitsError("limits have no owner approval reference")
    primary = limits["primary_measure"]
    if primary not in MEASURES:
        raise LimitsError(f"primary_measure must be one of {MEASURES} (referee AP50 is not computed)")
    noise = limits["noise"]
    if noise["resample_unit"] != "frame_within_match" or noise["undefined_draws"] not in UNDEFINED_DRAW_POLICIES:
        raise LimitsError("unknown noise.resample_unit or noise.undefined_draws")
    _number(noise["draws"], "noise.draws", 2)
    for key in ("gain_floor_pt", "drop_floor_pt", "match_drop_floor_pt"):
        _number(noise[key], f"noise.{key}")
    if not 0 < _number(limits["paired_interval"]["level"], "paired_interval.level") < 1:
        raise LimitsError("paired_interval.level must be below 1")
    for key in ("pooled", "per_match"):
        _number(limits["minimum_n"][key], f"minimum_n.{key}", 1)
    if limits["m_baseline_undefined"] not in ("skip_and_list", "not_measurable"):
        raise LimitsError("m_baseline_undefined must be skip_and_list or not_measurable")
    speed = limits["speed"]
    for key in ("ratio_floor", "spread_multiplier", "baseline_spread_v"):
        _number(speed[key], f"speed.{key}")
    for key in ("baseline_timing_runs", "min_timing_runs"):
        _number(speed[key], f"speed.{key}", 1)
    _exact_keys(limits["pooled"], gated_measures(primary), "limits.pooled")
    for name, block in limits["pooled"].items():
        _exact_keys(block, ("s", "H", "G") if name == primary else ("s", "H"), f"limits.pooled.{name}")
        _limit(block, "s", "H", noise["drop_floor_pt"], 1, name)
        if name == primary:
            _limit(block, "s", "G", noise["gain_floor_pt"], 2, name)
    if not isinstance(limits["per_match"], dict) or not limits["per_match"]:
        raise LimitsError("limits.per_match must name every match")
    for video, blocks in limits["per_match"].items():
        _exact_keys(blocks, match_measures(primary), f"limits.per_match.{video}")
        for name, block in blocks.items():
            _exact_keys(block, ("s_m", "H_m"), f"limits.per_match.{video}.{name}")
            _limit(block, "s_m", "H_m", noise["match_drop_floor_pt"], 2, f"{video} {name}")
    return limits


# ---------------------------------------------------------------- evidence

def _model_table(rows):
    """Truth, detections, hits, false alarms, misses and metrics. Zeros are written; unknown stays None."""
    classes = {}
    for cls in CLASSES:
        counts = {k: sum(r["classes"][cls][k] for r in rows)
                  for k in ("n_truth", "tp", "fp", "fn", "on_substitute", "in_ignore_region")}
        counts["detections"] = sum(r["detections_at_fixed_conf"][cls] for r in rows)
        for kind in ("recall", "precision"):
            if cls == "ball":
                den = counts["n_truth"] if kind == "recall" else counts["tp"] + counts["fp"]
                counts[kind] = 100.0 * counts["tp"] / den if den else None
            else:
                counts[kind] = measure(rows, f"{cls}_{kind}")["value"]
        classes[cls] = counts
    classes["player"]["ap50"] = measure(rows, "player_ap50")["value"]
    ap = average_precision([s for r in rows for s in r["ap"]["ball"]["scored"]],
                           sum(r["ap"]["ball"]["n_truth"] for r in rows))
    classes["ball"]["ap50"] = None if ap is None else 100.0 * ap
    return {"n_frames": len(rows), "n_substitute": sum(r["n_substitute"] for r in rows), "classes": classes}


def _rows_problem(rows):
    """P10: every class must be present for every frame; a missing value is not zero."""
    for model in ("baseline", "challenger"):
        for row in rows[model]:
            missing = [f"{part}.{c}" for part, names in
                       (("classes", CLASSES), ("detections_at_fixed_conf", CLASSES), ("ap", ("player", "ball")))
                       for c in names if c not in row.get(part, {})]
            if missing:
                return f"{model} frame {row.get('id')}: missing {missing}"
    return None


def _filter_problems(evidence, rows, fixed_conf):
    """'On-pitch filter not applied identically to truth and detections' (step 2) and rubric section 7.3.
    Any excluded uncalibrated frame makes the run invalid (DETECTOR_RUBRIC 7.3), whatever the filter's own
    uncalibrated_frames policy was: an OPEN OWNER QUESTION against PROTOTYPE_RUBRIC 3.4 requirement 6.
    rows is None when they could not be used; then only the two reports are compared."""
    if not isinstance(evidence, dict) or not all(isinstance(evidence.get(m), dict) for m in ("baseline", "challenger")):
        return ["no on-pitch filter report for both models"]
    problems = []
    if evidence.get("frozen") is not True:
        problems.append("the filter (calibration, band, edge rule) is not declared frozen")
    if evidence.get("calibration_c2_c3_reported") is not True:
        problems.append("calibration grades C2/C3 are not reported for the filter's calibrations")
    base, other = evidence["baseline"], evidence["challenger"]
    try:
        for key in ("filter_version", "calibration_sha256", "config", "frame_ids", "filtered_truth_sha256"):
            if base[key] != other[key]:
                problems.append(f"filter {key} differs between baseline and challenger")
        if base["config"]["count_conf"] != fixed_conf:
            problems.append("filter counts were made at another confidence than the scoring one")
        for model, report in (("baseline", base), ("challenger", other)):
            if report["uncalibrated_excluded"]:
                problems.append(f"{model}: frames without a usable calibration: "
                                f"{[f['id'] for f in report['uncalibrated_excluded']]}")
            if rows is None:
                continue
            if sorted(r["id"] for r in rows[model]) != sorted(report["frame_ids"]):
                problems.append(f"{model}: scored frames are not the filtered frames")
            counts = report["counts"]["pooled"]
            for cls in CLASSES:
                if sum(r["classes"][cls]["n_truth"] for r in rows[model]) != counts["truth"][cls]["kept"]:
                    problems.append(f"{model}: {cls} truth count differs from the filtered truth")
                if (sum(r["detections_at_fixed_conf"][cls] for r in rows[model])
                        != counts["detections_at_count_conf"][cls]["kept"]):
                    problems.append(f"{model}: {cls} detection count differs from the filtered detections")
            if sum(r["n_substitute"] for r in rows[model]) != counts["truth"]["substitute"]["kept"]:
                problems.append(f"{model}: substitute count differs from the filtered truth")
    except (KeyError, TypeError) as exc:
        problems.append(f"the filter report is incomplete: {exc!r}")
    return problems


def _speed(timing, limits):
    out = {"ratio": None, "max_ratio": None, "valid": False, "problems": []}
    speed = limits["speed"]
    out["max_ratio"] = max(speed["ratio_floor"], 1 + speed["spread_multiplier"] * speed["baseline_spread_v"])
    if speed["baseline_timing_runs"] < speed["min_timing_runs"]:
        out["problems"].append("too few repeat baseline runs behind the spread v")
    if not isinstance(timing, dict):
        out["problems"].append("no timing")
        return out
    out["problems"] += [f"timing condition not confirmed: {c}" for c in TIMING_CONDITIONS
                        if timing.get("conditions", {}).get(c) is not True]
    medians = [timing.get(f"{m}_median_seconds_per_frame") for m in ("baseline", "challenger")]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < float("inf") for v in medians):
        out["problems"].append("median seconds per frame missing or not positive")
    if not out["problems"]:
        out.update(valid=True, ratio=medians[1] / medians[0])
    return out


def _resolve_checks(given, automatic):
    unknown = sorted(set(given) - set(CHECK_TYPES))
    if unknown:
        raise ValueError(f"unknown checks {unknown}")
    out = {}
    for name, allowed in CHECK_TYPES.items():
        entry = given.get(name) or {"status": "not_run", "evidence": "no result given"}
        status, evidence = entry.get("status"), entry.get("evidence")
        if status not in ("pass", "not_run", *allowed):
            raise ValueError(f"{name}: status {status!r} is not allowed; use pass, not_run or one of {allowed}")
        if status == "pass" and not evidence:
            status, evidence = "not_run", "a pass without evidence does not count"
        out[name] = {"status": status, "evidence": evidence}
    for name, problem in automatic.items():
        worst = out[name]["status"]
        out[name] = {"status": worst if worst == "disqualified" else "invalid",
                     "evidence": [out[name]["evidence"], problem]}
    return out


# ---------------------------------------------------------------- gates and verdict

def _gate(gate, name, base, other, limit, status, video=None):
    return {"gate": gate, "measure": name, "match": video, "baseline": base, "challenger": other,
            "delta": difference(other, base), "limit": limit, "status": status}


def _no_harm(base, other, allowed_drop):
    """delta >= -H on unrounded values; an undefined challenger value where the baseline's is defined fails."""
    return "pass" if other is not None and other - base >= -allowed_drop - EPS else "fail"


def _judge(rows, limits, interval, judge, add):
    """Gates A, N, R1, R2, F1, F2 and M; adds the step 4 and 5 reasons when judge is true."""
    primary, minimum = limits["primary_measure"], limits["minimum_n"]
    gates = []
    for gate, name in (("A", primary), ("N", primary), *GUARDS):
        base, other = (measure(rows[m], name) for m in ("baseline", "challenger"))
        limit = limits["pooled"][name]["G" if gate == "A" else "H"]
        why = (f"truth n {base['n_truth']} is below the pooled minimum {minimum['pooled']}"
               if base["n_truth"] < minimum["pooled"] else
               "the baseline value is undefined" if base["value"] is None else None)
        if not judge:
            status = "report"
        elif why:
            status = "not_measurable"
            add(4, "not_measurable", f"{gate} {name}: {why}")
        else:
            if limit is None:
                raise LimitsError(f"{gate} {name}: measurable, but the limits file has no limit")
            if gate == "A":
                gain = (other["value"] is not None and other["value"] - base["value"] >= limit - EPS
                        and interval is not None and interval["low"] is not None and interval["low"] > EPS)
                status = "pass" if gain else "fail"
            else:
                status = _no_harm(base["value"], other["value"], limit)
                if status == "fail":
                    add(5, "regression", f"{gate} {name}: {other['value']} against {base['value']}, allowed drop {limit}")
        gates.append(_gate(gate, name, base["value"], other["value"], limit if gate == "A" else
                           None if limit is None else -limit, status))
    groups = {m: by_match(rows[m]) for m in ("baseline", "challenger")}
    skipped, judged = [], 0
    for video in groups["baseline"]:
        for name in match_measures(primary):
            base, other = (measure(groups[m][video], name) for m in ("baseline", "challenger"))
            limit = limits["per_match"][video][name]["H_m"]
            low_n = base["n_truth"] < minimum["per_match"]
            if not judge:
                status = "report"
            elif low_n or base["value"] is None:
                status = "not_measurable"
                why = (f"truth n {base['n_truth']} is below the per-match minimum {minimum['per_match']}" if low_n
                       else "the baseline value is undefined")
                skipped.append({"match": video, "measure": name, "reason": why})
                if not low_n and limits["m_baseline_undefined"] == "not_measurable":
                    add(4, "not_measurable", f"M {video} {name}: {why}")
            else:
                if limit is None:
                    raise LimitsError(f"M {video} {name}: measurable, but the limits file has no limit")
                judged += 1
                status = _no_harm(base["value"], other["value"], limit)
                if status == "fail":
                    add(5, "regression", f"M {video} {name}: {other['value']} against {base['value']}, allowed drop {limit}")
            gates.append(_gate("M", name, base["value"], other["value"], None if limit is None else -limit, status, video))
    if judge and not judged:
        add(4, "not_measurable", "M: every match/measure was skipped")
    return gates, skipped


def evaluate_verdict(run, limits_path, limits_sha256):
    """Verdict steps 1-8 for one open-split scoring call. The first step with a reason decides; all are recorded."""
    if run.get("data_kind") != ENABLED_DATA_KIND:
        raise RealVerdictRefused("the detector rubric is a DRAFT: only synthetic dry runs may be evaluated")
    if run.get("split") != "open":
        raise ValueError("only the open-split rule is built; the sealed confirmation rule is not")
    if not isinstance(run.get("preliminary"), bool):
        raise ValueError("preliminary must be true or false")
    for key in ("missing_detection_files", "scorer_errors"):
        if not isinstance(run.get(key), list):
            raise ValueError(f"{key} must be given as a list (empty means none)")
    reasons, automatic, errors = [], {}, list(run["scorer_errors"])

    def add(step, code, detail):
        reasons.append({"step": step, "code": code, "detail": detail})

    limits = None
    try:
        limits = load_limits(limits_path, limits_sha256)
    except LimitsError as exc:
        automatic["P12"] = str(exc)
    if limits is not None:
        if limits["data_kind"] != ENABLED_DATA_KIND:
            raise RealVerdictRefused("the detector rubric is a DRAFT: this limits file is not marked synthetic")
        expected = {"baseline_id": run.get("baseline_id"), "weights_sha256": run.get("baseline_weights_sha256"),
                    "record_sha256": run.get("baseline_record_sha256")}
        if limits["baseline"] != expected:
            automatic["P12"] = "the baseline id, weights or record hash differ from the limits file"
        used = (run.get("filter") or {}).get("baseline") or {}
        if {k: used.get(k) for k in limits["filter"]} != limits["filter"]:
            errors.append("on-pitch filter version, calibration or settings differ from those in the limits file")
        settings = run.get("scoring_settings")
        if settings != limits["scoring_settings"]:
            automatic["P5"] = f"scoring settings {settings} differ from the limits file {limits['scoring_settings']}"

    rows = run.get("rows") or {}
    have_rows = all(rows.get(m) for m in ("baseline", "challenger"))
    if not have_rows and not run["missing_detection_files"]:
        errors.append("no frame rows for both models")
    if have_rows:
        try:
            problem = _rows_problem(rows)
            if problem:
                automatic["P10"] = problem
                have_rows = False
            else:
                check_paired(rows["baseline"], rows["challenger"])
                if limits is not None and set(by_match(rows["baseline"])) != set(limits["per_match"]):
                    raise ValueError("the matches in the rows differ from the matches in the limits file")
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            have_rows = False

    checks = _resolve_checks(run.get("checks") or {}, automatic)
    claim_blocked = checks["P11"]["status"] != "pass"
    for name, check in checks.items():
        if check["status"] == "disqualified":
            add(1, "disqualified", f"{name}: {check['evidence']}")
        elif name != "P11" and check["status"] in ("invalid", "not_run"):
            add(2, "invalid_run", f"{name} {check['status']}: {check['evidence']}")
    if run["preliminary"]:
        add(2, "invalid_run", "preliminary run")
    for problem in _filter_problems(run.get("filter"), rows if have_rows else None,
                                    (run.get("scoring_settings") or {}).get("fixed_conf")):
        add(2, "invalid_run", f"on-pitch filter: {problem}")
    for name in run["missing_detection_files"]:
        add(2, "invalid_run", f"missing detection file: {name}")

    tables, zeros, deltas, interval, lomo, gates, skipped = None, [], None, None, None, [], []
    speed, headroom = None, None
    if have_rows:
        try:
            groups = {m: by_match(rows[m]) for m in ("baseline", "challenger")}
            tables = {m: {"pooled": _model_table(rows[m]),
                          "by_match": {v: _model_table(r) for v, r in groups[m].items()}} for m in groups}
            for video, table in tables["challenger"]["by_match"].items():
                for cls, counts in table["classes"].items():
                    if counts["detections"] == 0:
                        zeros.append({"match": video, "class": cls, "n_truth": counts["n_truth"],
                                      "gating": cls != "ball" and counts["n_truth"] > 0})
            for zero in zeros:
                if zero["gating"]:
                    add(3, "zero_detections", f"{zero['class']} in {zero['match']} (n truth {zero['n_truth']})")
            deltas = {name: difference(measure(rows["challenger"], name)["value"],
                                       measure(rows["baseline"], name)["value"]) for name in MEASURES}
            lomo = leave_one_match_out(rows["baseline"], rows["challenger"])
            if limits is not None:
                noise, primary = limits["noise"], limits["primary_measure"]
                if measure(rows["baseline"], primary)["value"] is not None:
                    interval = paired_interval(rows["baseline"], rows["challenger"], primary, draws=noise["draws"],
                                               seed=noise["seed"], level=limits["paired_interval"]["level"],
                                               undefined_draws=noise["undefined_draws"])
        except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    for error in errors:
        add(2, "invalid_run", f"scorer or input error: {error}")

    if limits is not None:
        speed = _speed(run.get("timing"), limits)
    if have_rows and limits is not None:
        # A preliminary or invalid run may show deltas, but no gate passes or fails.
        judge = not any(r["step"] == 2 for r in reasons)
        try:
            gates, skipped = _judge(rows, limits, interval, judge, add)
        except LimitsError as exc:
            reasons[:] = [r for r in reasons if r["step"] not in (4, 5)]
            add(2, "invalid_run", f"scorer error: {exc}")
            judge = False
            gates, skipped = _judge(rows, limits, interval, judge, add)
        value = measure(rows["baseline"], limits["primary_measure"])["value"]
        gain = limits["pooled"][limits["primary_measure"]]["G"]
        headroom = None if value is None or gain is None else value + gain <= 100.0 + EPS
        status = "report"
        if judge:
            if not speed["valid"]:
                status = "not_measurable"
                add(6, "no_valid_timing", "; ".join(speed["problems"]))
            elif speed["ratio"] <= speed["max_ratio"] + EPS:
                status = "pass"
            else:
                status = "fail"
                add(6, "too_slow", f"speed ratio {speed['ratio']} is over {speed['max_ratio']}")
        gates.append(_gate("S", "seconds_per_frame_ratio", None, None, speed["max_ratio"], status))
        gates[-1]["ratio"] = speed["ratio"]

    if reasons:
        first = min(reasons, key=lambda r: r["step"])
        verdict = FAIL if first["code"] in ("disqualified", "zero_detections", "regression", "too_slow") else NOT_MEASURABLE
        step, code = first["step"], first["code"]
    else:
        if not gates:
            raise AssertionError("no reason and no gates")  # never fall through to a verdict without judging
        if next(g for g in gates if g["gate"] == "A")["status"] == "pass" and headroom:
            verdict, step, code = PASS, 7, "pass"
            add(7, code, "the gain gate passes and there is headroom")
        else:
            verdict, step, code = NO_HARM, 8, "no_harm"
            add(8, code, "no earlier rule matched" + ("" if headroom else "; PASS impossible: baseline + G is over 100"))
    return {
        "data_kind": run["data_kind"], "verdict": verdict, "decision_step": step, "decision_reason": code,
        "reasons": sorted(reasons, key=lambda r: r["step"]), "action": ACTIONS[verdict],
        "preliminary": run["preliminary"], "split": run["split"], "claim_working_blocked": claim_blocked,
        "checks": checks, "models": tables, "zero_detections": zeros, "deltas_pt": deltas,
        "paired_interval": interval, "leave_one_match_out": lomo, "gates": gates, "m_skipped": skipped,
        "headroom": headroom, "speed": speed, "filter": run.get("filter"),
        "limits_sha256_expected": limits_sha256, "limits": limits}


# ---------------------------------------------------------------- result record and leaderboard row

def build_result_record(run, outcome, *, call_seq, code_commit, input_hashes, cumulative_open_scoring, sealed_use):
    """The full record of one scoring call. Append it with detector_ledger.append_result_record."""
    if not str(code_commit or "").strip() or not input_hashes:
        raise ValueError("code commit and input hashes are required")
    if set(cumulative_open_scoring) != {"calls", "challengers"}:
        raise ValueError("cumulative_open_scoring needs calls and challengers")
    ids = {k: run[k] for k in ("loop_id", "round", "attempt", "challenger_id", "baseline_id",
                               "challenger_weights_sha256", "baseline_weights_sha256", "change")}
    return {"schema": RECORD_SCHEMA, "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "call_seq": call_seq, **ids, "code_commit": code_commit, "input_hashes": dict(input_hashes),
            **outcome, "raw_timings": run.get("timing"), "cumulative_open_scoring": dict(cumulative_open_scoring),
            "sealed_use": sealed_use}


LEADERBOARD_COLUMNS = ("date", "loop/round/attempt", "challenger vs baseline", "change", "split", "preliminary",
                       "weights sha256", "primary e1 -> challenger (delta)", "player R/P e1 -> challenger",
                       "referee R/P e1 -> challenger", "ball AP50 e1 -> challenger (n)",
                       "worst per-match delta (judged)", "s/frame (ratio)", "zero detections", "verdict, reason",
                       "action")


def _pt(value):
    return "n/a" if value is None else f"{value:.1f}"


def _signed(value):
    return "n/a" if value is None else f"{value:+.2f}"


def leaderboard_header():
    return "| " + " | ".join(LEADERBOARD_COLUMNS) + " |\n|" + "---|" * len(LEADERBOARD_COLUMNS)


def leaderboard_row(record):
    """One markdown table row as text. Writing it anywhere is the caller's job."""
    models, limits = record["models"], record["limits"]
    primary = limits["primary_measure"] if limits else None

    def pooled(model, cls, key):
        return None if models is None else models[model]["pooled"]["classes"][cls][key]

    def pair(cls):
        return " -> ".join(f"{_pt(pooled(m, cls, 'recall'))}/{_pt(pooled(m, cls, 'precision'))}"
                           for m in ("baseline", "challenger"))

    gate = next((g for g in record["gates"] if g["gate"] == "A"), None)
    first = "n/a" if gate is None else (f"{primary} {_pt(gate['baseline'])} -> {_pt(gate['challenger'])} "
                                        f"({_signed(gate['delta'])})")
    judged = [g for g in record["gates"]
              if g["gate"] == "M" and g["status"] in ("pass", "fail") and g["delta"] is not None]
    worst = min(judged, key=lambda g: g["delta"], default=None)
    worst_text = "n/a" if worst is None else f"{_signed(worst['delta'])} {worst['measure']} in {worst['match']}"
    undefined = [g for g in record["gates"] if g["gate"] == "M" and g["status"] == "fail" and g["delta"] is None]
    if undefined:
        worst_text = "undefined: " + ", ".join(f"{g['measure']} in {g['match']}" for g in undefined)
    timing, speed = record["raw_timings"] or {}, record["speed"] or {}
    seconds = " -> ".join(str(timing.get(f"{m}_median_seconds_per_frame", "n/a")) for m in ("baseline", "challenger"))
    ratio = "n/a" if speed.get("ratio") is None else f"{speed['ratio']:.2f}"
    zeros = "n/a" if models is None else (", ".join(
        f"{z['class']} in {z['match']} (n {z['n_truth']})" for z in record["zero_detections"]) or "none")
    ball_n = "n/a" if models is None else pooled("baseline", "ball", "n_truth")
    cells = [record["time_utc"][:10], f"{record['loop_id']}/{record['round']}/{record['attempt']}",
             f"{record['challenger_id']} vs {record['baseline_id']}", record["change"], record["split"],
             "yes" if record["preliminary"] else "no", record["challenger_weights_sha256"][:16], first,
             pair("player"), pair("referee"),
             f"{_pt(pooled('baseline', 'ball', 'ap50'))} -> {_pt(pooled('challenger', 'ball', 'ap50'))} (n {ball_n})",
             worst_text, f"{seconds} ({ratio})", zeros,
             ("SYNTHETIC DRY RUN: " if record["data_kind"] == "synthetic" else "")
             + f"{record['verdict']}, step {record['decision_step']} {record['decision_reason']}", record["action"]]
    return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"
