"""Measures, frame bootstrap and rounding for the detector rubric (docs/DETECTOR_RUBRIC.md section 2, DRAFT).

Input is the per-frame rows of detector_score.evaluate_frame (not report.json: AP needs the per-box lists). All values
are in percentage points (0-100). "Match" is the row's `video`. Frames are resampled WITHIN each match.

compute_noise returns PROPOSED numbers from the baseline only. It writes nothing and makes no limits file: the verdict
reads limits only from a frozen, hash-checked limits file.
"""
from __future__ import annotations

import math
import random
import statistics

from .detector_score import _rates, _total, average_precision

MEASURES = ("player_ap50", "player_recall", "player_precision", "referee_recall", "referee_precision")
UNDEFINED_DRAW_POLICIES = ("drop", "refuse")
GAIN_SD, GAIN_BOXES = 2, 3          # G   = max(2s, floor, 3 truth boxes)
DROP_SD, DROP_BOXES = 1, 1          # H   = max(s, floor, 1 truth box)
MATCH_SD, MATCH_BOXES = 2, 2        # H_m = max(2s_m, floor, 2 truth boxes)
ROUND_STEP = 0.5
EPS = 1e-9                          # float noise only: it must not break "equality passes"


def round_up_half(value):
    """Round up to a multiple of 0.5; float noise above a multiple does not push it to the next one."""
    return math.ceil(value / ROUND_STEP - EPS) * ROUND_STEP


def measure(rows, name):
    """{value (pt or None), n_truth, denominator (the 'truth box' base)} for pooled counts over these rows."""
    cls, kind = name.split("_")
    if name not in MEASURES:
        raise ValueError(f"unknown measure {name}")
    if kind == "ap50":
        n_truth = sum(r["ap"][cls]["n_truth"] for r in rows)
        value = average_precision([s for r in rows for s in r["ap"][cls]["scored"]], n_truth)
        denominator = n_truth
    else:
        counts = _rates(_total([r["classes"][cls] for r in rows])) if rows else None
        n_truth = counts["n_truth"] if counts else 0
        value = counts[kind] if counts else None
        denominator = n_truth if kind == "recall" else (counts["tp"] + counts["fp"] if counts else 0)
    return {"value": None if value is None else 100.0 * value, "n_truth": n_truth, "denominator": denominator}


def by_match(rows):
    """{video: rows sorted by frame id}, so the result does not depend on input order."""
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("a frame appears twice in the rows")
    if not rows:
        raise ValueError("no frame rows")
    return {v: sorted((r for r in rows if r["video"] == v), key=lambda r: r["id"])
            for v in sorted({r["video"] for r in rows})}


def check_paired(baseline_rows, challenger_rows):
    """Both models must cover the same frames with the same (filtered) truth."""
    base, other = ({r["id"]: r for r in rows} for rows in (baseline_rows, challenger_rows))
    if set(base) != set(other):
        raise ValueError(f"baseline and challenger frames differ: {sorted(set(base) ^ set(other))[:10]}")
    for fid, row in base.items():
        mate = other[fid]
        if row["video"] != mate["video"] or row["n_substitute"] != mate["n_substitute"]:
            raise ValueError(f"{fid}: match or substitute truth differs between the models")
        if {c: v["n_truth"] for c, v in row["classes"].items()} != {c: v["n_truth"] for c, v in mate["classes"].items()}:
            raise ValueError(f"{fid}: truth counts differ between the models")


def _draw_indices(sizes, draws, seed):
    if draws < 2:
        raise ValueError("at least two draws are needed")
    rng = random.Random(seed)
    for _ in range(draws):
        yield {v: [rng.randrange(n) for _ in range(n)] for v, n in sizes.items()}


def _check_policy(undefined_draws):
    if undefined_draws not in UNDEFINED_DRAW_POLICIES:
        raise ValueError(f"undefined_draws must be one of {UNDEFINED_DRAW_POLICIES}")


def _valid(values, undefined_draws, what):
    kept = [v for v in values if v is not None]
    if len(kept) != len(values) and undefined_draws == "refuse":
        raise ValueError(f"{what}: {len(values) - len(kept)} bootstrap draws are undefined")
    return kept


def compute_noise(baseline_rows, *, primary, draws, seed, std_ddof, undefined_draws, gain_floor_pt, drop_floor_pt,
                  match_drop_floor_pt):
    """s, s_m, G, H and H_m from the BASELINE rows. Every setting is required; there are no defaults."""
    _check_policy(undefined_draws)
    if primary not in MEASURES:
        raise ValueError(f"primary measure must be one of {MEASURES}")
    if std_ddof not in (0, 1):
        raise ValueError("std_ddof must be 0 or 1")
    groups = by_match(baseline_rows)
    pooled_draws = {m: [] for m in MEASURES}
    match_draws = {v: {m: [] for m in MEASURES} for v in groups}
    for picks in _draw_indices({v: len(r) for v, r in groups.items()}, draws, seed):
        sample = {v: [groups[v][i] for i in picks[v]] for v in groups}
        everything = [row for v in groups for row in sample[v]]
        for name in MEASURES:
            pooled_draws[name].append(measure(everything, name)["value"])
            for video in groups:
                match_draws[video][name].append(measure(sample[video], name)["value"])

    def entry(rows, values, name, what):
        point = measure(rows, name)
        kept = _valid(values, undefined_draws, what) if point["value"] is not None else []
        spread = None
        if len(kept) > 1:
            mean = math.fsum(kept) / len(kept)
            spread = math.sqrt(math.fsum((v - mean) ** 2 for v in kept) / (len(kept) - std_ddof))
        box = 100.0 / point["denominator"] if point["denominator"] else None
        return {"e1": point["value"], "n_truth": point["n_truth"], "truth_box_pt": box, "valid_draws": len(kept)}, spread, box

    def limit(spread, box, sd, floor, boxes):
        return None if spread is None or box is None else round_up_half(max(sd * spread, floor, boxes * box))

    every = [row for rows in groups.values() for row in rows]
    pooled, per_match = {}, {v: {} for v in groups}
    for name in MEASURES:
        out, s, box = entry(every, pooled_draws[name], name, name)
        pooled[name] = {**out, "s": s, "H": limit(s, box, DROP_SD, drop_floor_pt, DROP_BOXES)}
        if name == primary:
            pooled[name]["G"] = limit(s, box, GAIN_SD, gain_floor_pt, GAIN_BOXES)
        for video, rows in groups.items():
            out, s_m, box = entry(rows, match_draws[video][name], name, f"{video} {name}")
            per_match[video][name] = {**out, "s_m": s_m,
                                      "H_m": limit(s_m, box, MATCH_SD, match_drop_floor_pt, MATCH_BOXES)}
    first = pooled[primary]
    headroom = None if first["e1"] is None or first["G"] is None else first["e1"] + first["G"] <= 100.0 + EPS
    return {"status": "PROPOSED numbers from the baseline only; not a limits file", "primary_measure": primary,
            "settings": {"resample_unit": "frame_within_match", "draws": draws, "seed": seed, "std_ddof": std_ddof,
                         "undefined_draws": undefined_draws, "gain_floor_pt": gain_floor_pt,
                         "drop_floor_pt": drop_floor_pt, "match_drop_floor_pt": match_drop_floor_pt},
            "pooled": pooled, "per_match": per_match, "headroom": headroom}


def _percentile(ordered, q):
    at = q * (len(ordered) - 1)
    low = int(at)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (at - low)


def paired_interval(baseline_rows, challenger_rows, name, *, draws, seed, level, undefined_draws):
    """Percentile interval of challenger minus baseline (pooled), the SAME frame draws for both."""
    _check_policy(undefined_draws)
    if not 0 < level < 1:
        raise ValueError("the interval level must be between 0 and 1")
    check_paired(baseline_rows, challenger_rows)
    base, other = by_match(baseline_rows), by_match(challenger_rows)
    deltas = []
    for picks in _draw_indices({v: len(r) for v, r in base.items()}, draws, seed):
        a, b = (measure([g[v][i] for v in g for i in picks[v]], name)["value"] for g in (base, other))
        deltas.append(None if a is None or b is None else b - a)
    kept = sorted(_valid(deltas, undefined_draws, f"paired {name}"))
    tail = (1 - level) / 2
    return {"measure": name, "level": level, "valid_draws": len(kept), "draws": draws,
            "low": _percentile(kept, tail) if kept else None, "high": _percentile(kept, 1 - tail) if kept else None,
            "mean": statistics.fmean(kept) if kept else None}


def difference(challenger, baseline):
    return None if challenger is None or baseline is None else challenger - baseline


def leave_one_match_out(baseline_rows, challenger_rows, names=MEASURES):
    check_paired(baseline_rows, challenger_rows)
    out = {}
    for left_out in by_match(baseline_rows):
        kept = [[r for r in rows if r["video"] != left_out] for rows in (baseline_rows, challenger_rows)]
        block = {}
        for name in names:
            a, b = (measure(rows, name) for rows in kept)
            block[name] = {"baseline": a["value"], "challenger": b["value"], "n_truth": a["n_truth"],
                           "delta": difference(b["value"], a["value"])}
        out[left_out] = block
    return out
