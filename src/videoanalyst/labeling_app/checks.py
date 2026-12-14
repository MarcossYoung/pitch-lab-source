"""Click-consistency check. A homography is fitted ONLY to measure how well the clicks agree with each other.
It never moves a click, is never stored under `homography`, and is not computed at all while a blind frame is unsubmitted.
"""
from __future__ import annotations

import math

from ..calibration import apply_homography, compute_homographies

MIN_POINTS = 4
CAVEAT = ("A low error does not prove the clicks are right: a wrong point name, or few spare points, can hide it.")


def _collinear(a, b, c):
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-9


def fit_possible(pitch):
    """At least 2 distinct x lines and 2 distinct y lines, and no three collinear among exactly four points."""
    if len({p[0] for p in pitch}) < 2 or len({p[1] for p in pitch}) < 2:
        return False
    if len(pitch) == 4:
        from itertools import combinations
        return not any(_collinear(*trio) for trio in combinations(pitch, 3))
    return True


def _fit(pixels, pitch):
    """pixel_to_pitch matrix, or None when the fit is degenerate."""
    if not fit_possible(pitch):
        return None
    try:
        matrix = compute_homographies(pixels, pitch)[0]
    except (ValueError, RuntimeError, ArithmeticError):
        return None
    flat = [v for row in matrix for v in row]
    return matrix if all(math.isfinite(v) for v in flat) else None


def _distance(matrix, pixel, target):
    x, y = apply_homography([pixel], matrix)[0]
    d = math.hypot(float(x) - target[0], float(y) - target[1])
    return d if math.isfinite(d) else None


def counting_points(points, catalog):
    """Points whose pitch position is known. Dead-ball corners with no measured depth do not count (never guessed)."""
    return [p for p in points if (catalog.get(p["name"]) or {}).get("pitch") is not None]


def point_check(points, catalog, reveal=True):
    """points: [{name, pixel: {x, y}}]. `reveal=False` (blind, unsubmitted) never computes or returns an error.

    Points with an unknown position are left out of the count, the fit and the per-point errors; `n` is the number
    that count, `n_unknown_position` the number left out.
    """
    total = len(points)
    points = counting_points(points, catalog)
    unknown = total - len(points)
    result = _check(points, catalog, reveal, len(points))
    result["n_unknown_position"] = unknown
    if unknown:
        n, s = len(points), "s" if unknown != 1 else ""
        result["summary"] += (f" {n} point{'s' if n != 1 else ''} count towards the check. {unknown} point{s} with an "
                              f"unknown position (in-goal depth not measured) {'are' if unknown != 1 else 'is'} saved "
                              "but left out of the check.")
    return result


def _check(points, catalog, reveal, n):
    if n < MIN_POINTS:
        return {"status": "too_few_points", "n": n, "message": f"At least {MIN_POINTS} points are needed.",
                "summary": f"{n} of {MIN_POINTS} points placed. {MIN_POINTS} points is the minimum to submit."}
    pixels = [(p["pixel"]["x"], p["pixel"]["y"]) for p in points]
    pitch = [(catalog[p["name"]]["pitch"]["x"], catalog[p["name"]]["pitch"]["y"]) for p in points]
    if n == MIN_POINTS:
        extra = ("Add a 5th point and the app will show how far each click is off." if reveal else
                 "With 5 or more points the app can check your clicks after you submit.")
        return {"status": "no_check_possible", "n": n, "message": "No check possible, add another point.",
                "summary": f"{MIN_POINTS} points is the minimum to submit. {extra}"}
    if not fit_possible(pitch) or _fit(pixels, pitch) is None:
        return {"status": "no_check_possible", "n": n,
                "message": "No check possible: the points do not span the pitch (need 2+ lines each way, not collinear).",
                "summary": "These points are too close together to be checked. Add points on other pitch lines "
                           "(at least 2 lines along and 2 across, and not all in one straight line)."}
    if not reveal:
        return {"status": "hidden_until_submit", "n": n,
                "message": "Per-point errors stay hidden until you submit this frame.",
                "summary": "Blind frame: the check stays hidden until you submit. After you submit you will see "
                           "how far each point is off, and the frame locks."}
    matrix = _fit(pixels, pitch)
    rows = []
    for i, p in enumerate(points):
        rest = [j for j in range(n) if j != i]
        loo = _fit([pixels[j] for j in rest], [pitch[j] for j in rest])
        # RMS of the OTHER points' residuals when this point is left out. With 6+ points it identifies the culprit
        # better than the leave-one-out distance alone: one bad click drags nearby points off, but leaving it out
        # is what makes everything else agree. (With 5 points the rest fit exactly, so it carries no information.)
        without = None
        if loo is not None and n >= 6:
            fit_rest = [_distance(loo, pixels[j], pitch[j]) for j in rest]
            without = math.sqrt(sum(v * v for v in fit_rest) / len(fit_rest)) if None not in fit_rest else None
        rows.append({"name": p["name"], "fit_residual_m": _distance(matrix, pixels[i], pitch[i]),
                     "loo_error_m": None if loo is None else _distance(loo, pixels[i], pitch[i]),
                     "rms_without_m": without})
    residuals = [r["fit_residual_m"] for r in rows if r["fit_residual_m"] is not None]
    if all(r["rms_without_m"] is not None for r in rows):
        key, worst = "rms_without_m", min(rows, key=lambda r: r["rms_without_m"])
    else:
        key = "loo_error_m" if any(r["loo_error_m"] is not None for r in rows) else "fit_residual_m"
        worst = max((r for r in rows if r[key] is not None), key=lambda r: r[key], default=None)
    return {"status": "checked", "n": n, "worst": worst["name"] if worst else None,
            "worst_metric": "rms_without_m (lowest)" if key == "rms_without_m" else key,
            "rms_fit_m": math.sqrt(sum(v * v for v in residuals) / len(residuals)) if residuals else None,
            "points": rows, "caveat": CAVEAT,
            "summary": f"Checked {n} points. The point marked 'check this one' is the most likely to be off, so "
                       "look at it again.",
            "explain": "loo_error_m: how far this point lies from where a fit WITHOUT it predicts (metres). "
                       "fit_residual_m: distance to the all-points fit. rms_without_m: how well the other points "
                       "agree once this one is dropped; with 6+ points the worst point is the one whose removal "
                       "helps most. These are hints: a far corner can also look bad, and a wrong name can hide."}
