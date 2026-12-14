"""Group image segments without calibration, then optionally fit named pitch lines.

Only association/refinement needs a pitch prior. Group IDs are image-local and do
not imply rugby identities, metre coordinates, or persistent tracking IDs.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


LINE_DEFAULTS = {
    "line_group_angle_degrees": 4.0,
    "line_group_distance_px": 5.0,
    "line_group_max_gap_px": 160.0,
    "line_association_distance_px": 24.0,
    "line_association_angle_degrees": 10.0,
    "line_association_ambiguity_margin_px": 2.0,
    "joint_fit_minimum_lines": 5,
    "joint_fit_maximum_residual_px": 8.0,
    "joint_fit_maximum_median_shift_px": 20.0,
    "joint_fit_maximum_p95_shift_px": 45.0,
}


def draw_line_groups(frame, groups, associations=()):
    """Show observed support, not imaginary paint across gaps; no truth pixels."""
    output = frame.copy()
    names = {a["group_id"]: a["name"] for a in associations if a["status"] == "matched"}
    ambiguous = {c["group_id"] for a in associations if a["status"] in ("ambiguous", "conflict")
                 for c in a["alternatives"]}
    for group in groups:
        index = group["group_id"]
        color = (255, 255, 0) if index in names else (0, 165, 255) if index in ambiguous else (140, 140, 140)
        for segment in group["support_segments"]:
            start, end = np.rint(segment).astype(int).reshape(2, 2)
            cv2.line(output, tuple(start), tuple(end), color, 2 if index in names else 1)
        if index in names or group["covered_length_px"] >= 100:
            position = np.rint((np.array(group["start"]) + group["end"]) / 2).astype(int)
            position = np.clip(position, [0, 80], [max(0, frame.shape[1] - 160), frame.shape[0] - 1])
            label = names.get(index, f"group {index} (unknown)")
            cv2.putText(output, label, tuple(position), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3)
            cv2.putText(output, label, tuple(position), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
    cv2.rectangle(output, (0, 0), (output.shape[1] - 1, 70), (0, 0, 0), -1)
    cv2.putText(output, "Cyan: prior-associated / orange: ambiguous / gray: unidentified image evidence",
                (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    return output


def _fit_group(segments):
    segments = np.asarray(segments, dtype=float).reshape(-1, 4)
    points = segments.reshape(-1, 2)
    weights = np.repeat(np.linalg.norm(segments[:, 2:] - segments[:, :2], axis=1), 2)
    center = np.average(points, axis=0, weights=weights)
    offsets = points - center
    _, vectors = np.linalg.eigh((offsets * weights[:, None]).T @ offsets)
    direction = vectors[:, -1]
    if direction[0] < 0 or (abs(direction[0]) < 1e-9 and direction[1] < 0):
        direction = -direction
    normal = np.array([-direction[1], direction[0]])
    residuals = offsets @ normal
    positions = (offsets @ direction).reshape(-1, 2)
    intervals = sorted((float(row.min()), float(row.max())) for row in positions)
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    span = merged[-1][1] - merged[0][0]
    covered = sum(end - start for start, end in merged)
    return {
        "coefficients": [float(normal[0]), float(normal[1]), float(-normal @ center)],
        "direction": direction.tolist(),
        "start": (center + direction * merged[0][0]).tolist(),
        "end": (center + direction * merged[-1][1]).tolist(),
        "rms_residual_px": float(np.sqrt(np.average(residuals ** 2, weights=weights))),
        "maximum_residual_px": float(np.max(np.abs(residuals))),
        "span_px": span,
        "covered_length_px": covered,
        "occupancy_fraction": covered / span if span > 0 else 0.0,
        "gap_count": len(merged) - 1,
        "support_segments": segments.tolist(),
        # Interrupted evidence may be dashes OR occlusion. Do not infer identity from it.
        "appearance": "continuous_like" if covered / max(span, 1e-9) >= .75 else "interrupted",
    }


def group_painted_segments(segments, settings=None):
    """Deterministic line grouping with real support lengths (gaps are not paint)."""
    settings = {**LINE_DEFAULTS, **(settings or {})}
    segments = np.asarray(segments, dtype=float).reshape(-1, 4)
    valid = np.isfinite(segments).all(axis=1)
    segments = segments[valid]
    segments = segments[np.linalg.norm(segments[:, 2:] - segments[:, :2], axis=1) > 1e-6]
    # Canonical endpoint order and sort make grouping independent of Hough enumeration.
    segments = [s if tuple(s[:2]) <= tuple(s[2:]) else np.r_[s[2:], s[:2]] for s in segments]
    segments.sort(key=lambda s: (-float(np.linalg.norm(s[2:] - s[:2])), *s.tolist()))
    groups = []
    angle_limit = math.cos(math.radians(settings["line_group_angle_degrees"]))
    for segment in segments:
        points = segment.reshape(2, 2)
        direction = points[1] - points[0]
        direction /= np.linalg.norm(direction)
        choices = []
        for i, group in enumerate(groups):
            if abs(np.dot(direction, group["direction"])) < angle_limit:
                continue
            coeff = np.array(group["coefficients"])
            distance = float(np.max(np.abs(points @ coeff[:2] + coeff[2])))
            if distance > settings["line_group_distance_px"]:
                continue
            station = (points - group["start"]) @ group["direction"]
            gap = max(0.0, -float(station.max()), float(station.min()) - group["span_px"])
            if gap > settings["line_group_max_gap_px"]:
                continue
            candidate = _fit_group([*group["support_segments"], segment.tolist()])
            # Prevent gradual chaining from joining distinct, converging lines.
            if candidate["maximum_residual_px"] <= settings["line_group_distance_px"]:
                choices.append((distance, i, candidate))
        if choices:
            _, index, candidate = min(choices, key=lambda item: (item[0], item[1]))
            groups[index] = candidate
        else:
            groups.append(_fit_group([segment]))
    for index, group in enumerate(groups):
        group["group_id"] = index
        group["pitch_line_name"] = None
    return groups


def associate_pitch_lines(grid, groups, settings):
    """Bounded prior-guided, one-to-one assignments. Ambiguity stays unresolved."""
    proposals = []
    for line in grid.get("lines", []):
        start, end = np.array(line["start"], dtype=float), np.array(line["end"], dtype=float)
        direction = end - start
        span = np.linalg.norm(direction)
        direction /= span
        normal = np.array([-direction[1], direction[0]])
        candidates = []
        for group in groups:
            angle = math.degrees(math.acos(float(np.clip(abs(np.dot(direction, group["direction"])), 0, 1))))
            if angle > settings["line_association_angle_degrees"]:
                continue
            points = np.array(group["support_segments"]).reshape(-1, 2)
            stations = (points - start) @ direction
            overlap = min(span, stations.max()) - max(0.0, stations.min())
            if overlap < 20:
                continue
            offsets = np.abs((points - start) @ normal)
            residual = float(np.median(offsets))
            if residual > settings["line_association_distance_px"]:
                continue
            candidates.append({"group_id": group["group_id"], "distance_px": residual,
                "angle_degrees": angle, "cost": residual + .5 * angle})
        candidates.sort(key=lambda c: (c["cost"], c["group_id"]))
        status = "unmatched"
        if candidates:
            status = "proposed"
            if len(candidates) > 1 and candidates[1]["cost"] - candidates[0]["cost"] < settings["line_association_ambiguity_margin_px"]:
                status = "ambiguous"
        proposals.append({"name": line["name"], "axis": line["axis"], "coordinate": line["coordinate"],
            "status": status, "alternatives": candidates[:3], "group_id": None})
    # Competing pitch identities must not reuse a single observed line.
    for proposal in proposals:
        if proposal["status"] != "proposed":
            continue
        best = proposal["alternatives"][0]
        competitors = [p for p in proposals if p["status"] in ("proposed", "matched", "conflict")
                       and p["alternatives"][0]["group_id"] == best["group_id"]]
        ranked = sorted(competitors, key=lambda p: (p["alternatives"][0]["cost"], p["name"]))
        ambiguous = len(ranked) > 1 and ranked[1]["alternatives"][0]["cost"] - ranked[0]["alternatives"][0]["cost"] < settings["line_association_ambiguity_margin_px"]
        if ambiguous or proposal is not ranked[0]:
            proposal["status"] = "conflict"
        else:
            proposal["status"] = "matched"
            proposal["group_id"] = best["group_id"]
    return proposals


def _line_residuals(matrix, assignments, groups):
    residuals = []
    inverse = np.linalg.inv(matrix)
    for assignment in assignments:
        pitch_line = np.array([1., 0, -assignment["coordinate"]]) if assignment["axis"] == "x" else np.array([0., 1, -assignment["coordinate"]])
        image_line = inverse.T @ pitch_line
        image_line /= np.linalg.norm(image_line[:2])
        points = np.array(groups[assignment["group_id"]]["support_segments"]).reshape(-1, 2)
        residuals.append(float(np.sqrt(np.mean((points @ image_line[:2] + image_line[2]) ** 2))))
    return np.array(residuals)


def refine_grid_from_lines(matrix, associations, groups, catalog, frame_shape, settings):
    """Normalized line constraints jointly fit one homography; no clicked target points.

    Each named line contributes two incidence equations l_image.T H X_pitch = 0.
    Iteratively reweighted fits limit the influence of conflicting line assignments.
    Redundant line constraints, both axes, residual and movement gates are required.
    """
    matched = [a for a in associations if a["status"] == "matched"]
    diagnostics = {"applied": False, "stop_reason": None, "matched_lines": len(matched),
                   "validation_uses_fit_image": True}

    def fail(reason):
        diagnostics["stop_reason"] = reason
        return None, diagnostics

    counts = {axis: sum(a["axis"] == axis for a in matched) for axis in ("x", "y")}
    if len(matched) < settings["joint_fit_minimum_lines"] or min(counts.values()) < 2:
        return fail("insufficient_independent_line_constraints")
    height, width = frame_shape[:2]
    scale = max(height, width)
    image_normalizer = np.array([[1/scale, 0, -.5*width/scale], [0, 1/scale, -.5*height/scale], [0, 0, 1]])
    pitch_normalizer = np.array([[.02, 0, -1.], [0, .02, -.7], [0, 0, 1.]])
    rows = []
    for assignment in matched:
        coordinate = assignment["coordinate"]
        points = [[coordinate, 0, 1], [coordinate, 70, 1]] if assignment["axis"] == "x" else [[0, coordinate, 1], [100, coordinate, 1]]
        image_line = np.linalg.inv(image_normalizer).T @ groups[assignment["group_id"]]["coefficients"]
        image_line /= np.linalg.norm(image_line[:2])
        for point in points:
            rows.append(np.outer(image_line, pitch_normalizer @ point).ravel())
    design = np.array(rows)
    weights = np.ones(len(matched))
    before = _line_residuals(matrix, matched, groups)
    candidate = None
    for _ in range(4):
        weighted = design * np.repeat(np.sqrt(weights), 2)[:, None]
        _, singular, vh = np.linalg.svd(weighted, full_matrices=False)
        if singular[-2] < singular[0] * 1e-8:
            return fail("degenerate_line_constraints")
        candidate = np.linalg.inv(image_normalizer) @ vh[-1].reshape(3, 3) @ pitch_normalizer
        if not np.isfinite(candidate).all() or np.linalg.matrix_rank(candidate) < 3:
            return fail("singular_line_fit")
        after = _line_residuals(candidate, matched, groups)
        weights = np.minimum(1.0, settings["joint_fit_maximum_residual_px"] / np.maximum(after, 1e-9))
    diagnostics.update(before_line_rms_px=float(np.sqrt(np.mean(before ** 2))),
                       after_line_rms_px=float(np.sqrt(np.mean(after ** 2))),
                       p95_line_residual_px=float(np.percentile(after, 95)))
    if np.percentile(after, 95) > settings["joint_fit_maximum_residual_px"]:
        return fail("inconsistent_observed_lines")
    if diagnostics["after_line_rms_px"] >= diagnostics["before_line_rms_px"] - 1e-6:
        return fail("line_fit_did_not_improve")
    pitch = np.array([[r["pitch"]["x"], r["pitch"]["y"], 1.] for r in catalog])
    old, new = pitch @ np.asarray(matrix).T, pitch @ candidate.T
    with np.errstate(divide="ignore", invalid="ignore"):
        old, new = old[:, :2] / old[:, 2:], new[:, :2] / new[:, 2:]
    visible = np.isfinite(old).all(axis=1) & (old[:, 0] >= 0) & (old[:, 0] < width) & (old[:, 1] >= 0) & (old[:, 1] < height)
    if not visible.any() or not np.isfinite(new[visible]).all():
        return fail("unbounded_joint_fit")
    shift = np.linalg.norm(new[visible] - old[visible], axis=1)
    diagnostics.update(median_grid_shift_px=float(np.median(shift)), p95_grid_shift_px=float(np.percentile(shift, 95)))
    if np.median(shift) > settings["joint_fit_maximum_median_shift_px"] or np.percentile(shift, 95) > settings["joint_fit_maximum_p95_shift_px"]:
        return fail("joint_fit_exceeds_motion_bound")
    diagnostics["applied"] = True
    return candidate, diagnostics
