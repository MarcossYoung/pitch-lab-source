"""Provisional A0/A1: substitute automatic calibration while holding player pixels fixed.

A0 = A(p_ref) vs R(p_ref)  -> calibration contribution at manual ground points.
A1 = A(p_est) vs R(p_ref)  -> combined detector + calibration disagreement.
Also reported: A(p_est) vs R(p_est), isolating the calibration swap on cached detections.
R is the provisional manual reference fit already stored in the R1 comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .auto_calibration import (_catalog, _read_json, _write_json_atomic, predict_frame, select_reference_anchor_candidates,
                               validate_corpus, validation_settings)
from .camera_model import image_to_pitch, legacy_homography
from .pitch_reference_validation import stats
from .positioning_map import MODES
from .positioning_review import file_hash

POLICIES = {
    "leave_target_out": "Seeds: every corpus anchor except the target frame itself (includes other scored frames' manual clicks).",
    "exclude_clip": "Seeds: corpus anchors outside the 544-574s clip only; no scored-frame or in-clip reference clicks are used.",
}
THRESHOLDS = (.5, 1., 2.)


def seed_pool(anchors, policy, clip_range):
    if policy == "leave_target_out":
        return list(anchors)
    if policy == "exclude_clip":
        lo, hi = clip_range
        return [a for a in anchors if not lo <= int(a["frame_index"]) <= hi]
    raise ValueError("Unknown seed policy")


def auto_model(prediction, frame):
    prov = prediction["provenance"]
    if not prov.get("globally_validated") or "composed_pitch_to_pixel" not in prov:
        return None
    return legacy_homography(prov["composed_pitch_to_pixel"], frame_index=frame["frame_index"],
                             timestamp_seconds=frame["timestamp_seconds"], image_size=[frame["width"], frame["height"]],
                             provenance={"mode": "full_image_feature_transfer", "source_frame_index": prov["source_frame_index"],
                                         "source_delta_seconds": prov["source_delta_seconds"], "target_clicks_used": False})


def project(model, pixel):
    xy = image_to_pitch(model, [[pixel["x"], pixel["y"]]])[0]
    if not np.isfinite(xy).all():
        raise ValueError("nonfinite")
    return xy


def distance(a, b):
    return float(np.hypot(a[0]-b["x_m"], a[1]-b["y_m"]))


def compare_frame(frame, model):
    """Players keep every reason; nothing is inferred when a position or association is unavailable."""
    rows = []
    for p in frame["players"]:
        row = {"observation_id": p["observation_id"], "a0": {}, "a1": {}, "a1_vs_r1": {}, "exclusions": []}
        r1 = p["r1"]
        if not p["map_eligible"]:
            row["exclusions"].append(p.get("not_mapped_reason", "ineligible_ground_point"))
        elif model is None:
            row["exclusions"].append("no_automatic_calibration")
        else:
            try:
                a_ref = project(model, p["ground_pixel"])
                for mode in MODES:
                    ref = p["positions"].get(mode, {})
                    if ref.get("status") == "projected_provisional":
                        row["a0"][mode] = distance(a_ref, ref)
                if r1.get("association_status") == "matched_unreviewed" and r1.get("exclusion_reason") is None:
                    a_est = project(model, r1["ground_pixel"])
                    for mode in MODES:
                        ref, est = p["positions"].get(mode, {}), r1["positions"].get(mode, {})
                        if ref.get("status") == "projected_provisional":
                            row["a1"][mode] = distance(a_est, ref)
                        if est.get("status") == "projected_provisional":
                            row["a1_vs_r1"][mode] = distance(a_est, est)
                else:
                    row["exclusions"].append("no_unambiguous_detection_match")
            except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
                row["exclusions"].append(f"projection_failed:{exc}")
        rows.append(row)
    return rows


def summarize(rows_by_frame, eligible):
    out = {}
    for mode in MODES:
        entry = {}
        for key in ("a0", "a1", "a1_vs_r1"):
            values = [r[key][mode] for rows in rows_by_frame for r in rows if mode in r[key]]
            entry[key] = {**stats(values), "within_metres": {str(t): (sum(v <= t for v in values)/len(values) if values else None) for t in THRESHOLDS}}
        entry["eligible_ground_points"] = eligible
        out[mode] = entry
    return out


def run(comparison_path, manifest_path, config_path, output, policy):
    if output.exists():
        raise ValueError("Use a fresh output directory")
    comparison = _read_json(comparison_path, "R1 comparison")
    manifest = _read_json(manifest_path, "manifest")
    config = _read_json(config_path, "auto-calibration config")
    if comparison.get("variant") != "R1_vs_R0" or comparison["provenance"]["manifest_sha256"] != file_hash(manifest_path):
        raise ValueError("Comparison does not match this manifest")
    root = (config_path.parent / config.get("project_root", ".")).resolve()
    corpus_path = root / config["anchor_corpus"]
    corpus = _read_json(corpus_path, "anchor corpus")
    anchors = validate_corpus(corpus)
    settings = validation_settings(config.get("prediction", {}))
    frames_dir = root / config["outputs"]["frames_dir"]
    clean = {int(f["frame_index"]): f for f in _read_json(frames_dir / "manifest.json", "anchor frame manifest")["frames"]}
    sources = {f["frame_index"]: f for f in manifest["frames"]}
    clip = (min(f["frame_index"] for f in manifest["frames"]), max(f["frame_index"] for f in manifest["frames"]))
    pool = seed_pool(anchors, policy, clip)
    if not pool:
        raise ValueError("Seed policy leaves no reference anchors")
    cache, feature_cache = {}, {}

    def load_reference(anchor):
        index = int(anchor["frame_index"])
        if index not in cache:
            entry = clean[index]
            path = frames_dir / entry["path"]
            if file_hash(path) != entry["sha256"]:
                raise ValueError(f"Anchor frame changed: {path.name}")
            cache[index] = cv2.imread(str(path))
        return cache[index]

    catalog = _catalog(anchors)
    frames_out, all_rows = [], []
    for frame in comparison["frames"]:
        src = sources[frame["frame_index"]]
        path = manifest_path.parent / src["image"]
        if file_hash(path) != frame["image_sha256"]:
            raise ValueError("Source image changed")
        image = cv2.imread(str(path))
        # Never seed a prediction from the target frame, whatever the pool contains.
        candidates = select_reference_anchor_candidates(frame["frame_index"], pool, maximum_candidates=settings["maximum_reference_candidates"])
        prediction = predict_frame(target_frame_index=frame["frame_index"], target_time_seconds=frame["timestamp_seconds"],
                                   target_frame=image, reference_candidates=candidates, load_reference_frame=load_reference,
                                   catalog=catalog, settings=settings, feature_cache=feature_cache)
        model = auto_model(prediction, frame)
        rows = compare_frame(frame, model)
        all_rows.append(rows)
        prov = prediction["provenance"]
        frames_out.append({
            "frame_index": frame["frame_index"], "timestamp_seconds": frame["timestamp_seconds"],
            "calibration": {"status": "accepted_unreviewed" if model else "rejected_or_unavailable",
                            "stop_reason": prov.get("stop_reason"), "source_frame_index": prov.get("source_frame_index"),
                            "source_delta_seconds": prov.get("source_delta_seconds"),
                            "candidates_attempted": [{"frame": a["source_frame_index"], "stop_reason": a["stop_reason"],
                                                      "selected": a["selected"]} for a in prov["reference_candidates_attempted"]],
                            "pitch_to_pixel": prov.get("composed_pitch_to_pixel")},
            "eligible_ground_points": sum(p["map_eligible"] for p in frame["players"]),
            "players": rows, "metrics": summarize([rows], sum(p["map_eligible"] for p in frame["players"]))})
    total = sum(f["eligible_ground_points"] for f in frames_out)
    result = {"schema_version": 1, "variant": "A0_A1_vs_R", "status": "completed_not_quality_approved",
              "seed_policy": policy, "seed_policy_description": POLICIES[policy],
              "seed_anchor_frames": [int(a["frame_index"]) for a in pool], "reference_approved": False, "score_eligible": False,
              "limitations": ["R is the same provisional manual fit as R0/R1; not independent physical truth",
                              "Automatic calibration is reference-assisted transfer from declared seeds, not image-only autonomy",
                              "Six sparse frames; no tracking, temporal stability or team classification evaluated",
                              "A1 covers matched detections only; missed players are not scored here",
                              "No smoothing, held calibration or hidden-point inference"],
              "provenance": {"comparison_sha256": file_hash(comparison_path), "manifest_sha256": file_hash(manifest_path),
                             "config_sha256": file_hash(config_path), "corpus_sha256": file_hash(corpus_path),
                             "implementation_sha256": file_hash(__file__), "prediction_settings": settings},
              "frames": frames_out, "aggregate": summarize(all_rows, total),
              "calibration_coverage": {"accepted": sum(f["calibration"]["status"] == "accepted_unreviewed" for f in frames_out),
                                       "frames": len(frames_out)}}
    output.mkdir(parents=True)
    _write_json_atomic(output / "comparison.json", result)
    lines = ["# A0 / A1 versus manual reference: provisional diagnostic", "", POLICIES[policy], "",
             "A0 = A(manual ground pixel) vs R(manual ground pixel). A1 = A(detected ground pixel) vs R(manual ground pixel).",
             "No approved gates; R is a provisional manual fit. Fixed-position R shown first; homography R is a sensitivity check.", "",
             "| Seconds | Calibration | Seed (delta s) | A0 n | A0 median / P95 (m) | A1 n | A1 median / P95 (m) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    fmt = lambda s: f"{s['median']:.2f} / {s['p95']:.2f}" if s["count"] else "n/a"
    for f in frames_out:
        m, c = f["metrics"]["fixed_position"], f["calibration"]
        seed = f"{c['source_frame_index']} ({c['source_delta_seconds']:+.1f})" if c["source_frame_index"] is not None else "-"
        lines.append(f"| {f['timestamp_seconds']} | {c['status']} ({c['stop_reason'] or 'ok'}) | {seed} | {m['a0']['count']} | {fmt(m['a0'])} | {m['a1']['count']} | {fmt(m['a1'])} |")
    for mode in MODES:
        a = result["aggregate"][mode]
        lines += ["", f"**All frames, R = {mode}** (eligible ground points {total}): "
                  f"A0 n={a['a0']['count']} median/P95 {fmt(a['a0'])} m; A1 n={a['a1']['count']} {fmt(a['a1'])} m; "
                  f"A(p_est) vs R(p_est) n={a['a1_vs_r1']['count']} {fmt(a['a1_vs_r1'])} m"]
    lines += ["", *["- "+s for s in result["limitations"]]]
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison", "manifest", "config", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--seed-policy", choices=sorted(POLICIES), default="leave_target_out")
    args = parser.parse_args()
    try:
        result = run(args.comparison, args.manifest, args.config, args.output_dir, args.seed_policy)
        print(json.dumps({"status": result["status"], "calibration_coverage": result["calibration_coverage"],
                          "aggregate": result["aggregate"]["fixed_position"]}))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2
    except RuntimeError as exc:
        print(json.dumps({"status": "runtime_failure", "message": str(exc)}))
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
