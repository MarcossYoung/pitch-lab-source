"""Diagnostic refits of manual pitch references; never approve or overwrite truth."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from .auto_calibration import _read_json, _write_json_atomic, validate_corpus
from .camera_benchmark import usable
from .camera_calibration import fit_frame, fit_setup, observations
from .camera_model import image_to_pitch, legacy_homography, pitch_to_image
from .pitch_collection import intersection_catalog
from .positioning_review import file_hash, validate_review


def compare_records(first, second):
    a, b = ({p["name"]: p for p in points} for points in (first, second))
    common = sorted(a.keys() & b.keys())
    changes = []
    for name in common:
        if any(not np.allclose([a[name][key][axis] for axis in ("x", "y")],
                               [b[name][key][axis] for axis in ("x", "y")], rtol=0, atol=1e-6)
               for key in ("pitch", "pixel")):
            changes.append(name)
    return {"shared_names": len(common), "conflicting_names": changes,
            "only_first": sorted(a.keys() - b.keys()), "only_second": sorted(b.keys() - a.keys())}


def choose_reference(candidates):
    """Prefer explicit reviewed provenance, not residuals or automatic-model scores."""
    comparisons = []
    for i, a in enumerate(candidates):
        for b in candidates[i+1:]:
            comparison = compare_records(a["points"], b["points"])
            comparisons.append({"first": a["source"], "second": b["source"], **comparison})
            if comparison["conflicting_names"] or not comparison["shared_names"]:
                raise ValueError("Conflicting or disjoint reference records require manual selection")
    reviewed = [c for c in candidates if c["kind"] == "reviewed_corpus"]
    if len(reviewed) > 1 or not candidates:
        raise ValueError("Missing or ambiguous reviewed reference")
    chosen = reviewed[0] if reviewed else candidates[0]
    return chosen, comparisons


def eligible_points(candidate):
    included, excluded = [], []
    for point in candidate["points"]:
        labels = point.get("training_labels", {})
        if candidate["kind"] == "reviewed_corpus":
            eligible = (labels.get("manually_clicked") is True and labels.get("in_usable_frame") is True
                        and labels.get("player_obstructed") is False)
        else:
            # Historical manual annotations have no visibility labels. Use them only
            # for provisional diagnostics; unknown is not converted to unobstructed.
            eligible = labels.get("player_obstructed") is not True
        (included if eligible else excluded).append(copy.deepcopy(point))
    return included, excluded


def stats(values):
    if not values:
        return {"count": 0, "rms": None, "median": None, "p95": None, "max": None}
    a = np.asarray(values, float)
    return {"count": len(a), "rms": float(np.sqrt(np.mean(a*a))), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(np.max(a))}


def fit_reference(frame, mode, session):
    xy, uv = observations(frame)
    if mode == "legacy_homography":
        H, _ = cv2.findHomography(xy, uv, 0)  # No silent RANSAC point removal.
        model = legacy_homography(H, frame_index=frame["frame_index"],
            timestamp_seconds=frame["frame_time_seconds"], image_size=session["image_size"],
            provenance={"mode": "manual_reference_diagnostic", "target_manual_clicks_used": True})
    else:
        seed = min(session["setup_states"], key=lambda f: (abs(f["timestamp_seconds"]-frame["frame_time_seconds"]), f["frame_index"]))
        model = fit_frame(session, frame, source_frame_index=seed["frame_index"],
                          provenance={"mode": "manual_reference_diagnostic", "target_manual_clicks_used": True})
    # Verify inverse/forward validity on all supplied evidence, not just matrix rank.
    image_to_pitch(model, uv)
    pitch_to_image(model, xy)
    return model


def error_at(model, point):
    xy = [point["pitch"][a] for a in ("x", "y")]
    uv = [point["pixel"][a] for a in ("x", "y")]
    return {"pixel_error": float(np.linalg.norm(pitch_to_image(model, [xy])[0]-uv)),
            "pitch_error_metres": float(np.linalg.norm(image_to_pitch(model, [uv])[0]-xy))}


def evaluate_reference(frame, mode, session):
    model = fit_reference(frame, mode, session)
    points = frame["intersections"]
    rows = []
    for i, point in enumerate(points):
        row = {"name": point["name"], "fit": error_at(model, point), "leave_one_out": None}
        try:
            other = {**frame, "intersections": points[:i] + points[i+1:]}
            held = fit_reference(other, mode, session)
            row["leave_one_out"] = error_at(held, point)
        except (ValueError, TypeError, cv2.error, np.linalg.LinAlgError) as exc:
            row["leave_one_out_failure"] = str(exc)
        rows.append(row)
    metrics = {}
    for key in ("fit", "leave_one_out"):
        good = [r[key] for r in rows if r[key] is not None]
        metrics[key] = {"pixels": stats([r["pixel_error"] for r in good]),
                        "metres": stats([r["pitch_error_metres"] for r in good]),
                        "eligible_points": len(points), "failed_points": len(points)-len(good)}
    return {"model": model, "metrics": metrics, "points": rows}


def overlay(image, frame, included, excluded, model, path, title):
    canvas = image.copy()
    # Sample projected lines: physical lens distortion need not map to raw straight lines.
    lines = [np.column_stack((np.full(100, x), np.linspace(0, 70, 100)))
             for x in (0, 5, 22, 40, 50, 60, 78, 95, 100)]
    lines += [np.column_stack((np.linspace(0, 100, 140), np.full(140, y)))
              for y in (0, 5, 15, 55, 65, 70)]
    for line in lines:
        previous = None
        for point in line:
            try:
                uv = pitch_to_image(model, [point])[0]
                if not (-2000 < uv[0] < image.shape[1]+2000 and -2000 < uv[1] < image.shape[0]+2000):
                    previous = None
                    continue
                current = tuple(np.rint(uv).astype(int))
                if previous is not None:
                    cv2.line(canvas, previous, current, (230, 170, 30), 1, cv2.LINE_AA)
                previous = current
            except ValueError:
                previous = None
    for i, point in enumerate(included + excluded, 1):
        raw = tuple(round(point["pixel"][a]) for a in ("x", "y"))
        used = i <= len(included)
        color = (60, 230, 70) if used else (110, 110, 255)
        cv2.circle(canvas, raw, 6, color, 2)
        cv2.putText(canvas, str(i), (raw[0]+8, raw[1]-8), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3)
        cv2.putText(canvas, str(i), (raw[0]+8, raw[1]-8), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        if used:
            predicted = tuple(np.rint(pitch_to_image(model, [[point["pitch"][a] for a in ("x", "y")]])[0]).astype(int))
            cv2.line(canvas, raw, predicted, (255, 0, 255), 2)
    cv2.rectangle(canvas, (0, 0), (image.shape[1], 70), (15, 15, 15), -1)
    cv2.putText(canvas, title, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
    cv2.putText(canvas, 'Green: fit clicks (visibility may be unknown); red: excluded; cyan: projected grid; magenta: residual',
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
    if not cv2.imwrite(str(path), canvas):
        raise OSError("Overlay write failed")


def run(manifest_path, output_dir, review_path=None):
    manifest_path, output = Path(manifest_path).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Use a fresh validation output directory")
    manifest = _read_json(manifest_path, "frozen manifest")
    root = (manifest_path.parent / manifest["project_root"]).resolve()
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest")
    for source in manifest["provenance"]["inputs"]:
        if file_hash(root / source["path"]) != source["sha256"]:
            raise ValueError(f"Frozen source changed: {source['path']}")
    review = _read_json(review_path, "player review") if review_path else None
    review_summary = validate_review(review, manifest, file_hash(manifest_path)) if review else None
    review_by_frame = {f["frame_index"]: f for f in review["frames"]} if review else {}
    # Reuse the frozen setup policy, not fitted parameters selected using target error.
    review_config = _read_json(root / manifest["provenance"]["inputs"][0]["path"], "review config")
    camera_path = root / review_config["camera_config"]
    config = _read_json(camera_path, "camera config")
    camera_root = (camera_path.parent / config["project_root"]).resolve()
    corpus = _read_json(camera_root / config["anchor_corpus"], "corpus")
    validate_corpus(corpus)
    anchors = {a["frame_index"]: a for a in corpus["anchors"]}
    if config["setup_frame_indices"] != manifest["setup_frame_indices"]:
        raise ValueError("Setup selection mismatch")
    catalog = intersection_catalog(corpus)
    size = [manifest["source"]["width"], manifest["source"]["height"]]
    cv2.setNumThreads(1)
    session = fit_setup([usable(anchors[i]) for i in config["setup_frame_indices"]], size,
                        session_id=config["session_id"], video_id=corpus["corpus_id"], pitch_model_id=config["pitch_model_id"])
    output.mkdir(parents=True)
    _write_json_atomic(output / "setup-session.json", session)
    report = {"schema_version": 1, "status": "diagnostics_complete_reference_approval_pending",
        "manifest_sha256": file_hash(manifest_path), "review_sha256": file_hash(review_path) if review else None,
        "review_summary": review_summary, "implementation_sha256": file_hash(__file__),
        "source_hashes": manifest["provenance"]["inputs"], "frames": [],
        "policy": {"source_selection": "reviewed_corpus_preferred_if_shared_clicks_agree_not_lowest_error",
                   "obstructed_points": "excluded", "annotation_only_unknown_visibility": "provisional_diagnostics_only",
                   "homography_fit": "all_eligible_points_no_ransac", "physical_fit": "existing_shared_setup_fixed_manual_target_ptz",
                   "leave_one_out": "internal_cross_validation_not_independent_annotation_or_generalization",
                   "player_model_disagreement": "sensitivity_not_player_position_error",
                   "quality_gates": None, "automatic_predictions_read": False,
                   "canonical_inputs_modified": False, "reference_approved": False},
        "limitations": ["No independently held-out manual reference-check set has been frozen",
                        "Physical reference and automatic camera share setup assumptions; their errors can be correlated",
                        "Metric dimensions/in-goal depths are assumed or previously derived, not newly surveyed",
                        "Fits cannot establish correct semantic identity or unobstructed visibility from residual alone"]}
    for target in manifest["frames"]:
        if not target["first_pass"]:
            continue
        index, time = target["frame_index"], target["timestamp_seconds"]
        if index in manifest["setup_frame_indices"]:
            raise ValueError("Setup frame in reference-scored selection")
        image_path = manifest_path.parent / target["image"]
        if file_hash(image_path) != target["image_sha256"]:
            raise ValueError("Target image changed")
        image = cv2.imread(str(image_path))
        if image is None or list(image.shape[1::-1]) != size:
            raise ValueError("Target image dimensions mismatch")
        candidates = []
        for source in target["reference_candidates"]:
            data = _read_json(root / source["source"], "manual reference")
            kind = "reviewed_corpus" if "anchors" in data else "historical_manual_annotation"
            records = data.get("anchors", data.get("calibrations"))
            record = records[source["record_index"]]
            video = data.get("source_video", data.get("video_path"))
            if (root / video).resolve() != (root / manifest["source"]["path"]).resolve():
                raise ValueError("Reference video mismatch")
            if record["frame_index"] != index or abs(record["frame_time_seconds"]-time) > 1e-6:
                raise ValueError("Reference frame/time mismatch")
            points = record.get("intersections", record.get("landmarks_used"))
            if len({p["name"] for p in points}) != len(points):
                raise ValueError("Duplicate manual landmark name")
            for p in points:
                expected = catalog[p["name"]]["pitch"]
                if not np.allclose([p["pitch"][a] for a in ("x", "y")], [expected[a] for a in ("x", "y")], atol=1e-6, rtol=0):
                    raise ValueError("Landmark identity/metric coordinate mismatch")
                if not all(isinstance(p["pixel"][a], (int, float)) and np.isfinite(p["pixel"][a]) and 0 <= p["pixel"][a] < n
                           for a, n in zip(("x", "y"), size)):
                    raise ValueError("Invalid raw landmark click")
            candidates.append({"source": source["source"], "record_index": source["record_index"], "kind": kind, "points": points})
        chosen, comparisons = choose_reference(candidates)
        included, excluded = eligible_points(chosen)
        frame = {"frame_index": index, "frame_time_seconds": time, "intersections": included}
        item = {"frame_index": index, "timestamp_seconds": time, "source": chosen["source"],
                "source_record_index": chosen["record_index"], "source_comparisons": comparisons,
                "visibility_review_pending": chosen["kind"] != "reviewed_corpus", "fit_point_count": len(included),
                "excluded_names": [p["name"] for p in excluded], "reference_approved": False,
                "point_legend": [{"number": i, "name": p["name"], "pixel": p["pixel"], "pitch": p["pitch"],
                                  "included": i <= len(included)} for i, p in enumerate(included+excluded, 1)], "fits": {}}
        for mode in ("legacy_homography", "fixed_position"):
            try:
                fit = evaluate_reference(frame, mode, session)
                filename = f"f{index:06d}.{mode}.png"
                overlay(image, frame, included, excluded, fit["model"], output / filename,
                        f"{time}s - {mode} - manual reference DIAGNOSTIC ONLY")
                fit["overlay"] = filename
                item["fits"][mode] = fit
            except (ValueError, TypeError, cv2.error, np.linalg.LinAlgError) as exc:
                item["fits"][mode] = {"failure": str(exc)}
        player_rows = []
        hull = cv2.convexHull(np.array([[p["pixel"][a] for a in ("x", "y")] for p in included], np.float32))
        for p in review_by_frame.get(index, {}).get("players", []):
            if p["role"] != "player" or p["ground_status"] != "visible":
                continue
            pixel = [p["ground_pixel"][a] for a in ("x", "y")]
            row = {"observation_id": p["observation_id"], "outside_image_support_hull": cv2.pointPolygonTest(hull, tuple(pixel), False) < 0,
                   "projected_positions": {}}
            for mode, fit in item["fits"].items():
                if "model" not in fit:
                    continue
                try:
                    row["projected_positions"][mode] = image_to_pitch(fit["model"], [pixel])[0].tolist()
                except ValueError as exc:
                    row.setdefault("failures", {})[mode] = str(exc)
            pos = row["projected_positions"]
            if len(pos) == 2:
                row["model_disagreement_metres"] = float(np.linalg.norm(np.subtract(pos["legacy_homography"], pos["fixed_position"])))
            player_rows.append(row)
        item["player_sensitivity"] = {"points": player_rows,
            "outside_support_count": sum(r["outside_image_support_hull"] for r in player_rows),
            "model_disagreement_metres": stats([r["model_disagreement_metres"] for r in player_rows if "model_disagreement_metres" in r])}
        report["frames"].append(item)
        print(json.dumps({"time": time, "fit_points": len(included), "visibility_review_pending": item["visibility_review_pending"]}), flush=True)
    _write_json_atomic(output / "report.json", report)
    lines = ["# Manual pitch-reference diagnostics", "", "Not quality approval. Originals unchanged. LOO is internal cross-validation, not independent truth.", "",
             "| Time | Fit / excluded | Visibility pending | H LOO median / P95 (m) | Camera LOO median / P95 (m) |",
             "| --- | --- | --- | --- | --- |"]
    for f in report["frames"]:
        results = []
        for mode in ("legacy_homography", "fixed_position"):
            metrics = f["fits"][mode].get("metrics", {}).get("leave_one_out", {}).get("metres", {})
            results.append(f"{metrics['median']:.3f} / {metrics['p95']:.3f}" if metrics.get("median") is not None else "failed")
        lines.append(f"| {f['timestamp_seconds']} | {f['fit_point_count']} / {len(f['excluded_names'])} | {f['visibility_review_pending']} | {results[0]} | {results[1]} |")
    for f in report["frames"]:
        lines += ["", f"## {f['timestamp_seconds']} seconds", "", f"Source: `{f['source']}` record {f['source_record_index']}. Shared-click comparisons: `{json.dumps(f['source_comparisons'])}`.", ""]
        for mode, fit in f["fits"].items():
            if "model" not in fit:
                lines += [f"{mode}: {fit['failure']}", ""]
                continue
            lines += [f"[{mode} overlay]({fit['overlay']})", "", "Largest leave-one-out disagreements:", ""]
            worst = sorted([p for p in fit["points"] if p["leave_one_out"]], key=lambda p:p["leave_one_out"]["pitch_error_metres"], reverse=True)[:3]
            lines += [f"- `{p['name']}`: {p['leave_one_out']['pitch_error_metres']:.3f}m / {p['leave_one_out']['pixel_error']:.1f}px" for p in worst]
            lines += [""]
        lines += ["Numbered click legend:", ""] + [f"- {p['number']}: `{p['name']}` ({'fit' if p['included'] else 'excluded'})" for p in f["point_legend"]]
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--player-review", type=Path)
    args = p.parse_args()
    try:
        report = run(args.manifest, args.output_dir, args.player_review)
        print(json.dumps({"status": report["status"], "report": str(args.output_dir / 'report.md')}))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
