"""Provisional R1: cached person detections versus R0, with image-space-only joins."""
from __future__ import annotations

import argparse
import base64
import copy
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .auto_calibration import _read_json, _write_json_atomic
from .camera_model import image_to_pitch
from .detection import PersonDetector
from .pitch_reference_validation import stats
from .positioning_map import MODES, build as build_reference
from .positioning_review import file_hash

MATCHING = {"method": "maximum_cardinality_then_total_iou", "minimum_iou": 0.30,
            "ambiguity_margin_iou": 0.10, "coordinate_space": "native_image_boxes_only",
            "manual_match_reviewed": False}


def box_iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return float(intersection / union) if union > 0 else 0.


def match_boxes(observations, detections, policy=MATCHING):
    """One-to-one assignment, independent of pitch coordinates, team or identity."""
    n, m = len(observations), len(detections)
    if not n or not m:
        return [], list(range(n)), list(range(m))
    overlap = np.array([[box_iou(o["bbox_xyxy"], d["bbox_xyxy"]) for d in detections] for o in observations])
    valid = overlap >= policy["minimum_iou"]
    # Dummy columns permit misses. One additional valid pair outweighs any IoU sum.
    weights = np.zeros((n, m+n))
    weights[:, :m] = np.where(valid, min(n, m)+1+overlap, -1.)
    rr, cc = linear_sum_assignment(weights, maximize=True)
    pairs = []
    for i, j in zip(rr, cc):
        if j >= m or not valid[i, j]:
            continue
        score = float(overlap[i, j])
        alternatives = [{"observation_index": int(i), "detection_index": int(k), "iou": float(overlap[i, k])}
                        for k in range(m) if k != j and valid[i, k] and overlap[i, k] >= score-policy["ambiguity_margin_iou"]]
        alternatives += [{"observation_index": int(k), "detection_index": int(j), "iou": float(overlap[k, j])}
                         for k in range(n) if k != i and valid[k, j] and overlap[k, j] >= score-policy["ambiguity_margin_iou"]]
        pairs.append({"observation_index": int(i), "detection_index": int(j), "iou": score,
                      "status": "ambiguous" if alternatives else "matched_unreviewed", "alternatives": alternatives})
    used_o, used_d = {p["observation_index"] for p in pairs}, {p["detection_index"] for p in pairs}
    return pairs, [i for i in range(n) if i not in used_o], [i for i in range(m) if i not in used_d]


def infer(manifest_path, model_path, confidence, image_size):
    """Inference receives native images and detector settings only, never review labels."""
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    manifest = _read_json(manifest_path, "manifest")
    detector = PersonDetector(str(model_path.resolve()), confidence, image_size, "cpu")
    cache = {"schema_version": 1, "manifest_sha256": file_hash(manifest_path),
             "source_video_sha256": manifest["source"]["sha256"],
             "detector": {"checkpoint": str(model_path.resolve()), "checkpoint_sha256": file_hash(model_path),
                          "confidence": confidence, "image_size": image_size, "device": "cpu", "classes": [0],
                          "seed": 0, "threads": 1, "deterministic_algorithms": True},
             "versions": {p: importlib.metadata.version(p) for p in ("torch", "ultralytics", "opencv-python", "numpy", "scipy")},
             "platform": platform.platform(), "postfilter": "none_after_detector_person_class_confidence_and_builtin_nms", "frames": []}
    for f in manifest["frames"]:
        if not f["first_pass"]:
            continue
        path = manifest_path.parent / f["image"]
        if file_hash(path) != f["image_sha256"]:
            raise ValueError("Image changed before detection")
        image = cv2.imread(str(path))
        start = time.perf_counter()
        found = detector.detect_frame(image, f["frame_index"], f["timestamp_seconds"])
        elapsed = time.perf_counter()-start
        rows = sorted((asdict(d) for d in found), key=lambda d: (*d["bbox_xyxy"], -d["confidence"]))
        for i, row in enumerate(rows):
            row["detection_id"] = f"f{f['frame_index']}-d{i+1}"
        cache["frames"].append({"frame_index": f["frame_index"], "timestamp_seconds": f["timestamp_seconds"],
                                "image_sha256": f["image_sha256"], "inference_seconds": elapsed, "detections": rows})
        print(json.dumps({"frame": f["frame_index"], "detections": len(rows)}), flush=True)
    return cache


def validate_cache(cache, baseline, manifest_hash):
    if (cache.get("schema_version") != 1 or cache.get("manifest_sha256") != manifest_hash or
            cache.get("source_video_sha256") != baseline["provenance"]["source_video_sha256"]):
        raise ValueError("Detection cache manifest/source mismatch")
    if [f["frame_index"] for f in cache["frames"]] != [f["frame_index"] for f in baseline["frames"]]:
        raise ValueError("Detection cache frame list/order mismatch")
    for found, truth in zip(cache["frames"], baseline["frames"]):
        if found["timestamp_seconds"] != truth["timestamp_seconds"] or found["image_sha256"] != truth["image_sha256"]:
            raise ValueError("Detection cache time/image mismatch")
        ids = set()
        for d in found["detections"]:
            box = np.asarray(d["bbox_xyxy"], float)
            if (box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= truth["width"])
                    or not (0 <= box[1] < box[3] <= truth["height"]) or not 0 <= d["confidence"] <= 1 or d["class_id"] != 0
                    or d["frame_index"] != truth["frame_index"] or d["timestamp_seconds"] != truth["timestamp_seconds"]):
                raise ValueError("Invalid detection box/confidence/class/frame")
            if not isinstance(d["detection_id"], str) or d["detection_id"] in ids:
                raise ValueError("Duplicate or invalid detection ID")
            ids.add(d["detection_id"])


def compare_frame(frame, detections):
    out = copy.deepcopy(frame)
    players = out["players"]
    pairs, unmatched_o, unmatched_d = match_boxes(players, detections)
    out["detections"] = copy.deepcopy(detections)
    for d in out["detections"]:
        x1, _, x2, y2 = d["bbox_xyxy"]
        d["estimated_ground_pixel"] = {"x": (x1+x2)/2, "y": y2}
        d["association_status"] = "unmatched_needs_review"
    for p in players:
        p["r1"] = {"association_status": "unmatched", "positions": {}, "disagreement_metres": {},
                   "exclusion_reason": "no_image_space_match", "score_eligible": False}
    for pair in pairs:
        p, d = players[pair["observation_index"]], out["detections"][pair["detection_index"]]
        d["association_status"] = pair["status"]
        d["matched_observation_id"] = p["observation_id"]
        r = p["r1"]
        r.update(association_status=pair["status"], detection_id=d["detection_id"], match_iou=pair["iou"],
                 alternative_candidates=pair["alternatives"], ground_pixel=d["estimated_ground_pixel"], bbox_xyxy=d["bbox_xyxy"],
                 ground_point_method="bbox_bottom_centre", identity_team_source="manual_review_via_unreviewed_image_match")
        if pair["status"] == "ambiguous":
            r["exclusion_reason"] = "ambiguous_association"
            continue
        if not p["map_eligible"]:
            r["exclusion_reason"] = p.get("not_mapped_reason", "reference_ground_point_ineligible")
            continue
        r["exclusion_reason"] = None
        uv = [r["ground_pixel"][axis] for axis in ("x", "y")]
        r["ground_disagreement_px"] = float(np.linalg.norm(np.array(uv)-[p["ground_pixel"][axis] for axis in ("x", "y")]))
        for mode in MODES:
            fit = out["reference"]["fits"].get(mode, {})
            refpos = p["positions"].get(mode, {})
            if "model" not in fit or refpos.get("status") != "projected_provisional":
                r["positions"][mode] = {"status": "unavailable"}
                continue
            try:
                xy = image_to_pitch(fit["model"], [uv])[0]
                if not np.isfinite(xy).all():
                    raise ValueError("Nonfinite R1 projection")
                r["positions"][mode] = {"status": "projected_provisional", "x_m": float(xy[0]), "y_m": float(xy[1])}
                r["disagreement_metres"][mode] = float(np.linalg.norm(xy-[refpos["x_m"], refpos["y_m"]]))
            except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
                r["positions"][mode] = {"status": "invalid_projection", "reason": str(exc)}
    out["r1_counts"] = {
        "detections": len(detections), "reviewed_observations": len(players),
        "reviewed_players": sum(p["role"] == "player" for p in players),
        "eligible_ground_points": sum(p["map_eligible"] for p in players),
        "unambiguous_player_matches": sum(p["role"] == "player" and p["r1"]["association_status"] == "matched_unreviewed" for p in players),
        "ambiguous_player_matches": sum(p["role"] == "player" and p["r1"]["association_status"] == "ambiguous" for p in players),
        "unmatched_reviewed_players": sum(players[i]["role"] == "player" for i in unmatched_o),
        "matched_non_players": sum(players[pair["observation_index"]]["role"] != "player" for pair in pairs),
        "unmatched_detections_needing_review": len(unmatched_d),
    }
    out["r1_metrics"] = metrics(players, out["r1_counts"]["eligible_ground_points"])
    return out


def metrics(players, denominator):
    result = {}
    for mode in MODES:
        values = [p["r1"]["disagreement_metres"][mode] for p in players if mode in p["r1"]["disagreement_metres"]]
        result[mode] = {**stats(values), "eligible_ground_points": denominator,
                        "matched_projection_coverage": len(values)/denominator if denominator else None,
                        "within_metres": {str(t): sum(v <= t for v in values)/len(values) if values else None for t in (.5, 1., 2.)}}
    return result


def run(manifest_path, review_path, references_path, output, model, confidence=.25, image_size=960, cache_path=None):
    if output.exists():
        raise ValueError("Use a fresh R1 output directory")
    if not 0 < confidence <= 1 or image_size < 32:
        raise ValueError("Invalid detector settings")
    if cache_path is None and not model.is_file():
        raise ValueError("A local detector checkpoint is required; no automatic download")
    baseline = build_reference(manifest_path, review_path, references_path, output / "reference")
    _write_json_atomic(output / "protocol.json", {"matching": MATCHING, "confidence": confidence,
        "image_size": image_size, "model": str(model), "ground_point": "bbox_bottom_centre",
        "cache_replay": str(cache_path) if cache_path else None, "status": "frozen_before_detection_and_comparison"})
    cache = _read_json(cache_path, "detection cache") if cache_path else infer(manifest_path, model, confidence, image_size)
    validate_cache(cache, baseline, file_hash(manifest_path))
    _write_json_atomic(output / "detections.json", cache)
    result = copy.deepcopy(baseline)
    result.update(variant="R1_vs_R0", kind="manual_reference_detection_comparison", matching_policy=MATCHING,
                  detector=cache["detector"], association_review_pending=True, automatic_teams_evaluated=False,
                  limitations=["Same provisional manual pitch fit for R0 and R1; not independent physical accuracy",
                               "Image-space matches require manual confirmation, especially at scrums",
                               "Unmatched detections may be spectators, officials, duplicates, or unannotated players; not automatically false positives",
                               "Reviewed inventories and unresolved groups do not establish complete visible-player recall",
                               "Six sparse frames; no tracking, identity continuity or automatic team classification evaluated"])
    result["policy"]["automatic_predictions_used"] = True
    result["policy"]["manual_ground_points_only"] = False
    result["policy"]["hidden_points_inferred"] = False
    result["provenance"]["r0_positions_sha256"] = file_hash(output / "reference" / "positions.json")
    result["provenance"]["detections_sha256"] = file_hash(output / "detections.json")
    result["provenance"]["r1_implementation_sha256"] = file_hash(__file__)
    result["frames"] = [compare_frame(f, d["detections"]) for f, d in zip(baseline["frames"], cache["frames"])]
    result["aggregate_counts"] = {k: sum(f["r1_counts"][k] for f in result["frames"]) for k in result["frames"][0]["r1_counts"]}
    result["aggregate_metrics"] = metrics([p for f in result["frames"] for p in f["players"]], result["aggregate_counts"]["eligible_ground_points"])
    _write_json_atomic(output / "comparison.json", result)
    manifest = _read_json(manifest_path, "manifest")
    images = {str(f["frame_index"]): "data:image/png;base64," + base64.b64encode((manifest_path.parent / f["image"]).read_bytes()).decode("ascii")
              for f in manifest["frames"] if f["first_pass"]}
    template = Path(__file__).with_name("positioning_map.html").read_text(encoding="utf-8")
    data = json.dumps({"map": result, "images": images}, allow_nan=False).replace("<", "\\u003c")
    (output / "index.html").write_text(template.replace("__MAP_DATA__", data), encoding="utf-8")
    lines = ["# R1 versus R0: provisional diagnostic", "", "Same manual pitch fit; automatic box-bottom centres versus manual ground clicks.",
             "No approved accuracy gates. Image-space associations are not yet human-confirmed. Team/identity labels are manual, not predicted.", "",
             "| Seconds | Person detections | Unmatched reviewed players | Ambiguous player matches | Compared / eligible | Median / P95 (m), fixed camera |",
             "| --- | --- | --- | --- | --- | --- |"]
    for f in result["frames"]:
        c, v = f["r1_counts"], f["r1_metrics"]["fixed_position"]
        error = f"{v['median']:.3f} / {v['p95']:.3f}" if v["count"] else "unavailable"
        lines.append(f"| {f['timestamp_seconds']} | {c['detections']} | {c['unmatched_reviewed_players']} | {c['ambiguous_player_matches']} | {v['count']} / {v['eligible_ground_points']} | {error} |")
    lines += ["", "[Open comparison](index.html)", "", *["- "+s for s in result["limitations"]]]
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "review", "references", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("yolov8n.pt"))
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--detections", type=Path, help="Replay an existing raw detection cache without inference")
    args = parser.parse_args()
    try:
        result = run(args.manifest, args.review, args.references, args.output_dir, args.model, args.confidence, args.image_size, args.detections)
        print(json.dumps({"status": result["status"], "counts": result["aggregate_counts"], "metrics": result["aggregate_metrics"], "viewer": str(args.output_dir / "index.html")}))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2
    except RuntimeError as exc:
        print(json.dumps({"status": "runtime_failure", "message": str(exc)}))
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
