"""Build a provisional R0 player map from manual review and diagnostic references."""
from __future__ import annotations

import argparse
import base64
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from .auto_calibration import _read_json, _write_json_atomic
from .camera_model import image_to_pitch
from .positioning_review import file_hash, validate_review

MODES = ("fixed_position", "legacy_homography")


def project_players(review_frame, reference, pitch):
    """Preserve every observation and reason; never infer hidden ground points."""
    support = [p["pixel"] for p in reference["point_legend"] if p["included"]]
    hull = (cv2.convexHull(np.array([[p["x"], p["y"]] for p in support], np.float32))
            if len(support) >= 3 else None)
    rows = []
    for player in review_frame["players"]:
        row = copy.deepcopy(player)
        row.update(positions={}, outside_landmark_support=None, map_eligible=False)
        if review_frame["frame_status"] != "usable":
            row["not_mapped_reason"] = "frame_not_usable"
        elif player["role"] != "player":
            row["not_mapped_reason"] = "non_player_role"
        elif player["ground_status"] != "visible" or player["ground_pixel"] is None:
            row["not_mapped_reason"] = "ground_" + player["ground_status"]
        else:
            row["map_eligible"] = True
            uv = [player["ground_pixel"][axis] for axis in ("x", "y")]
            if hull is not None:
                row["outside_landmark_support"] = cv2.pointPolygonTest(hull, tuple(uv), False) < 0
            for mode in MODES:
                fit = reference["fits"].get(mode, {})
                if "model" not in fit:
                    row["positions"][mode] = {"status": "unavailable", "reason": fit.get("failure", "missing_reference")}
                    continue
                try:
                    xy = image_to_pitch(fit["model"], [uv])[0]
                    if not np.isfinite(xy).all():
                        raise ValueError("Nonfinite position")
                    length, width = pitch["playing_area_length_m"], pitch["playing_area_width_m"]
                    row["positions"][mode] = {
                        "status": "projected_provisional", "x_m": float(xy[0]), "y_m": float(xy[1]),
                        "outside_playing_area": not (0 <= xy[0] <= length and 0 <= xy[1] <= width),
                    }
                except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
                    row["positions"][mode] = {"status": "invalid_projection", "reason": str(exc)}
        rows.append(row)
    return rows


def build(manifest_path, review_path, reference_path, output_dir):
    manifest_path, review_path, reference_path, output = map(Path, (manifest_path, review_path, reference_path, output_dir))
    if output.exists():
        raise ValueError("Use a fresh output directory; existing outputs are never overwritten")
    manifest = _read_json(manifest_path, "manifest")
    review = _read_json(review_path, "review")
    reference = _read_json(reference_path, "pitch references")
    manifest_hash = file_hash(manifest_path)
    summary = validate_review(review, manifest, manifest_hash)
    if reference.get("schema_version") != 1 or reference.get("manifest_sha256") != manifest_hash:
        raise ValueError("Pitch references do not match this manifest")
    if reference.get("review_sha256") != file_hash(review_path):
        raise ValueError("Review changed since reference diagnostics; rerun diagnostics with this review")
    root = (manifest_path.parent / manifest["project_root"]).resolve()
    if reference.get("source_hashes") != manifest["provenance"]["inputs"]:
        raise ValueError("Reference source provenance differs from frozen manifest")
    for source in manifest["provenance"]["inputs"]:
        if file_hash(root / source["path"]) != source["sha256"]:
            raise ValueError(f"Frozen input changed: {source['path']}")
    config = _read_json(root / manifest["provenance"]["inputs"][0]["path"], "review config")
    camera_path = root / config["camera_config"]
    camera_config = _read_json(camera_path, "camera config")
    corpus = _read_json(camera_path.parent / camera_config["project_root"] / camera_config["anchor_corpus"], "pitch corpus")
    pitch = corpus["coordinate_system"]
    refs = {f["frame_index"]: f for f in reference["frames"]}
    if len(refs) != len(reference["frames"]):
        raise ValueError("Duplicate reference frames")
    expected = {f["frame_index"] for f in manifest["frames"] if f["first_pass"]}
    if set(refs) != expected or expected.intersection(manifest["setup_frame_indices"]):
        raise ValueError("Reference frames must exactly match non-setup first-pass selection")
    reviewed = {f["frame_index"]: f for f in review["frames"]}
    frames, images = [], {}
    for target in manifest["frames"]:
        if not target["first_pass"]:
            continue
        index = target["frame_index"]
        ref, labels = refs[index], reviewed[index]
        if abs(ref["timestamp_seconds"] - target["timestamp_seconds"]) > 1e-6:
            raise ValueError("Reference timestamp mismatch")
        for mode in MODES:
            model = ref["fits"].get(mode, {}).get("model")
            if model and (model["frame_index"] != index or model["image_size"] != [target["width"], target["height"]]
                          or abs(model["timestamp_seconds"] - target["timestamp_seconds"]) > 1e-6):
                raise ValueError("Reference model frame/time/dimensions mismatch")
        path = manifest_path.parent / target["image"]
        if file_hash(path) != target["image_sha256"]:
            raise ValueError("Source image hash changed")
        image = cv2.imread(str(path))
        if image is None or list(image.shape[1::-1]) != [target["width"], target["height"]]:
            raise ValueError("Source image dimensions mismatch")
        images[str(index)] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        rows = project_players(labels, ref, pitch)
        counts = {"observations": len(rows), "eligible_ground_points": sum(r["map_eligible"] for r in rows),
                  "outside_landmark_support": sum(r["outside_landmark_support"] is True for r in rows)}
        for mode in MODES:
            counts[mode] = sum(r["positions"].get(mode, {}).get("status") == "projected_provisional" for r in rows)
        frames.append({"frame_index": index, "timestamp_seconds": target["timestamp_seconds"],
                       "width": target["width"], "height": target["height"], "image_sha256": target["image_sha256"],
                       "inventory_complete": labels["inventory_complete"], "frame_status": labels["frame_status"],
                       "unresolved_groups": labels["unresolved_groups"], "notes": labels["notes"],
                       "reference": copy.deepcopy(ref), "players": rows, "counts": counts})
    payload = {"schema_version": 1, "kind": "manual_reference_player_map", "variant": "R0",
               "status": "completed_not_quality_approved", "default_mode": "fixed_position",
               "reference_approved": False, "score_eligible": False, "pitch": pitch,
               "teams": manifest["teams"], "review_summary": summary, "frames": frames,
               "scope": {"manifest_frames": len(manifest["frames"]), "mapped_frames": len(frames),
                         "omitted_frame_indices": [f["frame_index"] for f in manifest["frames"] if not f["first_pass"]],
                         "omission_reason": "outside_initial_six_frame_reference_selection"},
               "policy": {"manual_ground_points_only": True, "hidden_points_inferred": False,
                          "smoothing": False, "interpolation": False, "off_pitch_clamping": False,
                          "automatic_predictions_used": False, "model_selection": "fixed_position_default_for_all_frames_homography_sensitivity_only"},
               "provenance": {"manifest_sha256": manifest_hash, "review_sha256": file_hash(review_path),
                              "reference_report_sha256": file_hash(reference_path), "source_video_sha256": manifest["source"]["sha256"],
                              "implementation_sha256": file_hash(__file__),
                              "template_sha256": file_hash(Path(__file__).with_suffix(".html"))}}
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    embedded = json.dumps({"map": payload, "images": images}, allow_nan=False).replace("<", "\\u003c")
    output.mkdir(parents=True)
    _write_json_atomic(output / "positions.json", payload)
    (output / "index.html").write_text(template.replace("__MAP_DATA__", embedded), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = build(args.manifest, args.review, args.references, args.output_dir)
        print(json.dumps({"status": result["status"], "frames": len(result["frames"]),
                          "projected_observations": sum(f["counts"]["fixed_position"] for f in result["frames"]),
                          "viewer": str(args.output_dir / "index.html")}))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input", "message": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
