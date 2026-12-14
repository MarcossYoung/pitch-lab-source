"""Development camera comparison using setup-only feature transfer, not player truth."""
from __future__ import annotations

import argparse
import copy
import json
import platform
from pathlib import Path
from importlib.metadata import version

import cv2
import numpy as np

from .auto_calibration import _read_json, _write_json_atomic, estimate_image_transform, validate_corpus
from .camera_calibration import fit_setup, fit_frame, observations
from .camera_model import image_to_pitch, legacy_homography, _project_h
from .pitch_dataset import digest


def validate_split(setup, scored, reserved=()):
    for ids in (setup, scored):
        if not ids or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Frame lists must be distinct nonnegative integer IDs")
    if set(setup) & set(scored):
        raise ValueError("Setup frames must never be scored frames")
    if (set(setup) | set(scored)) & set(reserved):
        raise ValueError("Reserved test frames must not be used by this development benchmark")


def usable(frame):
    result = copy.deepcopy(frame)
    result["intersections"] = [p for p in frame["intersections"] if
        p.get("training_labels", {}).get("manually_clicked") is True and
        p.get("training_labels", {}).get("in_usable_frame") is True and
        p.get("training_labels", {}).get("player_obstructed") is False]
    return result


def predict_target(session, setup, images, target_index, target_time, target_image, settings):
    """No target clicks argument: both fits consume identical transferred setup clicks."""
    if target_index in session["setup_frame_indices"]:
        raise ValueError("Target/setup leakage")
    attempts = []
    for source in sorted(setup, key=lambda f: (abs(f["frame_time_seconds"]-target_time), f["frame_index"])):
        transform, info = estimate_image_transform(images[source["frame_index"]], target_image,
            maximum_features=5000, ratio_test=.75, ransac_threshold_px=4., minimum_matches=12, settings=settings)
        attempt = {"source_frame_index": source["frame_index"], "transfer": info}
        attempts.append(attempt)
        if transform is None:
            continue
        _, uv = observations(source)
        try:
            target_uv = _project_h(uv, transform)
        except ValueError as exc:
            attempt["reason"] = str(exc)
            continue
        h, w = target_image.shape[:2]
        mask = (target_uv[:, 0]>=0)&(target_uv[:, 0]<w)&(target_uv[:, 1]>=0)&(target_uv[:, 1]<h)
        if int(mask.sum()) < 4:
            attempt["reason"] = "fewer_than_four_transferred_points_in_image"
            continue
        evidence = {"frame_index": target_index, "frame_time_seconds": target_time, "intersections": [
            {"name": p["name"], "pitch": p["pitch"], "pixel": {"x": float(q[0]), "y": float(q[1])}}
            for p, q, keep in zip(source["intersections"], target_uv, mask) if keep]}
        models, failures = {}, {}
        try:
            pitch, pixels = observations(evidence)
            H, _ = cv2.findHomography(pitch, pixels, 0)
            models["legacy_homography"] = legacy_homography(H, frame_index=target_index,
                timestamp_seconds=target_time, image_size=[w, h],
                provenance={"source_frame_index": source["frame_index"], "target_manual_clicks_used": False})
        except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
            failures["legacy_homography"] = str(exc)
        try:
            models["fixed_position"] = fit_frame(session, evidence, source_frame_index=source["frame_index"],
                provenance={"mode": "setup_assisted_feature_transfer", "target_manual_clicks_used": False})
        except ValueError as exc:
            failures["fixed_position"] = str(exc)
        # First usable shared evidence, not the model/truth that scores best.
        return {"frame_index": target_index, "models": models, "failures": failures,
                "attempts": attempts, "evidence": evidence}
    return {"frame_index": target_index, "models": {}, "failures": {"both": "no_accepted_setup_transfer"},
            "attempts": attempts, "evidence": None}


def summary(errors, eligible):
    return {"eligible_points": eligible, "projected_points": len(errors),
        "coverage": len(errors)/eligible if eligible else None,
        "median_metres": float(np.median(errors)) if errors else None,
        "p95_metres": float(np.percentile(errors, 95)) if errors else None}


def score(predictions, truth):
    errors = {k: [] for k in ("legacy_homography", "fixed_position")}
    paired = {k: [] for k in errors}
    frames, total = [], 0
    for prediction in predictions:
        target = usable(truth[prediction["frame_index"]])
        total += len(target["intersections"])
        frame_errors = {k: [] for k in errors}
        for point in target["intersections"]:
            point_errors = {}
            for mode, model in prediction["models"].items():
                try:
                    q = image_to_pitch(model, [[point["pixel"]["x"], point["pixel"]["y"]]])[0]
                    err = float(np.linalg.norm(q-[point["pitch"]["x"], point["pitch"]["y"]]))
                    errors[mode].append(err)
                    frame_errors[mode].append(err)
                    point_errors[mode] = err
                except (ValueError, np.linalg.LinAlgError):
                    pass
            if len(point_errors) == 2:
                for mode in paired:
                    paired[mode].append(point_errors[mode])
        frames.append({"frame_index": target["frame_index"], "metrics": {
            k: summary(v, len(target["intersections"])) for k, v in frame_errors.items()}})
    return {"all_eligible": {k: summary(v, total) for k, v in errors.items()},
            "jointly_projectable": {k: summary(v, total) for k, v in paired.items()}, "frames": frames}


def run(config_path, output_dir):
    config_path, output = Path(config_path).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Use a fresh output directory")
    config = _read_json(config_path, "camera config")
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported camera benchmark config version")
    root = (config_path.parent / config["project_root"]).resolve()
    split_path = root / config["detector_split_config"]
    split_config = _read_json(split_path, "split config")
    split_root = (split_path.parent / split_config["project_root"]).resolve()
    if (split_root / split_config["anchor_corpus"]).resolve() != (root / config["anchor_corpus"]).resolve():
        raise ValueError("Detector split config belongs to a different corpus")
    splits = split_config["splits"]
    validate_split(config["setup_frame_indices"], config["scored_frame_indices"], splits["test"])
    if not set(config["setup_frame_indices"] + config["scored_frame_indices"]) <= set(splits["train"]):
        raise ValueError("This development comparison only uses existing training frames")
    corpus_path = root / config["anchor_corpus"]
    corpus = _read_json(corpus_path, "corpus")
    validate_corpus(corpus)
    by_id = {f["frame_index"]: f for f in corpus["anchors"]}
    selected = config["setup_frame_indices"] + config["scored_frame_indices"]
    if not set(selected) <= set(by_id):
        raise ValueError("Missing requested frame in corpus")
    frames_path = root / config["frames_manifest"]
    manifest = _read_json(frames_path, "frames manifest")
    if (root / manifest["source_video"]).resolve() != (root / corpus["source_video"]).resolve():
        raise ValueError("Clean-frame manifest source video mismatch")
    entries = {f["frame_index"]: f for f in manifest["frames"]}
    if len(entries) != len(manifest["frames"]):
        raise ValueError("Duplicate clean-frame identities")
    images, image_hashes = {}, {}
    size = [corpus["video_metadata"]["width"], corpus["video_metadata"]["height"]]
    for index in selected:
        entry = entries[index]
        if (not np.isclose(entry["frame_time_seconds"], by_id[index]["frame_time_seconds"], rtol=0., atol=1e-6)
                or [entry["width"], entry["height"]] != size):
            raise ValueError("Clean-frame timestamp or dimensions mismatch")
        path = frames_path.parent / entry["path"]
        if digest(path) != entry["sha256"] or entry.get("contains_overlays") is not False:
            raise ValueError("Clean-frame hash or overlay flag mismatch")
        image = cv2.imread(str(path))
        if image is None or list(image.shape[1::-1]) != size:
            raise ValueError("Image dimensions/read mismatch")
        images[index], image_hashes[str(index)] = image, entry["sha256"]
    cv2.setNumThreads(1)
    setup = [usable(by_id[i]) for i in config["setup_frame_indices"]]
    session = fit_setup(setup, size, session_id=config["session_id"], video_id=corpus["corpus_id"],
                        pitch_model_id=config["pitch_model_id"])
    session["source_video"] = corpus["source_video"]
    session["coordinate_system"] = copy.deepcopy(corpus["coordinate_system"])
    session["provenance"] = {"anchor_corpus_sha256": digest(corpus_path), "config_sha256": digest(config_path),
                             "frames_manifest_sha256": digest(frames_path), "split_config_sha256": digest(split_path)}
    output.mkdir(parents=True)
    _write_json_atomic(output / "session.json", session)
    predictions = []
    for index in config["scored_frame_indices"]:
        prediction = predict_target(session, setup, images, index, by_id[index]["frame_time_seconds"],
                                    images[index], config.get("transfer_settings", {}))
        predictions.append(prediction)
        _write_json_atomic(output / "predictions.json", {"frames": predictions})
        print(json.dumps({"frame_index": index, "fitted_modes": list(prediction["models"])}), flush=True)
    # Only now score the withheld target clicks; setup frames have never entered this list.
    report = {"status": "completed_not_quality_approved", "scope": "held_out_pitch_landmarks_not_player_accuracy",
        "setup_frames_n": len(setup), "setup_frame_indices": config["setup_frame_indices"],
        "setup_click_count": session["setup_click_count"], "setup_time_seconds": None,
        "manual_interventions_after_setup": 0, "scored_frame_indices": config["scored_frame_indices"],
        "reserved_test_used": False, "setup_frames_scored": False, "pixel_only_autonomy": False,
        "inference_policy": "offline_setup_assisted_not_causal", "validation_frames_used": False,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
                     "scipy": version("scipy"), "opencv_threads": cv2.getNumThreads()},
        "provenance": {**session["provenance"], "frame_image_hashes": image_hashes,
            "source_sha256": {n: digest(Path(__file__).with_name(n)) for n in
                ("camera_model.py", "camera_calibration.py", "camera_benchmark.py", "auto_calibration.py")}},
        "metrics": score(predictions, by_id),
        "limitations": ["development frames with prior detector/development exposure", "no player ground-point truth",
            "feature transfer itself uses a homography and can fail", "shared k1 across zoom is an assumption",
            "physical plausibility is not calibration-quality approval", "no temporal smoothing or player tracking evaluated",
            "setup can include frames later than the target; not a causal online evaluation",
            "nearby setup and scored frames are not temporally independent generalization evidence"]}
    _write_json_atomic(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.config, args.output_dir)
        print(json.dumps({"status": result["status"], "metrics": result["metrics"]["all_eligible"]}, indent=2))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"status": "invalid_input_or_unidentifiable_setup", "message": str(exc)}))
        return 2
    except Exception as exc:
        print(json.dumps({"status": "runtime_failure", "message": str(exc)}))
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
