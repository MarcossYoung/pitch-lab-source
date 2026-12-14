"""Build an evaluation-only manifest for a locked test_holdout match from the labeling-app corpus.

Writes a manifest with a single "test" split using the class list of an existing training manifest.
It refuses matches whose registry role is not test_holdout, so training data cannot be built here.
It reads labels but runs no model and scores nothing.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-root", type=Path, default=Path("output/labeling_app"))
    ap.add_argument("--match", default="oldglory")
    ap.add_argument("--class-manifest", type=Path, default=Path("output/pitch_detector/dataset-38/manifest.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("output/pitch_detector/oldglory-holdout"))
    args = ap.parse_args()
    registry = json.loads((args.app_root / "registry.json").read_text(encoding="utf-8"))
    if registry["matches"][args.match]["role"] != "test_holdout":
        raise SystemExit("Refusing: match role is not test_holdout")
    corpus = json.loads((args.app_root / "corpora" / f"{args.match}.manual-anchors.json").read_text(encoding="utf-8"))
    classes = json.loads(args.class_manifest.read_text(encoding="utf-8"))["classes"]
    ids = {n: i for i, n in enumerate(classes)}
    frames = {}
    for p in (args.app_root / "matches" / args.match / "frames").rglob("*.png"):
        frames[int(p.stem.rsplit("-f", 1)[1])] = p
    usable = {u["frame_index"] for u in corpus["unusable_frames"]}
    samples = []
    for a in corpus["anchors"]:
        if a["frame_index"] in usable:
            continue
        path = frames[a["frame_index"]].resolve()
        if sha(path) != a["image_sha256"]:
            raise SystemExit(f"image hash mismatch {a['frame_index']}")
        h, w = cv2.imread(str(path)).shape[:2]
        labels = []
        for p in a["intersections"] + a.get("position_unknown_points", []):
            t = p["training_labels"]
            ok = t["manually_clicked"] is True and t["in_usable_frame"] is True and t["player_obstructed"] is False
            labels.append({"class_id": ids[p["name"]], "name": p["name"], "pixel": p["pixel"],
                           "supervised": ok, "ignore_reason": None if ok else "obstructed_or_unreviewed",
                           "pitch_known": p.get("pitch") is not None})
        samples.append({"frame_index": a["frame_index"], "frame_time_seconds": a["frame_time_seconds"],
                        "image": str(path), "image_sha256": a["image_sha256"], "width": w, "height": h,
                        "labels": labels})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split = args.output_dir / "test.json"
    split.write_text(json.dumps({"schema_version": 2, "split": "test", "classes": classes, "samples": samples}, indent=1),
                     encoding="utf-8")
    manifest = {"schema_version": 2, "task": "sparse_named_pitch_keypoints", "classes": classes,
                "policy": {"role": "test_holdout_grading_only", "never_train": True,
                           "match": args.match, "corpus_sha256": sha(args.app_root / "corpora" / f"{args.match}.manual-anchors.json")},
                "splits": {"test": {"path": "test.json", "sha256": sha(split)}}}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    sup = [l for s in samples for l in s["labels"] if l["supervised"]]
    print(len(samples), "frames", len(sup), "supervised points")
    train = json.loads(Path("output/pitch_detector/dataset-38/manifest.json").read_text())["summary"]["train"]["class_support"]
    print("holdout points with no training support:", sum(1 for l in sup if l["name"] not in train))


main()
