"""Standalone landmark-review dashboard for ONE historical-annotation frame.

Never touches the training corpus, splits or dashboard-38: it builds a scratch one-frame
collection and renders the existing pitch dashboard template over it. Downloaded review JSON
applies only to this scratch collection (not to the canonical corpus).
usage: python scripts/build_single_frame_review.py <annotation.json> <record_index> <out_dir>
"""
import copy
import json
import sys
from pathlib import Path

from videoanalyst.auto_calibration import _write_json_atomic, export_frames
from videoanalyst.pitch_collection import review_payload

ROOT = Path(__file__).resolve().parents[1]


def main(annotation, index, out):
    annotation, out = Path(annotation).resolve(), Path(out).resolve()
    if out.exists():
        raise SystemExit("Use a fresh output directory")
    data = json.loads(annotation.read_text(encoding="utf-8"))
    row = data["calibrations"][int(index)]
    points = copy.deepcopy(row["landmarks_used"])
    for p in points:
        p["training_labels"] = {"manually_clicked": True, "in_usable_frame": True, "player_obstructed": None,
                                "manual_provenance": "historical_annotation_unreviewed"}
    anchor = {"frame_index": row["frame_index"], "frame_time_seconds": row["frame_time_seconds"], "intersections": points,
              "homography": copy.deepcopy(row["homography"]), "internal_fit_rms_metres": row["rms_reprojection_error"],
              "selected_x_lines": row.get("selected_x_lines", []), "selected_y_lines": row.get("selected_y_lines", []),
              "image_alignment_reviewed": False,
              "selection_provenance": {"source_file": str(annotation.relative_to(ROOT)), "record_index": int(index)}}
    corpus = {"schema_version": 1, "corpus_id": "scratch-single-frame-review", "source_video": data["video_path"],
              "coordinate_system": data["coordinate_system"], "anchors": [anchor]}
    out.mkdir(parents=True)
    export_frames(ROOT / data["video_path"].replace("\\", "/"), [anchor], out / "frames")
    _write_json_atomic(out / "corpus.json", corpus)
    _write_json_atomic(out / "source.json", {"schema_version": 1, "project_root": ".", "anchor_corpus": "corpus.json",
                       "frames_manifest": "frames/manifest.json", "splits": {"review_only": [row["frame_index"]]}})
    config = {"schema_version": 2, "project_root": ".", "expected_frames": 1,
              "sources": [{"video_id": "seg1-review", "config": "source.json"}]}
    _write_json_atomic(out / "collection.json", config)
    payload = review_payload(out / "collection.json", out)
    payload["curve"] = {"status": "not_applicable_single_frame_review", "trials": [], "results": [],
                        "fixed_validation_ids": [], "manifest_sha256": None}
    payload["historical_smoke"] = None
    template = (ROOT / "src/videoanalyst/pitch_dashboard.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(template.replace("__COLLECTION_DATA__", json.dumps(payload).replace("<", "\u003c")), encoding="utf-8")
    print(json.dumps({"frames": 1, "points": len(points), "viewer": str(out / "index.html")}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
