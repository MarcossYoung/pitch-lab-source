"""Create the Old Glory match and its two frame sets through the labeling app's own registry code (no hand-edited files).

Run from the project root:  ./.venv/Scripts/python.exe scripts/setup_labeling_oldglory.py --root output/labeling_app
Safe to re-run: steps that already exist are reported and skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from videoanalyst.labeling_app.common import AppError, Context
from videoanalyst.labeling_app.frames import import_open_frames, sample_window
from videoanalyst.labeling_app.registry import create_match, load_registry

MATCH = {"id": "oldglory", "video_path": "data/OldGloryVSMiamiSharks/20250419_OldGloryDC_v_MiamiSharks_Cam1_Wide.mp4",
         "filmer": "unknown", "ground": "Old Glory DC (natural grass)", "role": "test_holdout",
         "pitch_length_m": "unknown", "pitch_width_m": "unknown", "in_goal_depth_a_m": "unknown",
         "in_goal_depth_b_m": "unknown",
         "notes": "Candidate unseen match for G2. Pitch test clicks here are grading data, never training data."}
SET_A = {"set_id": "development-trial", "label": "Development trial 2400-2430 s", "start_seconds": 2400,
         "end_seconds": 2430, "step_seconds": 3, "grading": False, "development_only": True,
         "restrictions": ["never_a_g3_test_clip"],
         "purpose": "DEVELOPMENT data for trying the tool (play-period time). This window must never be used as a G3 test clip."}
SET_B = {"set_id": "detection-open", "label": "Detection test set: open frames",
         "manifest_path": "benchmark/detection_testset_oldglory/manifest.json", "video_key": "oldglory",
         "grading": True, "development_only": False,
         "restrictions": ["grading_clicks_never_train"],
         "purpose": "Ground calibration clicks for the OPEN frames of detection-testset-oldglory-v1. Grading data, blind."}


def step(label, action):
    try:
        result = action()
        print(f"{label}: created", json.dumps(result, default=str)[:200])
    except AppError as exc:
        print(f"{label}: skipped ({exc.status} {exc.message})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    ctx = Context(args.root, args.project_root)
    ctx.root.mkdir(parents=True, exist_ok=True)
    step("match", lambda: {k: v for k, v in create_match(ctx, MATCH).items() if k in ("id", "role", "video")})
    step("set A", lambda: {"frames": len(sample_window(ctx, "oldglory", SET_A)["frames"])})
    step("set B", lambda: {"frames": len(import_open_frames(ctx, "oldglory", SET_B)["frames"])})
    match = load_registry(ctx)["matches"]["oldglory"]
    print({s["id"]: len(s["frames"]) for s in match["sets"].values()}, "hash source:", match["video"]["sha256_source"])


if __name__ == "__main__":
    main()
