"""Place tracked boxes on the pitch and classify them against the pitch boundary.

Ground point = bottom centre of the box (the repository's R1 convention), mapped through that frame's camera (clip_camera output).
Only frames whose camera status is `anchor` or `propagated` get a position; everything else is reported as unavailable, never held.
Boundary states reuse pitch_filter.region (inside / near_boundary / outside with a margin, default 2 m). The camera used for a frame is a
single chained model, so the "two models must agree" rule used for stills is not available here; `outside` is advisory and nothing is deleted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .clip_camera import project
from .pitch_filter import pitch_bounds, region

USABLE = ("anchor", "propagated", "propagated_noisy_anchors")


def native_frame(timestamp_seconds, clip_start_seconds, first_frame, fps):
    return first_frame + int(round((timestamp_seconds - clip_start_seconds) * fps))


def sample_frame_numbers(manifest, cameras_file):
    """{sample index: native frame} from the ingest manifest, which records exactly which read each tracked picture came from.

    Refuses a camera file whose chain may number frames differently: its chain must have sought to the ingest seek, or `clip_camera
    calibrate --frames-manifest` must have checked the numbering against the sample images."""
    ingest_seek = int(round(manifest["start_seconds"] * manifest["metadata"]["fps"]))
    checked = (cameras_file.get("anchor_placement") or {}).get("ingest_sample_check")
    seek = cameras_file.get("chain_seek_frame", cameras_file.get("first_frame"))
    if not checked and seek != ingest_seek:
        raise ValueError(f"The camera chain sought to frame {seek}, the ingest to {ingest_seek}, and the numbering was not checked; "
                         "rerun clip_camera calibrate with --frames-manifest")
    return {int(f["sample_index"]): int(f["source_frame_index"]) for f in manifest["frames"]}


def foot_pixel(bbox):
    return ((bbox[0] + bbox[2]) / 2.0, float(bbox[3]))


def position_tracks(rows, cameras, bounds, clip_start_seconds, first_frame, fps, margin=2.0, sample_frames=None):
    """rows: tracker observations (timestamp_seconds, bbox_xyxy, ...). cameras: clip_camera frames dict keyed by native frame (str).
    With `sample_frames` ({sample index: native frame}) a row's frame comes from its frame_index; otherwise it is computed from its time."""
    out = []
    for r in rows:
        item = dict(r)
        frame = (sample_frames[r["frame_index"]] if sample_frames is not None
                 else native_frame(r["timestamp_seconds"], clip_start_seconds, first_frame, fps))
        cam = cameras.get(str(frame))
        item["native_frame"] = frame
        item["foot_pixel"] = list(foot_pixel(r["bbox_xyxy"]))
        if cam is None or cam["status"] not in USABLE or cam.get("pitch_to_pixel") is None:
            item.update(position_status="unavailable", camera_status=None if cam is None else cam["status"], x_m=None, y_m=None, pitch_state="uncertain", clearance_m=None)
        else:
            xy = project(np.linalg.inv(np.asarray(cam["pitch_to_pixel"], float)), [item["foot_pixel"]])[0]
            if not np.isfinite(xy).all():
                item.update(position_status="unavailable", camera_status=cam["status"], x_m=None, y_m=None, pitch_state="uncertain", clearance_m=None)
            else:
                state, clearance = region((float(xy[0]), float(xy[1])), bounds, margin)
                item.update(position_status="projected", camera_status=cam["status"], x_m=float(xy[0]), y_m=float(xy[1]), pitch_state=state, clearance_m=clearance)
        out.append(item)
    return out


BOUNDARY_SHARE = 0.90      # share of a track's observations that must be near the boundary or outside
BOUNDARY_MIN_OBS = 10      # at 5 fps this is 2 s
REFEREE_SHARE = 0.50       # share of a track's observations the detector must call referee (per-frame calls flicker: stray 1-6 frame referee boxes on player tracks)
REFEREE_MIN_OBS = 5
BOUNDARY_MAX_EXTENT_M = 3.0  # 95th percentile distance from the track's median position: a person standing, not running along the line


def classify_roles(rows):
    """Adds `role_hint` per observation: 'touchline_person' for a track that stays on/near the boundary and barely moves (officials, bench, staff,
    ball boys), 'contact_group' for observations cut as contact, else 'pitch_participant'. Advisory only; positions are kept."""
    by_track = {}
    for r in rows:
        by_track.setdefault(r["track_id"], []).append(r)
    static_boundary = set()
    for tid, rs in by_track.items():
        pos = [(r["x_m"], r["y_m"]) for r in rs if r["position_status"] == "projected"]
        if len(rs) < BOUNDARY_MIN_OBS or len(pos) < BOUNDARY_MIN_OBS:
            continue
        near = sum(r["pitch_state"] in ("near_boundary", "outside") for r in rs) / len(rs)
        pts = np.asarray(pos)
        extent = float(np.percentile(np.linalg.norm(pts - np.median(pts, axis=0), axis=1), 95))
        if near >= BOUNDARY_SHARE and extent <= BOUNDARY_MAX_EXTENT_M:
            static_boundary.add(tid)
    referee_tracks = {tid for tid, rs in by_track.items()
                      if len(rs) >= REFEREE_MIN_OBS and sum(r.get("class_id") == 1 for r in rs) / len(rs) >= REFEREE_SHARE}
    out = []
    for r in rows:
        item = dict(r)
        item["role_hint"] = ("touchline_person" if r["track_id"] in static_boundary else "contact_group" if r.get("identity_state") == "contact"
                             else "referee" if r["track_id"] in referee_tracks else "pitch_participant")
        out.append(item)
    return out


def roles_without_camera(rows):
    """Role hints for a team run with no camera: every position is unavailable, so no touchline person can be found."""
    return classify_roles([{**r, "position_status": "unavailable", "pitch_state": "uncertain", "x_m": None, "y_m": None} for r in rows])


def summarize(rows):
    states = {}
    for r in rows:
        states[r["pitch_state"]] = states.get(r["pitch_state"], 0) + 1
    roles = {}
    for r in rows:
        if "role_hint" in r:
            roles[r["role_hint"]] = roles.get(r["role_hint"], 0) + 1
    return {"observations": len(rows), "projected": sum(r["position_status"] == "projected" for r in rows), "pitch_state": states, "role_hint": roles}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tracks", type=Path, required=True); p.add_argument("--cameras", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames-manifest", type=Path, help="ingest manifest of the tracked samples; preferred over computing frames from times")
    p.add_argument("--clip-start-seconds", type=float); p.add_argument("--first-frame", type=int)
    p.add_argument("--fps", type=float, default=30.0); p.add_argument("--margin-metres", type=float, default=2.0)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("Output exists; choose a new path")
    tracks = json.loads(a.tracks.read_text(encoding="utf-8"))
    cams = json.loads(a.cameras.read_text(encoding="utf-8"))
    corpus = json.loads(a.corpus.read_text(encoding="utf-8"))
    bounds = pitch_bounds(corpus["coordinate_system"])
    samples = None
    if a.frames_manifest:
        samples = sample_frame_numbers(json.loads(a.frames_manifest.read_text(encoding="utf-8")), cams)
    elif a.clip_start_seconds is None or a.first_frame is None:
        raise SystemExit("Pass --frames-manifest, or both --clip-start-seconds and --first-frame")
    rows = classify_roles(position_tracks(tracks["tracks"], cams["frames"], bounds, a.clip_start_seconds, a.first_frame, a.fps, a.margin_metres,
                                          samples))
    summary = summarize(rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"source_tracks": str(a.tracks), "cameras": str(a.cameras), "pitch_bounds_m": bounds, "margin_m": a.margin_metres,
                                    "summary": summary, "tracks": rows}), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
