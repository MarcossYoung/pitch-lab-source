"""Frame sets: sampling through the pipeline's exact-frame reader, importing the OPEN frames of a detection test set,
and hash-checked image loading.

Sealed frames: a frame record carries `visibility`. Only "open" frames have an image the app may read. No function in this
module reads, copies or lists a sealed image; `load_frame_image` refuses any record that is not open, and the import skips
non-open manifest entries before building any path.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from ..detection_testset import PREROLL_FRAMES, read_direct, read_forward
from .common import (AppError, bytes_sha256, check_id, frame_id_for, inside, now_iso, read_json_file, write_json)
from .registry import add_set, get_match, load_registry

MAX_FRAMES_PER_SET = 200
TESTSET_MANIFEST = re.compile(r"^benchmark/detection_testset[a-z0-9_]*/manifest\.json$")
TESTSET_SCHEMA = "detection-testset-manifest-v1"


def nominal_fps(fps):
    """30.000001 and 29.97-ish container rates: round only when within 0.01 of a whole number."""
    return float(round(fps)) if abs(fps - round(fps)) < 0.01 else float(fps)


def number(body, key, minimum=None, maximum=None):
    value = body.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AppError(400, f"{key} must be a finite number")
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise AppError(400, f"{key} out of range")
    return float(value)


def plan_window(video, start, end, step):
    """[(frame_index, time_seconds)] for t = start, start+step, ... <= end, native frame = round(t * fps)."""
    fps = nominal_fps(video["fps"])
    count = int(math.floor((end - start) / step + 1e-9)) + 1
    if count > MAX_FRAMES_PER_SET:
        raise AppError(400, f"more than {MAX_FRAMES_PER_SET} frames requested")
    indexes = []
    for k in range(count):
        index = int(round((start + k * step) * fps))
        if video["frame_count"] and index >= video["frame_count"]:
            raise AppError(400, "window runs past the end of the video")
        if index in indexes:
            raise AppError(400, "step is shorter than one frame")
        indexes.append(index)
    return [(index, index / fps) for index in indexes]


def clean_set_fields(body):
    set_id = check_id(body.get("set_id"), "set id")
    label = body.get("label")
    if not isinstance(label, str) or not label.strip():
        raise AppError(400, "label must be text")
    purpose = body.get("purpose", "")
    if not isinstance(purpose, str):
        raise AppError(400, "purpose must be text")
    restrictions = body.get("restrictions", [])
    if not isinstance(restrictions, list) or any(not isinstance(r, str) or not r.strip() for r in restrictions):
        raise AppError(400, "restrictions must be a list of text")
    for flag in ("grading", "development_only"):
        if flag in body and not isinstance(body[flag], bool):
            raise AppError(400, f"{flag} must be true or false")
    return {"id": set_id, "label": label.strip()[:120], "purpose": purpose.strip()[:1000],
            "restrictions": [r.strip()[:200] for r in restrictions], "grading": body.get("grading", False),
            "development_only": body.get("development_only", False), "created_at": now_iso()}


def write_png(path, image):
    import cv2
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("could not encode frame")
    payload = encoded.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return bytes_sha256(payload)


def sample_window(ctx, match_id, body):
    """Sample frames from a time window with the same direct-seek reader the detection test set uses."""
    import cv2
    import numpy as np
    from ..video_source import open_video
    if not isinstance(body, dict):
        raise AppError(400, "body must be an object")
    allowed = {"set_id", "label", "purpose", "restrictions", "grading", "development_only", "start_seconds",
               "end_seconds", "step_seconds"}
    if set(body) - allowed:
        raise AppError(400, f"unknown field(s): {', '.join(sorted(set(body) - allowed))}")
    fields = clean_set_fields(body)
    start = number(body, "start_seconds", 0)
    end = number(body, "end_seconds", start)
    step = number(body, "step_seconds", 0.04)
    match = get_match(load_registry(ctx), match_id)
    video, fps = match["video"], nominal_fps(match["video"]["fps"])
    plan = plan_window(video, start, end, step)
    path = ctx.project_root / video["path"]
    cap = open_video(cv2, path)
    if not cap.isOpened():
        raise AppError(400, "video could not be opened")
    folder = ctx.frames_dir(match_id) / fields["id"]
    frames = []
    try:
        for index, seconds in plan:
            image, msec = read_direct(cv2, cap, index)
            forward = read_forward(cv2, cap, index)
            name = f"t{seconds:010.2f}-f{index:06d}.png"
            digest = write_png(folder / name, image)
            frames.append({
                "frame_id": frame_id_for(index), "frame_index": index, "time_seconds": seconds,
                "width": int(image.shape[1]), "height": int(image.shape[0]), "visibility": "open",
                "origin": "sampled", "image": f"{fields['id']}/{name}", "image_sha256": digest,
                "read": {"method": "opencv-direct-seek (CAP_PROP_POS_FRAMES = frame_index, one read)",
                         "opencv": cv2.__version__, "backend": cap.getBackendName(),
                         "pos_msec_after_read": round(float(msec), 3), "nominal_fps": fps,
                         "read_forward_check": {"preroll_frames": PREROLL_FRAMES,
                                                "identical": bool(np.array_equal(image, forward)),
                                                "mean_abs_diff": round(float(np.mean(cv2.absdiff(image, forward))), 3)}}})
    finally:
        cap.release()
    frame_set = {**fields, "kind": "sampled", "frames": frames,
                 "sampling": {"start_seconds": start, "end_seconds": end, "step_seconds": step,
                              "rule": "t = start + k*step <= end; frame = round(t * nominal_fps)"}}
    add_set(ctx, match_id, frame_set)
    write_exporter_manifest(ctx, match_id)
    return frame_set


def import_open_frames(ctx, match_id, body):
    """Adopt the OPEN frames of a detection test set. Non-open manifest entries are skipped before any path is built."""
    import cv2
    import numpy as np
    if not isinstance(body, dict):
        raise AppError(400, "body must be an object")
    allowed = {"set_id", "label", "purpose", "restrictions", "grading", "development_only", "manifest_path",
               "video_key"}
    if set(body) - allowed:
        raise AppError(400, f"unknown field(s): {', '.join(sorted(set(body) - allowed))}")
    fields = clean_set_fields(body)
    manifest_rel = body.get("manifest_path")
    if not isinstance(manifest_rel, str) or not TESTSET_MANIFEST.match(manifest_rel):
        raise AppError(400, "manifest_path must be benchmark/detection_testset*/manifest.json")
    video_key = body.get("video_key")
    if not isinstance(video_key, str) or not video_key:
        raise AppError(400, "video_key must be text")
    match = get_match(load_registry(ctx), match_id)
    manifest = read_json_file(ctx.project_root / manifest_rel)
    if manifest.get("schema") != TESTSET_SCHEMA:
        raise AppError(400, "unexpected test-set manifest schema")
    video = manifest.get("videos", {}).get(video_key)
    if not video or video.get("path") != match["video"]["path"] or video.get("sha256") != match["video"]["sha256"]:
        raise AppError(400, "test-set video does not match this match's video (path and sha256)")
    images_dir = (ctx.project_root / manifest["images_dir"]).resolve()
    if not inside(images_dir, ctx.project_root):
        raise AppError(400, "images_dir leaves the project")
    fps = nominal_fps(match["video"]["fps"])
    folder = ctx.frames_dir(match_id) / fields["id"]
    frames = []
    for entry in manifest["frames"]:
        if entry.get("video") != video_key or entry.get("split") != "open":
            continue  # sealed (or other-video) entries are never opened, listed or recorded
        source = (images_dir / entry["image"]).resolve()
        if not inside(source, images_dir):
            raise AppError(400, "image path leaves the images folder")
        data = source.read_bytes()
        if bytes_sha256(data) != entry["sha256"]:
            raise AppError(409, f"image hash differs from the manifest for frame {entry['frame_index']}")
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None or decoded.shape[:2] != (entry["height"], entry["width"]):
            raise AppError(409, f"image size differs from the manifest for frame {entry['frame_index']}")
        index = int(entry["frame_index"])
        name = f"t{index / fps:010.2f}-f{index:06d}.png"
        target = folder / name
        folder.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{name}.tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
        frames.append({"frame_id": frame_id_for(index), "frame_index": index, "time_seconds": index / fps,
                       "width": int(entry["width"]), "height": int(entry["height"]), "visibility": "open",
                       "origin": "detection_testset_open", "testset_id": manifest["testset_id"],
                       "testset_frame_id": entry["id"], "image": f"{fields['id']}/{name}",
                       "image_sha256": entry["sha256"],
                       "read": {**(entry.get("read") or {}), "read_forward_check": entry.get("read_forward_check")}})
    if not frames:
        raise AppError(400, "no open frames found for this video")
    frame_set = {**fields, "kind": "detection_testset_open", "frames": frames, "source_manifest": manifest_rel}
    add_set(ctx, match_id, frame_set)
    write_exporter_manifest(ctx, match_id)
    return frame_set


def write_exporter_manifest(ctx, match_id):
    """frames/manifest.json in the schema `export_frames` writes, so the pitch exporter can read the images.
    Only open frames are listed; time is frame_index / nominal fps everywhere."""
    match = get_match(load_registry(ctx), match_id)
    listed = [{"frame_index": f["frame_index"], "frame_time_seconds": f["time_seconds"], "path": f["image"],
               "width": f["width"], "height": f["height"], "sha256": f["image_sha256"], "contains_overlays": False}
              for s in match["sets"].values() for f in s["frames"] if f["visibility"] == "open"]
    write_json(ctx.frames_dir(match_id) / "manifest.json",
               {"schema_version": 1, "source_video": str((ctx.project_root / match["video"]["path"]).resolve()),
                "frames": sorted(listed, key=lambda f: f["frame_index"])})


def load_frame_image(ctx, match_id, frame):
    """PNG bytes of an OPEN frame, with its sha256 checked against the registry on every load."""
    if frame.get("visibility") != "open" or not frame.get("image"):
        raise AppError(403, "this frame's image is not available to the app")
    root = ctx.frames_dir(match_id)
    path = (root / frame["image"]).resolve()
    if not inside(path, root) or not path.is_file():
        raise AppError(404, "image file missing")
    data = path.read_bytes()
    if bytes_sha256(data) != frame["image_sha256"]:
        raise AppError(409, "image file no longer matches its recorded sha256")
    return data
