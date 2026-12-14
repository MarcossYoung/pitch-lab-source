"""Match registry: one JSON file, atomic writes, content-addressed backups, locked roles."""
from __future__ import annotations

import math
from pathlib import Path

from ..pitch_collection import intersection_catalog
from ..pitch_geometry import POINT_LANDMARKS
from .common import (LOCK, AppError, backup_bytes, check_id, file_sha256, inside, now_iso, read_json_file,
                     write_json)

SCHEMA = "labeling-registry-v1"
ROLES = ("train", "test_holdout")
KNOWN_HASH_MANIFESTS = "benchmark/detection_testset*/manifest.json"
SOURCED_FIELDS = ("pitch_length_m", "pitch_width_m", "in_goal_depth_a_m", "in_goal_depth_b_m")
STANDARD_PITCH = {"pitch_length_m": 100.0, "pitch_width_m": 70.0}
EDITABLE = {"filmer", "ground", "notes", *SOURCED_FIELDS}


def load_registry(ctx):
    registry = read_json_file(ctx.registry_path, default={"schema": SCHEMA, "matches": {}})
    if registry.get("schema") != SCHEMA or not isinstance(registry.get("matches"), dict):
        raise AppError(500, "registry.json has an unexpected schema")
    return registry


def save_registry(ctx, registry):
    backup_bytes(ctx.registry_path, ctx.root / "backups" / "registry")
    write_json(ctx.registry_path, registry)


def parse_sourced(value, label):
    """'unknown', or {value: positive number, source: text}. Never filled in silently."""
    if value == "unknown" or value == {"value": "unknown"}:
        return {"known": False, "value": None, "source": "unknown"}
    if isinstance(value, dict) and set(value) == {"value", "source"}:
        number, source = value["value"], value["source"]
        if (isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number)
                or number <= 0):
            raise AppError(400, f"{label}: value must be a positive number")
        if not isinstance(source, str) or not source.strip() or source.strip().lower() == "unknown":
            raise AppError(400, f"{label}: a known value needs a source (tape, ground drawing, ...)")
        return {"known": True, "value": float(number), "source": source.strip()[:300]}
    raise AppError(400, f"{label}: give 'unknown' or {{\"value\": number, \"source\": text}}; there is no default")


def parse_pitch_fields(body, fields=SOURCED_FIELDS, required=True):
    out = {}
    for name in fields:
        if name not in body:
            if required:
                raise AppError(400, f"{name} is required: 'unknown' or a value with a source")
            continue
        out[name] = parse_sourced(body[name], name)
        standard = STANDARD_PITCH.get(name)
        if standard is not None and out[name]["known"] and out[name]["value"] != standard:
            raise AppError(400, f"{name}: the point catalog assumes a {standard:g} m playing area; "
                                "a different size is not supported in M1")
    return out


def _text(body, key, limit=200, required=True):
    value = body.get(key)
    if value is None and not required:
        return ""
    if not isinstance(value, str) or not value.strip():
        if not required and value == "":
            return ""
        raise AppError(400, f"{key} must be non-empty text (use 'unknown' if not known)")
    return value.strip()[:limit]


def find_stored_video_hash(ctx, video_rel, size):
    """Reuse a hash recorded by a detection test-set manifest (same path and size) rather than rehashing GBs."""
    wanted = Path(video_rel).as_posix()
    for manifest in sorted(ctx.project_root.glob(KNOWN_HASH_MANIFESTS)):
        try:
            videos = read_json_file(manifest).get("videos", {})
        except (ValueError, AppError):
            continue
        for entry in videos.values() if isinstance(videos, dict) else []:
            if (isinstance(entry, dict) and entry.get("path") == wanted and entry.get("size_bytes") == size
                    and isinstance(entry.get("sha256"), str) and len(entry["sha256"]) == 64):
                where = manifest.relative_to(ctx.project_root).as_posix()
                return entry["sha256"], f"reused from {where} (path and size matched)"
    return None, None


def probe_video(path):
    import cv2
    from ..video_source import open_video
    cap = open_video(cv2, path)
    try:
        if not cap.isOpened():
            raise AppError(400, "video could not be opened")
        return {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": float(cap.get(cv2.CAP_PROP_FPS)), "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    finally:
        cap.release()


def resolve_video(ctx, value):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise AppError(400, "video_path must be text")
    path = (ctx.project_root / value).resolve()
    if not inside(path, ctx.project_root):
        raise AppError(400, "video must be inside the project folder")
    if not path.is_file():
        raise AppError(400, "video file not found")
    return path, path.relative_to(ctx.project_root).as_posix()


def create_match(ctx, body, *, video=None):
    """`video` (Python callers only, never the HTTP body) supplies a ready video record for a match whose footage
    is not on this machine (contributor intake); the record must carry `contributor_supplied: True`."""
    if not isinstance(body, dict):
        raise AppError(400, "body must be an object")
    allowed = {"id", "filmer", "ground", "role", "notes", *SOURCED_FIELDS} | (set() if video else {"video_path"})
    extra = set(body) - allowed
    if extra:
        raise AppError(400, f"unknown field(s): {', '.join(sorted(extra))}")
    match_id = check_id(body.get("id"), "match id")
    role = body.get("role")
    if role not in ROLES:
        raise AppError(400, "role must be set explicitly to 'train' or 'test_holdout' (it is locked afterwards)")
    filmer, ground = _text(body, "filmer"), _text(body, "ground")
    sourced = parse_pitch_fields(body)
    if video is None:
        video_path, video_rel = resolve_video(ctx, body.get("video_path"))
    elif video.get("contributor_supplied") is not True:
        raise AppError(400, "a supplied video record must be marked contributor_supplied")
    with LOCK:
        registry = load_registry(ctx)
        if match_id in registry["matches"]:
            raise AppError(409, "a match with this id already exists")
        if video is None:
            size = video_path.stat().st_size
            digest, source = find_stored_video_hash(ctx, video_rel, size)
            if digest is None:
                digest, source = file_sha256(video_path), "computed"
            video = {"path": video_rel, "size_bytes": size, "sha256": digest, "sha256_source": source,
                     **probe_video(video_path)}
        match = {"id": match_id, "created_at": now_iso(), "role": role, "role_locked": True, "filmer": filmer,
                 "ground": ground, "notes": _text(body, "notes", 1000, required=False), "video": video,
                 **sourced, "sets": {}}
        registry["matches"][match_id] = match
        save_registry(ctx, registry)
        return match


def update_match(ctx, match_id, body):
    if not isinstance(body, dict):
        raise AppError(400, "body must be an object")
    with LOCK:
        registry = load_registry(ctx)
        match = get_match(registry, match_id)
        if "role" in body:
            if body["role"] != match["role"]:
                raise AppError(403, "role is locked after creation and cannot be changed")
            body = {k: v for k, v in body.items() if k != "role"}
        extra = set(body) - EDITABLE
        if extra:
            raise AppError(400, f"cannot change: {', '.join(sorted(extra))}")
        for key in ("filmer", "ground"):
            if key in body:
                match[key] = _text(body, key)
        if "notes" in body:
            match["notes"] = _text(body, "notes", 1000, required=False)
        match.update(parse_pitch_fields(body, required=False))
        save_registry(ctx, registry)
        return match


def get_match(registry, match_id):
    check_id(match_id, "match id")
    match = registry["matches"].get(match_id)
    if match is None:
        raise AppError(404, "unknown match")
    return match


def get_set(match, set_id):
    check_id(set_id, "set id")
    found = match["sets"].get(set_id)
    if found is None:
        raise AppError(404, "unknown frame set")
    return found


def get_frame(frame_set, frame_id):
    for frame in frame_set["frames"]:
        if frame["frame_id"] == frame_id:
            return frame
    raise AppError(404, "unknown frame")


def add_set(ctx, match_id, frame_set):
    with LOCK:
        registry = load_registry(ctx)
        match = get_match(registry, match_id)
        if frame_set["id"] in match["sets"]:
            raise AppError(409, "a frame set with this id already exists")
        used = {f["frame_index"] for s in match["sets"].values() for f in s["frames"]}
        clash = sorted(used & {f["frame_index"] for f in frame_set["frames"]})
        if clash:
            raise AppError(409, f"frame(s) already in another set of this match: {clash}")
        match["sets"][frame_set["id"]] = frame_set
        save_registry(ctx, registry)
        return frame_set


DEAD_BALL_TOUCHLINES = ("touchline_a", "touchline_b")  # the only places a dead-ball line physically meets a marked line


def catalog_for(match):
    """Everything that can be clicked: 54 pitch-line crossings, the four goal-post bases, and the four dead-ball corners.

    Dead-ball corners are ALWAYS listed. With a known in-goal depth they have a pitch position; without one the entry
    has pitch=None and position_known=False (the position is never guessed; such points stay out of the click check).
    """
    system = {key: match[key]["value"] for key in ("in_goal_depth_a_m", "in_goal_depth_b_m") if match[key]["known"]}
    out = {}
    for name, entry in intersection_catalog({"coordinate_system": system}).items():
        dead = entry["x_line"].startswith("dead_ball_line_")
        if dead and entry["y_line"] not in DEAD_BALL_TOUCHLINES:
            continue  # 5 m / 15 m lines do not reach the dead-ball line: no such physical crossing
        out[name] = {**entry, "kind": "dead_ball" if dead else "crossing", "position_known": True}
    for side in ("a", "b"):
        for y_line in DEAD_BALL_TOUCHLINES:
            name = f"dead_ball_line_{side}_x_{y_line}"
            if name not in out:
                out[name] = {"name": name, "pitch": None, "x_line": f"dead_ball_line_{side}", "y_line": y_line,
                             "kind": "dead_ball", "position_known": False}
    for post in POINT_LANDMARKS.values():
        out[post.name] = {"name": post.name, "pitch": {"x": post.pitch_x, "y": post.pitch_y}, "x_line": None,
                          "y_line": None, "kind": "goal_post", "position_known": True}
    return out


def is_blind_forced(match, frame_set):
    return match["role"] == "test_holdout" or bool(frame_set.get("grading"))
