"""Autosaved drafts, submit/lock, and the per-frame view the calibration page uses (the blind-mode gate lives here)."""
from __future__ import annotations

import copy
import math

from .checks import counting_points, point_check
from .common import (LOCK, AppError, check_frame_id, check_id, now_iso, read_json_file, write_json, bytes_sha256)
from .registry import catalog_for, get_frame, get_match, get_set, is_blind_forced, load_registry

DRAFT_SCHEMA = "labeling-draft-v1"
MAX_SECONDS_PER_SAVE = 600.0
MIN_POINTS_TO_SUBMIT = 4
MAX_POINTS = 120


def draft_path(ctx, match_id, set_id, frame_id):
    return ctx.drafts_dir(match_id, set_id) / f"{check_frame_id(frame_id)}.json"


def new_draft(match_id, set_id, frame):
    stamp = now_iso()
    return {"schema": DRAFT_SCHEMA, "match_id": match_id, "set_id": set_id, "frame_id": frame["frame_id"],
            "frame_index": frame["frame_index"], "image_sha256": frame["image_sha256"], "revision": 0,
            "created_at": stamp, "saved_at": stamp, "seconds_spent": 0.0, "points": [], "pitch_usable": None,
            "unusable_reason": "", "submitted": False, "submitted_at": None, "submitted_blind": None,
            "points_sha256": None}


def load_draft(ctx, match_id, set_id, frame):
    data = read_json_file(draft_path(ctx, match_id, set_id, frame["frame_id"]),
                          default=new_draft(match_id, set_id, frame))
    if data.get("image_sha256") != frame["image_sha256"]:
        raise AppError(409, "draft belongs to a different image (sha256 differs); it was not loaded")
    return data


def validate_points(points, catalog, frame):
    """Returns cleaned points or raises 422 listing every problem."""
    if not isinstance(points, list) or len(points) > MAX_POINTS:
        raise AppError(422, "points must be a list")
    problems, seen, clean = [], set(), []
    for i, p in enumerate(points):
        where = f"point {i + 1}"
        if not isinstance(p, dict) or set(p) - {"name", "pixel", "obstructed"}:
            problems.append(f"{where}: unexpected structure")
            continue
        name, pixel, obstructed = p.get("name"), p.get("pixel"), p.get("obstructed", False)
        if not isinstance(name, str) or name not in catalog:
            problems.append(f"{where}: name is not in this match's catalog")
            continue
        if name in seen:
            problems.append(f"{where}: duplicate point {name}")
            continue
        seen.add(name)
        ok = (isinstance(pixel, dict) and set(pixel) == {"x", "y"} and all(
            isinstance(pixel[a], (int, float)) and not isinstance(pixel[a], bool) and math.isfinite(pixel[a])
            and 0 <= pixel[a] < frame[limit] for a, limit in (("x", "width"), ("y", "height"))))
        if not ok:
            problems.append(f"{where} ({name}): pixel must be finite and inside the {frame['width']}x{frame['height']} image")
            continue
        if not isinstance(obstructed, bool):
            problems.append(f"{where} ({name}): obstructed must be true or false")
            continue
        clean.append({"name": name, "pixel": {"x": round(float(pixel["x"]), 2), "y": round(float(pixel["y"]), 2)},
                      "obstructed": obstructed})
    if problems:
        raise AppError(422, "; ".join(problems), problems)
    return clean


def points_hash(points):
    import json
    return bytes_sha256(json.dumps(points, sort_keys=True).encode())


def save_draft(ctx, match_id, set_id, frame_id, body):
    if not isinstance(body, dict):
        raise AppError(400, "body must be an object")
    extra = set(body) - {"points", "pitch_usable", "unusable_reason", "seconds_delta", "base_revision",
                         "image_sha256"}
    if extra:
        raise AppError(400, f"unknown field(s): {', '.join(sorted(extra))}")
    with LOCK:
        match = get_match(load_registry(ctx), match_id)
        frame_set = get_set(match, set_id)
        frame = get_frame(frame_set, check_frame_id(frame_id))
        if frame["visibility"] != "open":
            raise AppError(403, "this frame is not available to the app")
        if body.get("image_sha256") != frame["image_sha256"]:
            raise AppError(409, "image_sha256 does not match this frame")
        draft = load_draft(ctx, match_id, set_id, frame)
        if draft["submitted"]:
            raise AppError(409, "this frame was submitted and is locked")
        if body.get("base_revision") != draft["revision"]:
            raise AppError(409, "draft changed elsewhere (revision mismatch); reload the page")
        delta = body.get("seconds_delta", 0)
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta < 0:
            raise AppError(400, "seconds_delta must be a non-negative number")
        usable = body.get("pitch_usable", draft["pitch_usable"])
        if usable not in (None, True, False):
            raise AppError(400, "pitch_usable must be true, false or null")
        reason = body.get("unusable_reason", draft["unusable_reason"])
        if not isinstance(reason, str):
            raise AppError(400, "unusable_reason must be text")
        draft["points"] = validate_points(body.get("points", draft["points"]), catalog_for(match), frame)
        draft.update(pitch_usable=usable, unusable_reason=reason.strip()[:300], revision=draft["revision"] + 1,
                     saved_at=now_iso(), seconds_spent=round(draft["seconds_spent"] + min(float(delta), MAX_SECONDS_PER_SAVE), 1))
        write_json(draft_path(ctx, match_id, set_id, frame_id), draft)
        return frame_view(ctx, match_id, set_id, frame_id)


def submit_draft(ctx, match_id, set_id, frame_id, body):
    if not isinstance(body, dict) or set(body) - {"base_revision", "seconds_delta"}:
        raise AppError(400, "body must contain only base_revision and seconds_delta")
    with LOCK:
        match = get_match(load_registry(ctx), match_id)
        frame_set = get_set(match, set_id)
        frame = get_frame(frame_set, check_frame_id(frame_id))
        draft = load_draft(ctx, match_id, set_id, frame)
        if draft["submitted"]:
            raise AppError(409, "already submitted")
        if body.get("base_revision") != draft["revision"]:
            raise AppError(409, "draft changed elsewhere (revision mismatch); reload the page")
        known = counting_points(draft["points"], catalog_for(match))
        if draft["pitch_usable"] is not False and len(known) < MIN_POINTS_TO_SUBMIT:
            raise AppError(422, f"need at least {MIN_POINTS_TO_SUBMIT} points with a known position, or mark the pitch not usable")
        delta = body.get("seconds_delta", 0)
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta < 0:
            raise AppError(400, "seconds_delta must be a non-negative number")
        draft.update(submitted=True, submitted_at=now_iso(), revision=draft["revision"] + 1, saved_at=now_iso(),
                     submitted_blind=is_blind_forced(match, frame_set),
                     seconds_spent=round(draft["seconds_spent"] + min(float(delta), MAX_SECONDS_PER_SAVE), 1),
                     points_sha256=points_hash(draft["points"]))
        write_json(draft_path(ctx, match_id, set_id, frame_id), draft)
        return frame_view(ctx, match_id, set_id, frame_id)


def reopen_draft(ctx, match_id, set_id, frame_id):
    """Unlock a submitted frame. Refused for blind frames: their errors were shown at submit."""
    with LOCK:
        match = get_match(load_registry(ctx), match_id)
        frame_set = get_set(match, set_id)
        if is_blind_forced(match, frame_set):
            raise AppError(403, "blind frames cannot be reopened after submit")
        frame = get_frame(frame_set, check_frame_id(frame_id))
        draft = load_draft(ctx, match_id, set_id, frame)
        if not draft["submitted"]:
            raise AppError(409, "not submitted")
        draft.update(submitted=False, submitted_at=None, submitted_blind=None, points_sha256=None,
                     revision=draft["revision"] + 1, saved_at=now_iso())
        write_json(draft_path(ctx, match_id, set_id, frame_id), draft)
        return frame_view(ctx, match_id, set_id, frame_id)


def public_draft(draft):
    keep = ("revision", "saved_at", "seconds_spent", "points", "pitch_usable", "unusable_reason", "submitted",
            "submitted_at")
    return copy.deepcopy({k: draft[k] for k in keep})


def frame_view(ctx, match_id, set_id, frame_id, request_blind=False):
    """What the calibration page may see. Blind frames never get errors before submit; no mode gets a grid or suggestions."""
    match = get_match(load_registry(ctx), match_id)
    frame_set = get_set(match, set_id)
    frame = get_frame(frame_set, check_frame_id(frame_id))
    if frame["visibility"] != "open":
        raise AppError(403, "this frame is not available to the app")
    forced = is_blind_forced(match, frame_set)
    blind = forced or bool(request_blind)
    draft = load_draft(ctx, match_id, set_id, frame)
    reveal = (not blind) or draft["submitted"]
    check = point_check(draft["points"], catalog_for(match), reveal=reveal)
    frames = frame_set["frames"]
    position = [f["frame_id"] for f in frames].index(frame["frame_id"])
    return {"match": {"id": match["id"], "role": match["role"], "ground": match["ground"], "filmer": match["filmer"]},
            "set": {"id": frame_set["id"], "label": frame_set["label"], "grading": frame_set.get("grading", False),
                    "development_only": frame_set.get("development_only", False),
                    "restrictions": frame_set.get("restrictions", [])},
            "frame": {"frame_id": frame["frame_id"], "frame_index": frame["frame_index"],
                      "time_seconds": frame["time_seconds"], "width": frame["width"], "height": frame["height"],
                      "image_sha256": frame["image_sha256"],
                      "image_url": f"/api/matches/{match_id}/sets/{set_id}/frames/{frame['frame_id']}/image",
                      "previous": frames[position - 1]["frame_id"] if position else None,
                      "next": frames[position + 1]["frame_id"] if position + 1 < len(frames) else None},
            "blind": blind, "blind_forced": forced, "min_points": MIN_POINTS_TO_SUBMIT, "draft": public_draft(draft), "check": check}


def set_progress(ctx, match_id, match, frame_set):
    corpus = read_json_file(ctx.corpus_path(match_id), default={"anchors": [], "unusable_frames": []})
    applied = {a["frame_index"]: a.get("image_sha256") for a in corpus.get("anchors", [])}
    applied |= {u["frame_index"]: u.get("image_sha256") for u in corpus.get("unusable_frames", [])}
    out = {"total": 0, "started": 0, "submitted": 0, "not_usable": 0, "applied": 0, "seconds_spent": 0.0}
    for frame in frame_set["frames"]:
        if frame["visibility"] != "open":
            continue
        out["total"] += 1
        path = draft_path(ctx, match_id, frame_set["id"], frame["frame_id"])
        if path.is_file():
            draft = read_json_file(path)
            out["started"] += 1
            out["seconds_spent"] += draft.get("seconds_spent", 0.0)
            out["submitted"] += bool(draft.get("submitted"))
            out["not_usable"] += bool(draft.get("submitted") and draft.get("pitch_usable") is False)
        out["applied"] += applied.get(frame["frame_index"]) == frame["image_sha256"]
    out["seconds_spent"] = round(out["seconds_spent"], 1)
    return out
