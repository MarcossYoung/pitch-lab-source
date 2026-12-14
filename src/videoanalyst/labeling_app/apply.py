"""Apply: validate submitted drafts, back up the corpus, merge into the match's corpus (existing anchors[] schema).

The corpus is written ONLY here, under the app root. It is deliberately outside benchmark/anchors, which is the only
folder the pitch exporter reads, so a test_holdout match's clicks cannot reach training by accident.
"""
from __future__ import annotations

import copy
import json

from ..auto_calibration import validate_corpus
from ..pitch_collection import refresh_summary
from ..pitch_geometry import POINT_LANDMARKS
from .checks import counting_points, point_check
from .common import (LOCK, AppError, backup_bytes, bytes_sha256, check_id, now_iso, read_json_file, write_json)
from .drafts import MIN_POINTS_TO_SUBMIT, draft_path, points_hash, validate_points
from .frames import load_frame_image
from .registry import catalog_for, get_match, get_set, load_registry

PROVENANCE = "labeling_app_m1_click"
CONTRIBUTOR_PROVENANCE = "contributor_clicked"  # matches whose video record is marked contributor_supplied


def new_corpus(match):
    video = match["video"]
    depth = {f"in_goal_depth_{s}_m": (match[f"in_goal_depth_{s}_m"]["value"]) for s in ("a", "b")}
    return {"schema_version": 1, "corpus_id": f"{match['id']}-pitch-landmarks", "source_video": video["path"],
            "video_metadata": {k: video[k] for k in ("path", "width", "height", "fps", "frame_count", "sha256")},
            "coordinate_system": {"units": "metres", "origin": "goal line A / touchline A",
                                  "x_axis": "goal line A to goal line B", "y_axis": "touchline A to touchline B",
                                  "playing_area_size": "nominal_100x70_not_measured",
                                  **depth,
                                  "pitch_size_sources": {k: match[k] for k in
                                                         ("pitch_length_m", "pitch_width_m", "in_goal_depth_a_m",
                                                          "in_goal_depth_b_m")}},
            "match": {"id": match["id"], "role": match["role"], "filmer": match["filmer"], "ground": match["ground"]},
            "training_policy": {"manual_anchors_only": True, "unreviewed_player_obstruction_value": None,
                                "role": match["role"],
                                "grading_only_never_train": match["role"] == "test_holdout"},
            "anchors": [], "unusable_frames": []}


def build_anchor(match, frame_set, frame, draft, catalog):
    provenance = CONTRIBUTOR_PROVENANCE if match["video"].get("contributor_supplied") else PROVENANCE
    points, unknown = [], []
    for p in draft["points"]:
        entry = catalog[p["name"]]
        record = {"name": p["name"], "pitch": copy.deepcopy(entry["pitch"]),
                  "pixel": copy.deepcopy(p["pixel"]), "x_line": entry["x_line"], "y_line": entry["y_line"],
                  "training_labels": {"manually_clicked": True, "in_usable_frame": True,
                                      "player_obstructed": p["obstructed"], "manual_provenance": provenance}}
        if entry["kind"] == "goal_post":  # same shape as posts added by pitch_collection's review: no line names
            del record["x_line"], record["y_line"]
        if entry["pitch"] is None:
            # Position unknown (dead-ball depth not measured). The corpus schema needs a finite pitch on every
            # intersections[] record and the exporter side refits from all of them, so these go in a separate list.
            record["position_unknown_reason"] = "in_goal_depth_not_measured"
            unknown.append(record)
        else:
            points.append(record)
    check = point_check(draft["points"], catalog, reveal=True)
    posts = {}
    for name in POINT_LANDMARKS:  # the block pitch_collection reads; a post that was not clicked stays "unreviewed"
        hit = next((p for p in draft["points"] if p["name"] == name), None)
        posts[name] = ({"status": "obstructed" if hit["obstructed"] else "visible", "pixel": copy.deepcopy(hit["pixel"])}
                       if hit else {"status": "unreviewed", "pixel": None})
    return {"frame_index": frame["frame_index"], "frame_time_seconds": frame["time_seconds"],
            "image_sha256": frame["image_sha256"], "intersections": points, "goal_post_review": posts,
            "position_unknown_points": unknown, "review_status": "complete",
            "image_alignment_reviewed": True, "stored_homography_refit_after_review": False,
            "labeling": {"match_id": match["id"], "frame_set": frame_set["id"], "frame_id": frame["frame_id"],
                         "submitted_at": draft["submitted_at"], "blind": bool(draft["submitted_blind"]),
                         "seconds_spent": draft["seconds_spent"], "points_sha256": draft["points_sha256"],
                         "check_status": check["status"],
                         "check_unverified_four_point": len(points) == MIN_POINTS_TO_SUBMIT,
                         "points_without_known_position": len(unknown),
                         "check": {k: check.get(k) for k in ("worst", "worst_metric", "rms_fit_m", "points")
                                   if k in check}}}


def collect(ctx, match_id, match, set_id=None):
    """Validate every submitted draft. Returns (candidates, skipped_unsubmitted, errors-by-frame)."""
    catalog = catalog_for(match)
    sets = [get_set(match, set_id)] if set_id else list(match["sets"].values())
    candidates, skipped, errors = [], 0, {}
    for frame_set in sets:
        for frame in frame_set["frames"]:
            if frame["visibility"] != "open":
                continue
            path = draft_path(ctx, match_id, frame_set["id"], frame["frame_id"])
            if not path.is_file():
                continue
            draft = read_json_file(path)
            if not draft.get("submitted"):
                skipped += 1
                continue
            key = f"{frame_set['id']}/{frame['frame_id']}"
            problems = []
            try:
                load_frame_image(ctx, match_id, frame)  # the file must still hash to the registry value
            except AppError as exc:
                problems.append(exc.message)
            if draft.get("image_sha256") != frame["image_sha256"]:
                problems.append("draft image_sha256 differs from the frame's")
            if draft.get("pitch_usable") is not False:
                try:
                    draft["points"] = validate_points(draft.get("points"), catalog, frame)
                    if len(counting_points(draft["points"], catalog)) < MIN_POINTS_TO_SUBMIT:
                        problems.append(f"fewer than {MIN_POINTS_TO_SUBMIT} points with a known position")
                    if points_hash(draft["points"]) != draft.get("points_sha256"):
                        problems.append("points changed after submit (hash differs)")
                except AppError as exc:
                    problems.extend(exc.details or [exc.message])
            if problems:
                errors[key] = problems
            else:
                candidates.append((frame_set, frame, draft))
    return candidates, skipped, errors


def check_existing(corpus, catalog):
    """Earlier anchors must still agree with the catalog (e.g. a dead-ball depth must not have changed since)."""
    problems = []
    for anchor in corpus["anchors"]:
        for p in anchor["intersections"]:
            entry = catalog.get(p["name"])
            if entry is None or entry["pitch"] != p["pitch"]:
                problems.append(f"existing frame {anchor['frame_index']}: {p['name']} no longer matches the catalog")
    return problems


def apply_match(ctx, match_id, body):
    dry_run = isinstance(body, dict) and body.get("dry_run") is True
    if isinstance(body, dict) and "dry_run" in body and not isinstance(body["dry_run"], bool):
        raise AppError(400, "dry_run must be true or false")
    if not isinstance(body, dict) or set(body) - {"confirm", "set_id", "dry_run"} or (
            not dry_run and body.get("confirm") is not True):
        raise AppError(400, "Apply needs {\"confirm\": true} (optionally \"set_id\"), or {\"dry_run\": true} to preview")
    if body.get("set_id") is not None:
        check_id(body["set_id"], "set id")
    with LOCK:
        match = get_match(load_registry(ctx), match_id)
        candidates, skipped, errors = collect(ctx, match_id, match, body.get("set_id"))
        catalog = catalog_for(match)
        path = ctx.corpus_path(match_id)
        corpus = read_json_file(path, default=new_corpus(match))
        fresh = new_corpus(match)
        problems = check_existing(corpus, catalog)
        if problems:
            errors["_existing_corpus"] = problems
        by_index = {a["frame_index"]: a for a in corpus["anchors"]}
        by_index_unusable = {u["frame_index"]: u for u in corpus.get("unusable_frames", [])}
        for frame_set, frame, draft in candidates:
            old = by_index.get(frame["frame_index"]) or by_index_unusable.get(frame["frame_index"])
            if old and old.get("image_sha256") != frame["image_sha256"]:
                errors[f"{frame_set['id']}/{frame['frame_id']}"] = ["corpus already holds this frame index with a different image"]
        if errors:
            raise AppError(422, "Apply refused; nothing was written", errors)
        if dry_run:  # counts only: nothing below this point (corpus, backup, log) is touched
            usable = [c for c in candidates if c[2]["pitch_usable"] is not False]
            return {"status": "dry_run", "written": False, "frames": len(candidates),
                    "points": sum(len(c[2]["points"]) for c in usable),
                    "points_without_known_position": sum(1 for c in usable for p in c[2]["points"] if catalog[p["name"]]["pitch"] is None),
                    "unusable_frames": len(candidates) - len(usable), "skipped_unsubmitted": skipped,
                    "backup_would_be_made": path.is_file(), "corpus": str(path)}
        for frame_set, frame, draft in candidates:
            index = frame["frame_index"]
            by_index.pop(index, None)
            by_index_unusable.pop(index, None)
            if draft["pitch_usable"] is False:
                by_index_unusable[index] = {"frame_index": index, "frame_time_seconds": frame["time_seconds"],
                                            "image_sha256": frame["image_sha256"], "frame_set": frame_set["id"],
                                            "reason": draft.get("unusable_reason", ""), "submitted_at": draft["submitted_at"]}
            else:
                by_index[index] = build_anchor(match, frame_set, frame, draft, catalog)
        # Keep identity and policy fields in step with the registry; anchors are the merged state.
        corpus.update({k: fresh[k] for k in ("corpus_id", "source_video", "video_metadata", "coordinate_system",
                                              "match", "training_policy")})
        corpus["anchors"] = [by_index[i] for i in sorted(by_index)]
        corpus["unusable_frames"] = [by_index_unusable[i] for i in sorted(by_index_unusable)]
        refresh_summary(corpus)
        corpus["summary"]["unusable_frames"] = len(corpus["unusable_frames"])
        backup = backup_bytes(path, ctx.root / "backups" / "corpus" / match_id)
        write_json(path, corpus)
        loadable = {"loadable": True}
        try:
            validate_corpus(corpus)
        except Exception as exc:  # BenchmarkInputError: e.g. fewer than two anchors yet
            loadable = {"loadable": False, "reason": str(exc)}
        entry = {"at": now_iso(), "match_id": match_id, "set_id": body.get("set_id"),
                 "applied_frames": [f"{s['id']}/{f['frame_id']}" for s, f, _ in candidates],
                 "skipped_unsubmitted": skipped, "backup": backup.name if backup else None,
                 "corpus_sha256": bytes_sha256(path.read_bytes())}
        log = ctx.root / "applies" / f"{match_id}.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return {"status": "applied", "applied_frames": len(candidates), "anchors": len(corpus["anchors"]),
                "unusable_frames": len(corpus["unusable_frames"]), "skipped_unsubmitted": skipped,
                "backup": backup.name if backup else None, "corpus": str(path), "exporter_load": loadable}
