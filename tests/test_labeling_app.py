"""Labeling app M1: registry/role lock, catalog, click checks, blind mode, sampling, Apply, security, sealed frames."""
import re
import http.client
import json
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from videoanalyst.auto_calibration import validate_corpus
from videoanalyst.labeling_app import frames as frames_module
from videoanalyst.labeling_app import registry as registry_module
from videoanalyst.labeling_app.apply import apply_match
from videoanalyst.labeling_app.checks import point_check
from videoanalyst.labeling_app.common import AppError, Context, bytes_sha256
from videoanalyst.labeling_app.drafts import draft_path, frame_view, points_hash, reopen_draft, save_draft, submit_draft
from videoanalyst.labeling_app.frames import (import_open_frames, load_frame_image, plan_window, sample_window)
from videoanalyst.labeling_app.registry import catalog_for, create_match, load_registry, update_match
from videoanalyst.labeling_app.server import make_server
from videoanalyst.pitch_dataset import export_dataset, load_split

W, H, FPS = 160, 96, 30
UNKNOWN = "unknown"
FORBIDDEN_KEYS = {"grid", "projected_grid", "projection", "projections", "suggestion", "suggestions", "homography",
                  "model_output", "predicted", "projected"}


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def video_project(tmp_path_factory):
    project = tmp_path_factory.mktemp("project")
    (project / "data").mkdir()
    path = project / "data" / "match.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    assert writer.isOpened(), "this OpenCV build cannot write MJPG AVI"
    for i in range(600):
        image = np.zeros((H, W, 3), np.uint8)
        image[:, :, 1] = (i * 7) % 256
        cv2.putText(image, str(i), (5, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(image)
    writer.release()
    return project


def body(**over):
    value = {"id": "m1", "video_path": "data/match.avi", "filmer": "unknown", "ground": "Test ground",
             "role": "train", "pitch_length_m": UNKNOWN, "pitch_width_m": UNKNOWN, "in_goal_depth_a_m": UNKNOWN,
             "in_goal_depth_b_m": UNKNOWN}
    value.update(over)
    return value


@pytest.fixture()
def ctx(tmp_path, video_project):
    return Context(tmp_path / "app", video_project)


def sampled(ctx, match_id="m1", set_id="s1", **match_over):
    create_match(ctx, body(id=match_id, **match_over))
    sample_window(ctx, match_id, {"set_id": set_id, "label": "Set", "start_seconds": 1, "end_seconds": 7,
                                  "step_seconds": 2})
    return load_registry(ctx)["matches"][match_id]["sets"][set_id]["frames"]


# Well-spread points (pitch coordinates come from the catalog; pixels are arbitrary but consistent with a homography).
GOOD = [("halfway_x_touchline_a", 80, 10), ("halfway_x_touchline_b", 80, 90), ("ten_m_a_x_touchline_a", 60, 12),
        ("ten_m_b_x_touchline_b", 100, 88), ("ten_m_a_x_touchline_b", 62, 86), ("ten_m_b_x_touchline_a", 98, 14)]


def pts(count=6, **override):
    return [{"name": n, "pixel": {"x": float(x), "y": float(y)}, "obstructed": False} for n, x, y in GOOD[:count]]


def label_frame(ctx, frame, points, match_id="m1", set_id="s1", usable=None):
    first = save_draft(ctx, match_id, set_id, frame["frame_id"], {
        "points": points, "pitch_usable": usable, "seconds_delta": 4, "base_revision": 0,
        "image_sha256": frame["image_sha256"]})
    return submit_draft(ctx, match_id, set_id, frame["frame_id"], {"base_revision": first["draft"]["revision"]})


# ------------------------------------------------------------------ registry and roles
def test_role_is_required_and_locked(ctx):
    with pytest.raises(AppError) as err:
        create_match(ctx, body(role=None))
    assert err.value.status == 400
    with pytest.raises(AppError):
        create_match(ctx, body(role="maybe"))
    create_match(ctx, body(role="test_holdout"))
    with pytest.raises(AppError) as err:
        update_match(ctx, "m1", {"role": "train"})
    assert err.value.status == 403
    assert update_match(ctx, "m1", {"role": "test_holdout", "filmer": "Sam"})["filmer"] == "Sam"
    assert load_registry(ctx)["matches"]["m1"]["role"] == "test_holdout"
    for field in ("video", "id", "role_locked", "sets"):
        with pytest.raises(AppError):
            update_match(ctx, "m1", {field: "x"})


def test_pitch_fields_have_no_defaults(ctx):
    for field in ("pitch_length_m", "in_goal_depth_a_m"):
        bad = body()
        del bad[field]
        with pytest.raises(AppError):
            create_match(ctx, bad)
    with pytest.raises(AppError):  # a number without a source is refused
        create_match(ctx, body(in_goal_depth_a_m=10))
    with pytest.raises(AppError):
        create_match(ctx, body(in_goal_depth_a_m={"value": 10, "source": "unknown"}))
    with pytest.raises(AppError):  # catalog is 100x70 only in M1
        create_match(ctx, body(pitch_length_m={"value": 95, "source": "tape"}))
    match = create_match(ctx, body(in_goal_depth_a_m={"value": 10, "source": "tape"}))
    assert match["in_goal_depth_a_m"] == {"known": True, "value": 10.0, "source": "tape"}
    assert match["in_goal_depth_b_m"]["known"] is False


def test_catalog_always_has_dead_ball_corners_and_goal_posts(ctx):
    create_match(ctx, body())
    match = load_registry(ctx)["matches"]["m1"]
    catalog = catalog_for(match)
    assert len(catalog) == 62 and sum(e["kind"] == "crossing" for e in catalog.values()) == 54
    posts = {n: e for n, e in catalog.items() if e["kind"] == "goal_post"}
    assert sorted(posts) == ["goal_post_a", "goal_post_b", "goal_post_c", "goal_post_d"]
    assert posts["goal_post_a"]["pitch"] == {"x": 0.0, "y": 32.2} and posts["goal_post_d"]["pitch"] == {"x": 100.0, "y": 37.8}
    assert all(e["position_known"] for e in posts.values())
    dead = {n: e for n, e in catalog.items() if e["kind"] == "dead_ball"}
    assert sorted(dead) == ["dead_ball_line_a_x_touchline_a", "dead_ball_line_a_x_touchline_b",
                            "dead_ball_line_b_x_touchline_a", "dead_ball_line_b_x_touchline_b"]
    assert all(e["pitch"] is None and e["position_known"] is False for e in dead.values())  # never an invented depth
    updated = update_match(ctx, "m1", {"in_goal_depth_a_m": {"value": 8, "source": "drawing"}})
    names = catalog_for(updated)
    assert len(names) == 62
    assert names["dead_ball_line_a_x_touchline_a"]["pitch"] == {"x": -8.0, "y": 0.0}
    assert names["dead_ball_line_a_x_touchline_b"]["pitch"] == {"x": -8.0, "y": 70.0}
    assert names["dead_ball_line_a_x_touchline_a"]["position_known"] is True
    assert names["dead_ball_line_b_x_touchline_a"]["pitch"] is None
    # 5 m / 15 m lines do not reach the dead-ball line, so no such crossing is offered even when a depth is known
    assert not any(n.startswith("dead_ball") and not n.endswith(("touchline_a", "touchline_b")) for n in names)


def test_in_goal_depth_set_up_uses_the_sourced_rules(ctx):
    create_match(ctx, body())
    for bad in ({"in_goal_depth_b_m": 7}, {"in_goal_depth_b_m": {"value": 7, "source": "unknown"}},
                {"in_goal_depth_b_m": {"value": -1, "source": "tape"}}, {"in_goal_depth_b_m": {"value": 7}}):
        with pytest.raises(AppError) as err:
            update_match(ctx, "m1", bad)
        assert err.value.status == 400
    match = update_match(ctx, "m1", {"in_goal_depth_b_m": {"value": 7, "source": "tape"}})
    assert match["in_goal_depth_b_m"] == {"known": True, "value": 7.0, "source": "tape"} and match["role"] == "train"
    with pytest.raises(AppError) as err:  # role stays locked
        update_match(ctx, "m1", {"role": "test_holdout"})
    assert err.value.status == 403
    assert update_match(ctx, "m1", {"in_goal_depth_b_m": "unknown"})["in_goal_depth_b_m"]["known"] is False


def test_registry_backup_and_atomic_write(ctx):
    create_match(ctx, body())
    update_match(ctx, "m1", {"filmer": "Sam"})
    backups = list((ctx.root / "backups" / "registry").glob("*.json"))
    assert len(backups) == 1 and bytes_sha256(backups[0].read_bytes()) == backups[0].stem
    assert not list(ctx.root.glob(".*.tmp"))


def test_stored_video_hash_is_reused_not_recomputed(ctx, video_project, monkeypatch):
    video = video_project / "data" / "match.avi"
    folder = video_project / "benchmark" / "detection_testset_demo"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"videos": {"v": {"path": "data/match.avi", "size_bytes": video.stat().st_size,
                                                      "sha256": "ab" * 32}}}))
    monkeypatch.setattr(registry_module, "file_sha256", lambda p: pytest.fail("must not rehash"))
    try:
        match = create_match(ctx, body())
    finally:
        manifest.unlink()
    assert match["video"]["sha256"] == "ab" * 32 and "reused" in match["video"]["sha256_source"]


def test_video_hash_is_computed_when_size_differs(ctx, video_project):
    match = create_match(ctx, body())
    assert match["video"]["sha256_source"] == "computed" and len(match["video"]["sha256"]) == 64


# ------------------------------------------------------------------ sampling
def test_window_plan_matches_the_brief():
    video = {"fps": 30.000001193526362, "frame_count": 251356}
    plan = plan_window(video, 2400, 2430, 3)
    assert [i for i, _ in plan] == [72000 + 90 * k for k in range(11)]
    assert plan[1][1] == pytest.approx(2403.0)


def test_sampling_records_identity_and_rechecks_hash(ctx):
    frames = sampled(ctx)
    assert [f["frame_index"] for f in frames] == [30, 90, 150, 210]
    for f in frames:
        assert (f["width"], f["height"]) == (W, H) and len(f["image_sha256"]) == 64
        assert "read_forward_check" in f["read"] and f["time_seconds"] == f["frame_index"] / 30
        assert bytes_sha256(load_frame_image(ctx, "m1", f)) == f["image_sha256"]
    manifest = json.loads((ctx.frames_dir("m1") / "manifest.json").read_text())
    assert manifest["frames"][0]["contains_overlays"] is False and Path(manifest["source_video"]).is_absolute()
    (ctx.frames_dir("m1") / frames[0]["image"]).write_bytes(b"changed")
    with pytest.raises(AppError) as err:
        load_frame_image(ctx, "m1", frames[0])
    assert err.value.status == 409


def test_sampling_rejects_bad_windows(ctx):
    create_match(ctx, body())
    for bad in ({"start_seconds": 1, "end_seconds": 0, "step_seconds": 1}, {"start_seconds": 0, "end_seconds": 5, "step_seconds": 0},
                {"start_seconds": 0, "end_seconds": 500, "step_seconds": 1}):
        with pytest.raises(AppError):
            sample_window(ctx, "m1", {"set_id": "x", "label": "x", **bad})


# ------------------------------------------------------------------ checks
def test_four_points_have_no_check_and_five_get_errors():
    catalog = catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}})
    assert point_check(pts(3), catalog)["status"] == "too_few_points"
    four = point_check(pts(4), catalog)
    assert four["status"] == "no_check_possible" and "add another point" in four["message"]
    assert "points" not in four
    # Clicks generated by a true homography, then one click moved 40 px (about 5 m); with mild perspective it is the worst point.
    # (Under strong perspective a far-away leverage point can score worse: the numbers are a hint, not proof.)
    h = np.array([[8.0, 0.5, 50.0], [0.3, 8.0, 40.0], [0.00005, 0.0001, 1.0]])
    names = ["goal_line_a_x_touchline_a", "goal_line_a_x_touchline_b", "twenty_two_a_x_fifteen_m_touch_a",
             "twenty_two_b_x_fifteen_m_touch_b", "halfway_x_touchline_a", "halfway_x_touchline_b",
             "goal_line_b_x_touchline_a", "goal_line_b_x_touchline_b"]
    points = []
    for name in names:
        p = catalog[name]["pitch"]
        v = h @ np.array([p["x"], p["y"], 1.0])
        points.append({"name": name, "pixel": {"x": float(v[0] / v[2]), "y": float(v[1] / v[2])}})
    clean = point_check(points, catalog)
    assert clean["status"] == "checked" and max(r["fit_residual_m"] for r in clean["points"]) < 1e-3
    points[4]["pixel"]["x"] += 40
    bad = point_check(points, catalog)
    assert bad["worst"] == points[4]["name"] and bad["worst_metric"].startswith("rms_without_m")
    row = next(r for r in bad["points"] if r["name"] == points[4]["name"])
    assert row["loo_error_m"] > 1.0 and bad["caveat"]


def test_collinear_points_give_no_check():
    catalog = catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}})
    names = [n for n in catalog if n.endswith("_x_touchline_a")][:5]
    points = [{"name": n, "pixel": {"x": 10.0 + 12 * i, "y": 20.0}} for i, n in enumerate(names)]
    assert point_check(points, catalog)["status"] == "no_check_possible"


def test_hidden_check_does_not_compute(monkeypatch):
    catalog = catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}})
    from videoanalyst.labeling_app import checks
    calls = []
    real = checks.compute_homographies
    monkeypatch.setattr(checks, "compute_homographies", lambda *a: calls.append(1) or real(*a))
    hidden = point_check(pts(5), catalog, reveal=False)
    assert hidden["status"] == "hidden_until_submit" and "points" not in hidden
    n_hidden = len(calls)
    point_check(pts(5), catalog, reveal=True)
    assert len(calls) > n_hidden


# ------------------------------------------------------------------ blind mode
def walk(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk(v)


def test_blind_view_never_exposes_model_output(ctx):
    frames = sampled(ctx, role="test_holdout")
    frame = frames[0]
    save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": pts(6), "seconds_delta": 1, "base_revision": 0,
                                                     "image_sha256": frame["image_sha256"]})
    view = frame_view(ctx, "m1", "s1", frame["frame_id"])
    assert view["blind"] and view["blind_forced"]
    assert view["check"]["status"] == "hidden_until_submit" and not FORBIDDEN_KEYS & set(walk(view))
    assert "loo_error_m" not in json.dumps(view) and "fit_residual_m" not in json.dumps(view)
    assert not view["frame"]["image_url"].endswith("grid")
    # The client may not turn blind off for a holdout match.
    assert frame_view(ctx, "m1", "s1", frame["frame_id"], request_blind=False)["blind"] is True
    done = submit_draft(ctx, "m1", "s1", frame["frame_id"], {"base_revision": view["draft"]["revision"]})
    assert done["check"]["status"] == "checked" and not FORBIDDEN_KEYS & set(walk(done))
    with pytest.raises(AppError) as err:
        reopen_draft(ctx, "m1", "s1", frame["frame_id"])
    assert err.value.status == 403
    with pytest.raises(AppError) as err:  # locked
        save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": [], "base_revision": 2, "image_sha256": frame["image_sha256"]})
    assert err.value.status == 409


def test_grading_set_is_blind_even_in_a_train_match(ctx):
    create_match(ctx, body())
    sample_window(ctx, "m1", {"set_id": "g", "label": "g", "start_seconds": 1, "end_seconds": 1, "step_seconds": 1, "grading": True})
    frame = load_registry(ctx)["matches"]["m1"]["sets"]["g"]["frames"][0]
    assert frame_view(ctx, "m1", "g", frame["frame_id"])["blind_forced"] is True


def test_train_frames_show_errors_live_and_can_reopen(ctx):
    frame = sampled(ctx)[0]
    view = save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": pts(6), "base_revision": 0, "image_sha256": frame["image_sha256"]})
    assert not view["blind"] and view["check"]["status"] == "checked"
    assert frame_view(ctx, "m1", "s1", frame["frame_id"], request_blind=True)["check"]["status"] == "hidden_until_submit"
    submit_draft(ctx, "m1", "s1", frame["frame_id"], {"base_revision": view["draft"]["revision"]})
    assert reopen_draft(ctx, "m1", "s1", frame["frame_id"])["draft"]["submitted"] is False


def test_draft_rules(ctx):
    frame = sampled(ctx)[0]
    key = {"image_sha256": frame["image_sha256"], "base_revision": 0}
    pixel = lambda x, y: {"name": "halfway_x_touchline_a", "pixel": {"x": x, "y": y}}  # noqa: E731
    for bad, why in (([pixel(10, 10), pixel(20, 20)], "duplicate"), ([pixel(W, 10)], "inside"), ([pixel(-1, 10)], "inside"),
                     ([pixel(float("nan"), 3)], "inside"), ([{"name": "nope", "pixel": {"x": 1, "y": 1}}], "catalog"),
                     ([{**pixel(1, 1), "extra": 1}], "structure")):
        with pytest.raises(AppError) as err:
            save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": bad, **key})
        assert err.value.status == 422 and why in err.value.message
    with pytest.raises(AppError):
        save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": [], **key, "image_sha256": "0" * 64})
    ok = save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": [pixel(W - 0.5, 5)], "seconds_delta": 5000, **key})
    assert ok["draft"]["seconds_spent"] == 600.0 and ok["draft"]["revision"] == 1
    with pytest.raises(AppError) as err:  # stale revision
        save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": [], **key})
    assert err.value.status == 409
    with pytest.raises(AppError):  # four points are needed to submit
        submit_draft(ctx, "m1", "s1", frame["frame_id"], {"base_revision": 1})
    saved = json.loads(draft_path(ctx, "m1", "s1", frame["frame_id"]).read_text())
    assert saved["saved_at"] and saved["seconds_spent"] == 600.0
    assert not ctx.corpus_path("m1").exists(), "drafts never write the corpus"


# ------------------------------------------------------------------ apply
def test_apply_writes_existing_schema_and_backs_up(ctx):
    frames = sampled(ctx, role="test_holdout")
    label_frame(ctx, frames[0], pts(6))
    first = apply_match(ctx, "m1", {"confirm": True})
    assert first["anchors"] == 1 and first["backup"] is None and first["exporter_load"]["loadable"] is False
    label_frame(ctx, frames[1], pts(5))
    second = apply_match(ctx, "m1", {"confirm": True})
    assert second["backup"] and second["exporter_load"]["loadable"] is True
    backup = ctx.root / "backups" / "corpus" / "m1" / second["backup"]
    assert bytes_sha256(backup.read_bytes()) == backup.stem
    corpus = json.loads(ctx.corpus_path("m1").read_text())
    anchor = corpus["anchors"][0]
    point = anchor["intersections"][0]
    assert {"name", "pitch", "pixel", "x_line", "y_line", "training_labels"} <= set(point)
    assert point["training_labels"]["manually_clicked"] is True and point["training_labels"]["in_usable_frame"] is True
    assert {"frame_index", "frame_time_seconds", "review_status"} <= set(anchor) and "homography" not in anchor
    assert corpus["training_policy"]["manual_anchors_only"] is True and corpus["training_policy"]["grading_only_never_train"] is True
    assert corpus["coordinate_system"]["in_goal_depth_a_m"] is None
    assert corpus["coordinate_system"]["playing_area_size"] == "nominal_100x70_not_measured"
    assert corpus["summary"]["anchor_frames"] == 2 and anchor["labeling"]["seconds_spent"] == 4
    validate_corpus(corpus)
    third = apply_match(ctx, "m1", {"confirm": True})  # idempotent re-apply replaces, never duplicates
    assert third["anchors"] == 2


def test_apply_needs_confirmation_and_skips_unsubmitted(ctx):
    frames = sampled(ctx)
    save_draft(ctx, "m1", "s1", frames[0]["frame_id"], {"points": pts(6), "base_revision": 0, "image_sha256": frames[0]["image_sha256"]})
    for bad in ({}, {"confirm": "yes"}, {"confirm": True, "x": 1}):
        with pytest.raises(AppError):
            apply_match(ctx, "m1", bad)
    result = apply_match(ctx, "m1", {"confirm": True})
    assert result["applied_frames"] == 0 and result["skipped_unsubmitted"] == 1


def tamper(ctx, frame, mutate, rehash=True):
    path = draft_path(ctx, "m1", "s1", frame["frame_id"])
    draft = json.loads(path.read_text())
    mutate(draft)
    if rehash:
        draft["points_sha256"] = points_hash(draft["points"])
    path.write_text(json.dumps(draft))


@pytest.mark.parametrize("name,mutate,expected", [
    ("bad name", lambda d: d["points"][0].update(name="not_in_catalog"), "catalog"),
    ("out of image", lambda d: d["points"][0]["pixel"].update(x=W + 5), "inside"),
    ("negative", lambda d: d["points"][0]["pixel"].update(y=-0.5), "inside"),
    ("duplicate", lambda d: d["points"].append(dict(d["points"][0])), "duplicate"),
    ("too few", lambda d: d.update(points=d["points"][:3]), "fewer than 4"),
    ("different image", lambda d: d.update(image_sha256="1" * 64), "differs"),
])
def test_apply_refuses_invalid_drafts_and_writes_nothing(ctx, name, mutate, expected):
    frames = sampled(ctx)
    label_frame(ctx, frames[0], pts(6))
    tamper(ctx, frames[0], mutate)
    with pytest.raises(AppError) as err:
        apply_match(ctx, "m1", {"confirm": True})
    assert err.value.status == 422 and expected in json.dumps(err.value.details)
    assert not ctx.corpus_path("m1").exists()


def test_apply_refuses_points_edited_after_submit(ctx):
    frames = sampled(ctx)
    label_frame(ctx, frames[0], pts(6))
    tamper(ctx, frames[0], lambda d: d["points"][0]["pixel"].update(x=70.0), rehash=False)
    with pytest.raises(AppError) as err:
        apply_match(ctx, "m1", {"confirm": True})
    assert "hash" in json.dumps(err.value.details)


def test_apply_refuses_image_hash_mismatch(ctx):
    frames = sampled(ctx)
    label_frame(ctx, frames[0], pts(6))
    (ctx.frames_dir("m1") / frames[0]["image"]).write_bytes(b"swapped")
    with pytest.raises(AppError) as err:
        apply_match(ctx, "m1", {"confirm": True})
    assert "sha256" in json.dumps(err.value.details) and not ctx.corpus_path("m1").exists()


def test_apply_refuses_when_depth_change_invalidates_existing_points(ctx):
    frames = sampled(ctx, in_goal_depth_a_m={"value": 8, "source": "tape"})
    dead = {"name": "dead_ball_line_a_x_touchline_a", "pixel": {"x": 5.0, "y": 5.0}, "obstructed": False}
    label_frame(ctx, frames[0], [dead, *pts(5)])
    apply_match(ctx, "m1", {"confirm": True})
    update_match(ctx, "m1", {"in_goal_depth_a_m": {"value": 9, "source": "drawing"}})
    label_frame(ctx, frames[1], pts(5))
    with pytest.raises(AppError) as err:
        apply_match(ctx, "m1", {"confirm": True})
    assert "_existing_corpus" in err.value.details


def test_unusable_frames_are_recorded_not_anchored(ctx):
    frames = sampled(ctx)
    save_draft(ctx, "m1", "s1", frames[0]["frame_id"], {"points": [], "pitch_usable": False, "unusable_reason": "close-up",
                                                         "base_revision": 0, "image_sha256": frames[0]["image_sha256"]})
    submit_draft(ctx, "m1", "s1", frames[0]["frame_id"], {"base_revision": 1})
    apply_match(ctx, "m1", {"confirm": True})
    corpus = json.loads(ctx.corpus_path("m1").read_text())
    assert corpus["anchors"] == [] and corpus["unusable_frames"][0]["reason"] == "close-up"


def test_applied_corpus_loads_in_the_pitch_exporter(ctx, tmp_path):
    frames = sampled(ctx, role="train")
    for frame in frames[:3]:
        label_frame(ctx, frame, pts(6))
    apply_match(ctx, "m1", {"confirm": True})
    # Copy into a project layout the exporter accepts (it only reads benchmark/anchors).
    project = tmp_path / "exporter_project"
    anchors = project / "benchmark" / "anchors"
    anchors.mkdir(parents=True)
    shutil.copy(ctx.corpus_path("m1"), anchors / "m1.manual-anchors.json")
    shutil.copytree(ctx.frames_dir("m1"), anchors / "frames")
    (project / "benchmark" / "configs").mkdir()
    corpus = json.loads((anchors / "m1.manual-anchors.json").read_text())
    config = project / "benchmark" / "configs" / "training.json"
    indexes = [a["frame_index"] for a in corpus["anchors"]]
    config.write_text(json.dumps({
        "project_root": "../..", "anchor_corpus": "benchmark/anchors/m1.manual-anchors.json",
        "frames_manifest": "benchmark/anchors/frames/manifest.json", "dataset_dir": "output/dataset",
        "minimum_split_gap_seconds": 1.0,
        "splits": {"train": [indexes[0]], "validation": [indexes[1]], "test": [indexes[2]]}}))
    # Exporter compares the manifest's source_video with root/corpus.source_video; point both at the same absolute file.
    manifest_path = anchors / "frames" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source_video"] = str((project / corpus["source_video"]).resolve())
    manifest_path.write_text(json.dumps(manifest))
    result = export_dataset(config)
    assert result["status"] == "dataset_exported"
    assert result["summary"]["train"]["supervised_points"] == 6
    _, samples = load_split(result["manifest"], "test")
    assert len(samples[0]["labels"]) == 6 and all(label["supervised"] for label in samples[0]["labels"])


def test_exporter_rejects_the_app_corpus_location(ctx):
    """The corpus lives outside benchmark/anchors, which is what keeps a holdout match out of training."""
    frames = sampled(ctx, role="test_holdout")
    label_frame(ctx, frames[0], pts(6))
    apply_match(ctx, "m1", {"confirm": True})
    config = ctx.root / "training.json"
    config.write_text(json.dumps({"project_root": ".", "anchor_corpus": "corpora/m1.manual-anchors.json",
                                  "frames_manifest": "matches/m1/frames/manifest.json", "dataset_dir": "output/x",
                                  "minimum_split_gap_seconds": 1, "splits": {"train": [1], "validation": [2], "test": [3]}}))
    with pytest.raises(ValueError, match="benchmark/anchors"):
        export_dataset(config)


# ------------------------------------------------------------------ sealed frames
def make_testset(project, sealed_name="trapimg-f000200"):
    folder = project / "benchmark" / "detection_testset_fake"
    images = project / "output" / "fake_images"
    images.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, index, split in (("open-f000060", 60, "open"), ("open-f000120", 120, "open"), (sealed_name, 200, "sealed")):
        image = np.full((H, W, 3), index % 255, np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        data = encoded.tobytes()
        (images / f"{name}.png").write_bytes(data)
        entries.append({"id": name, "video": "v", "split": split, "frame_index": index, "image": f"{name}.png",
                        "sha256": bytes_sha256(data), "width": W, "height": H, "read": {"backend": "test"}})
    return folder, images, entries


def test_sealed_images_are_never_read(ctx, video_project, monkeypatch):
    folder, images, entries = make_testset(video_project)
    create_match(ctx, body())
    match = load_registry(ctx)["matches"]["m1"]
    manifest = {"schema": "detection-testset-manifest-v1", "testset_id": "fake", "images_dir": "output/fake_images",
                "videos": {"v": {"path": match["video"]["path"], "sha256": match["video"]["sha256"]}}, "frames": entries}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    touched = []
    real_read, real_open, real_imread, real_imdecode = Path.read_bytes, Path.open, cv2.imread, cv2.imdecode
    monkeypatch.setattr(Path, "read_bytes", lambda self: touched.append(str(self)) or real_read(self))
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: touched.append(str(self)) or real_open(self, *a, **k))
    monkeypatch.setattr(cv2, "imread", lambda path, *a: touched.append(str(path)) or real_imread(path, *a))
    import builtins
    real_builtin_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: touched.append(str(f)) or real_builtin_open(f, *a, **k))
    try:
        frame_set = import_open_frames(ctx, "m1", {"set_id": "open", "label": "open", "grading": True,
                                                   "manifest_path": "benchmark/detection_testset_fake/manifest.json",
                                                   "video_key": "v"})
    finally:
        monkeypatch.undo()
        shutil.rmtree(folder)
    assert [f["frame_index"] for f in frame_set["frames"]] == [60, 120]
    assert not [p for p in touched if "trapimg" in p.lower()], touched
    registry_text = ctx.registry_path.read_text()
    assert "trapimg" not in registry_text and 200 not in {f["frame_index"] for f in frame_set["frames"]}
    listing = (ctx.frames_dir("m1") / "manifest.json").read_text()
    assert "f000200" not in listing
    assert sorted(p.name for p in (ctx.frames_dir("m1") / "open").glob("*.png")) == [
        "t0000002.00-f000060.png", "t0000004.00-f000120.png"]


def test_loader_refuses_any_non_open_frame(ctx):
    sealed = {"frame_id": "f000200", "frame_index": 200, "visibility": "sealed", "image_sha256": "0" * 64}
    with pytest.raises(AppError) as err:
        load_frame_image(ctx, "m1", sealed)
    assert err.value.status == 403
    assert not hasattr(frames_module, "load_sealed_image") and "sealed" not in frames_module.load_frame_image.__code__.co_names


def test_import_requires_matching_video_and_safe_manifest_path(ctx, video_project):
    create_match(ctx, body())
    for path in ("../evil/manifest.json", "benchmark/anchors/x.json", "benchmark/detection_testset_x/../../x.json"):
        with pytest.raises(AppError):
            import_open_frames(ctx, "m1", {"set_id": "o", "label": "o", "manifest_path": path, "video_key": "v"})


# ------------------------------------------------------------------ HTTP: security and API
@pytest.fixture()
def running(ctx):
    sampled(ctx, role="test_holdout")
    server = make_server(ctx.root, ctx.project_root, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def call(server, method, path, payload=None, headers=None, raw_body=None):
    host, port = server.server_address
    connection = http.client.HTTPConnection(host, port, timeout=20)
    head = {"Host": f"127.0.0.1:{port}"}
    data = raw_body
    if payload is not None:
        data = json.dumps(payload).encode()
        head["Content-Type"] = "application/json"
    head.update(headers or {})
    connection.request(method, path, body=data, headers=head)
    response = connection.getresponse()
    content = response.read()
    connection.close()
    return response.status, content, response


def jcall(*args, **kwargs):
    status, content, _ = call(*args, **kwargs)
    return status, json.loads(content)


def test_server_binds_loopback_only(running):
    assert running.server_address[0] == "127.0.0.1"


def test_pages_and_home_listing(running):
    status, content, response = call(running, "GET", "/")
    assert status == 200 and b"Labeling app" in content and "default-src 'self'" in response.getheader("Content-Security-Policy")
    for path, marker in (("/calibrate", b"Pitch calibration"), ("/static/core.js", b"LabelCore"), ("/static/calibrate.js", b"showWorkspace")):
        status, content, _ = call(running, "GET", path)
        assert status == 200 and marker in content
    status, data = jcall(running, "GET", "/api/matches")
    match = data["matches"][0]
    assert match["role"] == "test_holdout" and match["tools"][0]["id"] == "calibration"
    assert match["sets"][0]["progress"]["total"] == 4 and match["sets"][0]["progress"]["submitted"] == 0


@pytest.mark.parametrize("path", [
    "/static/../registry.json", "/static/%2e%2e/registry.json", "/static/..%2fregistry.json", "/static/core.js/../../x",
    "/static/nope.js", "/static/", "/static/..\\registry.json", "/../registry.json", "/api/matches/..%2f..%2fregistry",
    "/api/matches/m1/sets/..%2f..%2f/frames/f000030", "/api/matches/M1", "/api/matches/m1/sets/s1/frames/..",
    "/api/matches/m1/sets/s1/frames/f1%00/image", "/registry.json", "/matches/m1/frames/manifest.json"])
def test_path_traversal_and_unknown_paths_are_rejected(running, path):
    status, content, _ = call(running, "GET", path)
    assert status in (400, 404), (path, status)
    assert b"registry" not in content.lower() or status == 400 or b'"error"' in content


def test_host_origin_and_content_type_checks(running):
    status, _, _ = call(running, "GET", "/api/matches", headers={"Host": "evil.example:80"})
    assert status == 403
    status, _, _ = call(running, "POST", "/api/matches/m1/apply", {"confirm": True}, headers={"Origin": "http://evil.example"})
    assert status == 403
    status, _, _ = call(running, "POST", "/api/matches/m1/apply", raw_body=b'{"confirm": true}', headers={"Content-Type": "text/plain"})
    assert status == 415
    status, _, _ = call(running, "POST", "/api/matches/m1/apply", raw_body=b"{not json", headers={"Content-Type": "application/json"})
    assert status == 400
    status, _, _ = call(running, "POST", "/api/matches/m1/apply", raw_body=b"[1]", headers={"Content-Type": "application/json"})
    assert status == 400
    # Send headers only: the server rejects on Content-Length and closes, and on Windows a body still
    # being written can hit a connection reset, which made this check flaky.
    host, port = running.server_address
    connection = http.client.HTTPConnection(host, port, timeout=20)
    connection.putrequest("POST", "/api/matches/m1/apply", skip_host=True)
    for name, value in (("Host", f"127.0.0.1:{port}"), ("Content-Type", "application/json"), ("Content-Length", "2000000")):
        connection.putheader(name, value)
    connection.endheaders()
    response = connection.getresponse()
    response.read()
    connection.close()
    assert response.status == 413


def test_api_role_lock_blind_flow_and_apply(running, ctx):
    status, data = jcall(running, "PATCH", "/api/matches/m1", {"role": "train"})
    assert status == 403
    base = "/api/matches/m1/sets/s1/frames/f000030"
    status, image, response = call(running, "GET", base + "/image")
    assert status == 200 and response.getheader("Content-Type") == "image/png" and image.startswith(b"\x89PNG")
    status, view = jcall(running, "GET", base)
    sha = view["frame"]["image_sha256"]
    status, view = jcall(running, "PUT", base + "/draft", {"points": pts(6), "base_revision": 0, "image_sha256": sha, "seconds_delta": 3})
    assert status == 200 and view["blind"] and view["check"]["status"] == "hidden_until_submit"
    assert not FORBIDDEN_KEYS & set(walk(view)) and "error_m" not in json.dumps(view)
    status, _ = jcall(running, "PUT", base + "/draft", {"points": [], "base_revision": 0, "image_sha256": sha})
    assert status == 409
    status, data = jcall(running, "PUT", base + "/draft", {"points": [pts(1)[0], pts(1)[0]], "base_revision": 1, "image_sha256": sha})
    assert status == 422 and "duplicate" in data["error"]
    status, view = jcall(running, "POST", base + "/submit", {"base_revision": 1})
    assert status == 200 and view["check"]["status"] == "checked"
    status, data = jcall(running, "POST", "/api/matches/m1/apply", {"confirm": True})
    assert status == 200 and data["applied_frames"] == 1
    status, data = jcall(running, "GET", "/api/matches/m1/sets/s1")
    assert data["frames"][0]["status"] == "submitted" and data["set"]["progress"]["applied"] == 1
    status, data = jcall(running, "GET", "/api/matches/m1/catalog")
    assert len(data["points"]) == 62 and data["in_goal_depth"]["a"]["known"] is False
    dead = [p for p in data["points"] if p["kind"] == "dead_ball"]
    assert len(dead) == 4 and all(p["pitch"] is None and p["position_known"] is False for p in dead)


def test_api_never_serves_non_open_frames(running, ctx):
    registry = json.loads(ctx.registry_path.read_text())
    frames = registry["matches"]["m1"]["sets"]["s1"]["frames"]
    frames.append({**frames[0], "frame_id": "f000999", "frame_index": 999, "visibility": "sealed", "image": None})
    ctx.registry_path.write_text(json.dumps(registry))
    for suffix in ("", "/image"):
        status, _, _ = call(running, "GET", "/api/matches/m1/sets/s1/frames/f000999" + suffix)
        assert status == 403
    status, data = jcall(running, "GET", "/api/matches/m1/sets/s1")
    assert all(row["frame_id"] != "f000999" for row in data["frames"])
    status, _ = jcall(running, "PUT", "/api/matches/m1/sets/s1/frames/f000999/draft", {"points": [], "base_revision": 0, "image_sha256": "x"})
    assert status == 403
    summary = json.dumps(jcall(running, "GET", "/api/matches")[1])
    assert '"total": 4' in summary


# ------------------------------------------------------------------ M1 polish: dry-run apply, min_points, summary, static page rules
def snapshot_tree(root):
    return {str(p.relative_to(root)): bytes_sha256(p.read_bytes()) for p in sorted(Path(root).rglob("*")) if p.is_file()}


def test_apply_dry_run_returns_counts_and_writes_nothing(ctx):
    frames = sampled(ctx, role="test_holdout")
    label_frame(ctx, frames[0], pts(6))
    label_frame(ctx, frames[1], pts(5))
    save_draft(ctx, "m1", "s1", frames[2]["frame_id"], {"points": pts(4), "base_revision": 0, "image_sha256": frames[2]["image_sha256"]})
    before = snapshot_tree(ctx.root)
    preview = apply_match(ctx, "m1", {"dry_run": True})
    assert preview["status"] == "dry_run" and preview["written"] is False
    assert preview["frames"] == 2 and preview["points"] == 11 and preview["unusable_frames"] == 0
    assert preview["skipped_unsubmitted"] == 1 and preview["backup_would_be_made"] is False
    assert snapshot_tree(ctx.root) == before, "dry run must not create or change any file (corpus, backup, apply log)"
    assert not ctx.corpus_path("m1").exists() and not (ctx.root / "applies").exists() and not (ctx.root / "backups" / "corpus").exists()
    apply_match(ctx, "m1", {"confirm": True})  # the real apply still works, and now a backup would be made
    after_real = snapshot_tree(ctx.root)
    again = apply_match(ctx, "m1", {"dry_run": True, "confirm": True})  # confirm does not turn a dry run into a write
    assert again["status"] == "dry_run" and again["backup_would_be_made"] is True
    assert snapshot_tree(ctx.root) == after_real


def test_apply_dry_run_counts_unusable_and_validates_like_the_real_thing(ctx):
    frames = sampled(ctx)
    label_frame(ctx, frames[0], [], usable=False)
    label_frame(ctx, frames[1], pts(6))
    preview = apply_match(ctx, "m1", {"dry_run": True})
    assert preview["frames"] == 2 and preview["points"] == 6 and preview["unusable_frames"] == 1
    tamper(ctx, frames[1], lambda d: d["points"][0]["pixel"].update(x=-5.0), rehash=False)
    before = snapshot_tree(ctx.root)
    with pytest.raises(AppError) as err:
        apply_match(ctx, "m1", {"dry_run": True})
    assert err.value.status == 422 and snapshot_tree(ctx.root) == before


def test_apply_without_confirm_is_still_refused_and_dry_run_must_be_boolean(ctx):
    sampled(ctx)
    for bad in ({}, {"dry_run": False}, {"dry_run": "yes"}, {"dry_run": 1}, {"confirm": False, "dry_run": False},
                {"dry_run": True, "other": 1}):
        with pytest.raises(AppError) as err:
            apply_match(ctx, "m1", bad)
        assert err.value.status == 400, bad
    assert not ctx.corpus_path("m1").exists()


def test_frame_view_exposes_min_points_and_check_summary(ctx):
    frames = sampled(ctx, role="test_holdout")
    view = frame_view(ctx, "m1", "s1", frames[0]["frame_id"])
    assert view["min_points"] == 4
    assert "4 points is the minimum" in view["check"]["summary"] and view["check"]["message"]  # old field kept
    summaries = {}
    for n in (0, 3, 4, 5):
        draft_points = pts(n) if n else []
        summaries[n] = point_check(draft_points, catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}}), reveal=False)
    assert summaries[3]["summary"].startswith("3 of 4 points placed")
    assert "after you submit" in summaries[4]["summary"]
    assert summaries[5]["status"] == "hidden_until_submit" and "locks" in summaries[5]["summary"]
    for s in summaries.values():  # the blind summary carries no error number and no per-point data
        assert "points" not in s and "worst" not in s
        assert " m." not in s["summary"] and "off by" not in s["summary"].lower().replace("how far each point is off", "")


def test_check_summary_by_status_and_live_wording():
    catalog = catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}})
    assert "Add a 5th point" in point_check(pts(4), catalog, reveal=True)["summary"]
    assert "after you submit" in point_check(pts(4), catalog, reveal=False)["summary"]
    names = [n for n in catalog if n.endswith("_x_touchline_a")][:5]
    flat = [{"name": n, "pixel": {"x": 10.0 + 12 * i, "y": 20.0}} for i, n in enumerate(names)]
    assert "too close together" in point_check(flat, catalog)["summary"]
    checked = point_check(pts(6), catalog)
    assert checked["status"] == "checked" and "check this one" in checked["summary"] and checked["caveat"]
    assert checked["explain"] and checked["points"]  # the old fields stay next to the new summary


def test_blind_view_keeps_hidden_summary_until_submit_and_reveals_after(ctx):
    frames = sampled(ctx, role="test_holdout")
    frame = frames[0]
    first = save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": pts(6), "base_revision": 0, "image_sha256": frame["image_sha256"]})
    assert first["check"]["status"] == "hidden_until_submit" and "points" not in first["check"] and "worst" not in first["check"]
    assert "explain" not in first["check"] and "caveat" not in first["check"]
    done = submit_draft(ctx, "m1", "s1", frame["frame_id"], {"base_revision": first["draft"]["revision"]})
    assert done["check"]["status"] == "checked" and done["check"]["caveat"] and done["min_points"] == 4


def test_api_dry_run_endpoint_writes_nothing_and_real_apply_needs_confirm(running, ctx):
    base = "/api/matches/m1/sets/s1/frames/f000030"
    status, view = jcall(running, "GET", base)
    sha = view["frame"]["image_sha256"]
    jcall(running, "PUT", base + "/draft", {"points": pts(6), "base_revision": 0, "image_sha256": sha})
    jcall(running, "POST", base + "/submit", {"base_revision": 1})
    assert view["min_points"] == 4
    before = snapshot_tree(ctx.root)
    status, data = jcall(running, "POST", "/api/matches/m1/apply", {"dry_run": True})
    assert status == 200 and data["status"] == "dry_run" and data["frames"] == 1 and data["points"] == 6
    assert snapshot_tree(ctx.root) == before
    status, _ = jcall(running, "POST", "/api/matches/m1/apply", {})
    assert status == 400 and snapshot_tree(ctx.root) == before
    status, data = jcall(running, "POST", "/api/matches/m1/apply", {"confirm": True})
    assert status == 200 and data["status"] == "applied" and ctx.corpus_path("m1").exists()


STATIC_DIR = Path(registry_module.__file__).parent / "static"


def test_static_pages_never_use_html_injection_or_external_network():
    for name in ("calibrate.js", "home.js", "core.js"):
        source = (STATIC_DIR / name).read_text(encoding="utf-8")
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            assert banned not in source, (name, banned)
    for name in ("calibrate.html", "home.html", "style.css", "calibrate.js", "home.js", "core.js"):
        source = (STATIC_DIR / name).read_text(encoding="utf-8")
        assert "style=\"" not in source or name.endswith(".js"), name  # the CSP forbids inline style attributes
        urls = [u for u in __import__("re").findall(r"https?://[^\s'\"<>)]+", source) if "www.w3.org/2000/svg" not in u]
        assert urls == [], (name, urls)
        assert "<link rel=\"stylesheet\" href=\"http" not in source


def test_calibrate_page_never_reads_projection_or_sealed_data():
    source = (STATIC_DIR / "calibrate.js").read_text(encoding="utf-8")
    for banned in ("projected", "homography", "ground_truth", "ground-truth", "sealed", "predictions", "benchmark/"):
        assert banned not in source.lower(), banned
    assert "keepalive: true" in source and "visibilityState" in source


def js_const(source, name):
    import re
    return re.search(rf"(?:const )?{name} = \[([^\]]*)\]", source).group(1)


def test_diagram_constants_match_pitch_geometry_and_the_catalog():
    import re
    from videoanalyst.pitch_geometry import POINT_LANDMARKS, X_LINES, Y_LINES
    core = (STATIC_DIR / "core.js").read_text(encoding="utf-8")
    xs, ys = (re.findall(r"'([a-z_]+)'", js_const(core, n)) for n in ("DIAGRAM_X", "DIAGRAM_Y"))
    xm, ym = ([float(v) for v in js_const(core, n).split(",")] for n in ("X_METRES", "Y_METRES"))
    assert xs == list(X_LINES) and ys == list(Y_LINES)
    assert xm == [X_LINES[n].coordinate for n in xs] and ym == [Y_LINES[n].coordinate for n in ys]
    assert re.findall(r"'([a-z_]+)'", js_const(core, "POSTS")) == list(POINT_LANDMARKS)
    post_y = [float(v) for v in re.search(r"POST_Y = \[([^\]]*)\]", core).group(1).split(",")]
    assert post_y == [POINT_LANDMARKS["goal_post_a"].pitch_y, POINT_LANDMARKS["goal_post_b"].pitch_y]
    assert [POINT_LANDMARKS[n].pitch_x for n in POINT_LANDMARKS] == [0.0, 0.0, 100.0, 100.0]
    assert re.search(r"PITCH_L = 100, PITCH_W = 70", core)


def layout_names(depth, flip):
    """Run core.js's pitchLayout in node and return the cell names, kinds and positions."""
    import shutil as _sh, subprocess
    node = _sh.which("node")
    if node is None:
        pytest.skip("node is not available")
    script = ("const fs=require('fs');const vm=require('vm');const c=vm.createContext({console,Math,JSON,Set});c.globalThis=c;"
              f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC_DIR / 'core.js'))},'utf8'),c);"
              f"console.log(JSON.stringify(vm.runInContext('LabelCore.pitchLayout({json.dumps(depth)},{json.dumps(flip)})',c)));")
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True, timeout=60).stdout
    return json.loads(out)


def test_diagram_covers_every_catalog_name_exactly_once_and_is_frame_independent():
    for depth in ({"a": None, "b": None}, {"a": 8.0, "b": None}, {"a": 8.0, "b": 12.0}):
        match = {"in_goal_depth_a_m": {"known": depth["a"] is not None, "value": depth["a"]},
                 "in_goal_depth_b_m": {"known": depth["b"] is not None, "value": depth["b"]}}
        catalog = catalog_for(match)
        layout = layout_names(depth, False)
        names = [c["name"] for c in layout["cells"]]
        assert sorted(names) == sorted(catalog) and len(names) == len(set(names)) == 62
        by_kind = {k: sum(c["kind"] == k for c in layout["cells"]) for k in ("crossing", "goal_post", "dead_ball")}
        assert by_kind == {"crossing": 54, "goal_post": 4, "dead_ball": 4}
        for cell in layout["cells"]:  # drawn position = catalog position (true scale), schematic only when no depth
            entry = catalog[cell["name"]]
            if entry["pitch"] is not None:
                assert (cell["x"], cell["y"]) == (entry["pitch"]["x"], entry["pitch"]["y"]), cell["name"]
                assert cell["schematic"] is False
            else:
                assert cell["schematic"] is True and cell["y"] in (0, 70) and cell["x"] in (-10, 110)
        assert [s["known"] for s in layout["strips"]] == [depth["a"] is not None, depth["b"] is not None]
        if depth["a"] is None:
            assert layout["strips"][0]["label"] == "in-goal (depth not measured)" and layout["strips"][0]["depth"] is None
    # same input, same picture: nothing about a frame, a draft or a check can reach it
    assert layout_names({"a": None, "b": None}, False) == layout_names({"a": None, "b": None}, False)


def test_flip_is_display_only_and_mirrors_positions():
    plain = layout_names({"a": None, "b": 9.0}, False)
    flipped = layout_names({"a": None, "b": 9.0}, True)
    assert [(c["name"], c["kind"]) for c in plain["cells"]] == [(c["name"], c["kind"]) for c in flipped["cells"]]
    view = plain["view"]
    assert flipped["view"] == view and flipped["flip"] is True and plain["flip"] is False
    for a, b in zip(plain["cells"], flipped["cells"]):
        assert a["x"] + b["x"] == pytest.approx(2 * view["x"] + view["w"]) and a["y"] + b["y"] == pytest.approx(2 * view["y"] + view["h"])
    core = (STATIC_DIR / "core.js").read_text(encoding="utf-8")
    calibrate = (STATIC_DIR / "calibrate.js").read_text(encoding="utf-8")
    assert "localStorage.setItem('flip:' + matchId" in calibrate
    assert "flip" not in calibrate.split("function save()")[1].split("function changed()")[0], "flip never reaches a save"
    assert "pitchLayout(depthNow, flip)" in calibrate and "flip" in core


# ------------------------------------------------------------------ dead-ball corners with unknown depth, goal posts
def dead(name="dead_ball_line_a_x_touchline_a", x=20.0, y=30.0, obstructed=False):
    return {"name": name, "pixel": {"x": x, "y": y}, "obstructed": obstructed}


def post(name="goal_post_a", x=40.0, y=50.0, obstructed=False):
    return {"name": name, "pixel": {"x": x, "y": y}, "obstructed": obstructed}


def test_unknown_position_points_are_saved_but_left_out_of_check_errors_and_minimum(ctx):
    frame = sampled(ctx)[0]
    catalog = catalog_for(load_registry(ctx)["matches"]["m1"])
    four_plus_dead = [*pts(3), dead(), dead("dead_ball_line_b_x_touchline_b", 90, 80)]
    check = point_check(four_plus_dead, catalog)
    assert check["status"] == "too_few_points" and check["n"] == 3 and check["n_unknown_position"] == 2
    assert "3 points count towards the check" in check["summary"] and "unknown position" in check["summary"]
    five = point_check([*pts(5), dead()], catalog)
    assert five["status"] == "checked" and five["n"] == 5 and five["n_unknown_position"] == 1
    assert "dead_ball_line_a_x_touchline_a" not in {r["name"] for r in five["points"]}, "no per-point error for an unknown position"
    assert "dead_ball_line_a_x_touchline_a" != five["worst"]
    assert "5 points count towards the check" in five["summary"] and "1 point with an unknown position" in five["summary"]
    same = point_check(pts(5), catalog)
    assert [r["fit_residual_m"] for r in same["points"]] == [r["fit_residual_m"] for r in five["points"]], "an unknown point cannot move the fit"
    four_known = point_check([*pts(4), dead()], catalog)
    assert four_known["status"] == "no_check_possible" and four_known["n"] == 4
    # Submit counts only known positions: 3 known + 1 dead-ball is not enough
    save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": four_plus_dead, "base_revision": 0, "image_sha256": frame["image_sha256"]})
    with pytest.raises(AppError) as err:
        submit_draft(ctx, "m1", "s1", frame["frame_id"], {"base_revision": 1})
    assert err.value.status == 422 and "known position" in err.value.message
    view = save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": [*pts(4), dead()], "base_revision": 1, "image_sha256": frame["image_sha256"]})
    assert view["min_points"] == 4 and view["check"]["n_unknown_position"] == 1
    assert submit_draft(ctx, "m1", "s1", frame["frame_id"], {"base_revision": 2})["draft"]["submitted"] is True


def test_blind_frame_with_unknown_position_points_still_reveals_nothing_before_submit(ctx):
    frame = sampled(ctx, role="test_holdout")[0]
    view = save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": [*pts(6), dead(), post()], "base_revision": 0, "image_sha256": frame["image_sha256"]})
    assert view["blind"] and view["check"]["status"] == "hidden_until_submit"
    assert not FORBIDDEN_KEYS & set(walk(view))
    text = json.dumps(view)
    assert "fit_residual_m" not in text and "loo_error_m" not in text and "worst" not in text and '"pitch"' not in text
    assert view["check"]["n"] == 7 and view["check"]["n_unknown_position"] == 1  # 6 crossings + 1 post count, the dead-ball does not
    assert "left out of the check" in view["check"]["summary"]
    done = submit_draft(ctx, "m1", "s1", frame["frame_id"], {"base_revision": 1})
    assert done["check"]["status"] == "checked"
    assert "dead_ball_line_a_x_touchline_a" not in {r["name"] for r in done["check"]["points"]}


def test_goal_posts_take_part_in_the_check_and_can_be_left_out_silently(ctx):
    frame = sampled(ctx)[0]
    catalog = catalog_for(load_registry(ctx)["matches"]["m1"])
    with_posts = point_check([*pts(4), post("goal_post_a"), post("goal_post_d", 70, 60)], catalog)
    assert with_posts["status"] == "checked" and with_posts["n"] == 6
    assert {"goal_post_a", "goal_post_d"} <= {r["name"] for r in with_posts["points"]}
    view = save_draft(ctx, "m1", "s1", frame["frame_id"], {"points": pts(6), "base_revision": 0, "image_sha256": frame["image_sha256"]})
    assert submit_draft(ctx, "m1", "s1", frame["frame_id"], {"base_revision": view["draft"]["revision"]})["draft"]["submitted"]
    summary = view["check"]["summary"]
    assert "post" not in summary.lower() and "missing" not in summary.lower()  # an unclicked post never triggers a warning


def test_apply_writes_posts_like_the_review_tool_and_unknown_positions_separately(ctx):
    frames = sampled(ctx, role="test_holdout")
    label_frame(ctx, frames[0], [*pts(6), dead(), post("goal_post_a"), post("goal_post_c", 70, 60, obstructed=True)])
    label_frame(ctx, frames[1], pts(5))
    preview = apply_match(ctx, "m1", {"dry_run": True})
    assert preview["frames"] == 2 and preview["points"] == 14 and preview["points_without_known_position"] == 1
    apply_match(ctx, "m1", {"confirm": True})
    corpus = json.loads(ctx.corpus_path("m1").read_text())
    anchor = next(a for a in corpus["anchors"] if a["labeling"]["frame_id"] == frames[0]["frame_id"])
    names = [p["name"] for p in anchor["intersections"]]
    assert "goal_post_a" in names and "goal_post_c" in names and "dead_ball_line_a_x_touchline_a" not in names
    a = next(p for p in anchor["intersections"] if p["name"] == "goal_post_a")
    assert a["pitch"] == {"x": 0.0, "y": 32.2} and "x_line" not in a  # same shape pitch_collection's review gives a post
    assert a["training_labels"]["manually_clicked"] is True and a["training_labels"]["player_obstructed"] is False
    assert all(isinstance(p["pitch"]["x"], float) for p in anchor["intersections"]), "every intersections[] record keeps a finite pitch"
    assert anchor["goal_post_review"]["goal_post_a"] == {"status": "visible", "pixel": {"x": 40.0, "y": 50.0}}
    assert anchor["goal_post_review"]["goal_post_c"]["status"] == "obstructed"
    assert anchor["goal_post_review"]["goal_post_b"] == {"status": "unreviewed", "pixel": None}
    unknown = anchor["position_unknown_points"]
    assert len(unknown) == 1 and unknown[0]["name"] == "dead_ball_line_a_x_touchline_a" and unknown[0]["pitch"] is None
    assert unknown[0]["position_unknown_reason"] == "in_goal_depth_not_measured" and unknown[0]["pixel"] == {"x": 20.0, "y": 30.0}
    assert anchor["labeling"]["points_without_known_position"] == 1
    other = next(x for x in corpus["anchors"] if x is not anchor)
    assert other["position_unknown_points"] == [] and all(g["status"] == "unreviewed" for g in other["goal_post_review"].values())
    validate_corpus(corpus)


def test_unknown_position_point_is_promoted_when_a_depth_is_recorded_later(ctx):
    frames = sampled(ctx, role="test_holdout")
    label_frame(ctx, frames[0], [*pts(6), dead()])
    apply_match(ctx, "m1", {"confirm": True})
    update_match(ctx, "m1", {"in_goal_depth_a_m": {"value": 8, "source": "drawing"}})
    apply_match(ctx, "m1", {"confirm": True})
    anchor = json.loads(ctx.corpus_path("m1").read_text())["anchors"][0]
    moved = next(p for p in anchor["intersections"] if p["name"] == "dead_ball_line_a_x_touchline_a")
    assert moved["pitch"] == {"x": -8.0, "y": 0.0} and anchor["position_unknown_points"] == []


def run_exporter(ctx, tmp_path):
    """Copy the applied corpus into a project layout the exporter accepts and export it (train/validation/test = first 3 anchors)."""
    project = tmp_path / "exporter_project"
    anchors = project / "benchmark" / "anchors"
    anchors.mkdir(parents=True)
    shutil.copy(ctx.corpus_path("m1"), anchors / "m1.manual-anchors.json")
    shutil.copytree(ctx.frames_dir("m1"), anchors / "frames")
    (project / "benchmark" / "configs").mkdir()
    corpus = json.loads((anchors / "m1.manual-anchors.json").read_text())
    config = project / "benchmark" / "configs" / "training.json"
    indexes = [a["frame_index"] for a in corpus["anchors"]]
    config.write_text(json.dumps({
        "project_root": "../..", "anchor_corpus": "benchmark/anchors/m1.manual-anchors.json",
        "frames_manifest": "benchmark/anchors/frames/manifest.json", "dataset_dir": "output/dataset",
        "minimum_split_gap_seconds": 1.0,
        "splits": {"train": [indexes[0]], "validation": [indexes[1]], "test": [indexes[2]]}}))
    manifest_path = anchors / "frames" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source_video"] = str((project / corpus["source_video"]).resolve())
    manifest_path.write_text(json.dumps(manifest))
    return export_dataset(config)


def test_corpus_with_posts_and_unknown_position_points_loads_in_the_pitch_exporter(ctx, tmp_path):
    frames = sampled(ctx, role="train")
    label_frame(ctx, frames[0], [*pts(6), dead(), post("goal_post_a"), post("goal_post_b", 41, 52)])
    label_frame(ctx, frames[1], [*pts(6), dead("dead_ball_line_b_x_touchline_a", 100, 20)])
    label_frame(ctx, frames[2], [*pts(6), post("goal_post_d", 90, 60)])
    apply_match(ctx, "m1", {"confirm": True})
    result = run_exporter(ctx, tmp_path)
    assert result["status"] == "dataset_exported"
    assert result["summary"]["train"]["supervised_points"] == 8  # 6 crossings + 2 posts; the dead-ball point is not a label
    _, samples = load_split(result["manifest"], "test")
    assert {label["name"] for label in samples[0]["labels"]} >= {"goal_post_d"} and len(samples[0]["labels"]) == 7
    manifest = json.loads(Path(result["manifest"]).read_text())
    assert "goal_post_a" in manifest["classes"] and not any("dead_ball" in c for c in manifest["classes"])


# ------------------------------------------------------------------ one window: the page itself never scrolls
def _css_rule(css, selector):
    import re
    return " ".join(m.group(1) for m in re.finditer(r"(?:^|\})\s*" + re.escape(selector) + r"\s*\{([^}]*)\}", css))


def test_page_is_one_window_html_and_body_never_scroll():
    css = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    both = _css_rule(css, "html,body")
    assert "overflow:hidden" in both and "height:100%" in both
    body = _css_rule(css, "body")
    assert "height:100vh" in body and "height:100dvh" in body and body.index("100vh") < body.index("100dvh"), "100vh fallback, then 100dvh"
    assert "display:flex" in body and "flex-direction:column" in body
    main = _css_rule(css, "main")
    assert "overflow:auto" in main and "min-height:0" in main and "overscroll-behavior:contain" in main
    assert "position:fixed;inset:0" in _css_rule(css, "#workspace")
    for panel in ("#side", "#pointsScroll", "#viewport", "#checkBox", "dialog"):
        assert "overscroll-behavior:contain" in "".join(_css_rule(css, panel).split()) or panel == "#viewport", panel
    assert "#viewport{overscroll-behavior:contain}" in css
    assert "90dvh" in _css_rule(css, "dialog") and "overflow:auto" in _css_rule(css, "dialog")
    for fixed in ("#notice", "#checkBox", "#statusBar", "#actionBar"):   # reserved space: text can never resize the image area
        assert re.search(r"(?<![-a-z])height:\d+px", _css_rule(css, fixed)), fixed
    assert "position:absolute" in _css_rule(css, "#overlays") and "pointer-events:none" in _css_rule(css, "#overlays")
    assert "#banner" not in "".join(l for l in css.splitlines() if l.startswith("#imagePane"))


def test_scripts_never_scroll_the_page():
    import re
    for name in ("calibrate.js", "home.js", "core.js"):
        source = (STATIC_DIR / name).read_text(encoding="utf-8")
        assert "scrollIntoView" not in source.replace("// scroll only the points panel (scrollIntoView would also move the page)", ""), name
        for call in re.findall(r"\.focus\(([^)]*)\)", source):
            assert "preventScroll: true" in call, f"{name}: focus() must pass preventScroll"
        assert "location.hash" not in source and "scrollTo(" not in source and "window.scroll" not in source, name
    core = (STATIC_DIR / "core.js").read_text(encoding="utf-8")
    assert "scrollRestoration = 'manual'" in core
    calibrate = (STATIC_DIR / "calibrate.js").read_text(encoding="utf-8")
    assert "LabelCore.pageScrollKey(" in calibrate and "ev.preventDefault();" in calibrate.split("LabelCore.pageScrollKey(")[1].split("if (!act) return;")[0]
    html_text = (STATIC_DIR / "calibrate.html").read_text(encoding="utf-8")
    assert 'id="overlays"' in html_text and html_text.index('id="overlays"') < html_text.index('id="banner"') < html_text.index('id="vwrap"')
