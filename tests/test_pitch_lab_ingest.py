"""Contribution intake: zip validation, quality report, loading into a scratch labeling-app root."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ingest_contribution as ic  # noqa: E402

from videoanalyst.auto_calibration import validate_corpus  # noqa: E402
from videoanalyst.labeling_app.common import Context  # noqa: E402
from videoanalyst.labeling_app.registry import catalog_for, load_registry  # noqa: E402

W, H = 640, 360
NAMES = ["halfway_x_touchline_a", "halfway_x_touchline_b", "ten_m_a_x_touchline_a", "ten_m_b_x_touchline_b",
         "ten_m_a_x_touchline_b", "ten_m_b_x_touchline_a", "twenty_two_a_x_touchline_a", "twenty_two_b_x_touchline_b"]
UNKNOWN_DEPTH = {"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}}
CATALOG = catalog_for(UNKNOWN_DEPTH)


def camera(shift=0.0):
    pitch = np.float32([[0, 0], [100, 0], [100, 70], [0, 70]])
    image = np.float32([[40 + shift, 330], [600 + shift, 330], [470 + shift, 60], [170 + shift, 60]])
    return cv2.getPerspectiveTransform(pitch, image)


def project(matrix, name):
    p = CATALOG[name]["pitch"]
    v = matrix @ np.array([p["x"], p["y"], 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def frame_entry(n, jpeg_dir, names=NAMES, noise=0.0, seed=None):
    rng = np.random.default_rng(n if seed is None else seed)
    image = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    data = cv2.imencode(".jpg", image)[1].tobytes()
    matrix = camera(shift=n)
    points = []
    for name in names:
        x, y = project(matrix, name)
        points.append({"name": name, "pixel": {"x": round(x + rng.normal(0, noise), 2), "y": round(y + rng.normal(0, noise), 2)},
                       "obstructed": False})
    return {"frame_id": f"f{n}", "time_seconds": n / 25, "width": W, "height": H,
            "image_sha256": hashlib.sha256(data).hexdigest(), "points": points, "position_unknown_points": [],
            "skipped": False, "skip_reason": ""}, data


CONSENT = {"schema": "contribution-v1", "contributor_handle": "tester", "filmer": "me", "ground": "Test Park",
           "licence_statement_version": "v1", "granted": {"training": True, "publish_frames": False},
           "accepted_at": "2026-12-01T10:00:00Z"}


def build_zip(path, frames=None, consent=CONSENT, labels_over=None, extra=None, skip=(), count=3, **entry_kw):
    """frames: list of (entry, jpeg bytes); extra: {name: bytes}; skip: names left out of the zip."""
    if frames is None:
        frames = [frame_entry(100 + 10 * i, None, **entry_kw) for i in range(count)]
    labels = {"schema": "contribution-v1", "tool_version": "test-0", "frames": [e for e, _ in frames]}
    labels.update(labels_over or {})
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in {"labels.json": json.dumps(labels), "consent.json": json.dumps(consent) if consent is not None else None,
                              "sampler.json": json.dumps({"k": 12})}.items():
            if content is not None and name not in skip:
                zf.writestr(name, content)
        for entry, data in frames:
            zf.writestr(f"frames/{entry['frame_id']}.jpg", data)
        for name, data in (extra or {}).items():
            zf.writestr(name, data)
    return path


def rejected(zip_path, root, **kw):
    with pytest.raises(ic.Rejected) as err:
        ic.ingest(zip_path, root, **kw)
    return str(err.value)


@pytest.fixture()
def root(tmp_path):
    return tmp_path / "scratch_root"


def tree(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


# ------------------------------------------------------------------ happy path
def test_happy_path_report_and_corpus(tmp_path, root):
    result = ic.ingest(build_zip(tmp_path / "a.zip"), root)
    assert result["status"] == "ingested"
    match_id = result["match_id"]
    ctx = Context(root, root)
    match = load_registry(ctx)["matches"][match_id]
    assert match["role"] == "train" and match["role_locked"] and match["video"]["contributor_supplied"] is True
    assert match["filmer"] == "me" and match["ground"] == "Test Park"
    corpus = json.loads(ctx.corpus_path(match_id).read_text())
    assert len(corpus["anchors"]) == 3
    assert {p["training_labels"]["manual_provenance"] for a in corpus["anchors"] for p in a["intersections"]} == {"contributor_clicked"}
    assert corpus["training_policy"]["manual_anchors_only"] is True
    validate_corpus(corpus)
    report = json.loads((ctx.match_dir(match_id) / "intake-report.json").read_text())
    assert report["frames_usable"] == 3 and report["mean_points_per_usable_frame"] == 8.0
    assert all(r["n_points"] == 8 and r["fit_rms_m"] < 0.01 for r in report["frames"])
    assert report["review_status"] == "ok" and result["review_status"] == "ok"
    assert (ctx.match_dir(match_id) / "contribution" / "consent.json").is_file()
    # everything the ingest wrote is under the scratch root; the project's live data folder is never named
    assert not any(str(root.resolve()) not in str(p.resolve()) for p in (ctx.root, ctx.registry_path, ctx.corpus_path(match_id)))
    assert "labeling_app" not in str(root) and tree(root)


def test_low_point_contribution_is_flagged_but_ingested(tmp_path, root):
    frames = [frame_entry(100 + 10 * i, None, names=NAMES[:5]) for i in range(2)]
    frames.append(frame_entry(200, None, names=NAMES[:2]))  # 2 points: recorded as unusable
    result = ic.ingest(build_zip(tmp_path / "a.zip", frames=frames), root)
    assert result["review_status"] == "needs_review"
    flags = " ".join(result["flags"])
    assert "only 2 points" in flags and "mean points" in flags
    corpus = json.loads(Context(root, root).corpus_path(result["match_id"]).read_text())
    assert len(corpus["anchors"]) == 2 and len(corpus["unusable_frames"]) == 1
    assert corpus["intake"]["review_status"] == "needs_review"


def test_high_residual_flagged(tmp_path, root):
    result = ic.ingest(build_zip(tmp_path / "a.zip", noise=8.0), root)
    assert any("high homography residual" in f for f in result["flags"])


def test_position_unknown_points_and_skipped_frame(tmp_path, root):
    entry, data = frame_entry(100, None)
    entry["position_unknown_points"] = [{"name": "dead_ball_line_a_x_touchline_a", "pixel": {"x": 10.0, "y": 300.0}}]
    skipped, sdata = frame_entry(110, None)
    skipped.update(skipped=True, skip_reason="no pitch visible")
    result = ic.ingest(build_zip(tmp_path / "a.zip", frames=[(entry, data), (skipped, sdata), frame_entry(120, None), ]), root)
    corpus = json.loads(Context(root, root).corpus_path(result["match_id"]).read_text())
    assert corpus["anchors"][0]["position_unknown_points"][0]["name"] == "dead_ball_line_a_x_touchline_a"
    assert corpus["unusable_frames"][0]["reason"] == "no pitch visible"


def test_role_is_locked_as_given(tmp_path, root):
    result = ic.ingest(build_zip(tmp_path / "a.zip"), root, role="test_holdout")
    ctx = Context(root, root)
    assert load_registry(ctx)["matches"][result["match_id"]]["role"] == "test_holdout"
    corpus = json.loads(ctx.corpus_path(result["match_id"]).read_text())
    assert corpus["training_policy"]["grading_only_never_train"] is True
    with pytest.raises(ic.Rejected):
        ic.ingest(tmp_path / "a.zip", root, role="anything")


def test_idempotent_second_ingest_refuses(tmp_path, root):
    z = build_zip(tmp_path / "a.zip")
    first = ic.ingest(z, root)
    registry = (root / "registry.json").read_bytes()
    second = ic.ingest(z, root)
    assert second["status"] == "already_ingested" and second["match_id"] == first["match_id"]
    assert (root / "registry.json").read_bytes() == registry
    assert ic.main([str(z), "--root", str(root)]) == 3


def test_dry_run_writes_nothing_and_root_is_required(tmp_path, root, capsys):
    z = build_zip(tmp_path / "a.zip")
    assert ic.ingest(z, root, dry_run=True)["status"] == "dry_run_ok"
    assert not root.exists()
    with pytest.raises(SystemExit):
        ic.main([str(z)])  # no default root


# ------------------------------------------------------------------ rejections
@pytest.mark.parametrize("name", ["../evil.jpg", "/abs.jpg", "..\\evil.jpg", "C:/x.jpg", "frames/../labels.json"])
def test_zip_slip_names(tmp_path, root, name):
    z = build_zip(tmp_path / "a.zip", extra={name: b"x"})
    assert "unsafe entry name" in rejected(z, root)
    assert not root.exists()


def test_unexpected_names_and_extensions(tmp_path, root):
    for name in ("notes.txt", "frames/f1.png", "frames/F2.jpg", "frames/sub/f3.jpg", "frames/f1234567890.jpg"):
        assert "unexpected file" in rejected(build_zip(tmp_path / "b.zip", extra={name: b"x"}), root)


def test_too_many_entries(tmp_path, root):
    z = build_zip(tmp_path / "a.zip", extra={f"frames/f{i}.jpg": b"x" for i in range(1000, 1045)})
    assert "more than 40 entries" in rejected(z, root)


def test_oversized_entry_and_ratio_bomb(tmp_path, root):
    z = build_zip(tmp_path / "a.zip", extra={"frames/f9.jpg": b"\0" * (16 * 1024 * 1024)})
    assert "larger than" in rejected(z, root)
    z = build_zip(tmp_path / "b.zip", extra={"frames/f9.jpg": b"\0" * (5 * 1024 * 1024)})
    assert "compression ratio" in rejected(z, root)
    z = build_zip(tmp_path / "c.zip", labels_over={"pad": "x" * (2 * 1024 * 1024)})
    assert "larger than" in rejected(z, root)


def test_symlink_entry(tmp_path, root):
    z = build_zip(tmp_path / "a.zip")
    with zipfile.ZipFile(z, "a") as zf:
        info = zipfile.ZipInfo("frames/f77.jpg")
        info.external_attr = (0o120777 << 16)
        zf.writestr(info, "labels.json")
    assert "symlink" in rejected(z, root)


def test_bad_zip_file(tmp_path, root):
    (tmp_path / "x.zip").write_bytes(b"not a zip")
    assert "not a readable zip" in rejected(tmp_path / "x.zip", root)


def test_pixel_outside_image(tmp_path, root):
    entry, data = frame_entry(100, None)
    entry["points"][0]["pixel"]["x"] = float(W)  # one past the last column
    z = build_zip(tmp_path / "a.zip", frames=[(entry, data), frame_entry(110, None)])
    assert "inside the 640x360 image" in rejected(z, root)
    entry["points"][0]["pixel"]["x"] = -1.0
    assert "inside" in rejected(build_zip(tmp_path / "b.zip", frames=[(entry, data)]), root)


def test_bad_point_names_and_duplicates(tmp_path, root):
    entry, data = frame_entry(100, None)
    entry["points"][0]["name"] = "not_a_point"
    assert "not in the point catalog" in rejected(build_zip(tmp_path / "a.zip", frames=[(entry, data)]), root)
    entry, data = frame_entry(100, None)
    entry["points"].append(dict(entry["points"][0]))
    assert "duplicate point" in rejected(build_zip(tmp_path / "b.zip", frames=[(entry, data)]), root)
    entry, data = frame_entry(100, None)
    entry["points"][0]["name"] = "dead_ball_line_a_x_touchline_a"
    assert "position_unknown_points" in rejected(build_zip(tmp_path / "c.zip", frames=[(entry, data)]), root)


def test_hash_mismatch_and_wrong_size(tmp_path, root):
    entry, data = frame_entry(100, None)
    entry["image_sha256"] = "0" * 64
    assert "does not match the image" in rejected(build_zip(tmp_path / "a.zip", frames=[(entry, data)]), root)
    entry, data = frame_entry(100, None)
    entry["width"] = W + 1
    assert "declared" in rejected(build_zip(tmp_path / "b.zip", frames=[(entry, data)]), root)
    entry, data = frame_entry(100, None)
    entry["image_sha256"] = hashlib.sha256(b"junk").hexdigest()
    assert "not a JPEG" in rejected(build_zip(tmp_path / "c.zip", frames=[(entry, b"junk")]), root)


def test_duplicate_image_across_frames(tmp_path, root):
    a, data = frame_entry(100, None)
    b, _ = frame_entry(110, None, seed=100)  # same pixels as frame 100
    b["image_sha256"] = a["image_sha256"]
    z = build_zip(tmp_path / "a.zip", frames=[(a, data), (b, data)])
    assert "same image as" in rejected(z, root)


def test_consent_missing_or_not_granted(tmp_path, root):
    assert "missing required file" in rejected(build_zip(tmp_path / "a.zip", consent=None), root)
    assert "does not grant training" in rejected(build_zip(tmp_path / "b.zip", consent={**CONSENT, "granted": {"training": False, "publish_frames": False}}), root)
    bad = {k: v for k, v in CONSENT.items() if k != "filmer"}
    assert "filmer" in rejected(build_zip(tmp_path / "c.zip", consent=bad), root)
    assert not root.exists()


def test_no_usable_frame_and_bad_schema(tmp_path, root):
    z = build_zip(tmp_path / "a.zip", names=NAMES[:3])
    assert "no usable frame" in rejected(z, root)
    z = build_zip(tmp_path / "b.zip", labels_over={"schema": "contribution-v2"})
    assert "schema" in rejected(z, root)


def test_unsafe_frame_ids_rejected(tmp_path, root):
    entry, data = frame_entry(100, None)
    entry["frame_id"] = "f../../x"
    assert rejected(build_zip(tmp_path / "a.zip", frames=[(entry, data)]), root)  # unsafe zip name
    entry, data = frame_entry(100, None)
    entry["frame_id"] = "f12x"  # labels name an id that is not f<digits>, even though a good file exists
    z = build_zip(tmp_path / "b.zip", frames=[(entry, data)], extra={"frames/f12.jpg": data})
    assert rejected(z, root)  # the file name pattern already refuses it


def test_failed_load_rolls_back(tmp_path, root, monkeypatch):
    z = build_zip(tmp_path / "a.zip")
    monkeypatch.setattr("videoanalyst.labeling_app.apply.apply_match", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(ic.Rejected):
        ic.ingest(z, root)
    monkeypatch.undo()
    ctx = Context(root, root)
    assert not load_registry(ctx)["matches"] and not (root / "matches" / f"contrib-{hashlib.sha256(z.read_bytes()).hexdigest()[:16]}").exists()
    assert ic.ingest(z, root)["status"] == "ingested"


def test_zip_recompressed_by_mac_finder_is_accepted(tmp_path, root):
    """Safari unzips downloads; the folder is then zipped again with a wrapper folder and macOS metadata."""
    plain = tmp_path / "plain.zip"
    build_zip(plain)
    mac = tmp_path / "mac.zip"
    with zipfile.ZipFile(plain) as src, zipfile.ZipFile(mac, "w") as dst:
        dst.writestr("pitch-lab-x/", b"")
        dst.writestr("pitch-lab-x/frames/", b"")
        for name in src.namelist():
            if not name.endswith("/"):
                dst.writestr("pitch-lab-x/" + name, src.read(name))
        dst.writestr("pitch-lab-x/.DS_Store", b"junk")
        dst.writestr("__MACOSX/pitch-lab-x/._labels.json", b"junk")
    assert ic.read_zip(mac) == ic.read_zip(plain)


@pytest.mark.parametrize("name", ["other/extra.txt", "pitch-lab-x/extra.txt", "__MACOSX/../evil"])
def test_wrapper_folder_does_not_relax_name_checks(tmp_path, root, name):
    plain = tmp_path / "plain.zip"
    build_zip(plain)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(plain) as src, zipfile.ZipFile(bad, "w") as dst:
        for entry in src.namelist():
            if not entry.endswith("/"):
                dst.writestr("pitch-lab-x/" + entry, src.read(entry))
        dst.writestr(name, b"junk")
    with pytest.raises(ic.Rejected):
        ic.read_zip(bad)


# ------------------------------------------------------------------ players.json (optional)
def player(review="confirmed", source="detected", **over):
    detected = source == "detected"
    row = {"source": source, "team": "A", "suggested_team": "A" if detected else None, "review": review,
           "feet": {"x": 10.0, "y": 20.0}, "box": [5.0, 5.0, 15.0, 20.0] if detected else None,
           "confidence": 0.8 if detected else None, "model_class": "player" if detected else None}
    row.update(over)
    return row


def players_json(rows, reviewed=False, frame_id="f100", **over):
    doc = {"schema": "players-v1", "model": {"name": "m", "confidence_threshold": 0.25, "nms_iou": 0.6},
           "teams": {"A": {"name": "Reds", "shirt_rgb": [200, 20, 20]}, "B": {"name": "", "shirt_rgb": None}},
           "frames": [{"frame_id": frame_id, "reviewed": reviewed, "detection": {"off_pitch_dropped": 1}, "players": rows}]}
    doc.update(over)
    return {"players.json": json.dumps(doc)}


def test_players_are_stored_and_counted_by_who_checked_them(tmp_path, root):
    rows = [player("unreviewed"), player("changed", team="referee"), player("removed", team=None),
            player("added", source="manual")]
    result = ic.ingest(build_zip(tmp_path / "p.zip", extra=players_json(rows)), root)
    assert result["status"] == "ingested"
    keep = Context(root, root).match_dir(result["match_id"])
    stored = json.loads((keep / "contribution" / "players.json").read_text(encoding="utf-8"))
    assert [p["review"] for p in stored["frames"][0]["players"]] == ["unreviewed", "changed", "removed", "added"]
    counts = json.loads((keep / "intake-report.json").read_text(encoding="utf-8"))["players"]
    assert counts == {"frames_reviewed": 0, "confirmed": 0, "changed": 1, "added": 1, "removed": 1, "unreviewed": 1}


@pytest.mark.parametrize("rows, kw", [
    ([player("unreviewed")], {"reviewed": True}),                      # a checked frame cannot hold unchecked output
    ([player("confirmed", source="manual")], {}),                      # a hand mark is "added"
    ([player(team="C")], {}),
    ([player(feet={"x": 99999, "y": 1})], {}),
    ([player(extra_field=1)], {}),
    ([player()], {"frame_id": "f999"}),                                # not a frame in labels.json
    ([player()], {"schema": "players-v2"}),
])
def test_bad_players_reject_the_zip(tmp_path, root, rows, kw):
    rejected(build_zip(tmp_path / "bad.zip", extra=players_json(rows, **kw)), root)
    assert not root.exists()


# ------------------------------------------------------------------ the optional per-frame `fit`
def page_fit(entry, **over):
    """What the page exports: pixel -> pitch homography fitted from the entry's clicks, in metres."""
    src = np.array([[p["pixel"]["x"], p["pixel"]["y"]] for p in entry["points"]], np.float64)
    dst = np.array([[CATALOG[p["name"]]["pitch"]["x"], CATALOG[p["name"]]["pitch"]["y"]] for p in entry["points"]], np.float64)
    h, _ = cv2.findHomography(src, dst, 0)
    h = h / h[2, 2]
    mapped = cv2.perspectiveTransform(src.reshape(-1, 1, 2), h).reshape(-1, 2)
    fit = {"model": "homography-dlt-lm-v1", "image_to_pitch_homography": h.tolist(),
           "pitch_to_image_homography": (np.linalg.inv(h) / np.linalg.inv(h)[2, 2]).tolist(),
           "rms_m": float(np.sqrt(np.mean(np.sum((mapped - dst) ** 2, axis=1)))), "n_points": len(src),
           "n_points_used": len(src), "pitch_length_m": 100, "pitch_width_m": 70, "in_goal_depth_known": False,
           "mirrored": False, "status": "checked"}
    fit.update(over)
    return fit


def frames_with_fit(count=3, **over):
    frames = [frame_entry(100 + 10 * i, None) for i in range(count)]
    for entry, _ in frames:
        entry["fit"] = page_fit(entry, **over)
    return frames


def test_zip_with_fit_is_accepted_stored_and_cross_checked(tmp_path, root):
    result = ic.ingest(build_zip(tmp_path / "a.zip", frames=frames_with_fit(), noise=0.0), root)
    assert result["review_status"] == "ok", result["flags"]
    match = Context(root, root).match_dir(result["match_id"])
    report = json.loads((match / "intake-report.json").read_text())
    assert all(r["exported_fit"]["agrees"] is True and r["exported_fit"]["max_disagreement_m"] < 0.05 for r in report["frames"])
    stored = json.loads((match / "contribution" / "labels.json").read_text())
    assert all("fit" in f for f in stored["frames"]), "the exported fit is kept with the labels"


def test_zip_without_fit_is_unchanged(tmp_path, root):
    result = ic.ingest(build_zip(tmp_path / "a.zip"), root)
    report = json.loads((Context(root, root).match_dir(result["match_id"]) / "intake-report.json").read_text())
    assert result["review_status"] == "ok" and all("exported_fit" not in r for r in report["frames"])


def test_fit_that_disagrees_with_our_refit_is_flagged_not_trusted(tmp_path, root):
    frames = frames_with_fit()
    shifted = np.array(frames[0][0]["fit"]["image_to_pitch_homography"])
    shifted[0, 2] += 6.0   # six metres along the pitch
    frames[0][0]["fit"]["image_to_pitch_homography"] = shifted.tolist()
    frames[0][0]["fit"].pop("pitch_to_image_homography")
    result = ic.ingest(build_zip(tmp_path / "a.zip", frames=frames), root)
    assert result["review_status"] == "needs_review"
    assert any("exported fit disagrees" in f and frames[0][0]["frame_id"] in f for f in result["flags"])
    report = json.loads((Context(root, root).match_dir(result["match_id"]) / "intake-report.json").read_text())
    bad = [r for r in report["frames"] if r["exported_fit"]["agrees"] is False]
    assert len(bad) == 1 and bad[0]["exported_fit"]["max_disagreement_m"] > 2
    assert bad[0]["fit_rms_m"] is not None and bad[0]["fit_rms_m"] < 0.1   # our own refit is what is reported


@pytest.mark.parametrize("change", [
    {"extra_field": 1}, {"image_to_pitch_homography": [[1, 0, 0], [0, 1, 0]]}, {"image_to_pitch_homography": [[0] * 3] * 3},
    {"image_to_pitch_homography": [[1, 0, 0], [0, 1, 0], [0, 0, "x"]]}, {"image_to_pitch_homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1e300]]},
    {"rms_m": -1}, {"rms_m": "0.1"}, {"n_points": 2, "n_points_used": 5}, {"n_points": True}, {"pitch_length_m": 0},
    {"pitch_width_m": 1e6}, {"in_goal_depth_known": "no"}, {"status": "great"}, {"model": ""}, {"mirrored": 1}])
def test_malformed_fit_rejects_the_zip(tmp_path, root, change):
    frames = frames_with_fit(count=2)
    frames[0][0]["fit"].update(change)
    message = rejected(build_zip(tmp_path / "a.zip", frames=frames), root)
    assert "fit" in message
    assert not root.exists() or not tree(root)


def test_fit_must_be_an_object_and_missing_fields_are_named(tmp_path, root):
    frames = frames_with_fit(count=2)
    frames[0][0]["fit"] = [1, 2]
    assert "fit must be an object" in rejected(build_zip(tmp_path / "a.zip", frames=frames), root)
    frames = frames_with_fit(count=2)
    del frames[0][0]["fit"]["rms_m"]
    assert "missing field" in rejected(build_zip(tmp_path / "b.zip", frames=frames), root)
