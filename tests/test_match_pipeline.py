"""Synthetic only: stubbed stages and a fake video reader; no weights and no footage."""
import json
import types

import pytest

from videoanalyst import ingest, match_pipeline as mp, segments as seg


# ---------------------------------------------------------------- planning

def test_plan_follows_play_periods_and_the_remainder_rule():
    plan = seg.plan_fixed_segments([[400, 495], [600, 665]])
    assert [(s["id"], s["start_s"], s["end_s"]) for s in plan] == [
        ("p1-c000", 400, 430), ("p1-c001", 430, 460), ("p1-c002", 460, 495),      # 5 s tail joins the previous chunk
        ("p2-c000", 600, 630), ("p2-c001", 630, 665)]
    assert {s["source"] for s in plan} == {"fixed-30s"}
    assert [s["end_s"] - s["start_s"] for s in seg.plan_fixed_segments([[0, 70]])] == [30, 30, 10]   # 10 s tail stays alone
    assert [(s["start_s"], s["end_s"]) for s in seg.plan_fixed_segments([[5, 12]])] == [(5, 12)]


def test_segments_file_from_any_source_is_accepted_and_checked(tmp_path):
    path = tmp_path / "s.json"
    rows = [{"id": "b", "start_s": 20, "end_s": 33.5, "source": "formation-model"},
            {"id": "a", "start_s": 10, "end_s": 20, "source": "formation-model"}]
    path.write_text(json.dumps(seg.segments_document("m", rows)))
    assert [s["id"] for s in seg.load_segments(path, "m")] == ["a", "b"]
    with pytest.raises(ValueError, match="planned for match"):
        seg.load_segments(path, "other")
    for bad in ([rows[0], {**rows[1], "end_s": 20.1}], [rows[0], {**rows[1], "id": "B"}], [{**rows[0], "id": "../x"}],
                [{**rows[0], "end_s": 20}]):
        with pytest.raises(ValueError):
            seg.validate_segments(bad)


@pytest.mark.parametrize("fps", [25.82, 30.0])
def test_half_open_chunks_sample_every_frame_once_and_lose_none(tmp_path, monkeypatch, fps):
    class Capture:
        position = 0

        def isOpened(self):
            return True

        def set(self, _, value):
            self.position = value

        def read(self):
            self.position += 1
            return True, None

        def release(self):
            pass

    monkeypatch.setattr(ingest, "_require_cv2", lambda: types.SimpleNamespace(
        VideoCapture=lambda *_: Capture(), CAP_PROP_POS_FRAMES=1, imwrite=lambda *_: True))
    monkeypatch.setattr(ingest, "probe_video", lambda p: ingest.VideoMetadata(str(p), 1, 1, fps, None, None, None, "fake"))

    def sample(start, end, name, exclusive=True):
        m = ingest.sample_frames("v", tmp_path / name, 5.0, start, end - start, end_exclusive=exclusive)
        assert all(start - 1e-9 <= f["timestamp_seconds"] < end or not exclusive for f in m["frames"])
        return [f["source_frame_index"] for f in m["frames"]]

    plan = seg.plan_fixed_segments([[90, 245]])
    parts = [n for i, s in enumerate(plan) for n in sample(s["start_s"], s["end_s"], f"c{i}")]
    whole = sample(90, 245, "whole")
    assert parts == whole and len(set(parts)) == len(parts) and len(parts) == 155 * 5
    # the old inclusive default is unchanged: it still takes the frame on the end time
    assert len(sample(544, 574, "inclusive", exclusive=False)) == (151 if fps == 30.0 else 150)


# ---------------------------------------------------------------- runner with stubbed stages

def _make_root(tmp_path, anchors=(100.0, 130.0, 135.0), depths=True, corpus=True):
    for name, text in (("video.mp4", "video"), ("weights.pt", "weights")):
        (tmp_path / name).write_text(text)
    config = {"match_id": "synthetic", "video": "video.mp4", "play_periods": [[100, 190]], "weights": "weights.pt",
              "anchor_corpus": "anchors/m.manual-anchors.json" if corpus else None, "seek_numbering": "verified-stable",
              "referee_rule": {"id": "r", "validated_for_this_match": False, "note": "NOT validated"}, "imgsz": 1280, "sample_fps": 5.0}
    if corpus:
        system = {"in_goal_depth_a_m": 6.0, "in_goal_depth_b_m": 5.0} if depths else {}
        (tmp_path / "anchors/frames/m/clean").mkdir(parents=True)
        (tmp_path / "anchors/m.manual-anchors.json").write_text(json.dumps(
            {"coordinate_system": system, "anchors": [{"frame_index": int(t * 30), "frame_time_seconds": t} for t in anchors]}))
        (tmp_path / "anchors/frames/m/clean/manifest.json").write_text(
            json.dumps({"frames": [{"frame_index": int(t * 30)} for t in anchors]}))
    return config


class Stubs(dict):
    """Fake stage runners that write the stage's main output; `fail` and `empty` are sets of (chunk, stage) / chunk ids."""

    def __init__(self, fail=(), empty=()):
        super().__init__()
        self.calls, self.fail, self.empty, self.params = [], set(fail), set(empty), {}
        for name in mp.STAGES:
            self[name] = self._runner(name)

    def _runner(self, name):
        def run(chunk, folder, params):
            self.calls.append((chunk.id, name))
            self.params[(chunk.id, name)] = params
            if (chunk.id, name) in self.fail:
                (folder / "partial.json").write_text("{}")
                raise SystemExit("boom")
            out = folder / mp.BEST_OUTPUT[name]
            out.parent.mkdir(parents=True, exist_ok=True)
            rows = [] if chunk.id in self.empty else [{"track_id": 1, "segment_id": "1.0", "team": 0}]
            if name == "ingest":
                first = int(round(params["start_s"] * 30))
                data = {"start_seconds": params["start_s"], "metadata": {"fps": 30.0},
                        "frames": [{"sample_index": i, "source_frame_index": first + 6 * i} for i in range(150)]}
            else:
                data = {"tracks": rows, "from": chunk.id, "params": params}
            out.write_text(json.dumps(data))
            if name != "ingest":
                mp.annotate_output(out, chunk.id)
            return {"ingest": {"sampled_frames": 150}, "camera": {"usable_sample_frames": 150},
                    "tracking": {"observations": len(rows), "zero_detections": not rows, "tracker_updates": 300,
                                 "frames_without_detections": 0 if rows else 150},
                    "positions": {"projected": len(rows)}}.get(name, {})

        return run


def _run(tmp_path, config, stubs, plan=None, **kwargs):
    plan = plan or seg.plan_fixed_segments(config["play_periods"])
    return mp.run_pipeline(config, plan, "output/run", root=tmp_path, runners=stubs, log=lambda _: None, **kwargs)


def _states(manifest):
    return {c["id"]: {n: s["status"] for n, s in c["stages"].items()} for c in manifest["chunks"]}


def test_run_resume_and_manifest(tmp_path):
    config = _make_root(tmp_path)     # chunk 0 [100,130] holds 2 anchors (one on its end), chunk 1 [130,160] holds 2, chunk 2 none
    stubs = Stubs()
    first = _run(tmp_path, config, stubs, max_chunks=1)
    assert _states(first)["p1-c000"] == {n: "completed" for n in mp.STAGES} and _states(first)["p1-c001"] == {}
    assert first["totals"]["chunk_states"] == {"ok": 1, "not_run": 2}
    assert stubs.params[("p1-c000", "camera")]["anchor_labels_in_chunk"] == [3000, 3900]
    assert stubs.params[("p1-c000", "camera")]["step"] == 3 and stubs.params[("p1-c000", "camera")]["last_frame"] == 3900
    stubs.calls.clear()
    full = _run(tmp_path, config, stubs)
    assert not [c for c in stubs.calls if c[0] == "p1-c000"]
    third = _states(full)["p1-c002"]
    assert (third["camera"], third["positions"], third["teams"], third["preview"]) == (
        "unavailable", "unavailable", "completed", "completed")
    assert "needs at least 2" in full["chunks"][2]["stages"]["camera"]["reason"]
    assert stubs.params[("p1-c002", "teams")]["input_from"] == "contact_cut"
    assert full["totals"]["chunks_with_usable_camera"] == 2 and full["totals"]["tracker_updates"] == 900
    assert full["run_label"] == "manual-assisted" and full["identity"]["weights"]["sha256"] and full["identity"]["anchor_corpus_sha256"]
    out = tmp_path / "output/run"
    assert "manual-assisted" in (out / "summary.md").read_text() and "unaligned" in (out / "chunks/p1-c000/README.md").read_text()
    row = json.loads((out / "chunks/p1-c001/06_teams/teams.json").read_text())["tracks"][0]
    assert (row["track_uid"], row["segment_uid"], row["team_uid"], row["track_id"]) == (
        "p1-c001:1", "p1-c001:1.0", "p1-c001:team0", 1)
    stubs.calls.clear()
    _run(tmp_path, config, stubs)
    assert stubs.calls == []


def test_positions_need_recorded_depths_and_a_corpus(tmp_path):
    for sub, kwargs, camera, reason in (("a", {"depths": False}, "completed", "never assumed"),
                                        ("b", {"corpus": False}, "unavailable", "no manual anchor corpus")):
        (tmp_path / sub).mkdir()
        config = _make_root(tmp_path / sub, **kwargs)
        chunk = _run(tmp_path / sub, config, Stubs(), max_chunks=1)["chunks"][0]
        assert chunk["stages"]["camera"]["status"] == camera and chunk["stages"]["positions"]["status"] == "unavailable"
        assert reason in chunk["stages"]["positions"]["reason"]
        assert chunk["state"] == "ok" and chunk["stages"]["teams"]["status"] == "completed"


def test_failure_is_recorded_isolated_and_retried_with_downstream_redone(tmp_path):
    config = _make_root(tmp_path)
    stubs = Stubs(fail={("p1-c000", "camera"), ("p1-c001", "tracking")}, empty={"p1-c002"})
    manifest = _run(tmp_path, config, stubs)
    states = _states(manifest)
    assert (states["p1-c000"]["camera"], states["p1-c000"]["positions"], states["p1-c000"]["teams"]) == (
        "failed", "unavailable", "completed")
    assert states["p1-c001"]["contact_cut"] == "blocked" and states["p1-c001"]["preview"] == "blocked"
    assert manifest["totals"]["failed"]["p1-c001"] == {"tracking": "SystemExit: boom"}
    assert manifest["totals"]["zero_detection_chunks"] == ["p1-c002"]
    assert manifest["chunks"][2]["state"] == "ok_zero_detections" and states["p1-c002"]["teams"] == "unavailable"
    stubs.fail.clear()
    stubs.calls.clear()
    healed = _run(tmp_path, config, stubs)
    assert healed["totals"]["failed"] == {}
    redone = [name for chunk, name in stubs.calls if chunk == "p1-c000"]
    assert redone == ["camera", "positions", "teams", "preview"]          # teams and preview now use the positions
    assert stubs.params[("p1-c000", "teams")]["input_from"] == "positions"
    assert not (tmp_path / "output/run/chunks/p1-c000/04_camera/partial.json").exists()
    assert not [c for c in stubs.calls if c[0] == "p1-c002"]


def test_interrupted_stage_is_not_complete_and_is_rerun(tmp_path):
    config = _make_root(tmp_path)
    stubs = Stubs()
    real = stubs["contact_cut"]

    def crash(chunk, folder, params):
        (folder / "tracks-contact.json").write_text("{}")
        raise KeyboardInterrupt

    stubs["contact_cut"] = crash
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, config, stubs, max_chunks=1)
    status = tmp_path / "output/run/chunks/p1-c000/03_contact_cut/status.json"
    assert json.loads(status.read_text())["status"] == "running"
    stubs["contact_cut"] = real
    stubs.calls.clear()
    assert _run(tmp_path, config, stubs, max_chunks=1)["chunks"][0]["state"] == "ok"
    assert ("p1-c000", "contact_cut") in stubs.calls and ("p1-c000", "tracking") not in stubs.calls


def test_changed_inputs_need_a_fresh_folder(tmp_path):
    config = _make_root(tmp_path)
    plan = seg.plan_fixed_segments(config["play_periods"])
    _run(tmp_path, config, Stubs(), plan, max_chunks=1)
    with pytest.raises(mp.ResumeMismatch, match="config_sha256"):
        _run(tmp_path, {**config, "imgsz": 960}, Stubs(), plan)
    with pytest.raises(mp.ResumeMismatch, match="segments_sha256"):
        _run(tmp_path, config, Stubs(), plan[:2])
    (tmp_path / "weights.pt").write_text("other weights")
    with pytest.raises(mp.ResumeMismatch, match="weights"):
        _run(tmp_path, config, Stubs(), plan)
    (tmp_path / "weights.pt").write_text("weights")
    (tmp_path / "output/run/chunks/p1-c000/02_tracking/tracks.json").write_text("edited")
    stubs = Stubs()
    with pytest.raises(mp.ResumeMismatch, match="its own output files changed"):
        _run(tmp_path, config, stubs, plan, max_chunks=1)
    assert stubs.calls == []
    (tmp_path / "output/other").mkdir()
    (tmp_path / "output/other/x.txt").write_text("x")
    with pytest.raises(mp.ResumeMismatch, match="not a run folder"):
        mp.run_pipeline(config, plan, "output/other", root=tmp_path, runners=Stubs())
    with pytest.raises(ValueError, match="under output"):
        mp.run_pipeline(config, plan, "elsewhere", root=tmp_path, runners=Stubs())


def test_selection_estimate_and_camera_step_for_unstable_video(tmp_path):
    config = {**_make_root(tmp_path), "seek_numbering": "unstable", "measured_seconds_per_30s": 300}
    plan = seg.plan_fixed_segments(config["play_periods"])
    assert [s["id"] for s in mp.select_chunks(plan, ["p1-c002", "p1-c001"], 1)] == ["p1-c001"]
    with pytest.raises(ValueError, match="unknown"):
        mp.select_chunks(plan, ["nope"])
    report = mp.estimate(config, plan, tmp_path)
    assert report["estimated_seconds_without_camera"] == 900
    assert report["chunks_that_could_get_positions"] == ["p1-c000", "p1-c001"]
    stubs = Stubs()
    seams = []
    stubs["seam"] = lambda chunk, previous: seams.append((previous.id, chunk.id)) or mp.seam_record(previous.id, 3894, 3900, 3890, 0.4, 3.0)
    manifest = _run(tmp_path, config, stubs, plan, max_chunks=2)
    params = stubs.params[("p1-c000", "camera")]
    assert params["step"] == 1 and params["last_frame"] == 3900 + 150       # padded: pictures can sit after their labels
    assert seams == [("p1-c000", "p1-c001")]
    assert manifest["chunks"][1]["seam_check"]["pictures_overlap"] is True
    assert "OVERLAP" in (tmp_path / "output/run/summary.md").read_text()


def test_boxes_only_preview_renders_without_pitch_bounds(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from videoanalyst import positions_preview
    from videoanalyst.track_positions import roles_without_camera

    frame = tmp_path / "f.jpg"
    cv2.imwrite(str(frame), np.zeros((720, 1280, 3), np.uint8))
    (tmp_path / "manifest.json").write_text(json.dumps({"frames": [{"path": str(frame), "timestamp_seconds": 0.0}]}))
    rows = roles_without_camera([{"frame_index": 0, "track_id": 1, "bbox_xyxy": [10, 10, 40, 90]}])
    (tmp_path / "rows.json").write_text(json.dumps({"tracks": rows}))
    rule = {"validated_for_this_match": False}
    result = positions_preview.render(tmp_path / "rows.json", tmp_path / "manifest.json", tmp_path / "p.mp4",
                                      banner=mp.preview_banner("c", rule))
    assert result["frames"] == 1 and (tmp_path / "p.mp4").stat().st_size > 0
    assert "MANUAL-ASSISTED" in mp.preview_banner("c", rule)[0] and len(mp.preview_banner("c", rule)) == 3
