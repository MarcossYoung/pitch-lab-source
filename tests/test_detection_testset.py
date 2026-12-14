import copy
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from videoanalyst import detection_testset as dt

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "benchmark" / "detection_testset"


def load(name):
    return json.loads((FOLDER / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- selection

def test_eligible_periods_cut_out_excluded_intervals():
    assert dt.eligible_periods([[0, 100], [200, 300]], [[-5, 10], [40, 50], [90, 210], [295, 400]]) == [
        [10, 40], [50, 90], [210, 295]]
    assert dt.bin_to_time(35, [[10, 40], [50, 90]]) == 55


def test_selection_is_deterministic_excluded_spaced_and_rejection_replaces_only_its_bin():
    args = ("v", 8, [[0, 1000]], 25.0, [[100, 200, "used"]])
    chosen, replaced = dt.select_times(*args, {}, 7, 20)
    assert replaced == [] and dt.select_times(*args, {}, 7, 20)[0] == chosen
    assert not any(dt.is_excluded(c["seconds"], args[4]) for c in chosen)
    assert all(abs(a["seconds"] - b["seconds"]) >= 20 for i, a in enumerate(chosen) for b in chosen[i + 1:])
    bad = chosen[3]["frame_index"]
    after, swaps = dt.select_times(*args, {bad: "break"}, 7, 20)
    assert swaps == [{"bin": 3, "frame_index": bad, "replaced_by": after[3]["frame_index"]}]
    assert [c for c in after if c["bin"] != 3] == [c for c in chosen if c["bin"] != 3]


def test_sealed_split_takes_one_frame_from_each_time_group():
    ids = [f"f{i:02d}" for i in range(20)]
    sealed = dt.split_sealed("v", ids, 6, 1)
    assert len(sealed) == 6 and sealed == dt.split_sealed("v", ids, 6, 1)
    assert all(len(sealed & set(ids[i * 20 // 6:(i + 1) * 20 // 6])) == 1 for i in range(6))


def test_committed_manifest_follows_the_selection_rules_and_is_reproducible():
    manifest, config = load("manifest.json"), load("selection.json")
    frames = manifest["frames"]
    assert len(frames) == 40 and len({f["id"] for f in frames}) == 40 and len({f["sha256"] for f in frames}) == 40
    for video in ("miami", "hindu"):
        mine = [f for f in frames if f["video"] == video]
        assert len(mine) == 20 and sum(f["split"] == "sealed" for f in mine) == 6
        times = sorted(f["requested_seconds"] for f in mine)
        assert min(b - a for a, b in zip(times, times[1:])) >= 20
        used = config["videos"][video]["used_windows"]
        anchors = json.loads((ROOT / config["videos"][video]["anchor_corpus"]).read_text(encoding="utf-8"))["anchors"]
        for t in times:
            assert not any(w["start"] - 10 <= t <= w["end"] + 10 for w in used), (video, t)
            assert min(abs(t - a["frame_time_seconds"]) for a in anchors) > 10, (video, t)
    assert all(f["situation"] and f["read"]["method"] for f in frames)
    plan, replaced = dt.plan_selection(config, ROOT, {k: v["fps"] for k, v in manifest["videos"].items()})
    assert [(p["id"], p["split"]) for p in plan] == [(f["id"], f["split"]) for f in frames]
    assert replaced == manifest["rejected_and_replaced"] and all(r["reason"] for r in replaced)


def test_committed_suggestions_belong_to_the_manifest_images_and_can_be_accepted():
    manifest, sugg = load("manifest.json"), load("suggestions-e1.json")
    for f in manifest["frames"]:
        entry = sugg["frames"][f["id"]]
        assert entry["image_sha256"] == f["sha256"]
        assert len({s["id"] for s in entry["suggestions"]}) == len(entry["suggestions"])
        for s in entry["suggestions"]:
            assert s["cls"] in ("player", "referee") and dt._box_errors(s["box"], f["width"], f["height"]) is None


def test_local_images_match_the_manifest():
    manifest = load("manifest.json")
    folder = ROOT / manifest["images_dir"]
    if not folder.is_dir():
        pytest.skip("test-set images are local only")
    for f in manifest["frames"]:
        assert dt.sha256_file(folder / f["image"]) == f["sha256"], f["id"]


def test_text_hash_ignores_checkout_line_endings(tmp_path):
    (tmp_path / "lf").write_bytes(b'{\n "a": 1\n}\n')
    (tmp_path / "crlf").write_bytes(b'{\r\n "a": 1\r\n}\r\n')
    assert dt.sha256_text(tmp_path / "lf") == dt.sha256_text(tmp_path / "crlf")


# ---------------------------------------------------------------- the separate Old Glory set

OLDGLORY = ROOT / "benchmark" / "detection_testset_oldglory"


def test_oldglory_set_is_separate_reproducible_and_split_seven_three():
    config, manifest, sugg = (json.loads((OLDGLORY / n).read_text(encoding="utf-8"))
                              for n in ("selection.json", "manifest.json", "suggestions-e1.json"))
    first = load("manifest.json")
    frames = manifest["frames"]
    assert len(frames) == 10 and sum(f["split"] == "sealed" for f in frames) == 3
    times = sorted(f["requested_seconds"] for f in frames)
    assert min(b - a for a, b in zip(times, times[1:])) >= 20
    periods = config["videos"]["oldglory"]["play_periods"]
    assert all(any(a <= t <= b for a, b in periods) for t in times) and all(f["situation"] for f in frames)
    plan, replaced = dt.plan_selection(config, ROOT, {k: v["fps"] for k, v in manifest["videos"].items()})
    assert [(p["id"], p["split"]) for p in plan] == [(f["id"], f["split"]) for f in frames]
    assert replaced == manifest["rejected_and_replaced"] and all(r["reason"] for r in replaced)
    # Separate identity: the page's storage key is built from the set id and both hashes.
    assert manifest["testset_id"] != first["testset_id"] == load("suggestions-e1.json")["testset_id"]
    assert sugg["testset_id"] == manifest["testset_id"] and sugg["model"] == load("suggestions-e1.json")["model"]
    assert dt.sha256_text(OLDGLORY / "manifest.json") != dt.sha256_text(FOLDER / "manifest.json")
    assert manifest["images_dir"] != first["images_dir"]
    assert not {f["id"] for f in frames} & {f["id"] for f in first["frames"]}
    for f in frames:
        entry = sugg["frames"][f["id"]]
        assert entry["image_sha256"] == f["sha256"]
        assert all(dt._box_errors(s["box"], f["width"], f["height"]) is None for s in entry["suggestions"])
        image = ROOT / manifest["images_dir"] / f["image"]
        assert not image.parent.is_dir() or dt.sha256_file(image) == f["sha256"]


def test_one_sets_files_are_never_written_over_by_another(tmp_path):
    dt._write(tmp_path / "theirs.json", {"testset_id": "a"})
    dt.guard_other_testset(tmp_path / "theirs.json", "a")
    dt.guard_other_testset(tmp_path / "absent.json", "b")
    with pytest.raises(ValueError, match="another test set"):
        dt.guard_other_testset(tmp_path / "theirs.json", "b")
    dt._write(tmp_path / "config.json", {"testset_id": "b"})
    before = (tmp_path / "theirs.json").read_bytes()
    with pytest.raises(ValueError, match="another test set"):
        dt.run_select(tmp_path / "config.json", tmp_path / "theirs.json", tmp_path)
    assert (tmp_path / "theirs.json").read_bytes() == before


@pytest.mark.parametrize("command, name, argument", [
    ("select", "run_select", 0), ("suggest", "run_suggest", 1), ("build", "build_page", 1)])
def test_cli_default_files_sit_next_to_the_chosen_manifest(monkeypatch, command, name, argument):
    seen = []
    monkeypatch.setattr(dt, name, lambda *a, **k: seen.append(a) or (_ for _ in ()).throw(ValueError("stop")))
    assert dt.main([command, "--manifest", "some/other/manifest.json"]) == 2
    expected = "selection.json" if command == "select" else "suggestions-e1.json"
    assert Path(seen[0][argument]) == Path("some/other") / expected


# ---------------------------------------------------------------- a small synthetic test set

def make_set(tmp_path):
    images = tmp_path / "bundle" / "frames"
    images.mkdir(parents=True)
    rng = np.random.default_rng(1)
    frames, sugg = [], {}
    for i, split in enumerate(["open", "open", "sealed"]):
        fid = f"miami-f{i:06d}"
        cv2.imwrite(str(images / f"{fid}.png"), rng.integers(0, 255, (360, 640, 3), dtype=np.uint8))
        digest = dt.sha256_file(images / f"{fid}.png")
        frames.append({"id": fid, "video": "miami", "split": split, "frame_index": i, "requested_seconds": 30.0 * i,
                       "image": f"{fid}.png", "sha256": digest, "width": 640, "height": 360})
        sugg[fid] = {"image_sha256": digest, "suggestions": [
            {"id": f"s{k + 1}", "cls": "player" if k < 3 else "referee", "conf": 0.5 + k / 20,
             "box": [100.0 + 90 * k, 80.0, 130.0 + 90 * k, 150.0]} for k in range(4)]}
    manifest = {"schema": dt.MANIFEST_SCHEMA, "testset_id": "synthetic", "purpose": "test",
                "images_dir": "bundle/frames", "frames": frames}
    suggestions = {"schema": dt.SUGGEST_SCHEMA, "testset_id": "synthetic", "frames": sugg}
    dt._write(tmp_path / "manifest.json", manifest)
    dt._write(tmp_path / "suggestions.json", suggestions)
    return manifest, suggestions


def good_labels(tmp_path, manifest):
    box = lambda cls, xy, origin="drawn", sid=None: {"cls": cls, "box": xy, "origin": origin, "suggestion_id": sid,
                                                     "accept_method": "single" if sid else None}
    return {"schema": dt.LABELS_SCHEMA, "testset_id": "synthetic", "reviewer": "me",
            "manifest_sha256": dt.sha256_text(tmp_path / "manifest.json"),
            "suggestions_sha256": dt.sha256_text(tmp_path / "suggestions.json"),
            "frames": [{"id": f["id"], "image_sha256": f["sha256"], "width": 640, "height": 360, "complete": True,
                        "ball_status": "no_ball_visible", "ignore_regions": [{"box": [0, 0, 640, 40]}],
                        "rejected_suggestion_ids": ["s3"],
                        "boxes": [box("player", [100.0, 80.0, 130.0, 150.0], "suggestion_accepted", "s1"),
                                  box("substitute", [190.0, 80.0, 220.0, 150.0], "suggestion_edited", "s2"),
                                  box("referee", [10.0, 200.0, 30.0, 260.0])]} for f in manifest["frames"]]}


def export(tmp_path, labels, out="gt", **kw):
    dt._write(tmp_path / "labels.json", labels)
    return dt.run_export(tmp_path / "labels.json", tmp_path / out, tmp_path / "manifest.json",
                         tmp_path / "suggestions.json", tmp_path, **kw)


def test_export_keeps_open_and_sealed_apart_and_never_overwrites(tmp_path):
    manifest, _ = make_set(tmp_path)
    errors, warnings, written = export(tmp_path, good_labels(tmp_path, manifest))
    assert errors == [] and warnings == [] and len(written) == 2
    opened, sealed = (json.loads(Path(p).read_text()) for p in written)
    assert [f["id"] for f in opened["frames"]] == ["miami-f000000", "miami-f000001"] and opened["complete"]
    assert [f["id"] for f in sealed["frames"]] == ["miami-f000002"] and sealed["split"] == "sealed"
    assert opened["counts"] == {"player": 2, "referee": 2, "substitute": 2, "ball": 0}
    assert opened["origin_counts"] == {"suggestion_accepted": 2, "suggestion_edited": 2, "drawn": 2}
    assert sorted(opened["frames"][0]) == ["ball_status", "boxes", "frame_index", "height", "id", "ignore_regions",
                                           "image", "image_sha256", "requested_seconds", "video", "width"]
    errors, _, written = export(tmp_path, good_labels(tmp_path, manifest))
    assert "nothing was overwritten" in errors[0] and written == []


def test_incomplete_frames_block_export_unless_partial(tmp_path):
    manifest, _ = make_set(tmp_path)
    labels = good_labels(tmp_path, manifest)
    labels["frames"][1]["complete"] = False
    errors, _, written = export(tmp_path, labels)
    assert errors == ["miami-f000001: not marked complete"] and written == [] and not (tmp_path / "gt").exists()
    errors, _, written = export(tmp_path, labels, allow_partial=True)
    opened = json.loads(Path(written[0]).read_text())
    assert errors == [] and [f["id"] for f in opened["frames"]] == ["miami-f000000"] and not opened["complete"]


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(manifest_sha256="x"), "different manifest"),
    (lambda d: d.update(suggestions_sha256="x"), "suggestions_sha256"),
    (lambda d: d.update(reviewer=" "), "reviewer"),
    (lambda d: d["frames"].pop(), "missing from the labels"),
    (lambda d: d["frames"].append(copy.deepcopy(d["frames"][0])), "appears twice"),
    (lambda d: d["frames"][0].update(image_sha256="x"), "image_sha256 differs"),
    (lambda d: d["frames"][0].update(width=1280), "image size differs"),
    (lambda d: d["frames"][0].update(ball_status=None), "needs ball_status"),
    (lambda d: d["frames"][0].update(ball_status="boxed"), "contradicts"),
    (lambda d: d["frames"][0]["boxes"][2].update(cls="coach"), "unknown class"),
    (lambda d: d["frames"][0]["boxes"][2].update(box=[10, 200, 700, 260]), "outside the image"),
    (lambda d: d["frames"][0]["boxes"][2].update(box=[10, 200, 11, 260]), "smaller than"),
    (lambda d: d["frames"][0]["boxes"][2].update(box=[10, float("nan"), 30, 260]), "not four numbers"),
    (lambda d: d["frames"][0]["boxes"][2].update(origin="suggestion"), "unknown origin"),
    (lambda d: d["frames"][0]["boxes"][2].update(suggestion_id="s4"), "cannot carry"),
    (lambda d: d["frames"][0]["boxes"][0].update(origin="suggestion_edited"), "does not match the suggestion"),
    (lambda d: d["frames"][0]["boxes"][1].update(origin="suggestion_accepted"), "does not match the suggestion"),
    (lambda d: d["frames"][0]["boxes"][0].update(suggestion_id="s9"), "not a suggestion"),
    (lambda d: d["frames"][0]["boxes"][0].update(accept_method=None), "accept_method"),
    (lambda d: d["frames"][0]["boxes"][1].update(suggestion_id="s1"), "two boxes"),
    (lambda d: d["frames"][0].update(rejected_suggestion_ids=["s1"]), "both accepted and rejected"),
    (lambda d: d["frames"][0].update(ignore_regions=[{"box": [-1, 0, 5, 5]}]), "ignore region 1"),
])
def test_invalid_labels_are_refused(tmp_path, change, message):
    manifest, _ = make_set(tmp_path)
    labels = good_labels(tmp_path, manifest)
    change(labels)
    errors, _, written = export(tmp_path, labels)
    assert written == [] and any(message in e for e in errors), errors


def test_changed_or_missing_image_is_refused_and_ignore_over_a_person_warns(tmp_path):
    manifest, _ = make_set(tmp_path)
    labels = good_labels(tmp_path, manifest)
    labels["frames"][0]["ignore_regions"] = [{"box": [0, 190, 60, 300]}]
    errors, warnings, _ = export(tmp_path, labels)
    assert errors == [] and any("inside an ignore region" in w for w in warnings)
    images = tmp_path / "bundle" / "frames"
    (images / "miami-f000000.png").write_bytes(b"changed")
    (images / "miami-f000001.png").unlink()
    errors, _, _ = export(tmp_path, labels, out="gt2")
    assert any("does not match the manifest hash" in e for e in errors) and any("is missing" in e for e in errors)
    with pytest.raises(ValueError, match="manifest hash"):
        dt.build_page(tmp_path / "manifest.json", tmp_path / "suggestions.json", root=tmp_path)


def test_page_embeds_hashes_and_hides_the_split(tmp_path):
    manifest, _ = make_set(tmp_path)
    page = dt.build_page(tmp_path / "manifest.json", tmp_path / "suggestions.json", root=tmp_path)
    text = page.read_text(encoding="utf-8")
    payload = json.loads(text.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    assert page == tmp_path / "bundle" / "index.html"
    assert payload["manifest_sha256"] == dt.sha256_text(tmp_path / "manifest.json")
    assert payload["frames"][0]["src"] == "frames/miami-f000000.png"
    assert all("split" not in f for f in payload["frames"]) and "http://" not in text and "https://" not in text


def test_page_in_headless_chrome_round_trips_into_the_export_cli(tmp_path):
    chrome = next((p for p in (Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                               Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")) if p.is_file()), None)
    node = shutil.which("node")
    if not chrome or not node:
        pytest.skip("needs node and Chrome or Edge")
    make_set(tmp_path)
    page = dt.build_page(tmp_path / "manifest.json", tmp_path / "suggestions.json", root=tmp_path)
    run = subprocess.run([node, str(ROOT / "tests" / "test_detection_testset_browser.cjs"), str(chrome), str(page),
                          str(tmp_path / "browser")], capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stdout + run.stderr
    downloads = tmp_path / "browser" / "downloads"
    for name, allow, count in (("full", False, (2, 1)), ("partial", True, (1, 0))):
        errors, _, written = dt.run_export(downloads / f"{name}.json", tmp_path / f"gt-{name}", tmp_path / "manifest.json",
                                           tmp_path / "suggestions.json", tmp_path, allow_partial=allow)
        assert errors == []
        assert tuple(len(json.loads(Path(p).read_text())["frames"]) for p in written) == count
