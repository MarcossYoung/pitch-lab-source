"""Training manifest (P2, P7 declaration) and time exclusion (P3), on synthetic data only."""
import json
import zipfile

import pytest

from videoanalyst import training_manifest as tm
from videoanalyst.detection_testset import sha256_file

CLASSES = ["player", "referee", "ball"]
VIDEO_A, VIDEO_B = "a" * 64, "b" * 64


def make_zip(path, train_list=("jfc_one", "evid_two", "evid_two"), extra=None):
    files = {
        "set-v1/data.yaml": "train: train.txt\nnc: 3\nnames: ['player', 'referee', 'ball']\n",
        "set-v1/train.txt": "".join(f"./train/images/{n}.jpg\n" for n in train_list),
        "set-v1/CREDITS.md": "credits\n",
        "set-v1/train/images/jfc_one.jpg": "image-one",
        "set-v1/train/labels/jfc_one.txt": "0 .5 .5 .1 .1\n0 .2 .2 .1 .1\n1 .3 .3 .1 .1\n",
        "set-v1/train/images/evid_two.jpg": "image-two",
        "set-v1/train/labels/evid_two.txt": "2 .5 .5 .1 .1\n",
        "set-v1/valid/images/tokyo_three.jpg": "image-three",
        "set-v1/valid/labels/tokyo_three.txt": "",
        **(extra or {}),
    }
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return path


def own(item_id="own_1", video=VIDEO_A, seconds=100.0, balls=0, no_ball=True, **extra):
    item = {"id": item_id, "split": "train", "kind": "own_footage", "image_sha256": "1" * 64, "label_sha256": "2" * 64,
            "train_list_count": 1, "class_counts": {"player": 3, "referee": 1, "ball": balls},
            "video_sha256": video, "timestamp_seconds": seconds, "frame_index": 0,
            "boxing": {"exhaustively_boxed": True, "no_visible_ball": no_ball}}
    item.update(extra)
    return item


def manifest(*items):
    return {"schema": tm.SCHEMA, "items": list(items)}


def make_testset(requested=200.0, decoder_msec=None, pad=10, sha=VIDEO_A, split="sealed"):
    return {"training_exclusion_seconds": pad, "videos": {"some-name": {"sha256": sha, "path": "x/clip.mp4"}},
            "frames": [{"id": "secret-frame-7", "video": "some-name", "split": split, "requested_seconds": requested,
                        "read": {} if decoder_msec is None else {"pos_msec_after_read": decoder_msec}}]}


def test_build_lists_every_image_without_changing_the_zip(tmp_path):
    path = make_zip(tmp_path / "set-v1.zip")
    before = sha256_file(path)
    built = tm.build_from_zip(path)
    assert sha256_file(path) == before == built["zip"]["sha256"]
    items = {i["id"].rsplit("/", 1)[1]: i for i in built["items"]}
    assert set(items) == {"jfc_one.jpg", "evid_two.jpg", "tokyo_three.jpg"}
    assert items["jfc_one.jpg"]["source_project"] == "jfc__rugby-matches"
    assert items["jfc_one.jpg"]["class_counts"] == {"player": 2, "referee": 1, "ball": 0}
    assert items["evid_two.jpg"]["train_list_count"] == 2
    assert items["tokyo_three.jpg"]["train_list_count"] is None
    assert built["totals"]["train"]["train_list_entries"] == 3
    assert built["totals"]["train"]["oversampled_images"] == 1
    assert built["totals"]["train"]["boxes"]["ball"] == 1
    assert built["totals"]["train"]["boxes_with_oversampling"]["ball"] == 2
    assert tm.validate_manifest(built) == {"invalid": [], "boxing": []}


def test_build_rejects_train_list_entries_without_an_image(tmp_path):
    with pytest.raises(ValueError, match="not train images"):
        tm.build_from_zip(make_zip(tmp_path / "z.zip", train_list=("jfc_one", "jfc_missing")))


def test_build_rejects_unlisted_files_and_missing_labels(tmp_path):
    with pytest.raises(ValueError, match="unlisted"):
        tm.build_from_zip(make_zip(tmp_path / "a.zip", extra={"set-v1/other/images/jfc_x.jpg": "x"}))
    with pytest.raises(ValueError, match="no label"):
        tm.build_from_zip(make_zip(tmp_path / "b.zip", extra={"set-v1/train/images/jfc_x.jpg": "x"}))


def test_unknown_filename_prefix_makes_the_manifest_invalid(tmp_path):
    path = make_zip(tmp_path / "z.zip", extra={"set-v1/train/images/mystery_1.jpg": "x",
                                               "set-v1/train/labels/mystery_1.txt": ""})
    built = tm.build_from_zip(path)
    assert [p["id"] for p in tm.validate_manifest(built)["invalid"]] == ["set-v1/train/images/mystery_1.jpg"]
    assert tm.time_exclusion_check(built, [make_testset()])["status"] == "invalid"


@pytest.mark.parametrize("seconds, hit", [(190.0, True), (210.0, True), (200.0, True), (189.999, False),
                                          (210.001, False)])
def test_time_window_is_inclusive(seconds, hit):
    result = tm.time_exclusion_check(manifest(own(seconds=seconds)), [make_testset()])
    assert result["violations"] == (["own_1"] if hit else [])
    assert result["status"] == ("disqualified" if hit else "no_violation_among_checked")


def test_floating_point_does_not_move_the_boundary():
    assert tm.time_exclusion_check(manifest(own(seconds=10.3)), [make_testset(requested=20.3)])["violations"] == ["own_1"]


def test_the_nearer_of_the_two_recorded_times_counts():
    result = tm.time_exclusion_check(manifest(own(seconds=210.1)), [make_testset(200.0, decoder_msec=200150.0)])
    assert result["status"] == "disqualified"


def test_videos_are_matched_by_content_not_name():
    item = own(seconds=200.0, video=VIDEO_B, video_path="x/clip.mp4")
    result = tm.time_exclusion_check(manifest(item), [make_testset()])
    assert result["violations"] == [] and result["own_footage_from_other_videos"] == 1


def test_every_test_manifest_and_both_splits_are_used():
    sets = [make_testset(requested=500.0, split="open"), make_testset(requested=100.0, split="sealed")]
    assert tm.time_exclusion_check(manifest(own(seconds=101.0)), sets)["violations"] == ["own_1"]


def test_result_never_names_a_test_frame_or_split():
    text = json.dumps(tm.time_exclusion_check(manifest(own(seconds=200.0)), [make_testset()]))
    assert "secret-frame-7" not in text and "sealed" not in text and "some-name" not in text


@pytest.mark.parametrize("change", [{"video_sha256": None}, {"timestamp_seconds": None}, {"video_sha256": "clip.mp4"},
                                    {"timestamp_seconds": float("nan")}, {"timestamp_seconds": True}])
def test_own_footage_without_source_video_or_time_is_invalid(change):
    data = manifest(own(**change))
    assert tm.time_exclusion_check(data, [make_testset()])["status"] == "invalid"
    assert tm.validate_manifest(data)["invalid"]


def test_public_items_are_reported_as_not_covered():
    public = {"id": "p", "split": "train", "kind": "public", "source_project": "x", "image_sha256": "1" * 64,
              "label_sha256": "2" * 64}
    result = tm.time_exclusion_check(manifest(public), [make_testset()])
    assert result["status"] == "nothing_to_check"
    assert result["public_items_not_covered"] == 1 and result["own_footage_checked"] == 0
    public["timestamp_seconds"] = 1.0
    assert "own-footage fields" in tm.validate_manifest(manifest(public))["invalid"][0]["reason"]


def test_copies_inherit_the_parent_frame_time():
    crop = own("crop", video_sha256=None, timestamp_seconds=None, derived_from="own_1")
    data = manifest(own(seconds=205.0), crop)
    assert tm.validate_manifest(data)["invalid"] == []
    assert tm.time_exclusion_check(data, [make_testset()])["violations"] == ["crop", "own_1"]


@pytest.mark.parametrize("extra", [{"derived_from": "nobody"}, {"derived_from": "crop"},
                                   {"derived_from": "own_1", "timestamp_seconds": 999.0}])
def test_bad_parent_links_are_invalid(extra):
    data = manifest(own(seconds=100.0), own("crop", **extra))
    assert [p["id"] for p in tm.time_exclusion_check(data, [make_testset()])["unresolved"]] == ["crop"]


def test_a_violation_outranks_an_unresolved_item():
    data = manifest(own(seconds=200.0), own("lost", video_sha256=None))
    result = tm.time_exclusion_check(data, [make_testset()])
    assert result["status"] == "disqualified" and len(result["unresolved"]) == 1


@pytest.mark.parametrize("item, ok", [
    (own(balls=0, no_ball=True), True),
    (own(balls=1, no_ball=False), True),
    (own(balls=1, no_ball=True), False),
    (own(balls=0, no_ball=False), False),
    (own(boxing=None), False),
    (own(boxing={"exhaustively_boxed": True}), False),
    (own(boxing={"exhaustively_boxed": False, "no_visible_ball": True}), False),
])
def test_every_own_frame_needs_an_explicit_boxing_declaration(item, ok):
    assert (tm.validate_manifest(manifest(item))["boxing"] == []) is ok


def test_command_line_build_does_not_overwrite_and_check_writes_json(tmp_path):
    path = make_zip(tmp_path / "set-v1.zip")
    out = tmp_path / "m.json"
    assert tm.main(["build", str(path), "--out", str(out)]) == 0
    with pytest.raises(SystemExit):
        tm.main(["build", str(path), "--out", str(out)])
    tests = tmp_path / "t.json"
    tests.write_text(json.dumps(make_testset()))
    assert tm.main(["check", str(out), "--testset", str(tests), "--out", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text())["time_exclusion"]["public_items_not_covered"] == 3
