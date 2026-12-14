"""Near-duplicate screen (P4) on synthetic pictures only."""
import hashlib
import json
import random
import zipfile

import cv2
import numpy as np
import pytest

from videoanalyst import training_screen as ts

CUTOFFS = {"phash_max": 6, "inliers_min": 30, "agreement_min": 0.5}


def scene(seed, size=(960, 540)):
    """A textured picture: random shapes and text."""
    rng = random.Random(seed)
    image = np.full((size[1], size[0], 3), 90, np.uint8)
    for _ in range(450):
        colour = tuple(rng.randint(0, 255) for _ in range(3))
        x, y = rng.randrange(size[0]), rng.randrange(size[1])
        kind = rng.randrange(3)
        if kind == 0:
            cv2.rectangle(image, (x, y), (x + rng.randint(6, 45), y + rng.randint(6, 45)), colour, -1)
        elif kind == 1:
            cv2.circle(image, (x, y), rng.randint(4, 22), colour, rng.choice((-1, 2)))
        else:
            cv2.putText(image, str(rng.randrange(10000)), (x, y), 0, rng.uniform(0.4, 1.2), colour, 2)
    return image


@pytest.fixture(scope="module")
def index():
    return ts.ReferenceIndex([ts.prepare_reference(scene(1)), ts.prepare_reference(scene(2))])


def result(image, index):
    return ts.summarise(ts.compare(ts.prepare_query(image), index), CUTOFFS)


@pytest.mark.parametrize("transform", ts.TRANSFORMS)
def test_exported_copies_are_flagged(index, transform):
    copy = ts.export_copy(scene(1), transform, random.Random(3))
    assert result(copy, index)["flagged"]


def test_a_crop_is_found_by_features_not_by_the_hash(index):
    out = result(cv2.resize(scene(1)[120:430, 200:760], (640, 640)), index)
    assert out["scores"]["reasons"] == ["aligned_feature_match"]
    assert out["scores"]["phash_distance"] > CUTOFFS["phash_max"]


def test_unrelated_pictures_are_not_flagged(index):
    for seed in (11, 12, 13):
        assert not result(ts.export_copy(scene(seed), "stretch_640x640", random.Random(seed)), index)["flagged"]


def test_feature_matches_alone_do_not_flag_when_the_picture_changed(index):
    """Same features in places, but most of the frame differs: inliers stay high while agreement drops."""
    changed = scene(1)
    changed[:, 320:] = scene(99)[:, 320:]
    pair = ts.compare(ts.prepare_query(changed), index)[0]
    inliers, agreement = max(pair["points"])
    assert inliers >= CUTOFFS["inliers_min"] and agreement < 0.6


def test_one_matrix_matching_equals_brute_force(index):
    query = ts.prepare_query(ts.export_copy(scene(1), "crop_640x640", random.Random(5)))["versions"][0]
    for reference, (query_ids, target_ids) in zip(index.references, index.ratio_matches(query["descriptors"])):
        best = {}
        for first, second in cv2.BFMatcher(cv2.NORM_L2).knnMatch(query["descriptors"], reference["descriptors"], k=2):
            if first.distance < ts.RATIO * second.distance and (
                    first.trainIdx not in best or first.distance < best[first.trainIdx].distance):
                best[first.trainIdx] = first
        expected = {(m.queryIdx, t) for t, m in best.items()}
        found = set(zip(query_ids.tolist(), target_ids.tolist()))
        assert len(found ^ expected) <= max(2, len(expected) // 100)  # ties and rounding only


def test_a_blank_picture_gives_no_match(index):
    out = result(np.zeros((640, 640, 3), np.uint8), index)
    assert not out["flagged"] and out["max_inliers"] == 0


def test_summary_scores_come_only_from_flagged_pairs():
    pairs = [{"phash": 30, "points": [(500, 0.1)]}, {"phash": 28, "points": [(40, 0.7)]}]
    out = ts.summarise(pairs, CUTOFFS)
    assert out["scores"] == {"tier": "near_duplicate", "reasons": ["aligned_feature_match"], "phash_distance": 28,
                             "inliers": 40, "aligned_agreement": 0.7, "max_inliers": 500}


def test_many_inliers_with_low_agreement_is_the_same_scene_tier():
    pairs = [{"phash": 30, "points": [(90, 0.2)]}]
    assert ts.summarise(pairs, {**CUTOFFS, "same_scene_inliers_min": 35})["scores"]["tier"] == "same_scene"
    assert not ts.summarise(pairs, CUTOFFS)["flagged"]


def test_same_scene_cutoff_is_set_from_other_match_negatives_only():
    pairs = [{"phash": 20, "points": [(400, 0.3)]}]
    negative = {"pairs": pairs, "same": pairs, "other": [{"phash": 20, "points": [(23, 0.0)]}]}
    cut = ts.propose_cutoffs([{"offset": 0.0, "pairs": [{"phash": 0, "points": [(500, 0.99)]}]}], [negative])
    assert cut["same_scene_inliers_min"] == 35


def test_a_switched_off_test_never_flags():
    off = {"phash_max": None, "inliers_min": None, "agreement_min": None}
    assert ts.pair_flag({"phash": 0, "points": [(999, 1.0)]}, off) == []


def test_negative_times_stay_away_from_every_test_frame():
    times = ts.negative_times([[0, 400], [600, 1000]], [100.0, 700.0], 40, 60.0, random.Random(1))
    assert len(times) >= 20  # slices wholly inside an excluded window give nothing
    assert all(min(abs(t - 100), abs(t - 700)) >= 60 for t in times)
    assert all(0 <= t <= 400 or 600 <= t <= 1000 for t in times)


def test_proposed_cutoffs_flag_no_known_negative():
    def sample(phash, inliers, agreement, offset=0.0):
        return {"offset": offset, "pairs": [{"phash": phash, "points": [(inliers, agreement)]}]}

    positives = [sample(2, 300, 0.9), sample(30, 90, 0.8, 1.0)]
    negatives = [sample(14, 250, 0.3), sample(20, 9, 0.9)]
    cut = ts.propose_cutoffs(positives, negatives)
    assert cut["phash_max"] == 12
    assert not any(ts.pair_flag(n["pairs"][0], cut) for n in negatives)
    assert all(ts.pair_flag(p["pairs"][0], cut) for p in positives)


def test_neighbour_frames_are_found_by_picture_not_by_frame_number(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 180))
    pictures = [cv2.resize(scene(200 + i), (320, 180)) for i in range(80)]
    for picture in pictures:
        writer.write(picture)
    writer.release()
    cap = cv2.VideoCapture(str(path))
    frames = [cap.read()[1] for _ in range(80)]
    cap.release()
    # the stored picture is frame 43 although it is asked for as frame 40, as with unstable seek numbering
    got, error = ts.neighbour_frames(path, 40, 10.0, frames[43], (0.0, -1.0, 1.0))
    assert error == pytest.approx(0.0)
    assert [int(np.array_equal(got[o], frames[43 + int(o * 10)])) for o in (0.0, -1.0, 1.0)] == [1, 1, 1]
    assert ts.neighbour_frames(path, 40, 10.0, cv2.resize(scene(999), (320, 180)), (0.0,))[0] == {}


def _fixture_set(tmp_path):
    """A dataset zip (one duplicate, one unrelated) and a test set whose frame ids must never be printed."""
    images = tmp_path / "frames"
    images.mkdir()
    frames = []
    for split, seed in (("open", 1), ("sealed", 2)):
        name = f"hidden-{split}-{seed}.png"
        cv2.imwrite(str(images / name), scene(seed))
        frames.append({"image": name, "sha256": hashlib.sha256((images / name).read_bytes()).hexdigest()})
    testset = tmp_path / "testset.json"
    testset.write_text(json.dumps({"images_dir": "frames", "frames": frames}))
    members = {"s/train/images/jfc_copy.jpg": ts.export_copy(scene(2), "stretch_640x640", random.Random(1)),
               "s/train/images/jfc_other.jpg": scene(50, (640, 640))}
    encoded = {k: cv2.imencode(".jpg", v)[1].tobytes() for k, v in members.items()}
    zip_path = tmp_path / "s.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for name, data in encoded.items():
            z.writestr(name, data)
    manifest = {"zip": {"sha256": ts.sha256_file(zip_path)},
                "items": [{"id": n, "split": "train", "image_sha256": hashlib.sha256(d).hexdigest()}
                          for n, d in encoded.items()]}
    return zip_path, manifest, ts.reference_files([testset], tmp_path)


def test_screen_lists_only_flagged_training_files_and_never_the_match(tmp_path):
    zip_path, manifest, files = _fixture_set(tmp_path)
    before = ts.sha256_file(zip_path)
    report = ts.screen(manifest, zip_path, files, CUTOFFS)
    assert [f["id"] for f in report["flagged"]] == ["s/train/images/jfc_copy.jpg"]
    assert report["status"] == "flags_unresolved" and report["complete"]
    assert report["flagged"][0]["resolution"] == "unresolved"
    text = json.dumps(report)
    assert "hidden-" not in text and "sealed" not in text and "frames/" not in text
    assert ts.sha256_file(zip_path) == before
    pages = ts.contact_sheet(zip_path, report["flagged"], tmp_path / "sheet")
    assert len(pages) == 1 and pages[0].is_file()
    with pytest.raises(ValueError, match="not empty"):
        ts.contact_sheet(zip_path, report["flagged"], tmp_path / "sheet")
    assert ts.contact_sheet(zip_path, [], tmp_path / "none") == [] and not (tmp_path / "none").exists()


def test_a_partial_screen_is_never_reported_clean(tmp_path):
    zip_path, manifest, files = _fixture_set(tmp_path)
    assert ts.screen(manifest, zip_path, files, CUTOFFS, limit=1)["status"] == "incomplete"


def test_screen_refuses_another_zip(tmp_path):
    zip_path, manifest, files = _fixture_set(tmp_path)
    manifest["zip"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="not the one"):
        ts.screen(manifest, zip_path, files, CUTOFFS)


def test_a_changed_test_image_stops_the_run_without_naming_it(tmp_path):
    _, _, files = _fixture_set(tmp_path)
    with pytest.raises(ValueError) as error:
        ts.load_references([(files[0][0], files[0][1]), (files[1][0], "0" * 64)])
    assert "1 test image" in str(error.value) and "hidden" not in str(error.value)
