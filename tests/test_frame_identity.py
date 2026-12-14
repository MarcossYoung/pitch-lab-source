import hashlib
import json

import cv2
import numpy as np
import pytest

from videoanalyst.clip_camera import place_on_chain
from videoanalyst.frame_identity import (candidate_labels, chain_seek_frame, check_samples, choose_frames, default_image_dir,
                                         place_references)
from videoanalyst.track_positions import position_tracks, sample_frame_numbers

SIZE = (320, 180)


def picture(i):
    """A distinct, textured picture per frame (mean grey difference between any two is far above the match limit)."""
    blocks = np.random.default_rng(i).integers(0, 256, (9, 16), dtype=np.uint8)
    return cv2.cvtColor(cv2.resize(blocks, SIZE, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, SIZE)
    for i in range(40):
        writer.write(picture(i))
    writer.release()
    cap = cv2.VideoCapture(str(path))
    frames = [cap.read()[1] for _ in range(40)]
    cap.release()
    return path, frames


def corpus_with_images(tmp_path, labelled):
    """labelled: {anchor label: picture saved for it}."""
    corpus = tmp_path / "match.manual-anchors.json"
    corpus.write_text(json.dumps({"anchors": [{"frame_index": k} for k in labelled]}))
    folder = default_image_dir(corpus)
    folder.mkdir(parents=True)
    entries = []
    for label, image in labelled.items():
        path = folder / f"f{label}.png"
        cv2.imwrite(str(path), image)
        entries.append({"frame_index": label, "path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (folder / "manifest.json").write_text(json.dumps({"frames": entries}))
    return corpus


def chain(first, last, step=1):
    return {"first_frame": first, "step": step, "frames": list(range(first, last + 1, step))}


def manifest_for(tmp_path, frames, numbers, shift=0):
    rows = []
    for i, n in enumerate(numbers):
        path = tmp_path / f"s{i}.jpg"
        cv2.imwrite(str(path), frames[n + shift])
        rows.append({"sample_index": i, "source_frame_index": n, "path": str(path)})
    out = tmp_path / "manifest.json"
    out.write_text(json.dumps({"frames": rows}))
    return out


def test_anchors_go_to_the_frame_showing_their_picture_with_any_offset(video, tmp_path):
    path, frames = video
    # labels disagree with pictures by different amounts and signs; label 22 agrees
    corpus = corpus_with_images(tmp_path, {12: frames[8], 22: frames[22], 25: frames[31]})
    record = place_references(path, chain(5, 35), corpus)
    assert {k: v["frame"] for k, v in record["anchors"].items()} == {"12": 8, "22": 22, "25": 31}
    assert all(v["difference"] <= record["max_difference"] < v["next_best_difference"] for v in record["anchors"].values())
    assert record["ingest_sample_check"] is None
    assert place_on_chain({12: "a", 25: "c", 999: "z"}, record["anchors"]) == {8: "a", 31: "c"}


def test_anchor_without_a_confident_match_is_an_error(video, tmp_path):
    path, frames = video
    corpus = corpus_with_images(tmp_path, {12: picture(1000)})
    with pytest.raises(RuntimeError, match="Anchor 12: no read-forward frame"):
        place_references(path, chain(5, 35), corpus)


def test_anchor_numbered_inside_the_chain_but_pictured_outside_it_is_an_error(video, tmp_path):
    path, frames = video
    corpus = corpus_with_images(tmp_path, {12: frames[38]})
    with pytest.raises(RuntimeError, match="may need to be longer"):
        place_references(path, chain(5, 30), corpus)


def test_anchor_numbered_outside_the_chain_is_used_only_if_its_picture_is_inside(video, tmp_path):
    path, frames = video
    corpus = corpus_with_images(tmp_path, {33: frames[28], 36: frames[38]})
    assert list(place_references(path, chain(5, 30), corpus)["anchors"]) == ["33"]


def test_holdouts_without_a_saved_image_use_the_direct_seek_picture(video, tmp_path):
    path, frames = video
    corpus = corpus_with_images(tmp_path, {10: frames[10]})
    record = place_references(path, chain(5, 35), corpus, holdout_labels=[20])
    assert record["holdouts"]["20"]["frame"] == 20 and record["holdouts"]["20"]["reference"] == "direct_seek"


def test_missing_or_altered_anchor_image_is_an_error(video, tmp_path):
    path, frames = video
    corpus = corpus_with_images(tmp_path, {10: frames[10]})
    corpus.write_text(json.dumps({"anchors": [{"frame_index": 10}, {"frame_index": 15}]}))
    with pytest.raises(RuntimeError, match=r"No saved clean image for anchor\(s\) \[15\]"):
        place_references(path, chain(5, 35), corpus)
    cv2.imwrite(str(default_image_dir(corpus) / "f10.png"), frames[11])
    with pytest.raises(RuntimeError, match="sha256"):
        place_references(path, chain(5, 35), corpus)


def test_sample_check_accepts_the_ingest_numbering_and_rejects_a_shifted_one(video, tmp_path):
    path, frames = video
    corpus = corpus_with_images(tmp_path, {10: frames[10]})
    good = manifest_for(tmp_path, frames, [5, 12, 35])
    assert place_references(path, chain(5, 35), corpus, manifest_path=good)["ingest_sample_check"]["samples_checked"] == 3
    shifted = manifest_for(tmp_path, frames, [5, 12, 30], shift=3)
    with pytest.raises(RuntimeError, match="numbering differs"):
        place_references(path, chain(5, 35), corpus, manifest_path=shifted)


def test_sample_check_rejects_a_neighbour_that_is_closer_even_within_the_noise_limit():
    assert check_samples({10: {9: 1.5, 10: 0.3, 11: 1.4}}, 1)["samples_checked"] == 1
    with pytest.raises(RuntimeError, match="closest nearby: frame 11"):
        check_samples({10: {9: 2.0, 10: 1.2, 11: 0.3}}, 1)
    with pytest.raises(RuntimeError, match="No ingest sample"):
        check_samples({10: {9: 0.1}}, 1)


def test_off_grid_picture_on_a_stepped_chain_is_an_error():
    with pytest.raises(RuntimeError, match="--step 1"):
        choose_frames({10: {9: 5.0, 10: 5.0, 11: 0.0}}, [8, 10, 12], {10})


def test_candidate_labels_and_chain_seek():
    assert candidate_labels([1, 100, 160, 900], [100, 150, 200], pad=99) == ([1, 100, 160], {100, 160})
    assert chain_seek_frame({"first_frame": 7}) == 7
    assert chain_seek_frame({"first_frame": 7, "seek_frame": 3}) == 3


def test_positions_take_frames_from_the_manifest_and_refuse_unchecked_numbering():
    manifest = {"start_seconds": 4.0, "metadata": {"fps": 25.0},
                "frames": [{"sample_index": 0, "source_frame_index": 101}, {"sample_index": 1, "source_frame_index": 106}]}
    assert sample_frame_numbers(manifest, {"first_frame": 100, "chain_seek_frame": 100}) == {0: 101, 1: 106}
    with pytest.raises(ValueError, match="numbering was not checked"):
        sample_frame_numbers(manifest, {"first_frame": 130})
    assert sample_frame_numbers(manifest, {"first_frame": 130, "anchor_placement": {"ingest_sample_check": {"samples_checked": 2}}})
    rows = [{"frame_index": 1, "timestamp_seconds": 999.0, "bbox_xyxy": [0, 0, 2, 2]}]
    out = position_tracks(rows, {"106": {"status": "anchor", "pitch_to_pixel": np.eye(3).tolist()}}, (-5, 105, 0, 70), 0.0, 0, 25.0,
                          sample_frames={1: 106})
    assert out[0]["native_frame"] == 106 and out[0]["position_status"] == "projected"
