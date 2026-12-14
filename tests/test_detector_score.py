"""Synthetic data only: no real weights, test-set files or footage are used."""
import json

import pytest

from videoanalyst.detection_testset import MANIFEST_SCHEMA, TRUTH_SCHEMA, sha256_file, sha256_text
from videoanalyst.detector_score import (PREDICTIONS_SCHEMA, average_precision, evaluate_frame, greedy_match, main,
                                         map_classes, markdown, run_predict, score, select_frames, summarize_group)

A, B, C, S = [0, 0, 20, 50], [100, 0, 120, 30], [200, 0, 220, 20], [300, 0, 320, 50]
ALL = ["player", "referee", "ball"]


def det(box, conf=0.9, cls="player"):
    return {"box": box, "conf": conf, "cls": cls}


def truth_frame(fid="v-f1", boxes=(("player", A),), regions=()):
    return {"id": fid, "video": "v", "image_sha256": "x" + fid,
            "boxes": [{"cls": c, "box": b, "origin": "drawn"} for c, b in boxes], "ignore_regions": list(regions)}


def test_greedy_match_is_one_to_one_and_follows_confidence():
    rows = greedy_match([det([2, 0, 22, 50], 0.5), det(A, 0.9)], [A])
    assert rows == [(1, "tp", 0), (0, "fp", None)]
    # The more confident box takes its best free truth first.
    rows = greedy_match([det([4, 0, 24, 50], 0.9), det([0, 0, 20, 50], 0.8)], [A, [5, 0, 25, 50]])
    assert rows == [(0, "tp", 1), (1, "tp", 0)]


def test_greedy_match_needs_iou_half():
    assert greedy_match([det([0, 0, 20, 24])], [A])[0][1] == "fp"
    assert greedy_match([det([0, 0, 20, 25])], [A])[0][1] == "tp"


def test_substitute_is_neutral_once_and_never_beats_a_real_box():
    rows = greedy_match([det(S, 0.9), det(S, 0.8), det(A, 0.7)], [A], neutral=[S, A])
    assert [(d, k) for d, k, _ in rows] == [(0, "substitute"), (1, "fp"), (2, "tp")]


def test_ignore_region_drops_only_unmatched_detections():
    region = [0, 0, 400, 100]
    assert [r[1] for r in greedy_match([det(A, 0.9), det(S, 0.8)], [A], ignore_regions=[region])] == ["tp", "ignored"]


def test_average_precision_known_values():
    assert average_precision([(0.9, True), (0.8, True)], 2) == 1.0
    assert average_precision([(0.9, True), (0.8, False), (0.7, True)], 2) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert average_precision([], 3) == 0.0
    assert average_precision([(0.9, False)], 0) is None
    assert average_precision([(0.5, True), (0.5, False)], 1) == average_precision([(0.5, False), (0.5, True)], 1) == 0.5


def test_frame_metrics_substitutes_confusion_and_heights():
    truth = truth_frame(boxes=[("player", A), ("player", C), ("referee", B), ("substitute", S)])
    boxes = [det(A), det(B, 0.8), det(S, 0.7), det(C, 0.1)]
    g = summarize_group([evaluate_frame(truth, boxes, ALL, 0.25)], ALL)
    player = g["classes"]["player"]
    assert (player["tp"], player["fp"], player["fn"], player["on_substitute"]) == (1, 1, 1, 1)
    assert player["recall"] == 0.5 and player["precision"] == 0.5
    assert player["ap50"] == pytest.approx(0.5 + 0.5 * 2 / 3)  # the 0.1 box counts for AP, not at the fixed confidence
    assert g["class_given_to_truth"]["referee"] == {"player": 1, "referee": 0, "missed": 0}
    assert g["class_agnostic_person"]["tp"] == 2 and g["class_agnostic_person"]["fp"] == 0
    assert g["substitutes"]["detections_on_substitutes"]["player_evaluation"] == 1
    assert g["substitutes"]["detections_on_substitutes"]["class_agnostic_by_detected_class"] == {"player": 1, "referee": 0}
    bands = g["player_recall_by_height_px"]
    assert (bands["lt25"]["n_truth"], bands["ge40"]["n_truth"], bands["ge40"]["recall"]) == (1, 1, 1.0)


def test_zero_detections_are_explicit_and_precision_is_undefined():
    g = summarize_group([evaluate_frame(truth_frame(), [], ALL, 0.25)], ALL, bootstrap_samples=20)
    player = g["classes"]["player"]
    assert player["zero_detections"] and player["recall"] == 0.0 and player["precision"] is None and player["ap50"] == 0.0
    assert g["classes"]["ball"]["zero_detections"] and g["classes"]["ball"]["recall"] is None
    assert g["frames_without_any_detection_at_fixed_conf"] == ["v-f1"]
    assert g["bootstrap_95"]["player_precision"] is None


def test_class_mapping_by_name():
    assert map_classes({0: "player", 1: "referee", 2: "ball"}) == ({0: "player", 1: "referee", 2: "ball"}, [])
    mapping, ignored = map_classes({2: "player", 0: "ball", 1: "referee", 3: "ruck"})
    assert mapping == {0: "ball", 1: "referee", 2: "player"} and ignored == ["ruck"]
    coco = {i: f"thing{i}" for i in range(80)}
    coco.update({0: "person", 32: "sports ball"})
    assert map_classes(coco)[0] == {0: "player", 32: "ball"}
    assert map_classes({0: "person"})[0] == {0: "player"}


@pytest.mark.parametrize("names", [{0: "player", 1: "person"}, {0: "player", 1: "Player"}, {0: "player", 1: "coach"},
                                   {0: "person", 1: "car"}, {0: "athlete", 1: "ball"}, {0: "0", 1: "1"}])
def test_class_mapping_refuses_unknown_or_ambiguous(names):
    with pytest.raises(ValueError):
        map_classes(names)


def make_testset(root, conf=0.9, sealed_too=True):
    directory = root / "set"
    (directory / "ground_truth").mkdir(parents=True)
    (root / "images").mkdir()
    frames = []
    for fid, split in (("v-f1", "open"), ("v-f2", "sealed")):
        (root / "images" / f"{fid}.png").write_bytes(fid.encode())
        frames.append({"id": fid, "video": "v", "split": split, "image": f"{fid}.png", "width": 400, "height": 100,
                       "sha256": sha256_file(root / "images" / f"{fid}.png")})
    manifest = {"schema": MANIFEST_SCHEMA, "testset_id": "t", "images_dir": "images", "frames": frames,
                "videos": {"v": {"path": "data/match.mp4"}}}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    sha = sha256_text(directory / "manifest.json")
    for frame in frames if sealed_too else frames[:1]:
        truth = {**truth_frame(frame["id"]), "image_sha256": frame["sha256"]}
        truth["boxes"][0]["origin"] = "suggestion_accepted"
        (directory / "ground_truth" / f"ground-truth-{frame['split']}.json").write_text(json.dumps(
            {"schema": TRUTH_SCHEMA, "testset_id": "t", "split": frame["split"], "complete": True,
             "manifest_sha256": sha, "frames": [truth]}))
    return directory, manifest, sha


def write_predictions(root, manifest, sha, split="open", name="p.json", boxes=None):
    frame = next(f for f in manifest["frames"] if f["split"] == split)
    data = {"schema": PREDICTIONS_SCHEMA, "testset_id": "t", "manifest_sha256": sha, "split": split, "partial": False,
            "model": {"weights": "w.pt", "sha256": "abc", "class_map": {"person": "player"}, "ignored_classes": [],
                      "supported": ["player"], "training": {"status": "unverified", "training_data_in_checkpoint": None,
                                                           "local_files_checked": 0, "names_matching_test_videos": []}},
            "settings": {"conf_floor": 0.01, "imgsz": 640, "nms_iou": 0.7, "agnostic_nms": True},
            "frames": {frame["id"]: {"video": "v", "split": split, "image_sha256": frame["sha256"],
                                     "hit_max_det": False, "boxes": [det(A)] if boxes is None else boxes}}}
    (root / name).write_text(json.dumps(data))
    return root / name


def test_score_defaults_to_open_and_never_reads_sealed_truth(tmp_path):
    _, manifest, sha = make_testset(tmp_path, sealed_too=False)  # no sealed truth file exists at all
    report = score([write_predictions(tmp_path, manifest, sha)], ["set"], tmp_path, bootstrap_samples=10)
    assert report["split"] == "open" and list(report["by_frame"]) == ["v-f1"]
    assert report["status"] == "PRELIMINARY / UNFILTERED" and report["verdict"] is None
    assert report["unsupported"] == {"referee": "not supported", "ball": "not supported"}
    assert report["pooled"]["classes"]["referee"] == {"supported": False}
    assert report["label_bias"]["pooled"]["all"]["share"] == 1.0
    assert set(report["by_testset"]) == {"t"} and set(report["by_video"]) == {"v"}
    text = markdown(report)
    assert "not supported" in text and "PRELIMINARY / UNFILTERED" in text and "No PASS/FAIL" in text


def test_sealed_predictions_need_the_explicit_flag(tmp_path, capsys):
    _, manifest, sha = make_testset(tmp_path)
    sealed = write_predictions(tmp_path, manifest, sha, split="sealed")
    with pytest.raises(ValueError, match="--use-sealed"):
        score([sealed], ["set"], tmp_path, bootstrap_samples=0)
    args = ["score", "--predictions", str(sealed), "--testsets", "set", "--root", str(tmp_path), "--bootstrap-samples", "0",
            "--output-dir", str(tmp_path / "report"), "--use-sealed"]
    assert main(args) == 0
    assert "used only to confirm a final choice" in capsys.readouterr().err
    assert json.loads((tmp_path / "report" / "report.json").read_text())["split"] == "sealed"


def test_score_refuses_missing_frame_but_accepts_zero_detections(tmp_path):
    _, manifest, sha = make_testset(tmp_path)
    empty = write_predictions(tmp_path, manifest, sha, boxes=[])
    assert score([empty], ["set"], tmp_path, bootstrap_samples=0)["pooled"]["classes"]["player"]["zero_detections"]
    data = json.loads(empty.read_text())
    data["frames"] = {}
    empty.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="no predictions entry"):
        score([empty], ["set"], tmp_path, bootstrap_samples=0)
    data["partial"] = True  # a --limit smoke run: only what was predicted is scored, and the report says so
    empty.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="no frames"):
        score([empty], ["set"], tmp_path, bootstrap_samples=0)


class _FakeBoxes:
    xyxy = cls = conf = ()

    def __len__(self):
        return 0


class _FakeModel:
    names = {0: "player", 1: "referee", 2: "ball"}

    def __init__(self):
        self.seen = []

    def predict(self, source, **kwargs):
        self.seen.append(source)
        return [type("Result", (), {"boxes": _FakeBoxes()})()]


def test_predict_skips_sealed_frames_by_default(tmp_path):
    _, manifest, _ = make_testset(tmp_path)
    assert [f["id"] for f in select_frames(manifest["frames"])] == ["v-f1"]
    assert [f["id"] for f in select_frames(manifest["frames"], use_sealed=True)] == ["v-f2"]
    (tmp_path / "w.pt").write_bytes(b"not weights")
    model = _FakeModel()
    data = run_predict("set", "w.pt", tmp_path / "pred.json", root=tmp_path, model=model)
    assert len(model.seen) == 1 and model.seen[0].endswith("v-f1.png")
    assert list(data["frames"]) == ["v-f1"] and data["frames"]["v-f1"]["boxes"] == []
    assert data["split"] == "open" and data["model"]["training"]["status"] == "unverified"
    with pytest.raises(ValueError, match="exists"):
        run_predict("set", "w.pt", tmp_path / "pred.json", root=tmp_path, model=model)


def test_ap_floor_and_max_detections_match_the_rubric():
    from videoanalyst import detector_score

    assert (detector_score.CONF_FLOOR, detector_score.MAX_DET) == (0.001, 300)
