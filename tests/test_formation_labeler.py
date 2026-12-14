import json

from videoanalyst.formation_labeler import build_page, export_yolo


def _manifest(tmp_path, n=6):
    frames = []
    for i in range(n):
        p = tmp_path / f"f{i}.jpg"
        p.write_bytes(b"x")
        frames.append({"sample_index": i, "timestamp_seconds": i * 0.2, "path": str(p)})
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps({"metadata": {"width": 200, "height": 100}, "frames": frames}))
    return m


def test_build_uses_stride_and_suggestions(tmp_path):
    det = tmp_path / "det.json"
    det.write_text(json.dumps({"detections": [
        {"frame_index": 0, "class_name": "ruck", "confidence": 0.4, "bbox_xyxy": [1, 2, 3, 4]},
        {"frame_index": 0, "class_name": "player", "confidence": 0.9, "bbox_xyxy": [1, 2, 3, 4]},
        {"frame_index": 3, "class_name": "scrum", "confidence": 0.01, "bbox_xyxy": [1, 2, 3, 4]}]}))
    page, n = build_page(_manifest(tmp_path), tmp_path / "out", stride=3, detections=det)
    assert n == 2
    html = page.read_text()
    assert '"ruck"' in html and "__DATA__" not in html
    assert '"scrum", "box"' not in html  # below min_conf, and player never suggested


def test_export_yolo_skips_unreviewed_and_keeps_negatives(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    labels = tmp_path / "formation_labels.json"
    fr = lambda id, rev, boxes: {"id": id, "src": "a.jpg", "w": 200, "h": 100, "reviewed": rev, "boxes": boxes}
    labels.write_text(json.dumps({"frames": [
        fr("a.jpg", True, [{"cls": "scrum", "box": [50, 20, 150, 80]}]),
        fr("b.jpg", True, []),
        fr("c.jpg", False, [{"cls": "ruck", "box": [0, 0, 10, 10]}])]}))
    s = export_yolo(labels, tmp_path / "ds")
    assert s["frames_reviewed"] == 2 and s["frames_without_formation"] == 1 and s["instances"]["scrum"] == 1
    assert (tmp_path / "ds/labels/a.txt").read_text().split() == ["5", "0.500000", "0.500000", "0.500000", "0.600000"]
    assert (tmp_path / "ds/labels/b.txt").read_text() == ""
    assert not (tmp_path / "ds/labels/c.txt").exists()
