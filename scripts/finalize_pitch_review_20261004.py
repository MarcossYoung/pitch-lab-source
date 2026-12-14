"""Apply the user's explicit out-of-view corrections; preserve hashed backups."""
from pathlib import Path
import json

from videoanalyst.auto_calibration import _read_json, _write_json_atomic, validate_corpus
from videoanalyst.pitch_collection import read_config, refresh_summary
from videoanalyst.pitch_dataset import digest


def main():
    root = Path(__file__).resolve().parents[1]
    config, _ = read_config(root / "benchmark/configs/pitch-training-38.json")
    removals = {
        2711: {"ten_m_b_x_fifteen_m_touch_b"},
        48025: {"twenty_two_b_x_fifteen_m_touch_b"},
        48103: {"goal_line_b_x_touchline_b", "halfway_x_five_m_touch_b"},
    }
    expected_hashes = {
        "miami-houston": "c0b62e496d75a110b62eb7ef35070e39310dd28d470c23146c0e34608b988a7c",
        "cuba-hindu": "53f496705cbc52b643a56b9b962b036a2daaf78ea3b58294f9b936213c539598",
    }
    audit_path = root / "output/pitch_detector/review-backups/finalization-20261004.json"
    if audit_path.exists():
        raise ValueError("Finalization already recorded; refusing to overwrite")
    audit = {"date": "2026-10-04", "authority": "explicit_user_instruction",
             "reason": "Unreviewed posts and four specified landmarks are not in frame",
             "sources": [], "removed_landmarks": [], "posts_marked_not_in_view": []}
    pending = []
    for source in config["sources"]:
        cfg, _ = read_config(root / source["config"])
        path = root / cfg["anchor_corpus"]
        old_hash = digest(path)
        if old_hash != expected_hashes[source["video_id"]]:
            raise ValueError(f"Unexpected corpus revision: {source['video_id']}")
        corpus = _read_json(path, "corpus")
        for anchor in corpus["anchors"]:
            sample = f"{source['video_id']}:{anchor['frame_index']}"
            names = removals.get(anchor["frame_index"], set()) if source["video_id"] == "cuba-hindu" else set()
            removed = [p for p in anchor["intersections"] if p["name"] in names]
            if {p["name"] for p in removed} != names or any(
                p["training_labels"]["player_obstructed"] is not None for p in removed
            ):
                raise ValueError(f"Removal targets differ from reviewed unknowns: {sample}")
            audit["removed_landmarks"].extend({"sample_id": sample, "point": p} for p in removed)
            anchor["intersections"] = [p for p in anchor["intersections"] if p["name"] not in names]
            for name, goal in anchor["goal_post_review"].items():
                if goal["status"] != "unreviewed":
                    continue
                if goal.get("pixel") is not None or any(p["name"] == name for p in anchor["intersections"]):
                    raise ValueError(f"Unreviewed goal has a conflicting click: {sample}:{name}")
                goal["status"] = "not_in_view"
                audit["posts_marked_not_in_view"].append({"sample_id": sample, "name": name})
            if not anchor["image_alignment_reviewed"] or any(
                p["training_labels"]["player_obstructed"] is None for p in anchor["intersections"]
            ):
                raise ValueError(f"Review still incomplete: {sample}")
            anchor["review_status"] = "complete"
            anchor["stored_homography_refit_after_review"] = False
        refresh_summary(corpus)
        validate_corpus(corpus)
        backup = root / "output/pitch_detector/review-backups" / f"{old_hash}.json"
        audit["sources"].append({"video_id": source["video_id"], "path": str(path.relative_to(root)),
                                 "before_sha256": old_hash, "backup": str(backup.relative_to(root))})
        pending.append((path, corpus, backup))
    if len(audit["removed_landmarks"]) != 4 or len(audit["posts_marked_not_in_view"]) != 114:
        raise ValueError("Correction totals differ from the user-reviewed scope")
    # All input checks precede writes. Preserve both originals before updating either.
    for path, _, backup in pending:
        if backup.exists():
            if digest(backup) != digest(path):
                raise ValueError("Existing backup hash mismatch")
        else:
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(path.read_bytes())
    audit["status"] = "validated_backed_up"
    _write_json_atomic(audit_path, audit)
    for (path, corpus, _), record in zip(pending, audit["sources"]):
        if digest(path) != record["before_sha256"]:
            raise ValueError("Corpus changed during finalization")
        _write_json_atomic(path, corpus)
        record["after_sha256"] = digest(path)
    audit["status"] = "completed"
    _write_json_atomic(audit_path, audit)
    print(json.dumps({"status": "completed", "removed_landmarks": 4,
                      "posts_marked_not_in_view": 114, "audit": str(audit_path)}))


if __name__ == "__main__":
    main()
