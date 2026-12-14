"""Compare a downloaded GPU test result with the local reference run. Local only; reads JSON files.

  PYTHONPATH=src python scripts/compare_gpu_run.py <extracted result folder> output/pipeline/p0-miami-544-574-run1 --output-dir <new>

Either side may be a result folder (run/run-manifest.json) or a pipeline run folder (run-manifest.json). Differences are MEASURED, not
judged: another device and library build are expected to move boxes a little, and everything downstream with them. The reference is not
ground truth, so a difference says nothing about which side is better. Times are one run each on different machines.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from videoanalyst.clip_camera import compare_to_reference
from videoanalyst.tracking_proxy import _iou

MATCH_IOU = 0.5
STAGES = ("ingest", "tracking", "contact_cut", "camera", "positions", "teams", "preview")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_folder(path):
    path = Path(path)
    for candidate in (path / "run", path):
        if (candidate / "run-manifest.json").is_file():
            return candidate
    raise SystemExit(f"no run-manifest.json in {path} or {path / 'run'}")


def stats(values):
    if not len(values):
        return {"n": 0, "median": None, "p95": None, "max": None}
    values = np.asarray(values, float)
    return {"n": int(len(values)), "median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
            "max": float(values.max())}


def match_boxes(reference, other, min_iou=MATCH_IOU):
    """One-to-one matching inside one frame, best overlap first. Boxes are [x1, y1, x2, y2]. Returns [(i, j, iou)]."""
    pairs = sorted(((_iou(a, b), i, j) for i, a in enumerate(reference) for j, b in enumerate(other)), reverse=True)
    used_a, used_b, out = set(), set(), []
    for overlap, i, j in pairs:
        if overlap < min_iou:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append((i, j, overlap))
    return out


def match_rows(reference, other, frame_key, box_of):
    """Rows grouped by frame and matched by box overlap. Returns (matched [(ref row, other row, iou)], only_reference, only_other)."""
    def grouped(rows):
        out = {}
        for r in rows:
            out.setdefault(r[frame_key], []).append(r)
        return out

    a, b = grouped(reference), grouped(other)
    matched, only_a, only_b = [], [], []
    for frame in sorted(set(a) | set(b)):
        left, right = a.get(frame, []), b.get(frame, [])
        pairs = match_boxes([box_of(r) for r in left], [box_of(r) for r in right])
        matched += [(left[i], right[j], v) for i, j, v in pairs]
        only_a += [r for i, r in enumerate(left) if i not in {p[0] for p in pairs}]
        only_b += [r for j, r in enumerate(right) if j not in {p[1] for p in pairs}]
    return matched, only_a, only_b


def box_report(reference, other, frame_key, box_of, conf_of, class_of):
    matched, only_a, only_b = match_rows(reference, other, frame_key, box_of)
    return {"reference_boxes": len(reference), "other_boxes": len(other), "matched_at_iou_0.5": len(matched),
            "only_reference": len(only_a), "only_other": len(only_b),
            "matched_iou": {**stats([v for *_, v in matched]),
                            "min": min((v for *_, v in matched), default=None)},
            "matched_confidence_abs_difference": stats([abs(conf_of(a) - conf_of(b)) for a, b, _ in matched]),
            "matched_class_differences": sum(class_of(a) != class_of(b) for a, b, _ in matched),
            "only_reference_confidence": stats([conf_of(r) for r in only_a]),
            "only_other_confidence": stats([conf_of(r) for r in only_b])}, matched


def track_report(reference, other):
    report, matched = box_report(reference, other, "frame_index", lambda r: r["bbox_xyxy"], lambda r: r["confidence"],
                                 lambda r: r["class_id"])
    partners = {}
    for a, b, _ in matched:
        partners.setdefault(a["track_id"], Counter())[b["track_id"]] += 1
    agree = sum(c.most_common(1)[0][1] for c in partners.values())
    report.update(reference_tracks=len({r["track_id"] for r in reference}), other_tracks=len({r["track_id"] for r in other}),
                  matched_boxes_following_the_main_partner_track=agree,
                  track_continuity_note="for each reference track, the other run's track id most of its matched boxes carry; ids are "
                                        "numbers in order of appearance, so only this correspondence is compared, not the numbers")
    return report, matched


def detection_cache_report(reference, other):
    def rows(cache):
        return [{"f": f["f"], "box": b[:4], "conf": b[4], "cls": b[5]} for f in cache["frames"] for b in f["b"]]

    report, _ = box_report(rows(reference), rows(other), "f", lambda r: r["box"], lambda r: r["conf"], lambda r: r["cls"])
    report.update(reference_frames=len(reference["frames"]), other_frames=len(other["frames"]))
    return report


def camera_report(reference, other, size=(1920, 1080)):
    a, b = reference["frames"], other["frames"]
    shared = sorted(set(a) & set(b), key=int)
    transitions = Counter(f"{a[f]['status']} -> {b[f]['status']}" for f in shared if a[f]["status"] != b[f]["status"])
    elements, pixel_median, pixel_max, metre_median, metre_max = [], [], [], [], []
    identical = compared = 0
    for f in shared:
        left, right = a[f].get("pitch_to_pixel"), b[f].get("pitch_to_pixel")
        if left is None or right is None:
            continue
        compared += 1
        identical += left == right
        elements.append(float(np.abs(np.asarray(left) - np.asarray(right)).max()))
        error = compare_to_reference(right, left, size)
        if error["pixels"]["count"]:
            pixel_median.append(error["pixels"]["median"])
            pixel_max.append(error["pixels"]["max"])
        if error["metres"]["count"]:
            metre_median.append(error["metres"]["median"])
            metre_max.append(error["metres"]["max"])
    return {"reference_frames": len(a), "other_frames": len(b), "shared_frames": len(shared),
            "status_counts_reference": dict(Counter(v["status"] for v in a.values())),
            "status_counts_other": dict(Counter(v["status"] for v in b.values())),
            "status_differences": sum(transitions.values()), "status_transitions": dict(transitions),
            "anchor_frames_equal": reference.get("anchor_frames") == other.get("anchor_frames"),
            "matrices_compared": compared, "matrices_identical": identical,
            "max_abs_element_difference_per_frame": stats(elements),
            "element_note": "elements of matrices normalised to [2][2] = 1 mix units; read the pixel and metre lines",
            "pitch_grid_pixel_difference_per_frame_median": stats(pixel_median),
            "pitch_grid_pixel_difference_per_frame_max": stats(pixel_max),
            "ground_metre_difference_per_frame_median": stats(metre_median),
            "ground_metre_difference_per_frame_max": stats(metre_max)}


def position_report(matched):
    """`matched`: box-matched rows of the two positions files."""
    both, one_a, one_b, distances, state_changes = 0, 0, 0, [], 0
    for a, b, _ in matched:
        left, right = a.get("position_status") == "projected", b.get("position_status") == "projected"
        if left and right:
            both += 1
            distances.append(float(np.hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"])))
            state_changes += a.get("pitch_state") != b.get("pitch_state")
        else:
            one_a += left
            one_b += right
    return {"matched_boxes": len(matched), "both_projected": both, "projected_only_reference": one_a,
            "projected_only_other": one_b, "distance_metres": stats(distances),
            "share_within_0.5_m": float(np.mean(np.asarray(distances) <= 0.5)) if distances else None,
            "pitch_state_differences": state_changes,
            "note": "includes the effect of both box and camera differences"}


def team_counts(rows):
    players = [r for r in rows if r.get("role_hint") == "pitch_participant"]
    return {"observations": len(rows), "role_hint": dict(Counter(str(r.get("role_hint")) for r in rows)),
            "player_observations_by_team": dict(Counter(str(r.get("team")) for r in players))}


def team_report(reference, other, matched):
    """Team 0/1 are anonymous clusters and may swap between runs, so the labelling that agrees more is used and reported."""
    pairs = [(a.get("team"), b.get("team")) for a, b, _ in matched]
    same = sum(x == y for x, y in pairs)
    flip = {0: 1, 1: 0}
    swapped = sum(x == flip.get(y, y) for x, y in pairs)
    use_swap = swapped > same
    mapped = [(x, flip.get(y, y) if use_swap else y) for x, y in pairs]
    return {"reference": team_counts(reference), "other": team_counts(other), "other_team_numbers_swapped": use_swap,
            "matched_boxes": len(pairs), "same_team_value": max(same, swapped),
            "team_value_changes": {f"{x} -> {y}": n for (x, y), n in Counter((x, y) for x, y in mapped if x != y).items()},
            "role_hint_differences": sum(a.get("role_hint") != b.get("role_hint") for a, b, _ in matched)}


def stage_report(reference, other):
    out = {}
    for name in STAGES:
        a, b = reference["stages"].get(name, {}), other["stages"].get(name, {})
        x, y = a.get("seconds"), b.get("seconds")
        ran = a.get("status") == b.get("status") == "completed"
        out[name] = {"reference_status": a.get("status"), "other_status": b.get("status"), "reference_seconds": x,
                     "other_seconds": y, "speedup_reference_over_other": x / y if ran and x and y else None,
                     "other_seconds_by_part": (b.get("counts") or {}).get("seconds_by_part"),
                     "reference_seconds_by_part": (a.get("counts") or {}).get("seconds_by_part"),
                     "other_memory": b.get("memory"), "reference_memory": a.get("memory")}
    both = [v for v in out.values() if v["speedup_reference_over_other"] is not None]
    totals = [sum(v[k] for v in both) for k in ("reference_seconds", "other_seconds")]
    out["total_of_stages_completed_in_both"] = {"reference_seconds": totals[0], "other_seconds": totals[1],
                                                "speedup_reference_over_other": totals[0] / totals[1] if totals[1] else None}
    return out


def input_report(reference, other):
    a, b = reference["identity"], other["identity"]
    same = {key: a.get(key) == b.get(key) for key in ("segments_sha256", "anchor_corpus_sha256", "reference_annotation_sha256")}
    same["weights_sha256"] = a["weights"]["sha256"] == b["weights"]["sha256"]
    source = (other["config"].get("video_segment") or {}).get("source_video_sha256", b["video"]["sha256"])
    same["source_video_sha256"] = source == a["video"]["sha256"]
    same["imgsz_and_sample_fps"] = all(reference["config"].get(k) == other["config"].get(k) for k in ("imgsz", "sample_fps"))
    code_a, code_b = reference.get("stage_code_sha256", {}), other.get("stage_code_sha256", {})
    versions = lambda m: (m.get("environment") or {}).get("versions")
    return {"same": same, "stage_code_files_that_differ": sorted(k for k in set(code_a) | set(code_b) if code_a.get(k) != code_b.get(k)),
            "reference_device": reference.get("device") or "not recorded (made before the device option: cpu)",
            "other_device": other.get("device"), "reference_versions": versions(reference), "other_versions": versions(other),
            "reference_platform": (reference.get("environment") or {}).get("platform"),
            "other_platform": (other.get("environment") or {}).get("platform")}


def compare(reference_dir, other_dir):
    ref_root, other_root = run_folder(reference_dir), run_folder(other_dir)
    reference, other = read_json(ref_root / "run-manifest.json"), read_json(other_root / "run-manifest.json")
    ran = {c["id"]: c for c in other["chunks"] if c["stages"]}
    report = {"reference_run": str(ref_root), "other_run": str(other_root), "inputs": input_report(reference, other), "chunks": {}}
    for chunk in reference["chunks"]:
        if not chunk["stages"]:
            continue
        cid = chunk["id"]
        if cid not in ran:
            report["chunks"][cid] = {"missing": "the other run has no such chunk"}
            continue
        entry = {"stages": stage_report(chunk, ran[cid])}

        def pair(relative):
            paths = [root / "chunks" / cid / relative for root in (ref_root, other_root)]
            if not all(p.is_file() for p in paths):
                return None
            return [read_json(p) for p in paths]

        if files := pair("01_ingest/manifest.json"):
            samples = [[f["source_frame_index"] for f in m["frames"]] for m in files]
            entry["ingest"] = {"reference_samples": len(samples[0]), "other_samples": len(samples[1]),
                               "same_frame_numbers": samples[0] == samples[1]}
        if files := pair("02_tracking/tracks.json"):
            entry["tracking"], _ = track_report(files[0]["tracks"], files[1]["tracks"])
        if files := pair("04_camera/detections-native.json"):
            entry["camera_detection_cache"] = detection_cache_report(*files)
        if files := pair("04_camera/chain.json"):
            entry["camera_chain"] = {side: {"links": len(c["links"]), "links_ok": sum(x["ok"] for x in c["links"])}
                                     for side, c in zip(("reference", "other"), files)}
        if files := pair("04_camera/cal/cameras.json"):
            entry["camera"] = camera_report(*files)
        if files := pair("05_positions/positions.json"):
            matched = match_rows(files[0]["tracks"], files[1]["tracks"], "frame_index", lambda r: r["bbox_xyxy"])[0]
            entry["positions"] = position_report(matched)
        if files := pair("06_teams/teams.json"):
            a, b = files[0]["tracks"], files[1]["tracks"]
            matched = match_rows(a, b, "frame_index", lambda r: r["bbox_xyxy"])[0]
            entry["teams"] = team_report(a, b, matched)
        report["chunks"][cid] = entry
    return report


def text_report(report):
    def show(value, digits=2):
        return "-" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)

    lines = ["# GPU test against the local reference run", "",
             "Measured differences between two runs of the same inputs. Neither is ground truth. One run each; times are not a benchmark.",
             f"Reference: `{report['reference_run']}`  ", f"Other: `{report['other_run']}`", "", "## Inputs",
             f"Same: {report['inputs']['same']}",
             f"Reference device: {report['inputs']['reference_device']}; other device: {json.dumps(report['inputs']['other_device'])}",
             f"Stage code files that differ: {', '.join(report['inputs']['stage_code_files_that_differ']) or 'none'}",
             f"Reference versions: {report['inputs']['reference_versions']}", f"Other versions: {report['inputs']['other_versions']}"]
    for cid, entry in report["chunks"].items():
        lines += ["", f"## Chunk {cid}"]
        if "missing" in entry:
            lines.append(entry["missing"])
            continue
        lines += ["", "| Stage | Reference s | Other s | Speedup | Status (reference / other) |", "|---|---|---|---|---|"]
        for name, s in entry["stages"].items():
            status = f"{s['reference_status']} / {s['other_status']}" if "reference_status" in s else ""
            lines.append(f"| {name} | {show(s['reference_seconds'], 1)} | {show(s['other_seconds'], 1)} | "
                         f"{show(s['speedup_reference_over_other'])} | {status} |")
        for key, value in entry.items():
            if key == "stages":
                continue
            lines += ["", f"### {key.replace('_', ' ')}"]
            for name, item in value.items():
                lines.append(f"- {name}: {json.dumps(item)}")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("result", type=Path, help="extracted Kaggle result folder")
    ap.add_argument("reference", type=Path, help="local reference run folder")
    ap.add_argument("--output-dir", type=Path, required=True, help="new folder for comparison.json and comparison.md")
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        raise SystemExit(f"{a.output_dir} exists; choose a new folder")
    report = compare(a.reference, a.result)
    text = text_report(report)
    a.output_dir.mkdir(parents=True)
    (a.output_dir / "comparison.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (a.output_dir / "comparison.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
