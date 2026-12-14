"""ROUGH off-pitch box filter that runs before team colour. It is NOT the position gate and produces no positions.

A box is removed when its bottom-centre is outside the touchlines + touch margin or the goal lines + goal margin (the 10 m in-goal depth is
ASSUMED, not measured), or lies on or above the estimated horizon. The pitch -> pixel estimate comes from a camera chain over the whole clip
window (step 1) propagated from the manual anchors, and deliberately also uses matrices the position gate REJECTED (`candidate`) and
one-direction extrapolation. Those are good enough only for this coarse test. A frame with no estimate keeps all its boxes and is counted.

CLI (repo root, PYTHONPATH=src):
  python -m videoanalyst.pitch_prefilter --video V --corpus ANCHORS --manifest frames/manifest.json --tracks tracks.json \
      --contact-tracks tracks-contact.json --output-dir <new folder>
The chain masks players with the boxes of the nearest SAMPLED tracker frame (--tracks), not a per-frame detection cache.

Anchor placement: on this kind of file a direct seek to frame N and "seek once, then read forward to N" give DIFFERENT pictures. The anchors
were clicked on direct-seek pictures; the tracker frames and the chain read forward from the ingest seek. Each anchor is therefore placed on the
read-forward frame whose picture matches the direct-seek picture of its label (--anchors-by-label turns this off, for comparison only).
"""
from __future__ import annotations

import argparse
import bisect
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .clip_camera import _anchor_rms_from_corpus, _anchors_from_corpus, estimate_chain, propagate

TOUCH_MARGIN_M = 2.0
GOAL_MARGIN_M = 10.0       # in-goal depth ASSUMED
PITCH_LENGTH_M = 100.0
PITCH_WIDTH_M = 70.0
MASK_MIN_CONF = 0.25       # same cut clip_camera applies to a detection cache
ANCHOR_MATCH_MAX_DIFF = 0.5  # mean grey difference (320x180) for "the same picture"; true matches measured 0.00, other frames >= 1
SAMPLE_MATCH_MAX_DIFF = 3.0  # read-forward picture vs the stored JPEG of a sampled frame (JPEG noise about 1)
ANCHOR_SEARCH_PAD = 150      # frames read past the window while looking for an anchor picture


def ground_orientation(anchors):
    """Which side of the horizon is ground, from the anchors' own clicked points (which were visible, so in front of the camera).
    sign(det(H) * w) of a visible ground point is the same for every frame of a camera that stays above the pitch, and does not change when
    H is multiplied by -1. This replaces a hard-coded reference pixel assumed to be on the ground. `anchors`: [(H, [(x, y), ...])]."""
    signs = Counter()
    for matrix, points in anchors:
        m = np.asarray(matrix, float)
        det = np.linalg.det(m)
        for x, y in points:
            signs[int(np.sign(det * (m @ [x, y, 1.0])[2]))] += 1
    if len(signs) != 1 or 0 in signs:
        raise ValueError(f"Anchor points disagree about the ground side of the horizon: {dict(signs)}")
    return next(iter(signs))


def pixel_to_ground(matrix, pixel, orientation):
    """Pitch (x, y) in metres under an image point, or None if the point is on or above the horizon."""
    m = np.asarray(matrix, float)
    q = np.linalg.solve(m, [pixel[0], pixel[1], 1.0])
    if abs(q[2]) < 1e-12 or np.sign(np.linalg.det(m) * q[2]) != orientation:     # sign(q[2]) == sign(w)
        return None
    return q[:2] / q[2]


def metres_outside(point, touch_margin=TOUCH_MARGIN_M, goal_margin=GOAL_MARGIN_M):
    """How far beyond the allowed rectangle a ground point is (0 = inside); None (above the horizon) is infinitely far."""
    if point is None:
        return float("inf")
    x, y = point
    dx = max(-goal_margin - x, x - (PITCH_LENGTH_M + goal_margin), 0.0)
    dy = max(-touch_margin - y, y - (PITCH_WIDTH_M + touch_margin), 0.0)
    return float(np.hypot(dx, dy))


def box_on_pitch(matrix, bbox, orientation, touch_margin=TOUCH_MARGIN_M, goal_margin=GOAL_MARGIN_M):
    foot = ((bbox[0] + bbox[2]) / 2, bbox[3])
    return metres_outside(pixel_to_ground(matrix, foot, orientation), touch_margin, goal_margin) == 0.0


def filter_estimates(propagated, anchor_frames, fps):
    """clip_camera.propagate output -> {frame: {status, source, pitch_to_pixel, seconds_from_anchor, disagreement}} for filter use only."""
    out = {}
    for frame, r in propagated.items():
        source = "pitch_to_pixel" if r.get("pitch_to_pixel") is not None else "candidate" if r.get("candidate") is not None else None
        out[frame] = {"status": r["status"], "source": source, "pitch_to_pixel": r.get(source) if source else None,
                      "seconds_from_anchor": round(min(abs(frame - a) for a in anchor_frames) / fps, 2) if anchor_frames else None,
                      "disagreement": r.get("disagreement")}
    return out


def split_rows(rows, source_frames, estimates, orientation, touch_margin=TOUCH_MARGIN_M, goal_margin=GOAL_MARGIN_M):
    """rows carry `frame_index` (sample index); source_frames[sample index] = native frame. Returns (kept, removed, rows without estimate)."""
    kept, removed, unknown = [], [], 0
    for r in rows:
        e = estimates.get(source_frames[r["frame_index"]])
        if e is None or e["pitch_to_pixel"] is None:
            unknown += 1
            kept.append(r)
        elif box_on_pitch(e["pitch_to_pixel"], r["bbox_xyxy"], orientation, touch_margin, goal_margin):
            kept.append(r)
        else:
            removed.append(r)
    return kept, removed, unknown


def nearest_sample_boxes(rows, source_frames, first, last, min_conf=MASK_MIN_CONF):
    """{native frame: boxes of the nearest sampled frame}, used only to mask players out of the camera chain."""
    boxes = {}
    for r in rows:
        if r.get("confidence", 1.0) >= min_conf:
            boxes.setdefault(source_frames[r["frame_index"]], []).append(r["bbox_xyxy"])
    samples = sorted(source_frames)
    out = {}
    for f in range(first, last + 1):
        k = bisect.bisect_left(samples, f)
        near = min(samples[max(0, k - 1):k + 1], key=lambda s: abs(s - f))
        out[f] = boxes.get(near, [])
    return out


def window_anchors(corpus, start_seconds, duration_seconds):
    return [a for a in corpus["anchors"] if start_seconds - 1e-6 <= a["frame_time_seconds"] <= start_seconds + duration_seconds + 1e-6]


def _small(image):
    import cv2
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def best_match(differences, label, max_diff=ANCHOR_MATCH_MAX_DIFF):
    """{read-forward frame: difference} -> the matching frame (ties: nearest to the label). Raises if no picture matches."""
    low = min(differences.values())
    if low > max_diff:
        raise RuntimeError(f"Anchor {label}: no read-forward frame shows its picture (best difference {low:.2f})")
    return min((f for f, d in differences.items() if d <= low + 1e-6), key=lambda f: abs(f - label))


def locate_anchors(video, seek_frame, last_frame, labels, samples):
    """One read-forward pass from the ingest seek. Returns ({anchor label: read-forward frame}, worst difference between a sampled frame's
    stored image and the read-forward picture of the same number). `samples`: {source frame: image path}."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    references = {}
    for label in labels:
        cap.set(cv2.CAP_PROP_POS_FRAMES, label)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read anchor frame {label}")
        references[label] = _small(image)
    differences = {label: {} for label in labels}
    worst = 0.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, seek_frame)
    for n in range(seek_frame, last_frame + ANCHOR_SEARCH_PAD + 1):
        ok, image = cap.read()
        if not ok:
            break
        small = _small(image)
        for label, ref in references.items():
            differences[label][n] = float(np.abs(small - ref).mean())
        if n in samples:
            stored = cv2.imread(str(samples[n]))
            worst = max(worst, float(np.abs(_small(stored) - small).mean()))
    cap.release()
    if worst > SAMPLE_MATCH_MAX_DIFF:
        raise RuntimeError(f"Read-forward frames do not match the sampled frame images (difference {worst:.2f})")
    return {label: best_match(differences[label], label) for label in labels}, worst


def run(video, corpus_path, manifest_path, tracks_path, contact_path, output_dir, touch_margin=TOUCH_MARGIN_M,
        goal_margin=GOAL_MARGIN_M, chain_path=None, anchors_by_label=False):
    out = Path(output_dir)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out} already holds a result; choose a new folder")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    source_frames = [int(f["source_frame_index"]) for f in manifest["frames"]]
    fps = float(manifest["metadata"]["fps"])
    in_window = window_anchors(corpus, manifest["start_seconds"], manifest["duration_seconds"])
    labels = sorted(int(a["frame_index"]) for a in in_window)
    contact = json.loads(Path(contact_path).read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    estimates, orientation, chain_info, placed, anchor_ids, sample_diff = {}, None, None, {}, [], None
    if labels:
        seek = int(round(manifest["start_seconds"] * fps))     # the seek ingest.sample_frames makes
        if anchors_by_label:
            placed = {f: f for f in labels}
        else:
            samples = {int(f["source_frame_index"]): f["path"] for f in manifest["frames"]}
            placed, sample_diff = locate_anchors(video, seek, max(source_frames[-1], labels[-1]), labels, samples)
        anchor_ids = sorted(placed.values())
        if len(set(anchor_ids)) != len(anchor_ids):
            raise RuntimeError(f"Two anchors landed on one frame: {placed}")
        first, last = min(seek, anchor_ids[0]), max(source_frames[-1], anchor_ids[-1])
        if chain_path:
            chain = json.loads(Path(chain_path).read_text(encoding="utf-8"))
        else:
            tracks = json.loads(Path(tracks_path).read_text(encoding="utf-8"))["tracks"]
            chain = estimate_chain(video, first, last, 1, nearest_sample_boxes(tracks, source_frames, first, last))
            (out / "chain.json").write_text(json.dumps(chain), encoding="utf-8")
        if chain["step"] != 1 or chain["frames"][0] > first or chain["frames"][-1] < last:
            raise RuntimeError(f"Chain does not cover frames {first}-{last} at step 1")
        matrices = _anchors_from_corpus(corpus_path, labels[0], labels[-1])
        rms = _anchor_rms_from_corpus(corpus_path, labels[0], labels[-1])
        # orientation comes from every anchor in the corpus: same camera position, same pitch coordinates
        orientation = ground_orientation([(_anchors_from_corpus(corpus_path, a["frame_index"], a["frame_index"])[int(a["frame_index"])],
                                           [(i["pitch"]["x"], i["pitch"]["y"]) for i in a["intersections"]]) for a in corpus["anchors"]])
        propagated = propagate(chain, {placed[f]: m for f, m in matrices.items()}, tuple(chain["image_size"]),
                               anchor_rms={placed[f]: v for f, v in rms.items()})
        estimates = filter_estimates(propagated, anchor_ids, fps)
        chain_info = {"first_frame": chain["frames"][0], "last_frame": chain["frames"][-1], "links": len(chain["links"]),
                      "links_ok": sum(link["ok"] for link in chain["links"])}
    kept, removed, unknown = split_rows(contact["tracks"], source_frames, estimates, orientation, touch_margin, goal_margin)
    sampled = [estimates.get(f) for f in source_frames]
    summary = {
        "note": "ROUGH off-pitch filter before team colour. Includes gate-rejected and extrapolated camera estimates. Not positions.",
        "touch_margin_m": touch_margin, "goal_margin_m_in_goal_assumed": goal_margin, "ground_orientation": orientation,
        "player_mask": f"boxes of the nearest sampled tracker frame, confidence >= {MASK_MIN_CONF}",
        "anchor_frames": anchor_ids, "anchor_label_to_read_forward_frame": {str(k): v for k, v in placed.items()},
        "anchors_placed_by": "label" if anchors_by_label else "picture match", "worst_sample_image_difference": sample_diff, "chain": chain_info, "sampled_frames": len(source_frames),
        "sampled_frame_status": dict(Counter("unavailable" if e is None else e["status"] for e in sampled)),
        "sampled_frames_without_estimate": sum(e is None or e["pitch_to_pixel"] is None for e in sampled),
        "boxes": len(contact["tracks"]), "boxes_in_frames_without_estimate": unknown, "boxes_removed": len(removed),
        "non_contact_removed": sum(r.get("segment_id") is not None for r in removed),
        "contact_group_removed": sum(r.get("segment_id") is None for r in removed),
    }
    (out / "estimates.json").write_text(json.dumps({"anchor_frames": anchor_ids, "ground_orientation": orientation,
                                                    "frames": {str(k): v for k, v in estimates.items()}}), encoding="utf-8")
    (out / "removed.json").write_text(json.dumps([{"frame_index": r["frame_index"], "track_id": r["track_id"]} for r in removed]), encoding="utf-8")
    (out / "tracks-contact-filtered.json").write_text(json.dumps({**contact, "tracks": kept, "pitch_prefilter": summary}), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True, help="tracker output, used to mask players in the camera chain")
    p.add_argument("--contact-tracks", type=Path, required=True, help="contact-cut tracks to filter")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--touch-margin", type=float, default=TOUCH_MARGIN_M)
    p.add_argument("--goal-margin", type=float, default=GOAL_MARGIN_M, help="beyond the goal lines; in-goal depth is assumed")
    p.add_argument("--chain", type=Path, help="reuse a step-1 chain that covers the whole window")
    p.add_argument("--anchors-by-label", action="store_true", help="comparison only: put anchors at their label numbers")
    a = p.parse_args()
    print(json.dumps(run(a.video, a.corpus, a.manifest, a.tracks, a.contact_tracks, a.output_dir, a.touch_margin, a.goal_margin, a.chain,
                         a.anchors_by_label)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
