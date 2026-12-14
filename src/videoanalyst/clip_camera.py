"""Per-frame camera (pitch -> pixel homography) for a clip, chained from anchor frames.

The broadcast camera sits at a fixed position and only pans/zooms, so any two frames of the static background are related by one image
homography. We estimate that homography between consecutive sampled frames (SIFT, player boxes masked out), chain it forward from the
anchor before a frame and backward from the anchor after it, and blend the two. The forward/backward disagreement is the quality signal.
No frame silently inherits a neighbour's calibration: a broken link leaves frames `unavailable`.

Anchor labels are frame numbers from a direct seek, while the chain numbers frames by reading forward; on some files these show different
pictures. `calibrate` therefore places every anchor on the chain frame whose picture matches its saved clean image (see frame_identity).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .video_source import open_video

PITCH_X = (-5.0, 105.0)
PITCH_Y = (0.0, 70.0)
GRID_STEP_M = 5.0
IMAGE_MARGIN = 0.10          # projected grid points may fall this fraction outside the image and still count
MIN_BLEND_POINTS = 12
# Forward/backward disagreement gate in metres at ground points. Set just above the largest value seen on validated targets (0.94 m median, 1.88 m p95;
# actual errors there were <= 0.48 m median, 1.10 m p95, 2.05 m max). Chosen after seeing the Miami clip, so it is an envelope, not an independent threshold.
DISAGREE_MEDIAN_M = 1.0
DISAGREE_P95_M = 2.0
NOISE_K = 2.0   # gate for a gap = max(fixed gate, NOISE_K * sqrt(rms_a^2 + rms_b^2)) when both anchors record a fit error (metres); two noisy anchors cannot agree better than that
MIN_INLIERS = 40
MIN_INLIER_RATIO = 0.30


def pitch_grid():
    xs = np.arange(PITCH_X[0], PITCH_X[1] + 1e-6, GRID_STEP_M)
    ys = np.arange(PITCH_Y[0], PITCH_Y[1] + 1e-6, GRID_STEP_M)
    return np.array([[x, y] for x in xs for y in ys], float)


def project(matrix, points):
    pts = np.asarray(points, float).reshape(-1, 2)
    homo = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ np.asarray(matrix, float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        out = homo[:, :2] / homo[:, 2:3]
    out[np.abs(homo[:, 2]) < 1e-12] = np.nan
    return out


def _in_image(points, size, margin=IMAGE_MARGIN):
    w, h = size
    ok = np.isfinite(points).all(axis=1)
    return ok & (points[:, 0] >= -margin * w) & (points[:, 0] <= (1 + margin) * w) & (points[:, 1] >= -margin * h) & (points[:, 1] <= (1 + margin) * h)


def normalise(matrix):
    m = np.asarray(matrix, float)
    return m / m[2, 2] if abs(m[2, 2]) > 1e-12 else m


# ---------------------------------------------------------------- frame-to-frame chain
def estimate_chain(video, first_frame, last_frame, step, boxes_by_frame=None, scale=0.5, box_margin=0.15, video_first_frame=0):
    """Returns {"first_frame","step","frames":[...],"links":[{"H": 3x3 list | None, "inliers", "matches", "ok"}]} with H mapping frame i -> frame i+1 (native pixels)."""
    import cv2
    cap = open_video(cv2, video, video_first_frame)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    sift = cv2.SIFT_create(nfeatures=3000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    S = np.diag([scale, scale, 1.0])
    frames, feats, links = [], [], []
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    n = first_frame
    while n <= last_frame:
        ok, image = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for b in (boxes_by_frame or {}).get(n, []):
            w, h = b[2] - b[0], b[3] - b[1]
            x1, y1 = int((b[0] - box_margin * w) * scale), int((b[1] - box_margin * h) * scale)
            x2, y2 = int((b[2] + box_margin * w) * scale), int((b[3] + box_margin * h) * scale)
            mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 0
        kp, desc = sift.detectAndCompute(gray, mask)
        frames.append(n)
        feats.append(([k.pt for k in kp], desc))
        if len(frames) > 1:
            (p0, d0), (p1, d1) = feats[-2], feats[-1]
            link = {"H": None, "inliers": 0, "matches": 0, "ok": False}
            if d0 is not None and d1 is not None and len(p0) >= 8 and len(p1) >= 8:
                good = [m for m, nn in (pair for pair in matcher.knnMatch(d0, d1, k=2) if len(pair) == 2) if m.distance < 0.75 * nn.distance]
                link["matches"] = len(good)
                if len(good) >= 8:
                    a = np.float32([p0[m.queryIdx] for m in good]); b = np.float32([p1[m.trainIdx] for m in good])
                    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.5)
                    if H is not None:
                        count = int(inl.sum())
                        link["inliers"] = count
                        if count >= MIN_INLIERS and count / len(good) >= MIN_INLIER_RATIO:
                            link["H"] = normalise(np.linalg.inv(S) @ H @ S).tolist()
                            link["ok"] = True
            links.append(link)
        n += step
        for _ in range(step - 1):
            cap.grab()
    cap.release()
    return {"first_frame": first_frame, "seek_frame": first_frame, "step": step, "image_size": size, "frames": frames, "links": links}


# ---------------------------------------------------------------- propagation
def _forward(chain, start_index, matrix, stop_index):
    """{index: pitch->pixel} for indexes start_index+1 .. stop_index chained forward; stops at the first broken link."""
    out, m = {}, np.asarray(matrix, float)
    for i in range(start_index, stop_index):
        link = chain["links"][i]
        if not link["ok"]:
            break
        m = np.asarray(link["H"], float) @ m
        out[i + 1] = normalise(m)
    return out


def _backward(chain, start_index, matrix, stop_index):
    """{index: pitch->pixel} for indexes start_index-1 down to stop_index chained backward."""
    out, m = {}, np.asarray(matrix, float)
    for i in range(start_index - 1, stop_index - 1, -1):
        link = chain["links"][i]
        if not link["ok"]:
            break
        m = np.linalg.inv(np.asarray(link["H"], float)) @ m
        out[i] = normalise(m)
    return out


def _blend(pf, pb, weight_b, size):
    """Blend two pitch->pixel matrices by projecting a pitch grid through both and refitting. Returns (matrix, disagreement dict)."""
    grid = pitch_grid()
    a, b = project(pf, grid), project(pb, grid)
    ok = _in_image(a, size) & _in_image(b, size)
    if ok.sum() < MIN_BLEND_POINTS:
        return None, {"points": int(ok.sum()), "median_px": None, "p95_px": None}
    import cv2
    target = (1 - weight_b) * a[ok] + weight_b * b[ok]
    H, _ = cv2.findHomography(grid[ok].astype(np.float32), target.astype(np.float32), 0)
    d = np.linalg.norm(a[ok] - b[ok], axis=1)
    metres = compare_to_reference(pf, pb, size)["metres"]    # forward vs backward at ground points where players stand
    return (normalise(H) if H is not None else None), {"points": int(ok.sum()), "median_px": float(np.median(d)), "p95_px": float(np.percentile(d, 95)),
                                                         "median_m": metres["median"], "p95_m": metres["p95"], "max_m": metres["max"]}


def propagate(chain, anchors, image_size=(1920, 1080), median_gate=DISAGREE_MEDIAN_M, p95_gate=DISAGREE_P95_M, anchor_rms=None):
    """anchors: {native_frame: pitch->pixel 3x3}. Returns {native_frame: {status, pitch_to_pixel, disagreement}} for every chain frame."""
    frames, first, step = chain["frames"], chain["first_frame"], chain["step"]
    index_of = {f: i for i, f in enumerate(frames)}
    anchor_idx = sorted(index_of[f] for f in anchors if f in index_of)
    out = {}
    fwd, bwd = {}, {}
    for k, ai in enumerate(anchor_idx):
        m = np.asarray(anchors[frames[ai]], float)
        nxt = anchor_idx[k + 1] if k + 1 < len(anchor_idx) else len(frames) - 1
        prv = anchor_idx[k - 1] if k > 0 else 0
        fwd[ai] = _forward(chain, ai, m, nxt)
        bwd[ai] = _backward(chain, ai, m, prv)
    for i, f in enumerate(frames):
        if i in anchor_idx:
            out[f] = {"status": "anchor", "pitch_to_pixel": normalise(anchors[f]).tolist(), "disagreement": None}
            continue
        before = [a for a in anchor_idx if a < i]
        after = [a for a in anchor_idx if a > i]
        a = before[-1] if before else None
        b = after[0] if after else None
        pf = fwd[a].get(i) if a is not None else None
        pb = bwd[b].get(i) if b is not None else None
        if pf is not None and pb is not None:
            w = (i - a) / (b - a)
            m, d = _blend(pf, pb, w, image_size)
            if m is None:
                out[f] = {"status": "unavailable", "reason": "too_few_common_points", "pitch_to_pixel": None, "disagreement": d}
            elif d["median_m"] is None:
                out[f] = {"status": "rejected_disagreement", "pitch_to_pixel": None, "disagreement": d, "candidate": m.tolist()}
            elif d["median_m"] <= median_gate and d["p95_m"] <= p95_gate:
                out[f] = {"status": "propagated", "pitch_to_pixel": m.tolist(), "disagreement": d}
            else:
                ra, rb = (anchor_rms or {}).get(frames[a]), (anchor_rms or {}).get(frames[b])
                wide = max(1.0, NOISE_K * (ra ** 2 + rb ** 2) ** 0.5 / median_gate) if ra is not None and rb is not None else 1.0
                if wide > 1.0 and d["median_m"] <= median_gate * wide and d["p95_m"] <= p95_gate * wide:
                    out[f] = {"status": "propagated_noisy_anchors", "pitch_to_pixel": m.tolist(), "disagreement": d, "gate_scale": wide}
                else:
                    out[f] = {"status": "rejected_disagreement", "pitch_to_pixel": None, "disagreement": d, "candidate": m.tolist()}
        elif pf is not None or pb is not None:
            out[f] = {"status": "extrapolated_one_direction", "pitch_to_pixel": (pf if pf is not None else pb).tolist(), "disagreement": None}
        else:
            out[f] = {"status": "unavailable", "reason": "broken_chain", "pitch_to_pixel": None, "disagreement": None}
    return out


# ---------------------------------------------------------------- validation
def _sample_image_points(size, rows=9, cols=16):
    w, h = size
    xs = np.linspace(0.04 * w, 0.96 * w, cols)
    ys = np.linspace(0.30 * h, 0.96 * h, rows)       # pitch ground is in the lower part of the image
    return np.array([[x, y] for y in ys for x in xs])


def compare_to_reference(predicted, reference, size=(1920, 1080), bounds=(-10.0, 110.0, -5.0, 75.0)):
    """Pixel error on pitch-grid points visible in the reference, and metres error on ground-plane image points inside `bounds`."""
    grid = pitch_grid()
    a, b = project(predicted, grid), project(reference, grid)
    ok = _in_image(a, size, 0.0) & _in_image(b, size, 0.0)
    px = np.linalg.norm(a[ok] - b[ok], axis=1) if ok.any() else np.array([])
    pts = _sample_image_points(size)
    inv_p, inv_r = np.linalg.inv(np.asarray(predicted, float)), np.linalg.inv(np.asarray(reference, float))
    pr, rr = project(inv_p, pts), project(inv_r, pts)
    inside = np.isfinite(rr).all(axis=1) & np.isfinite(pr).all(axis=1) & (rr[:, 0] >= bounds[0]) & (rr[:, 0] <= bounds[1]) & (rr[:, 1] >= bounds[2]) & (rr[:, 1] <= bounds[3])
    m = np.linalg.norm(pr[inside] - rr[inside], axis=1) if inside.any() else np.array([])
    stat = lambda v: {"count": int(len(v)), "median": float(np.median(v)) if len(v) else None, "p95": float(np.percentile(v, 95)) if len(v) else None, "max": float(v.max()) if len(v) else None}
    return {"pixels": stat(px), "metres": stat(m)}


def validate(chain, anchors, holdouts, image_size=(1920, 1080)):
    """Leave-one-out on interior anchors plus independent holdout references. Returns list of per-target dicts."""
    results = []
    frames = chain["frames"]
    interior = sorted(anchors)[1:-1]
    for target in interior:
        rest = {f: m for f, m in anchors.items() if f != target}
        r = propagate(chain, rest, image_size)[target]
        results.append(_entry(target, "left_out_anchor", r, anchors[target], image_size))
    full = propagate(chain, anchors, image_size)
    for target, ref in sorted(holdouts.items()):
        if target in full:
            results.append(_entry(target, "independent_reference", full[target], ref, image_size))
    return results


def _entry(frame, kind, result, reference, image_size):
    entry = {"frame": frame, "kind": kind, "status": result["status"], "disagreement": result.get("disagreement")}
    cand = result.get("pitch_to_pixel") or result.get("candidate")
    if cand is not None:
        entry["error_if_used"] = compare_to_reference(cand, reference, image_size)
    return entry


def place_on_chain(by_label, placed):
    """{label: value} + {str(label): {"frame": n}} -> {chain frame: value} for the labels that were placed."""
    return {placed[str(label)]["frame"]: value for label, value in by_label.items() if str(label) in placed}


# ---------------------------------------------------------------- CLI
def _load_boxes(cache_path, min_conf=0.25):
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    return {f["f"]: [b[:4] for b in f["b"] if b[4] >= min_conf] for f in cache["frames"]}


def _anchors_from_corpus(corpus_path, first, last):
    from .auto_calibration import _anchor_pitch_to_pixel
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    return {int(a["frame_index"]): np.asarray(_anchor_pitch_to_pixel(a)[0], float) for a in corpus["anchors"] if first <= int(a["frame_index"]) <= last}


def _anchor_rms_from_corpus(corpus_path, first, last):
    """Recorded fit error (metres) of each manual anchor in range; anchors without one are omitted (fixed gate applies)."""
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    return {int(a["frame_index"]): float(a["internal_fit_rms_metres"]) for a in corpus["anchors"]
            if first <= int(a["frame_index"]) <= last and a.get("internal_fit_rms_metres") is not None}


def _holdouts_from_annotation(path, first, last, exclude):
    ann = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(e["frame_index"]): np.asarray(e["homography"]["pitch_to_pixel"], float) for e in ann["calibrations"]
            if first <= int(e["frame_index"]) <= last and int(e["frame_index"]) not in exclude}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chain")
    c.add_argument("--video", type=Path, required=True); c.add_argument("--first-frame", type=int, required=True)
    c.add_argument("--last-frame", type=int, required=True); c.add_argument("--step", type=int, default=3)
    c.add_argument("--detections-cache", type=Path); c.add_argument("--output", type=Path, required=True)
    c.add_argument("--video-first-frame", type=int, default=0, help="full-video frame number of the first frame of a verified segment")
    v = sub.add_parser("calibrate")
    v.add_argument("--chain", type=Path, required=True); v.add_argument("--corpus", type=Path, required=True)
    v.add_argument("--annotation", type=Path); v.add_argument("--output-dir", type=Path, required=True)
    v.add_argument("--video", type=Path, help="the chain's video; needed to place anchors by picture")
    v.add_argument("--anchor-images", type=Path, help="folder with the clean anchor images and manifest.json (default: beside the corpus)")
    v.add_argument("--frames-manifest", type=Path, help="ingest manifest; check that the chain numbers frames like the ingest samples")
    v.add_argument("--video-first-frame", type=int, default=0, help="as for chain")
    v.add_argument("--anchors-by-label", action="store_true", help="comparison only: trust frame numbers instead of matching pictures")
    a = p.parse_args()
    if a.cmd == "chain":
        if a.output.exists():
            raise SystemExit("Output exists; choose a new path")
        boxes = _load_boxes(a.detections_cache) if a.detections_cache else None
        chain = estimate_chain(a.video, a.first_frame, a.last_frame, a.step, boxes, video_first_frame=a.video_first_frame)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(chain), encoding="utf-8")
        ok = sum(l["ok"] for l in chain["links"])
        print(json.dumps({"frames": len(chain["frames"]), "links": len(chain["links"]), "links_ok": ok}))
        return 0
    chain = json.loads(a.chain.read_text(encoding="utf-8"))
    first, last = chain["frames"][0], chain["frames"][-1]
    if a.output_dir.exists():
        raise SystemExit("Output dir exists; choose a new path")
    if a.anchors_by_label:
        anchors = _anchors_from_corpus(a.corpus, first, last)
        rms = _anchor_rms_from_corpus(a.corpus, first, last)
        holdouts = _holdouts_from_annotation(a.annotation, first, last, set(anchors)) if a.annotation else {}
        placement, labels = {"method": "label"}, {}
    else:
        if a.video is None:
            raise SystemExit("--video is required to place anchors by picture (or pass --anchors-by-label, for comparison only)")
        from .frame_identity import place_references
        everything = float("-inf"), float("inf")
        corpus_anchors = _anchors_from_corpus(a.corpus, *everything)
        refs = _holdouts_from_annotation(a.annotation, *everything, set(corpus_anchors)) if a.annotation else {}
        placement = place_references(a.video, chain, a.corpus, sorted(refs), a.anchor_images, a.frames_manifest,
                                     video_first_frame=a.video_first_frame)
        anchors = place_on_chain(corpus_anchors, placement["anchors"])
        rms = place_on_chain(_anchor_rms_from_corpus(a.corpus, *everything), placement["anchors"])
        holdouts = place_on_chain(refs, placement["holdouts"])
        if set(holdouts) & set(anchors):
            raise SystemExit(f"Holdout and anchor show the same picture: {sorted(set(holdouts) & set(anchors))}")
        labels = {r["frame"]: int(k) for group in ("anchors", "holdouts") for k, r in placement[group].items()}
    if not anchors:
        raise SystemExit("No anchor lies on this chain")
    a.output_dir.mkdir(parents=True)
    size = tuple(chain.get("image_size") or (1920, 1080))     # chains written before image_size existed are all 1920x1080
    result = propagate(chain, anchors, size, anchor_rms=rms)
    report = validate(chain, anchors, holdouts, size)
    for entry in report:
        entry["label_frame"] = labels.get(entry["frame"], entry["frame"])
    (a.output_dir / "cameras.json").write_text(json.dumps({"first_frame": first, "step": chain["step"], "anchor_frames": sorted(anchors),
        "chain_seek_frame": chain.get("seek_frame", first), "anchor_placement": placement,
        "gates": {"median_m": DISAGREE_MEDIAN_M, "p95_m": DISAGREE_P95_M, "noise_k": NOISE_K}, "frames": {str(k): v for k, v in result.items()}}), encoding="utf-8")
    (a.output_dir / "validation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    counts = {}
    for v_ in result.values():
        counts[v_["status"]] = counts.get(v_["status"], 0) + 1
    print(json.dumps({"statuses": counts, "anchors": sorted(anchors), "holdouts": sorted(holdouts),
                      "anchor_label_to_chain_frame": {k: v["frame"] for k, v in placement.get("anchors", {}).items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
