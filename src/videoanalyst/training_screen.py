"""Near-duplicate screen (rubric P4): every training image against every test frame, open and sealed. Offline, CPU only.

Per (training image, test frame) pair:
  phash      Hamming distance of a 64-bit DCT hash (both brought to 16:9, which undoes a square stretch; also mirrored)
  inliers    SIFT matches that fit one RANSAC homography (finds crops, rescales, rotations)
  agreement  after warping the training image onto the test frame, the share of textured blocks that still correlate
             (the same camera and ground also match by features; moved players and a moved camera lower this)
Two tiers of flag, both for a person to resolve:
  near_duplicate  phash <= phash_max, or inliers >= inliers_min and agreement >= agreement_min
  same_scene      inliers >= same_scene_inliers_min only: looks like the ground / camera view of a test video, at any
                  time. Calibration showed that the near-duplicate rule misses many neighbouring frames, and the time
                  rule (P3) cannot cover public images.

calibrate: known positives from frames next to OPEN test frames, known negatives far from every test frame.
screen:    flag training images in a dataset zip, which is read in place.

Sealed rule: sealed pictures are read for comparison only. No output, log or error names a test frame, test split or
which frame a training image matched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from videoanalyst.detection_testset import _read as _read_json, _write as _write_json, sha256_file

CONFIG_SCHEMA = "detector-near-duplicate-config-v1"
REPORT_SCHEMA = "detector-near-duplicate-report-v1"
WIDTH, HEIGHT = 960, 540
MAX_FEATURES = 1500
RATIO = 0.75
RANSAC_PX = 4.0
MIN_MATCHES = 8
BLOCK = 24
BLOCK_NCC = 0.8
MIN_TEXTURE = 8.0
MIN_BLOCKS = 20
SETTINGS = {"canonical": [WIDTH, HEIGHT], "max_features": MAX_FEATURES, "ratio": RATIO, "ransac_px": RANSAC_PX,
            "block": BLOCK, "block_ncc": BLOCK_NCC, "min_texture": MIN_TEXTURE, "min_blocks": MIN_BLOCKS}

# calibration
OFFSETS = (0.0, -0.2, 0.2, -1.0, 1.0, -5.0, 5.0)
NEAR_OFFSET = 1.0  # positives within this many seconds drive the proposed cut-off
TRANSFORMS = ("stretch_640x640", "stretch_1280x720", "stretch_704x704", "crop_640x640", "mirror_640x640")
NEGATIVE_TRANSFORMS = TRANSFORMS[:4]
NEGATIVES_PER_VIDEO = 48
NEGATIVE_MIN_SECONDS = 60.0
INLIER_GRID = (8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200)
AGREEMENT_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))
SAME_SCENE_MARGIN = 1.5  # times the best inlier count between different matches, rounded up to 5
NEAR_REASONS = ("phash", "aligned_feature_match")


# ---------------------------------------------------------------- comparison

def phash(gray):
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].ravel()
    return int("".join("1" if v else "0" for v in low > np.median(low[1:])), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


def _features(gray, sift):
    points, descriptors = sift.detectAndCompute(gray, None)
    return np.float32([p.pt for p in points]).reshape(-1, 2), descriptors


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def prepare_reference(image, sift=None):
    sift = sift or cv2.SIFT_create(nfeatures=MAX_FEATURES)
    gray = cv2.resize(_gray(image), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    points, descriptors = _features(gray, sift)
    return {"gray": gray, "points": points, "descriptors": descriptors, "phash": phash(gray)}


def prepare_query(image, sift=None):
    """Versions of a training image: brought to 16:9, plus its own aspect if that differs; each also mirrored."""
    sift = sift or cv2.SIFT_create(nfeatures=MAX_FEATURES)
    gray = _gray(image)
    h, w = gray.shape
    shapes = [(WIDTH, HEIGHT)]
    if abs(w / h - WIDTH / HEIGHT) > 0.02:
        scale = WIDTH / max(w, h)
        shapes.append((max(1, round(w * scale)), max(1, round(h * scale))))
    versions, hashes = [], []
    for index, size in enumerate(shapes):
        base = cv2.resize(gray, size, interpolation=cv2.INTER_AREA if size[0] < w else cv2.INTER_CUBIC)
        for picture in (base, cv2.flip(base, 1)):
            points, descriptors = _features(picture, sift)
            versions.append({"gray": picture, "points": points, "descriptors": descriptors})
            if index == 0:
                hashes.append(phash(picture))
    return {"versions": versions, "phashes": hashes}


def aligned_agreement(query_gray, reference_gray, homography):
    h, w = reference_gray.shape
    warped = cv2.warpPerspective(query_gray, homography, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(query_gray.shape, 255, np.uint8), homography, (w, h), flags=cv2.INTER_NEAREST)
    rows, cols = h // BLOCK, w // BLOCK

    def blocks(picture):
        cut = picture[:rows * BLOCK, :cols * BLOCK]
        return cut.reshape(rows, BLOCK, cols, BLOCK).swapaxes(1, 2).reshape(rows * cols, -1)

    inside = (blocks(mask) == 255).all(axis=1)
    a = blocks(cv2.GaussianBlur(warped, (0, 0), 1.5)).astype(np.float32)
    b = blocks(cv2.GaussianBlur(reference_gray, (0, 0), 1.5)).astype(np.float32)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    sa, sb = np.sqrt((a * a).mean(axis=1)), np.sqrt((b * b).mean(axis=1))
    # textured in the test frame is enough: a flat patch laid over texture is a disagreement
    usable = inside & (sb >= MIN_TEXTURE)
    if usable.sum() < MIN_BLOCKS:
        return 0.0
    ncc = (a * b).mean(axis=1)[usable] / np.maximum(sa[usable] * sb[usable], 1e-6)
    return float((ncc >= BLOCK_NCC).mean())


def _plausible(homography):
    if homography is None or not np.isfinite(homography).all():
        return False
    corners = np.float32([[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]]).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(corners, homography)
    if not cv2.isContourConvex(moved.astype(np.float32)):
        return False
    area = cv2.contourArea(moved.astype(np.float32), oriented=True)
    return 0.04 * WIDTH * HEIGHT < area < 25 * WIDTH * HEIGHT  # positive: not folded or mirrored


class ReferenceIndex:
    """All test-frame descriptors in one matrix with their squared norms. Each query's two nearest neighbours in a frame
    come from one matrix multiplication: the neighbours brute force finds (up to rounding), several times faster. One
    frame is multiplied at a time, which keeps a worker's memory small."""

    def __init__(self, references):
        self.references = list(references)
        stacks = [r["descriptors"] for r in self.references if r["descriptors"] is not None]
        self.slices, at = [], 0
        for r in self.references:
            size = 0 if r["descriptors"] is None else len(r["descriptors"])
            self.slices.append((at, at + size))
            at += size
        self.matrix = torch.from_numpy(np.concatenate(stacks).astype(np.float32)) if stacks else None
        self.norms = None if self.matrix is None else (self.matrix * self.matrix).sum(dim=1)

    def ratio_matches(self, descriptors):
        """Per test frame: (query indices, frame keypoint indices) passing the ratio test, one per frame keypoint."""
        empty = (np.empty(0, int), np.empty(0, int))
        if descriptors is None or self.matrix is None:
            return [empty] * len(self.references)
        query = torch.from_numpy(descriptors.astype(np.float32))
        query_norms = (query * query).sum(dim=1, keepdim=True)
        out = []
        for a, b in self.slices:
            if b - a < 2:
                out.append(empty)
                continue
            squared = (query_norms + self.norms[a:b] - 2.0 * (query @ self.matrix[a:b].T)).clamp_(min=0)
            values, indices = torch.topk(squared, 2, dim=1, largest=False)
            keep = torch.nonzero(values[:, 0] < RATIO * RATIO * values[:, 1]).ravel()
            query_ids, target_ids = keep.numpy(), indices[keep, 0].numpy()
            order = np.lexsort((values[keep, 0].numpy(), target_ids))
            # one match per test keypoint (the closest), so repeats cannot inflate the inlier count
            _, first = np.unique(target_ids[order], return_index=True)
            out.append((query_ids[order][first], target_ids[order][first]))
        return out


def fit_pair(version, reference, matches):
    """(inliers, agreement) of one version of a training image against one test frame."""
    query_ids, target_ids = matches
    if len(query_ids) < MIN_MATCHES:
        return 0, 0.0
    source, target = version["points"][query_ids], reference["points"][target_ids]
    cv2.setRNGSeed(0)
    homography, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, RANSAC_PX)
    if inlier_mask is None or not _plausible(homography):
        return 0, 0.0
    inliers = int(inlier_mask.sum())
    if inliers < MIN_MATCHES:
        return inliers, 0.0
    return inliers, aligned_agreement(version["gray"], reference["gray"], homography)


def compare(query, index):
    """Per test frame: the hash distance and one (inliers, agreement) point per version of the training image."""
    matched = [index.ratio_matches(v["descriptors"]) for v in query["versions"]]
    return [{"phash": min(hamming(h, r["phash"]) for h in query["phashes"]),
             "points": [fit_pair(v, r, m[k]) for v, m in zip(query["versions"], matched)]}
            for k, r in enumerate(index.references)]


def pair_flag(pair, cutoffs):
    """The flag reasons of one pair (empty list: not flagged). A cut-off of None switches that test off."""
    reasons = []
    if cutoffs.get("phash_max") is not None and pair["phash"] <= cutoffs["phash_max"]:
        reasons.append("phash")
    if cutoffs.get("inliers_min") is not None and any(
            i >= cutoffs["inliers_min"] and a >= cutoffs["agreement_min"] for i, a in pair["points"]):
        reasons.append("aligned_feature_match")
    if cutoffs.get("same_scene_inliers_min") is not None and any(
            i >= cutoffs["same_scene_inliers_min"] for i, _ in pair["points"]):
        reasons.append("same_scene")
    return reasons


def summarise(pairs, cutoffs):
    """Reduce one image's pairs to scores that do not say which test frame produced them."""
    flagged = [(p, r) for p in pairs for r in [pair_flag(p, cutoffs)] if r]
    out = {"flagged": bool(flagged),
           "max_inliers": max((i for p in pairs for i, _ in p["points"]), default=0),
           "max_agreement": round(max((a for p in pairs for _, a in p["points"]), default=0.0), 3),
           "min_phash": min((p["phash"] for p in pairs), default=64)}
    if flagged:
        points = [pt for p, _ in flagged for pt in p["points"]]
        inliers, agreement = max(points, key=lambda pt: (pt[1], pt[0]))
        reasons = sorted({x for _, r in flagged for x in r})
        out["scores"] = {"tier": "near_duplicate" if set(reasons) & set(NEAR_REASONS) else "same_scene",
                         "reasons": reasons, "phash_distance": min(p["phash"] for p, _ in flagged),
                         "inliers": inliers, "aligned_agreement": round(agreement, 3),
                         "max_inliers": out["max_inliers"]}
    return out


# ---------------------------------------------------------------- test frames

def reference_files(testset_paths, root="."):
    """[(path, sha256)] of every test frame of every test set, both splits."""
    out = []
    for path in testset_paths:
        m = _read_json(path)
        out += [(str(Path(root) / m["images_dir"] / f["image"]), f["sha256"]) for f in m["frames"]]
    if not out:
        raise ValueError("the test manifests list no frames")
    return out


def load_references(files):
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES)
    out, bad = [], 0
    for path, digest in files:
        data = Path(path).read_bytes() if Path(path).is_file() else b""
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None or hashlib.sha256(data).hexdigest() != digest:
            bad += 1
            continue
        out.append(prepare_reference(image, sift))
    if bad:  # a count only: a name could identify a sealed frame
        raise ValueError(f"{bad} test image(s) are missing or do not match the manifest hash; the screen is invalid")
    return out


# ---------------------------------------------------------------- screen

_WORKER = {}


def _init_worker(files, zip_path, threads):
    cv2.setNumThreads(threads)
    torch.set_num_threads(threads)
    _WORKER.update(index=ReferenceIndex(load_references(files)), zip=zipfile.ZipFile(zip_path, "r"),
                   sift=cv2.SIFT_create(nfeatures=MAX_FEATURES))


def _screen_member(job):
    name, digest, cutoffs = job
    data = _WORKER["zip"].read(name)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} does not match the training manifest hash")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{name} cannot be decoded")
    query = prepare_query(image, _WORKER["sift"])
    return name, summarise(compare(query, _WORKER["index"]), cutoffs)


def _quantiles(values):
    return {str(q): round(float(np.quantile(values, q)), 3) for q in (0, 0.01, 0.5, 0.99, 0.999, 1)}


def screen(manifest, zip_path, files, cutoffs, workers=1, limit=None, progress=None):
    """Screen every image the training manifest lists."""
    digest = sha256_file(zip_path)
    if digest != manifest["zip"]["sha256"]:
        raise ValueError("the zip is not the one the training manifest was built from")
    items = manifest["items"][:limit]
    jobs = [(i["id"], i["image_sha256"], cutoffs) for i in items]
    split_of = {i["id"]: i["split"] for i in items}
    started = time.monotonic()
    results = []
    if workers > 1:
        threads = max(1, (os.cpu_count() or 1) // workers)
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(files, str(zip_path), threads)) as pool:
            for result in pool.map(_screen_member, jobs, chunksize=4):
                results.append(result)
                if progress:
                    progress(len(results), len(jobs))
    else:
        _init_worker(files, str(zip_path), os.cpu_count() or 1)
        try:
            for job in jobs:
                results.append(_screen_member(job))
        finally:
            _WORKER.pop("zip").close()
            _WORKER.clear()
    if sha256_file(zip_path) != digest:
        raise RuntimeError("the zip changed during the screen")
    flagged = [{"id": name, "training_split": split_of[name], **r["scores"], "resolution": "unresolved"}
               for name, r in sorted(results) if r["flagged"]]
    return {"schema": REPORT_SCHEMA, "check": "P4", "zip_sha256": digest, "images_listed": len(manifest["items"]),
            "images_screened": len(results), "test_frames_compared": len(files),
            "complete": len(results) == len(manifest["items"]),
            "status": ("flags_unresolved" if flagged else "no_flags") if len(results) == len(manifest["items"])
            else "incomplete",
            "flagged_count": len(flagged),
            "flagged_by_tier": {t: sum(f["tier"] == t for f in flagged) for t in ("near_duplicate", "same_scene")},
            "flagged": flagged,
            "all_images_quantiles": {k: _quantiles([r[k] for _, r in results])
                                     for k in ("max_inliers", "max_agreement", "min_phash")} if results else {},
            "runtime_seconds": round(time.monotonic() - started, 1), "workers": workers}


def contact_sheet(zip_path, flagged, out_dir, per_page=24, columns=4, tile=(480, 270)):
    """Pages showing flagged TRAINING images only. out_dir must be new or empty."""
    out_dir = Path(out_dir)
    if not flagged:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise ValueError(f"{out_dir} is not empty")
    pages = []
    with zipfile.ZipFile(zip_path, "r") as z:
        for start in range(0, len(flagged), per_page):
            tiles = []
            for number, f in enumerate(flagged[start:start + per_page], start + 1):
                image = cv2.imdecode(np.frombuffer(z.read(f["id"]), np.uint8), cv2.IMREAD_COLOR)
                body = cv2.resize(image, tile, interpolation=cv2.INTER_AREA)
                head = np.zeros((44, tile[0], 3), np.uint8)
                name = f["id"].rsplit("/", 1)[-1]
                for y, text in ((17, f"#{number} {f['training_split']} {name[:48]}"),
                                (37, f"{f['tier']} phash {f['phash_distance']} inl {f['inliers']} "
                                     f"agr {f['aligned_agreement']:.2f}")):
                    cv2.putText(head, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                tiles.append(np.vstack([head, body]))
            while len(tiles) % columns:
                tiles.append(np.zeros_like(tiles[0]))
            page = out_dir / f"flagged-training-images-{len(pages) + 1:02d}.jpg"
            rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
            if not cv2.imwrite(str(page), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise RuntimeError(f"could not write {page}")
            pages.append(page)
    return pages


# ---------------------------------------------------------------- calibration

def export_copy(image, transform, rng):
    """Imitate a public export: stretch (or crop, or mirror) and JPEG re-encode."""
    h, w = image.shape[:2]
    if transform.startswith("crop"):
        cw, ch = int(w * rng.uniform(0.65, 0.85)), int(h * rng.uniform(0.65, 0.85))
        x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
        image = image[y:y + ch, x:x + cw]
    elif transform.startswith("mirror"):
        image = cv2.flip(image, 1)
    size = tuple(int(v) for v in transform.rsplit("_", 1)[1].split("x"))
    ok, data = cv2.imencode(".jpg", cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 85)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def negative_times(periods, test_times, count, min_seconds, rng):
    """One random time per equal slice of play, each at least min_seconds from EVERY test frame (both splits)."""
    total = sum(b - a for a, b in periods)
    out = []
    for k in range(count):
        for _ in range(500):
            position = (k + rng.random()) * total / count
            for a, b in periods:
                if position <= b - a:
                    t = a + position
                    break
                position -= b - a
            if all(abs(t - u) >= min_seconds for u in test_times):
                out.append(t)
                break
    return out


def neighbour_frames(video, frame_index, fps, stored, offsets, max_diff=3.0):
    """Frames at `offsets` seconds from the picture `stored`, counted by sequential reading. Seeking is not trusted:
    the stored picture is located inside the read window first (Hindu seek numbering is unstable)."""
    reach = int(round(max(abs(o) for o in offsets) * fps))
    start = max(0, frame_index - 2 * reach - 60)
    count = 4 * reach + 121
    small = cv2.resize(stored, (160, 90), interpolation=cv2.INTER_AREA)

    def read_window():
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for i in range(count):
            ok, image = cap.read()
            if not ok:
                break
            yield i, image
        cap.release()

    diffs = [float(cv2.absdiff(cv2.resize(im, (160, 90), interpolation=cv2.INTER_AREA), small).mean())
             for _, im in read_window()]
    if not diffs:
        return {}, None
    anchor = int(np.argmin(diffs))
    wanted = {anchor + int(round(o * fps)): o for o in offsets}
    got, error = {}, None
    for i, image in read_window():
        if i == anchor:
            error = float(cv2.absdiff(image, stored).mean())
        if i in wanted:
            got[wanted[i]] = image
    return (got, error) if error is not None and error <= max_diff else ({}, error)


def sweep(positives, negatives):
    """Recall and false-flag counts for the hash alone and for the (inliers, agreement) grid."""
    def flagged(sample_pairs, cutoffs):
        return any(pair_flag(p, cutoffs) for p in sample_pairs)

    near = [p for p in positives if abs(p["offset"]) <= NEAR_OFFSET]
    grid = []
    for i in INLIER_GRID:
        for a in AGREEMENT_GRID:
            cut = {"phash_max": None, "inliers_min": i, "agreement_min": a}
            grid.append({"inliers_min": i, "agreement_min": a,
                         "near_recall": sum(flagged(p["pairs"], cut) for p in near) / max(1, len(near)),
                         "false_flags": sum(flagged(n["pairs"], cut) for n in negatives)})
    return grid


def propose_cutoffs(positives, negatives):
    """Same-scene rule: SAME_SCENE_MARGIN times the highest inlier count between a negative and ANOTHER match's test
    frames (negatives of the same match show the same scene, so that tier is meant to flag them).
    Near-duplicate rule: no flag on any known negative. Hash cut-off = 2 below the closest negative pair. Feature cut-off = the grid
    point with the most near positives (|offset| <= 1 s) among those with no negative flagged; among tied points take the
    middle inlier value, then its middle agreement value, to leave margin on both sides."""
    closest = min(p["phash"] for n in negatives for p in n["pairs"])
    clean = [g for g in sweep(positives, negatives) if not g["false_flags"]]
    cut = {"phash_max": closest - 2 if closest >= 2 else None, "inliers_min": None, "agreement_min": None}
    if clean:
        best = max(g["near_recall"] for g in clean)
        ties = [g for g in clean if g["near_recall"] == best]
        middle_i = sorted({g["inliers_min"] for g in ties})
        i = middle_i[len(middle_i) // 2]
        agreements = sorted(g["agreement_min"] for g in ties if g["inliers_min"] == i)
        cut.update(inliers_min=i, agreement_min=agreements[len(agreements) // 2])
    across = [i for n in negatives for p in n.get("other", []) for i, _ in p["points"]]
    cut["same_scene_inliers_min"] = (
        max(MIN_MATCHES, 5 * math.ceil(SAME_SCENE_MARGIN * max(across) / 5)) if across else None)
    return cut


def separation(positives, negatives, cutoffs):
    def rate(samples, pick=lambda s: s["pairs"], use=cutoffs):
        hits = sum(any(pair_flag(p, use) for p in pick(s)) for s in samples)
        return {"flagged": hits, "of": len(samples)}

    both_tiers, cutoffs = cutoffs, {**cutoffs, "same_scene_inliers_min": None}
    scene = {"same_scene_inliers_min": both_tiers.get("same_scene_inliers_min")}
    hash_only = {"phash_max": cutoffs["phash_max"], "inliers_min": None}
    features_only = {**cutoffs, "phash_max": None}
    groups = lambda key, rows: {str(v): rate([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    tiers = {name: {
        "positives_all": rate(positives, use=use),
        "positives_by_offset_seconds": {str(v): rate([r for r in positives if r["offset"] == v], use=use)
                                        for v in sorted({r["offset"] for r in positives})},
        "positives_by_transform": {v: rate([r for r in positives if r["transform"] == v], use=use)
                                   for v in sorted({r["transform"] for r in positives})},
        "negatives_vs_same_match_frames": rate(negatives, pick=lambda s: s["same"], use=use),
        "negatives_vs_other_match_frames": rate(negatives, pick=lambda s: s["other"], use=use),
    } for name, use in (("same_scene_tier", scene), ("either_tier", both_tiers))}
    return {**tiers, "near_duplicate_tier": {
        "positives_all": rate(positives),
        "positives_within_1s": rate([p for p in positives if abs(p["offset"]) <= NEAR_OFFSET]),
        "positives_by_offset_seconds": groups("offset", positives),
        "positives_by_transform": groups("transform", positives),
        "positives_by_match": groups("video", positives),
        "positives_hash_only": rate(positives, use=hash_only),
        "positives_features_only": rate(positives, use=features_only),
        "negatives_all": rate(negatives),
        "negatives_vs_same_match_frames": rate(negatives, pick=lambda s: s["same"]),
        "negatives_vs_other_match_frames": rate(negatives, pick=lambda s: s["other"]),
    }}


def _distribution(samples, pick=lambda s: s["pairs"]):
    """Per-sample best values, as quantiles. `joint` is the best agreement among points with >= 20 inliers."""
    if not samples:
        return {}
    return {"max_inliers": _quantiles([max(i for p in pick(s) for i, _ in p["points"]) for s in samples]),
            "max_agreement_with_20_inliers": _quantiles(
                [max([a for p in pick(s) for i, a in p["points"] if i >= 20], default=0.0) for s in samples]),
            "min_phash": _quantiles([min(p["phash"] for p in pick(s)) for s in samples])}


def collect_samples(testset_paths, root=".", seed=20261130, log=print):
    """Calibration measurements, kept in memory. Positive pictures come from OPEN frames' neighbours only."""
    root = Path(root)
    manifests = [_read_json(p) for p in testset_paths]
    references = load_references(reference_files(testset_paths, root))
    reference_video = [m["videos"][f["video"]]["sha256"] for m in manifests for f in m["frames"]]
    sift, index = cv2.SIFT_create(nfeatures=MAX_FEATURES), ReferenceIndex(references)
    rng = random.Random(seed)
    positives, negatives, anchors = [], [], {}
    checked_videos = set()
    cursor = 0
    for m in manifests:
        for key, video in m["videos"].items():
            path = root / video["path"]
            if video["sha256"] not in checked_videos and sha256_file(path) != video["sha256"]:
                raise ValueError(f"video {key} does not match the test manifest hash")
            checked_videos.add(video["sha256"])
        for position, frame in enumerate(m["frames"]):
            if frame["split"] != "open":
                continue
            video = m["videos"][frame["video"]]
            stored = cv2.imread(str(root / m["images_dir"] / frame["image"]))
            got, error = neighbour_frames(root / video["path"], frame["frame_index"], video["fps"], stored, OFFSETS)
            tally = anchors.setdefault(frame["video"], {"open_frames": 0, "located": 0, "max_mean_abs_diff": 0.0})
            tally["open_frames"] += 1
            if not got:
                continue
            tally["located"] += 1
            tally["max_mean_abs_diff"] = max(tally["max_mean_abs_diff"], round(error, 3))
            source = ReferenceIndex([references[cursor + position]])
            for offset, image in sorted(got.items()):
                for transform in TRANSFORMS:
                    query = prepare_query(export_copy(image, transform, rng), sift)
                    positives.append({"video": frame["video"], "offset": offset, "transform": transform,
                                      "pairs": compare(query, source)})
        cursor += len(m["frames"])
        log(f"positives so far: {len(positives)}")
    for m in manifests:
        times = {}
        for other in manifests:
            for frame in other["frames"]:
                times.setdefault(other["videos"][frame["video"]]["sha256"], []).append(frame["requested_seconds"])
        for key, video in m["videos"].items():
            cap = cv2.VideoCapture(str(root / video["path"]))
            chosen = negative_times(video["play_periods"], times[video["sha256"]], NEGATIVES_PER_VIDEO,
                                    NEGATIVE_MIN_SECONDS, rng)
            for n, t in enumerate(chosen):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * video["fps"])))
                ok, image = cap.read()
                if not ok:
                    continue
                transform = NEGATIVE_TRANSFORMS[n % len(NEGATIVE_TRANSFORMS)]
                query = prepare_query(export_copy(image, transform, rng), sift)
                pairs = compare(query, index)
                negatives.append({"video": key, "transform": transform, "pairs": pairs,
                                  "same": [p for p, v in zip(pairs, reference_video) if v == video["sha256"]],
                                  "other": [p for p, v in zip(pairs, reference_video) if v != video["sha256"]]})
            cap.release()
            log(f"negatives so far: {len(negatives)}")
    return positives, negatives, anchors


def calibration_report(positives, negatives, anchors, cutoffs):
    grid = sweep(positives, negatives)
    trade_off = {}
    for allowed in (0, 1, 3, 7, 14, 29):
        within = [g for g in grid if g["false_flags"] <= allowed]
        trade_off[str(allowed)] = max(within, key=lambda g: (g["near_recall"], -g["false_flags"]), default=None)
    near = [p for p in positives if abs(p["offset"]) <= NEAR_OFFSET]
    return {"positives": len(positives), "negatives": len(negatives), "positive_anchor_check": anchors,
            "proposed_cutoffs": cutoffs, "at_proposed_cutoffs": separation(positives, negatives, cutoffs),
            "feature_test_best_near_recall_by_allowed_false_flags": trade_off,
            "distributions": {"positives_within_1s": _distribution(near),
                              "positives_5s": _distribution([p for p in positives if abs(p["offset"]) > NEAR_OFFSET]),
                              "negatives_vs_same_match": _distribution(negatives, lambda s: s["same"]),
                              "negatives_vs_other_match": _distribution(negatives, lambda s: s["other"])},
            "limits": "Cut-offs were chosen and measured on the same samples (no held-out set), so the zero false flags "
                      "are in-sample. Positives are made from this footage: another camera's view of the same moment is "
                      "not represented and should not be expected to be found. Negatives are only these three matches."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--testset", action="append", required=True)
    cal.add_argument("--report", required=True)
    cal.add_argument("--config-out", required=True)
    cal.add_argument("--samples-cache", help="local scratch file for the raw measurements (no pictures, no frame ids)")
    cal.add_argument("--from-samples", action="store_true",
                     help="derive cut-offs and report from --samples-cache instead of measuring again")
    run = sub.add_parser("screen")
    run.add_argument("--testset", action="append", required=True)
    run.add_argument("--manifest", required=True)
    run.add_argument("--zip", required=True)
    run.add_argument("--config", required=True)
    run.add_argument("--report", required=True)
    run.add_argument("--sheet-dir", required=True)
    run.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    started = time.monotonic()
    if args.command == "calibrate":
        if args.from_samples:
            cached = _read_json(args.samples_cache)
            positives, negatives, anchors = cached["positives"], cached["negatives"], cached["anchors"]
        else:
            positives, negatives, anchors = collect_samples(args.testset, log=lambda s: print(s, flush=True))
        if args.samples_cache and not args.from_samples:
            _write_json(args.samples_cache, {"positives": positives, "negatives": negatives, "anchors": anchors})
        cutoffs = propose_cutoffs(positives, negatives)
        report = calibration_report(positives, negatives, anchors, cutoffs)
        report["runtime_seconds"] = round(time.monotonic() - started, 1)
        report["measured_in_this_run"] = not args.from_samples
        _write_json(args.report, report)
        _write_json(args.config_out, {
            "schema": CONFIG_SCHEMA, "status": "PROPOSED",
            "note": "PROPOSED only. The owner and rubric must fix these cut-offs before round 1 (docs/DETECTOR_RUBRIC.md P4).",
            "cutoffs": cutoffs, "settings": SETTINGS,
            "test_manifest_sha256": [sha256_file(p) for p in args.testset],
            "calibration_report": Path(args.report).as_posix(), "calibration_report_sha256": sha256_file(args.report)})
        print(json.dumps(report, indent=1))
        return 0
    config = _read_json(args.config)
    if config.get("schema") != CONFIG_SCHEMA or config.get("settings") != SETTINGS:
        parser.error("the config was made for another version of the screen; calibrate again")
    if config.get("test_manifest_sha256") != [sha256_file(p) for p in args.testset]:
        parser.error("the config was calibrated against other test manifests")
    for path in (Path(args.report), Path(args.sheet_dir)):
        if path.is_file() or (path.is_dir() and any(path.iterdir())):
            parser.error(f"{path} exists; outputs are not overwritten")
    report = screen(_read_json(args.manifest), args.zip, reference_files(args.testset), config["cutoffs"], args.workers,
                    progress=lambda done, total: done % 100 == 0 and print(f"screened {done}/{total}", flush=True))
    report.update(cutoffs=config["cutoffs"], cutoffs_status=config["status"], config_sha256=sha256_file(args.config),
                  training_manifest_sha256=sha256_file(args.manifest))
    pages = contact_sheet(args.zip, report["flagged"], args.sheet_dir)
    report["contact_sheets"] = [p.as_posix() for p in pages]
    _write_json(args.report, report)
    print(json.dumps({k: v for k, v in report.items() if k != "flagged"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
