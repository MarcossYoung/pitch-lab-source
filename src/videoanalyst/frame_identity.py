"""Which frame number shows which picture.

On some files (seen: the Hindu v Cuba .mov) a direct seek to frame N and "seek to S, then read forward to N" return DIFFERENT pictures.
Manual anchors are labelled with, and were clicked on, direct-seek pictures. The camera chain, ingest samples and tracker read forward.
So a number alone does not identify a picture: each anchor is placed on the chain frame whose picture matches its saved clean image.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .pitch_prefilter import ANCHOR_MATCH_MAX_DIFF, ANCHOR_SEARCH_PAD, SAMPLE_MATCH_MAX_DIFF, _small, best_match
from .video_source import open_video


def chain_seek_frame(chain):
    """The frame the chain's reader sought to before reading forward. Chains written before this was recorded sought to their first frame."""
    return int(chain.get("seek_frame", chain["first_frame"]))


def default_image_dir(corpus_path):
    """benchmark/anchors/<name>.manual-anchors.json keeps its clean images in benchmark/anchors/frames/<name>/clean."""
    return Path(corpus_path).parent / "frames" / Path(corpus_path).name.split(".")[0] / "clean"


def load_anchor_images(image_dir, labels):
    """{label: clean anchor picture} for the labels listed in <image_dir>/manifest.json; each file's recorded sha256 is checked."""
    import cv2
    folder = Path(image_dir)
    listed = {int(f["frame_index"]): f for f in json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["frames"]}
    out = {}
    for label in labels:
        entry = listed.get(label)
        if entry is None:
            continue
        data = (folder / entry["path"]).read_bytes()
        if entry.get("sha256") and hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"Anchor image {entry['path']} does not match its recorded sha256")
        out[label] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return out


def direct_seek_pictures(video, labels, video_first_frame=0):
    """{label: picture a direct seek returns}. Only for references that have no saved image."""
    import cv2
    cap = open_video(cv2, video, video_first_frame)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    out = {}
    for label in labels:
        cap.set(cv2.CAP_PROP_POS_FRAMES, label)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read reference frame {label}")
        out[label] = image
    cap.release()
    return out


def match_pictures(video, seek_frame, last_frame, references, samples=None, video_first_frame=0):
    """One read-forward pass from `seek_frame` to `last_frame`.

    references: {key: picture}. samples: {frame number: stored image path} from an ingest manifest.
    Returns ({key: {frame: mean grey difference}}, sample check or None). The sample check proves that this numbering is the ingest's:
    each stored sample must be within SAMPLE_MATCH_MAX_DIFF of the same-numbered picture and no closer to the picture before or after it.
    """
    import cv2
    cap = open_video(cv2, video, video_first_frame)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    small = {k: _small(v) for k, v in references.items()}
    differences = {k: {} for k in references}
    inside = {n: p for n, p in (samples or {}).items() if seek_frame <= n <= last_frame}
    stored = {}
    sample_diffs = {}       # {sample frame: {read frame: difference}} for the sample's own number and its two neighbours
    read = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, seek_frame)
    for n in range(seek_frame, last_frame + 1):
        ok, image = cap.read()
        if not ok:
            break
        current = _small(image)
        for key, ref in small.items():
            differences[key][n] = float(np.abs(current - ref).mean())
        for s in (n - 1, n, n + 1):
            if s in inside:
                if s not in stored:
                    picture = cv2.imread(str(inside[s]))
                    if picture is None:
                        raise RuntimeError(f"Could not read sampled frame image {inside[s]}")
                    stored[s] = _small(picture)
                sample_diffs.setdefault(s, {})[n] = float(np.abs(current - stored[s]).mean())
        read += 1
    cap.release()
    if read == 0:
        raise RuntimeError(f"Could not read any frame from {seek_frame}")
    if samples is None:
        return differences, None
    return differences, check_samples(sample_diffs, len(samples))


def check_samples(sample_diffs, total):
    """sample_diffs: {sample frame: {read frame: difference}}. Raises unless every checked sample shows the same-numbered picture."""
    checked = {s: d for s, d in sample_diffs.items() if s in d}
    if not checked:
        raise RuntimeError("No ingest sample lies inside the chain, so its frame numbering cannot be checked")
    for s, d in sorted(checked.items()):
        if d[s] > SAMPLE_MATCH_MAX_DIFF or d[s] > min(d.values()) + 1e-6:
            near = min(d, key=d.get)
            raise RuntimeError(f"Chain numbering differs from the ingest samples: sample {s} differs by {d[s]:.2f} from chain frame {s} "
                               f"(closest nearby: frame {near}, {d[near]:.2f}). Rebuild the chain with --first-frame at the ingest seek.")
    return {"samples_checked": len(checked), "samples_total": total, "worst_difference": max(d[s] for s, d in checked.items())}


def choose_frames(differences, chain_frames, required, max_diff=ANCHOR_MATCH_MAX_DIFF):
    """{label: {frame: difference}} -> {label: {"frame", "difference", "next_best_difference"}}.

    A label in `required` must match a chain frame or this raises; any other label is left out if no picture matches."""
    on_chain = set(chain_frames)
    out = {}
    for label, diffs in sorted(differences.items()):
        if label not in required and min(diffs.values()) > max_diff:
            continue
        try:
            frame = best_match(diffs, label, max_diff)
        except RuntimeError as error:
            near = min(diffs, key=diffs.get)
            raise RuntimeError(f"{error} at frame {near}; limit {max_diff}. The chain (frames {chain_frames[0]}-{chain_frames[-1]}) "
                               "may need to be longer, or the anchor image is from another video.") from None
        if frame not in on_chain:
            if label not in required:
                continue
            raise RuntimeError(f"Anchor {label}: its picture is frame {frame}, which falls between the chain's sampled frames; "
                               "rebuild the chain with --step 1")
        rest = [d for f, d in diffs.items() if f != frame]
        out[label] = {"frame": frame, "difference": diffs[frame], "next_best_difference": min(rest) if rest else None}
    frames = [v["frame"] for v in out.values()]
    if len(set(frames)) != len(frames):
        raise RuntimeError(f"Two references landed on one frame: { {k: v['frame'] for k, v in out.items()} }")
    return out


def candidate_labels(labels, chain_frames, pad=ANCHOR_SEARCH_PAD):
    """(labels worth searching for, labels that must be found). A label numbered inside the chain must be found; a label numbered just
    outside it is searched too, because its picture can still be inside."""
    first, last = chain_frames[0], chain_frames[-1]
    return [x for x in labels if first - pad <= x <= last + pad], {x for x in labels if first <= x <= last}


def place_references(video, chain, corpus_path, holdout_labels=(), image_dir=None, manifest_path=None, video_first_frame=0):
    """Place every anchor (and holdout) near the chain on the chain frame that shows its picture. Returns the record stored with outputs."""
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    anchors, required = candidate_labels([int(a["frame_index"]) for a in corpus["anchors"]], chain["frames"])
    holdouts, holdouts_required = candidate_labels(list(holdout_labels), chain["frames"])
    folder = Path(image_dir) if image_dir else default_image_dir(corpus_path)
    images = load_anchor_images(folder, sorted(set(anchors) | set(holdouts)))
    missing = sorted(set(anchors) - set(images))
    if missing:
        raise RuntimeError(f"No saved clean image for anchor(s) {missing} in {folder}")
    unsaved = sorted(set(holdouts) - set(images))
    references = {**images, **direct_seek_pictures(video, unsaved, video_first_frame)}
    samples = None
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        samples = {int(f["source_frame_index"]): f["path"] for f in manifest["frames"]}
    differences, sample_check = match_pictures(video, chain_seek_frame(chain), chain["frames"][-1], references, samples,
                                                video_first_frame)
    placed = choose_frames({k: differences[k] for k in anchors}, chain["frames"], required)
    placed_holdouts = choose_frames({k: differences[k] for k in holdouts}, chain["frames"], holdouts_required)
    for label, record in placed_holdouts.items():
        record["reference"] = "direct_seek" if label in unsaved else "saved_image"
    return {"method": "picture_match", "max_difference": ANCHOR_MATCH_MAX_DIFF, "video": str(video), "seek_frame": chain_seek_frame(chain),
            "anchor_images": str(folder), "anchors": {str(k): v for k, v in placed.items()},
            "holdouts": {str(k): v for k, v in placed_holdouts.items()}, "ingest_sample_check": sample_check}
