"""Detector training-data manifest (rubric P2, P7 declaration) and the time-exclusion check (P3).

build:  READ a packaged training zip (never written) and list every image: sha256, split, source project, label sha256,
        class counts and how often train.txt lists it.
check:  validate a manifest and compare own-footage items with each test manifest's `training_exclusion_seconds`.

Own-footage entry (format; pilot-v3 has none):
  {"id": ..., "split": "train", "kind": "own_footage", "image_sha256": ..., "label_sha256": ..., "train_list_count": 1,
   "class_counts": {...}, "video_sha256": <content hash of the source video>, "timestamp_seconds": 12.3,
   "frame_index": 369, "boxing": {"exhaustively_boxed": true, "no_visible_ball": false}}
A crop, tile or augmented copy names its frame in "derived_from" and inherits that item's video and time; values it states
itself must agree. "no_visible_ball" is always explicit: true means the frame was checked and shows no ball.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

from videoanalyst.detection_testset import _read as _read_json, _write as _write_json, sha256_file

SCHEMA = "detector-training-manifest-v1"
SPLITS = ("train", "valid", "test")
# Filename prefix -> Roboflow project. Same map as SOURCES in scripts/build_pilot_dataset.py (not imported: it runs on import).
SOURCE_PREFIXES = {"jfc": "jfc__rugby-matches", "evid": "evidence-informed-performance__rugby-referee",
                   "tokyo": "university-of-tokyo-eqewd__rugby-model", "ana": "ana-workspace__rugby-9wam6"}
KINDS = ("public", "own_footage")
HEX64 = re.compile(r"[0-9a-f]{64}")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def source_project(filename):
    return SOURCE_PREFIXES.get(PurePosixPath(filename).name.split("_", 1)[0])


def label_counts(text, class_names):
    counts = dict.fromkeys(class_names, 0)
    for line in text.splitlines():
        if not line.strip():
            continue
        index = int(line.split()[0])
        if not 0 <= index < len(class_names):
            raise ValueError(f"label class {index} is outside the class list")
        counts[class_names[index]] += 1
    return counts


def _class_names(yaml_text):
    import ast
    found = re.search(r"^names:\s*(\[.*\])\s*$", yaml_text, re.M)
    if not found:
        raise ValueError("data.yaml has no inline names list")
    return list(ast.literal_eval(found.group(1)))


def totals(items, class_names):
    """Per split and per source: images, train.txt entries, boxes once per image and boxes weighted by train.txt."""
    out = {}
    for item in items:
        for key in (item["split"], f"{item['split']}/{item.get('source_project') or item['kind']}"):
            t = out.setdefault(key, {"images": 0, "oversampled_images": 0, "train_list_entries": 0,
                                     "boxes": dict.fromkeys(class_names, 0),
                                     "boxes_with_oversampling": dict.fromkeys(class_names, 0)})
            count = item.get("train_list_count") or 0
            t["images"] += 1
            t["oversampled_images"] += count > 1
            t["train_list_entries"] += count
            for name in class_names:
                t["boxes"][name] += item["class_counts"][name]
                t["boxes_with_oversampling"][name] += item["class_counts"][name] * (count if item["split"] == "train" else 1)
    return dict(sorted(out.items()))


def build_from_zip(zip_path):
    """Manifest of a packaged dataset zip, read in place: nothing is extracted and the zip is opened read-only."""
    zip_path = Path(zip_path)
    before = sha256_file(zip_path)
    with zipfile.ZipFile(zip_path, "r") as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("zip has repeated member names")
        roots = {n.split("/", 1)[0] for n in names}
        if len(roots) != 1:
            raise ValueError(f"expected one top folder in the zip, found {sorted(roots)}")
        root = roots.pop()
        files = {n for n in names if not n.endswith("/")}
        class_names = _class_names(z.read(f"{root}/data.yaml").decode("utf-8"))
        listed = collections.Counter()
        for line in z.read(f"{root}/train.txt").decode("utf-8").splitlines():
            if line.strip():
                listed[f"{root}/{line.strip().removeprefix('./')}"] += 1
        items, used = [], {f"{root}/data.yaml", f"{root}/train.txt"}
        for name in sorted(files):
            parts = name.split("/")
            if len(parts) != 4 or parts[1] not in SPLITS or parts[2] != "images":
                continue
            label = f"{root}/{parts[1]}/labels/{PurePosixPath(parts[3]).stem}.txt"
            if label not in files:
                raise ValueError(f"{name} has no label file")
            used |= {name, label}
            label_bytes = z.read(label)
            project = source_project(parts[3])
            items.append({"id": name, "split": parts[1], "kind": "public" if project else "unknown",
                          "source_project": project, "image_sha256": _sha(z.read(name)), "label_sha256": _sha(label_bytes),
                          "train_list_count": listed.get(name, 0) if parts[1] == "train" else None,
                          "class_counts": label_counts(label_bytes.decode("utf-8"), class_names)})
        image_ids = {i["id"] for i in items if i["split"] == "train"}
        if set(listed) - image_ids:
            raise ValueError(f"train.txt names {len(set(listed) - image_ids)} files that are not train images")
        others = {n: _sha(z.read(n)) for n in sorted(files - used)}
        stray = [n for n in others if len(n.split("/")) > 2]
        if stray:
            raise ValueError(f"zip has {len(stray)} unlisted files below the top folder, e.g. {stray[0]}")
        control = {n: _sha(z.read(n)) for n in (f"{root}/data.yaml", f"{root}/train.txt")}
    if sha256_file(zip_path) != before:
        raise RuntimeError("the zip changed while it was being read")
    return {"schema": SCHEMA, "dataset_id": root,
            "zip": {"path": zip_path.as_posix(), "size_bytes": zip_path.stat().st_size, "sha256": before},
            "class_names": class_names, "other_files": {**control, **others},
            "totals": totals(items, class_names), "items": items}


def resolve_source(item, by_id):
    """(video_sha256, timestamp_seconds) of an own-footage item, following derived_from. Raises if missing or conflicting."""
    seen, chain = set(), [item]
    while chain[-1].get("derived_from") is not None:
        parent = chain[-1]["derived_from"]
        if parent in seen or parent not in by_id:
            raise ValueError(f"derived_from {parent!r} is unknown or circular")
        seen.add(parent)
        chain.append(by_id[parent])
    if any(c.get("kind") != "own_footage" for c in chain):
        raise ValueError("an own-footage copy must derive from own-footage items")
    found = {}
    for key in ("video_sha256", "timestamp_seconds"):
        values = {c[key] for c in chain if c.get(key) is not None}
        if len(values) != 1:
            raise ValueError(f"{key} is {'missing' if not values else 'different from the parent frame'}")
        found[key] = values.pop()
    video, time = found["video_sha256"], found["timestamp_seconds"]
    if not isinstance(video, str) or not HEX64.fullmatch(video):
        raise ValueError("video_sha256 is not a lowercase sha256")
    if isinstance(time, bool) or not isinstance(time, (int, float)) or not 0 <= time < float("inf"):
        raise ValueError("timestamp_seconds is not a finite, non-negative number")
    return video, float(time)


def boxing_problem(item):
    """P7: why an own-footage item's exhaustive-boxing declaration fails, or None. The owner still checks the boxes."""
    boxing = item.get("boxing")
    if not isinstance(boxing, dict) or boxing.get("exhaustively_boxed") is not True:
        return "no declaration that every player, referee and visible ball is boxed"
    no_ball = boxing.get("no_visible_ball")
    if not isinstance(no_ball, bool):
        return "no_visible_ball must be stated as true or false"
    balls = (item.get("class_counts") or {}).get("ball", 0)
    if no_ball and balls:
        return "declares no visible ball but has a ball box"
    if not no_ball and not balls:
        return "has no ball box and does not declare 'no visible ball'"
    return None


def validate_manifest(manifest):
    """{"invalid": P2 problems (rubric I), "boxing": P7 problems (rubric D)}; each is a list of {id, reason}."""
    invalid, boxing = [], []
    if manifest.get("schema") != SCHEMA:
        invalid.append({"id": None, "reason": f"schema is not {SCHEMA}"})
    items = manifest.get("items") or []
    if not items:
        invalid.append({"id": None, "reason": "the manifest lists no images"})
    by_id = {i.get("id"): i for i in items}
    if len(by_id) != len(items):
        invalid.append({"id": None, "reason": "item ids are not unique"})
    for item in items:
        def bad(reason, target=invalid):
            target.append({"id": item.get("id"), "reason": reason})
        if not item.get("id") or item.get("split") not in SPLITS:
            bad("id or split is missing")
        for key in ("image_sha256", "label_sha256"):
            if not HEX64.fullmatch(str(item.get(key))):
                bad(f"{key} is missing")
        if item.get("kind") not in KINDS:
            bad("source is unknown (kind must be public or own_footage)")
        elif item["kind"] == "public":
            if not item.get("source_project"):
                bad("public item has no source project")
            if any(item.get(k) is not None for k in ("video_sha256", "timestamp_seconds", "derived_from")):
                bad("public item carries own-footage fields")
        else:
            try:
                resolve_source(item, by_id)
            except ValueError as error:
                bad(str(error))
            reason = boxing_problem(item)
            if reason:
                bad(reason, boxing)
    return {"invalid": invalid, "boxing": boxing}


def test_frame_times(test_manifest):
    """{video content sha256: [seconds]} for every frame, open and sealed. Both recorded times of a frame are used
    (requested and decoder position), so the smaller distance counts. Nothing but video and time is read."""
    videos = {key: v["sha256"] for key, v in test_manifest["videos"].items()}
    times = {}
    for frame in test_manifest["frames"]:
        values = times.setdefault(videos[frame["video"]], [])
        values.append(float(frame["requested_seconds"]))
        msec = (frame.get("read") or {}).get("pos_msec_after_read")
        if msec is not None:
            values.append(float(msec) / 1000.0)
    return times


def time_exclusion_check(manifest, test_manifests):
    """Rubric P3. The result names offending training items only: never a test frame, split, test set or distance."""
    if not test_manifests:
        raise ValueError("no test manifest was given")
    rules = [(float(m["training_exclusion_seconds"]), test_frame_times(m)) for m in test_manifests]
    items = manifest.get("items") or []
    by_id = {i.get("id"): i for i in items}
    violations, unresolved, checked, other_video = [], [], 0, 0
    for item in items:
        if item.get("kind") == "public":
            continue
        try:
            if item.get("kind") != "own_footage":
                raise ValueError("source is unknown, so no video or time can be checked")
            video, time = resolve_source(item, by_id)
        except ValueError as error:
            unresolved.append({"id": item.get("id"), "reason": str(error)})
            continue
        checked += 1
        other_video += all(video not in times for _, times in rules)
        # 1e-6 s keeps "exactly 10 s away" inside the window despite floating-point subtraction
        if any(abs(time - t) <= pad + 1e-6 for pad, times in rules for t in times.get(video, ())):
            violations.append(item["id"])
    public = sum(i.get("kind") == "public" for i in items)
    if violations:
        status = "disqualified"
    elif unresolved or not items:
        status = "invalid"
    elif not checked:
        status = "nothing_to_check"
    else:
        status = "no_violation_among_checked"
    return {"check": "P3", "status": status, "exclusion_seconds": sorted({pad for pad, _ in rules}), "inclusive": True,
            "total_items": len(items), "own_footage_checked": checked, "own_footage_from_other_videos": other_video,
            "violations": sorted(violations), "unresolved": unresolved, "public_items_not_covered": public,
            "limits": "Public images have no source video or timestamp, so this check cannot cover them. Videos match by "
                      "file sha256: a re-encoded or different copy of a test match is not recognised."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("zip")
    build.add_argument("--out", required=True)
    check = sub.add_parser("check")
    check.add_argument("manifest")
    check.add_argument("--testset", action="append", required=True)
    check.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        if Path(args.out).exists():
            parser.error(f"{args.out} exists; manifests are not overwritten")
        manifest = build_from_zip(args.zip)
        _write_json(args.out, manifest)
        print(json.dumps({"zip_sha256": manifest["zip"]["sha256"], "items": len(manifest["items"]),
                          "totals": {k: v for k, v in manifest["totals"].items() if "/" not in k}}, indent=1))
        return 0
    manifest = _read_json(args.manifest)
    result = {"manifest": {"path": Path(args.manifest).as_posix(), "sha256": sha256_file(args.manifest)},
              "test_manifest_sha256": [sha256_file(p) for p in args.testset],
              **validate_manifest(manifest),
              "time_exclusion": time_exclusion_check(
                  manifest, [_read_json(p) for p in args.testset])}
    _write_json(args.out, result)
    print(json.dumps(result, indent=1))
    bad = result["invalid"] or result["boxing"] or result["time_exclusion"]["status"] in ("invalid", "disqualified")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
