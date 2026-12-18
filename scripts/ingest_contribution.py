"""Validate a `contribution-v1` zip (docs/CONTRIBUTION_FORMAT.md) and load it into a labeling-app root.

python scripts/ingest_contribution.py <zip> --root <labeling-app-root> [--role train|test_holdout] [--dry-run]

Run from the repo root with PYTHONPATH=src. There is NO default --root: a stray run can never write into the owner's live
data. Exit codes: 0 ingested (or dry-run ok), 2 rejected, 3 this zip was already ingested.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import stat
import struct
import sys
import zipfile
from pathlib import Path

SCHEMA = "contribution-v1"
MAX_ENTRIES, MAX_ENTRY_BYTES, MAX_TOTAL_BYTES = 40, 15 * 1024 * 1024, 120 * 1024 * 1024
MAX_RATIO, RATIO_FLOOR_BYTES = 100, 64 * 1024
JSON_CAPS = {"labels.json": 1024 * 1024, "consent.json": 64 * 1024, "sampler.json": 256 * 1024}
OPTIONAL_JSON_CAPS = {"players.json": 1024 * 1024}
MAX_PLAYERS_PER_FRAME = 150
MAX_FRAMES, MAX_SIDE, MAX_PIXELS = 30, 8192, 40_000_000
MIN_POINTS, MIN_MEAN_POINTS, MAX_RMS_M, MIN_FIT_POINTS = 4, 6.0, 1.5, 5
# Optional per-frame `fit` (the page's own homography): a cross-check only, our refit stays authoritative.
FIT_KEYS = {"model", "image_to_pitch_homography", "pitch_to_image_homography", "rms_m", "n_points", "n_points_used",
            "pitch_length_m", "pitch_width_m", "in_goal_depth_known", "mirrored", "status"}
FIT_REQUIRED = {"model", "image_to_pitch_homography", "rms_m", "n_points", "n_points_used", "pitch_length_m",
                "pitch_width_m", "in_goal_depth_known", "status"}
FIT_STATUSES = {"checked", "no_check_possible"}
FIT_MAX_DISAGREE_M, FIT_MAX_RMS_DIFF_M = 0.5, 0.1   # exported vs refit: pitch position of the clicks, and the RMS
FRAME_NAME = re.compile(r"^frames/(f[0-9]{1,9})\.jpg$")
SHA = re.compile(r"^[0-9a-f]{64}$")
SET_ID = "contributed"
LICENCE_NOTE = "contribution consent: training only; frames are not to be published"


class Rejected(Exception):
    def __init__(self, problems):
        problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(problems))
        self.problems = problems


# ------------------------------------------------------------------ step 1: the zip itself
def safe_name(name):
    if (not name or "\\" in name or ":" in name or name.startswith("/") or "\x00" in name
            or any(ord(c) < 32 for c in name)):
        return False
    return all(part not in ("", ".", "..") for part in name.rstrip("/").split("/"))


def finder_junk(name):
    """Metadata macOS adds when a folder is compressed; never read."""
    return name.startswith("__MACOSX/") or name.rsplit("/", 1)[-1] == ".DS_Store"


def wrapper_folder(names):
    """'folder/' when every entry sits inside one folder (Finder "Compress"), else ''."""
    tops = {n.split("/", 1)[0] for n in names}
    if len(tops) != 1 or not all("/" in n for n in names):
        return ""
    top = tops.pop()
    return "" if top == "frames" else top + "/"


def read_zip(path):
    """{name: bytes} after every structural check; never extracts to disk."""
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise Rejected(f"not a readable zip: {exc}")
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ENTRIES:
            raise Rejected(f"more than {MAX_ENTRIES} entries")
        names, files, total, packed = set(), {}, 0, 0
        wrapper = wrapper_folder([i.filename for i in infos if not finder_junk(i.filename)])
        for info in infos:
            name = info.filename
            if not safe_name(name):
                raise Rejected(f"unsafe entry name: {name!r}")
            if name in names:
                raise Rejected(f"duplicate entry: {name}")
            names.add(name)
            if finder_junk(name):
                continue
            name = name[len(wrapper):]
            if not name:
                continue  # the wrapping folder's own entry
            if info.flag_bits & 0x1:
                raise Rejected(f"encrypted entry: {name}")
            if stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK:
                raise Rejected(f"symlink entry: {name}")
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise Rejected(f"unsupported compression in {name}")
            if info.is_dir():
                if name != "frames/":
                    raise Rejected(f"unexpected folder: {name}")
                continue
            if name not in JSON_CAPS and name not in OPTIONAL_JSON_CAPS and not FRAME_NAME.match(name):
                raise Rejected(f"unexpected file: {name}")
            cap = JSON_CAPS.get(name, OPTIONAL_JSON_CAPS.get(name, MAX_ENTRY_BYTES))
            if info.file_size > cap:
                raise Rejected(f"{name} is larger than {cap} bytes")
            if info.file_size > RATIO_FLOOR_BYTES and info.file_size > MAX_RATIO * max(info.compress_size, 1):
                raise Rejected(f"{name}: compression ratio above {MAX_RATIO}:1")
            total += info.file_size
            packed += info.compress_size
            if total > MAX_TOTAL_BYTES:
                raise Rejected("total uncompressed size over 120 MB")
            with zf.open(info) as fh:
                data = fh.read(cap + 1)  # the header size is not trusted
            if len(data) > cap or len(data) != info.file_size:
                raise Rejected(f"{name}: real size differs from the declared size")
            files[name] = data
        if total > RATIO_FLOOR_BYTES and total > MAX_RATIO * max(packed, 1):
            raise Rejected(f"archive compression ratio above {MAX_RATIO}:1")
    missing = [n for n in JSON_CAPS if n not in files]
    if missing:
        raise Rejected(f"missing required file(s): {', '.join(missing)}")
    return files


# ------------------------------------------------------------------ step 2: content
def load_json(files, name):
    try:
        value = json.loads(files[name].decode("utf-8-sig"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except (ValueError, UnicodeDecodeError) as exc:
        raise Rejected(f"{name} is not valid JSON: {exc}")
    if not isinstance(value, dict):
        raise Rejected(f"{name} must be a JSON object")
    return value


def clean_text(value, limit, label, required=True, problems=None):
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()):
        problems.append(f"{label} must be {'non-empty ' if required else ''}text")
        return ""
    return "".join(c for c in value if c >= " " and c != "\x7f").strip()[:limit]


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def jpeg_size(data):
    """(width, height) from the first SOF marker without decoding, or None."""
    if data[:3] != b"\xff\xd8\xff":
        return None
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xFF, 0x01) or 0xD0 <= marker <= 0xD8:
            i += 2 if marker != 0xFF else 1
            continue
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", data[i + 5:i + 9])
            return width, height
        i += 2 + length
    return None


def check_consent(consent):
    problems = []
    allowed = {"schema", "contributor_handle", "contact", "filmer", "ground", "match_date", "pitch_length_m",
               "pitch_width_m", "licence_statement_version", "granted", "accepted_at"}
    if consent.get("schema") != SCHEMA:
        problems.append(f"consent.json schema must be {SCHEMA!r}")
    extra = set(consent) - allowed
    if extra:
        problems.append(f"consent.json unknown field(s): {sorted(extra)}")
    out = {"schema": SCHEMA,
           "contributor_handle": clean_text(consent.get("contributor_handle"), 80, "contributor_handle", True, problems),
           "contact": clean_text(consent.get("contact"), 200, "contact", False, problems),
           "filmer": clean_text(consent.get("filmer"), 200, "filmer", True, problems),
           "ground": clean_text(consent.get("ground"), 200, "ground", True, problems),
           "match_date": clean_text(consent.get("match_date"), 40, "match_date", False, problems),
           "licence_statement_version": clean_text(consent.get("licence_statement_version"), 40,
                                                   "licence_statement_version", True, problems),
           "accepted_at": clean_text(consent.get("accepted_at"), 40, "accepted_at", True, problems)}
    for key in ("pitch_length_m", "pitch_width_m"):
        if key in consent:
            v = consent[key]
            ok = (isinstance(v, dict) and set(v) <= {"known", "value"} and isinstance(v.get("known"), bool)
                  and (not v["known"] or (finite(v.get("value")) and v["value"] > 0)))
            if ok:
                out[key] = {"known": v["known"], "value": v.get("value") if v["known"] else None}
            else:
                problems.append(f"{key} must be {{known: bool, value: positive number when known}}")
    granted = consent.get("granted")
    if not (isinstance(granted, dict) and set(granted) == {"training", "publish_frames"}
            and all(isinstance(v, bool) for v in granted.values())):
        problems.append("granted must be {training: bool, publish_frames: bool}")
    elif granted["training"] is not True:
        problems.append("consent does not grant training use (granted.training must be true)")
    else:
        out["granted"] = {"training": True, "publish_frames": granted["publish_frames"]}
    if problems:
        raise Rejected(problems)
    return out


def clean_matrix(value, label, problems):
    """A 3x3 matrix of finite numbers that is not singular, as a list of float rows, or None (problem recorded)."""
    ok = (isinstance(value, list) and len(value) == 3 and all(isinstance(r, list) and len(r) == 3 for r in value)
          and all(finite(v) and abs(v) < 1e15 for r in value for v in r))
    if not ok:
        problems.append(f"{label} must be a 3x3 list of finite numbers")
        return None
    m = [[float(v) for v in r] for r in value]
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    scale = max(abs(v) for r in m for v in r)
    if scale == 0 or not math.isfinite(det) or abs(det) <= 1e-12 * scale ** 3:
        problems.append(f"{label} is singular")
        return None
    return m


def check_fit(fit, where, problems):
    """Validate the optional per-frame `fit` object (docs/CONTRIBUTION_FORMAT.md); returns a clean dict or None."""
    if fit is None:
        return None
    mine = []
    if not isinstance(fit, dict):
        problems.append(f"{where}: fit must be an object")
        return None
    if set(fit) - FIT_KEYS:
        mine.append(f"unknown field(s) {sorted(set(fit) - FIT_KEYS)}")
    if FIT_REQUIRED - set(fit):
        mine.append(f"missing field(s) {sorted(FIT_REQUIRED - set(fit))}")
    out = {}
    model = fit.get("model")
    if isinstance(model, str) and 1 <= len(model) <= 60 and model.isprintable():
        out["model"] = model
    else:
        mine.append("model must be short text")
    out["image_to_pitch_homography"] = clean_matrix(fit.get("image_to_pitch_homography"), "image_to_pitch_homography", mine)
    if fit.get("pitch_to_image_homography") is not None:
        out["pitch_to_image_homography"] = clean_matrix(fit["pitch_to_image_homography"], "pitch_to_image_homography", mine)
    rms = fit.get("rms_m")
    if rms is None or (finite(rms) and 0 <= rms <= 1000):
        out["rms_m"] = None if rms is None else float(rms)
    else:
        mine.append("rms_m must be null or a finite number between 0 and 1000")
    n, used = fit.get("n_points"), fit.get("n_points_used")
    if all(isinstance(v, int) and not isinstance(v, bool) for v in (n, used)) and 0 <= used <= n <= 120:
        out["n_points"], out["n_points_used"] = n, used
    else:
        mine.append("n_points and n_points_used must be whole numbers, 0 <= used <= n <= 120")
    for key, low, high in (("pitch_length_m", 20, 300), ("pitch_width_m", 20, 200)):
        v = fit.get(key)
        if finite(v) and low <= v <= high:
            out[key] = float(v)
        else:
            mine.append(f"{key} must be a finite number between {low} and {high}")
    for key in ("in_goal_depth_known", "mirrored"):
        if key in fit:
            if isinstance(fit[key], bool):
                out[key] = fit[key]
            else:
                mine.append(f"{key} must be true or false")
        elif key == "in_goal_depth_known":
            mine.append("in_goal_depth_known must be true or false")
    if fit.get("status") in FIT_STATUSES:
        out["status"] = fit["status"]
    else:
        mine.append(f"status must be one of {sorted(FIT_STATUSES)}")
    problems += [f"{where}: fit: {m}" for m in mine]
    return None if mine else out


def check_labels(labels, files, catalog):
    """Returns clean frame records (with decoded image) or raises Rejected with every problem found."""
    import cv2
    import numpy as np
    problems = []
    if labels.get("schema") != SCHEMA:
        problems.append(f"labels.json schema must be {SCHEMA!r}")
    if set(labels) - {"schema", "tool_version", "frames"}:
        problems.append(f"labels.json unknown field(s): {sorted(set(labels) - {'schema', 'tool_version', 'frames'})}")
    tool_version = clean_text(labels.get("tool_version"), 80, "tool_version", True, problems)
    frames = labels.get("frames")
    if not isinstance(frames, list) or not 1 <= len(frames) <= MAX_FRAMES:
        raise Rejected(problems + [f"frames must be a list of 1-{MAX_FRAMES} entries"])
    out, ids, indexes, hashes = [], set(), set(), {}
    frame_keys = {"frame_id", "time_seconds", "width", "height", "image_sha256", "points", "position_unknown_points",
                  "skipped", "skip_reason", "fit"}
    for n, frame in enumerate(frames, 1):
        where = f"frame {n}"
        if not isinstance(frame, dict):
            problems.append(f"{where}: must be an object")
            continue
        fid = frame.get("frame_id")
        if not isinstance(fid, str) or not re.fullmatch(r"f[0-9]{1,9}", fid):
            problems.append(f"{where}: frame_id must look like f1234")
            continue
        where = f"frame {fid}"
        if set(frame) - frame_keys:
            problems.append(f"{where}: unknown field(s) {sorted(set(frame) - frame_keys)}")
        if fid in ids or int(fid[1:]) in indexes:
            problems.append(f"{where}: duplicate frame id")
            continue
        ids.add(fid)
        indexes.add(int(fid[1:]))
        seconds, skipped = frame.get("time_seconds"), frame.get("skipped", False)
        if not finite(seconds) or seconds < 0:
            problems.append(f"{where}: time_seconds must be a finite number >= 0")
        if not isinstance(skipped, bool):
            problems.append(f"{where}: skipped must be true or false")
            skipped = False
        reason = clean_text(frame.get("skip_reason", ""), 300, f"{where} skip_reason", False, problems)
        declared = frame.get("image_sha256")
        data = files.get(f"frames/{fid}.jpg")
        if data is None:
            problems.append(f"{where}: frames/{fid}.jpg is missing")
            continue
        if not isinstance(declared, str) or not SHA.match(declared) or hashlib.sha256(data).hexdigest() != declared:
            problems.append(f"{where}: image_sha256 does not match the image")
            continue
        if declared in hashes:
            problems.append(f"{where}: same image as {hashes[declared]}")
            continue
        hashes[declared] = fid
        size = jpeg_size(data)
        w, h = frame.get("width"), frame.get("height")
        if size is None:
            problems.append(f"{where}: not a JPEG")
            continue
        if size[0] > MAX_SIDE or size[1] > MAX_SIDE or size[0] * size[1] > MAX_PIXELS:
            problems.append(f"{where}: image dimensions too large")
            continue
        if (w, h) != size or isinstance(w, bool) or isinstance(h, bool):
            problems.append(f"{where}: declared {w}x{h} but the JPEG is {size[0]}x{size[1]}")
            continue
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (h, w):
            problems.append(f"{where}: JPEG does not decode at {w}x{h}")
            continue
        points, pproblems = [], []
        seen = set()
        for list_key, want_known in (("points", True), ("position_unknown_points", False)):
            items = frame.get(list_key, [])
            if not isinstance(items, list) or len(items) > 120:
                pproblems.append(f"{list_key} must be a list")
                continue
            for p in items:
                allowed = {"name", "pixel", "obstructed"} if want_known else {"name", "pixel"}
                if not isinstance(p, dict) or set(p) - allowed or "name" not in p or "pixel" not in p:
                    pproblems.append(f"{list_key}: unexpected structure")
                    continue
                name, pixel = p["name"], p["pixel"]
                entry = catalog.get(name) if isinstance(name, str) else None
                if entry is None:
                    pproblems.append(f"{list_key}: {str(name)[:60]!r} is not in the point catalog")
                    continue
                if (entry["pitch"] is not None) != want_known:
                    pproblems.append(f"{name} belongs in {'position_unknown_points' if want_known else 'points'}")
                    continue
                if name in seen:
                    pproblems.append(f"duplicate point {name}")
                    continue
                seen.add(name)
                if not (isinstance(pixel, dict) and set(pixel) == {"x", "y"} and finite(pixel["x"]) and finite(pixel["y"])
                        and 0 <= pixel["x"] < w and 0 <= pixel["y"] < h):
                    pproblems.append(f"{name}: pixel must be finite and inside the {w}x{h} image")
                    continue
                obstructed = p.get("obstructed", False)
                if not isinstance(obstructed, bool):
                    pproblems.append(f"{name}: obstructed must be true or false")
                    continue
                points.append({"name": name, "pixel": {"x": float(pixel["x"]), "y": float(pixel["y"])},
                               "obstructed": obstructed, "_known": want_known})
        problems += [f"{where}: {m}" for m in pproblems]
        fit = check_fit(frame.get("fit"), where, problems)
        out.append({"frame_id": fid, "frame_index": int(fid[1:]), "time_seconds": float(seconds) if finite(seconds) else 0.0,
                    "width": w, "height": h, "jpeg": data, "image": image, "image_sha256": declared,
                    "points": points, "skipped": skipped, "skip_reason": reason, "fit": fit})
    if problems:
        raise Rejected(problems)
    unused = sorted(n for n in files if n.startswith("frames/") and n[7:-4] not in ids)
    if unused:
        raise Rejected([f"image without a labels.json entry: {n}" for n in unused])
    if not any(not f["skipped"] and sum(p["_known"] for p in f["points"]) >= MIN_POINTS for f in out):
        raise Rejected(f"no usable frame (needs {MIN_POINTS}+ points with a known position and not skipped)")
    return tool_version, out


def check_players(players, frames):
    """Clean copy of the optional players.json. Model output nobody checked stays marked 'unreviewed'."""
    if players.get("schema") != "players-v1" or set(players) != {"schema", "model", "teams", "frames"}:
        raise Rejected("players.json must be {schema: 'players-v1', model, teams, frames}")
    problems = []
    model = players["model"]
    if model is not None and not (isinstance(model, dict) and set(model) == {"name", "confidence_threshold", "nms_iou"}
                                  and isinstance(model["name"], str) and finite(model["confidence_threshold"])
                                  and finite(model["nms_iou"])):
        problems.append("players.json model must be null or {name, confidence_threshold, nms_iou}")
    teams, clean_teams = players["teams"], {}
    for key in ("A", "B"):
        team = teams.get(key) if isinstance(teams, dict) else None
        rgb = team.get("shirt_rgb") if isinstance(team, dict) else None
        if not isinstance(team, dict) or set(team) != {"name", "shirt_rgb"} or not (rgb is None or (
                isinstance(rgb, list) and len(rgb) == 3 and all(finite(v) and 0 <= v <= 255 for v in rgb))):
            problems.append(f"players.json teams.{key} must be {{name, shirt_rgb: null or [r, g, b]}}")
            continue
        clean_teams[key] = {"name": clean_text(team["name"], 60, f"team {key} name", False, problems), "shirt_rgb": rgb}
    sizes = {f["frame_id"]: (f["width"], f["height"]) for f in frames}
    rows, seen = players["frames"], set()
    if not isinstance(rows, list) or len(rows) > MAX_FRAMES:
        raise Rejected(problems + ["players.json frames must be a list"])
    keys = {"source", "team", "suggested_team", "review", "feet", "box", "confidence", "model_class"}
    for row in rows:
        fid = row.get("frame_id") if isinstance(row, dict) else None
        if (not isinstance(fid, str) or fid not in sizes or fid in seen
                or set(row) != {"frame_id", "reviewed", "detection", "players"}):
            problems.append("players.json: every entry needs exactly frame_id (once, in labels.json), reviewed, detection, players")
            continue
        seen.add(fid)
        w, h = sizes[fid]
        where = f"players.json {fid}"
        detection = row["detection"]
        if not isinstance(row["reviewed"], bool) or not (detection is None or (
                isinstance(detection, dict) and set(detection) == {"off_pitch_dropped"}
                and isinstance(detection["off_pitch_dropped"], int))):
            problems.append(f"{where}: bad reviewed or detection")
        if not isinstance(row["players"], list) or len(row["players"]) > MAX_PLAYERS_PER_FRAME:
            problems.append(f"{where}: players must be a list of at most {MAX_PLAYERS_PER_FRAME}")
            continue

        def inside(x, y):
            return finite(x) and finite(y) and 0 <= x <= w and 0 <= y <= h

        for p in row["players"]:
            if not isinstance(p, dict) or set(p) != keys:
                problems.append(f"{where}: unexpected player structure")
                break
            feet, box, source, review = p["feet"], p["box"], p["source"], p["review"]
            ok = (source in ("detected", "manual") and p["team"] in ("A", "B", "referee", None)
                  and p["suggested_team"] in ("A", "B", None)
                  and isinstance(feet, dict) and set(feet) == {"x", "y"} and inside(feet["x"], feet["y"]))
            if source == "manual":
                ok = ok and review == "added" and box is None and p["confidence"] is None and p["model_class"] is None
            else:
                ok = (ok and review in ("unreviewed", "confirmed", "changed", "removed")
                      and isinstance(box, list) and len(box) == 4 and inside(box[0], box[1]) and inside(box[2], box[3])
                      and finite(p["confidence"]) and 0 <= p["confidence"] <= 1 and p["model_class"] in ("player", "referee")
                      and not (row["reviewed"] is True and review == "unreviewed"))
            if not ok:
                problems.append(f"{where}: invalid player entry")
                break
    if problems:
        raise Rejected(problems)
    return {"schema": "players-v1", "model": model, "teams": clean_teams, "frames": rows}


def player_counts(players):
    everyone = [p for f in players["frames"] for p in f["players"]]
    return {"frames_reviewed": sum(f["reviewed"] for f in players["frames"]),
            **{key: sum(p["review"] == key for p in everyone)
               for key in ("confirmed", "changed", "added", "removed", "unreviewed")}}


# ------------------------------------------------------------------ step 3: quality report
def refit(points, catalog, min_points):
    """Our own pixel->pitch homography from the clicks: (matrix, src pixels, dst metres), or None."""
    import cv2
    import numpy as np
    from videoanalyst.pitch_geometry import explicit_landmark_points
    usable = [p for p in points if p["_known"] and catalog[p["name"]]["kind"] != "dead_ball"]
    if len(usable) < min_points:
        return None
    landmarks = explicit_landmark_points([p["name"] for p in usable])
    src = np.array([[p["pixel"]["x"], p["pixel"]["y"]] for p in usable], np.float64)
    dst = np.array([[l.pitch_x, l.pitch_y] for l in landmarks], np.float64)
    matrix, _ = cv2.findHomography(src, dst, 0)
    if matrix is None or not np.all(np.isfinite(matrix)):
        return None
    return matrix, src, dst


def homography_rms(points, catalog):
    """RMS pixel->pitch fit residual in metres over non-dead-ball points, or None when < 5 such points."""
    import cv2
    import numpy as np
    found = refit(points, catalog, MIN_FIT_POINTS)
    if found is None:
        return None
    matrix, src, dst = found
    mapped = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    if not np.all(np.isfinite(mapped)):
        return None
    return float(math.sqrt(float(np.mean(np.sum((mapped - dst) ** 2, axis=1)))))


def compare_fit(frame, catalog):
    """Cross-check the exported fit against our refit from the same clicks. Our refit stays authoritative."""
    import cv2
    import numpy as np
    fit = frame["fit"]
    found = refit(frame["points"], catalog, MIN_POINTS)
    row = {"present": True, "status": fit["status"], "rms_declared_m": fit["rms_m"], "agrees": None,
           "max_disagreement_m": None, "tolerance_m": FIT_MAX_DISAGREE_M}
    if found is None:
        return row
    matrix, src, _ = found
    theirs = np.array(fit["image_to_pitch_homography"], np.float64)
    here = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    there = cv2.perspectiveTransform(src.reshape(-1, 1, 2), theirs).reshape(-1, 2)
    gap = np.linalg.norm(here - there, axis=1)
    row["max_disagreement_m"] = round(float(np.max(gap)), 3) if np.all(np.isfinite(gap)) else None
    row["agrees"] = bool(row["max_disagreement_m"] is not None and row["max_disagreement_m"] <= FIT_MAX_DISAGREE_M)
    refit_rms = homography_rms(frame["points"], catalog)
    row["rms_refit_m"] = None if refit_rms is None else round(refit_rms, 3)
    if fit["rms_m"] is not None and refit_rms is not None and abs(fit["rms_m"] - refit_rms) > FIT_MAX_RMS_DIFF_M:
        row["agrees"] = False
    return row


def quality_report(frames, catalog, intake_id):
    rows, flags = [], []
    for f in frames:
        known = sum(p["_known"] for p in f["points"])
        rms = None if f["skipped"] else homography_rms(f["points"], catalog)
        problems = []
        if f["skipped"]:
            status = "skipped"
        elif known < MIN_POINTS:
            status, problems = "unusable", [f"only {known} points with a known position (need {MIN_POINTS})"]
        else:
            status = "usable"
            if rms is not None and rms > MAX_RMS_M:
                problems.append(f"high homography residual {rms:.2f} m (limit {MAX_RMS_M} m)")
        row = {"frame_id": f["frame_id"], "status": status, "n_points": len(f["points"]),
               "n_known_position": known, "n_obstructed": sum(p["obstructed"] for p in f["points"]),
               "fit_rms_m": None if rms is None else round(rms, 3), "flags": problems}
        if f.get("fit") is not None:
            row["exported_fit"] = {"present": True, "agrees": None} if status != "usable" else compare_fit(f, catalog)
            if row["exported_fit"]["agrees"] is False:
                problems.append("the page's exported fit disagrees with our refit (max "
                                f"{row['exported_fit']['max_disagreement_m']} m, tolerance {FIT_MAX_DISAGREE_M} m)")
        rows.append(row)
        flags += [f"{f['frame_id']}: {m}" for m in problems]
    usable = [r for r in rows if r["status"] == "usable"]
    mean = sum(r["n_points"] for r in usable) / len(usable)
    if mean <= MIN_MEAN_POINTS:
        flags.append(f"mean points per usable frame is {mean:.2f}; policy wants more than {MIN_MEAN_POINTS:g}")
    return {"schema": "contribution-intake-report-v1", "intake_id": intake_id,
            "policy": {"min_points_per_frame": MIN_POINTS, "mean_points_must_exceed": MIN_MEAN_POINTS,
                       "max_fit_rms_m": MAX_RMS_M, "fit_needs_points": MIN_FIT_POINTS},
            "frames_total": len(rows), "frames_usable": len(usable),
            "frames_skipped": sum(r["status"] == "skipped" for r in rows),
            "frames_unusable": sum(r["status"] == "unusable" for r in rows),
            "mean_points_per_usable_frame": round(mean, 2), "frames": rows, "flags": flags,
            "review_status": "needs_review" if flags else "ok"}


# ------------------------------------------------------------------ step 4/5: load into the app root
def intake_paths(root, match_id):
    return {"match": root / "matches" / match_id, "drafts": root / "drafts" / match_id,
            "corpus": root / "corpora" / f"{match_id}.manual-anchors.json",
            "applies": root / "applies" / f"{match_id}.jsonl", "backups": root / "backups" / "corpus" / match_id}


def already_ingested(ctx, match_id):
    from videoanalyst.labeling_app.registry import load_registry
    return match_id in load_registry(ctx)["matches"] or (ctx.match_dir(match_id) / "intake-report.json").exists()


def load_into_root(ctx, role, match_id, zip_sha, zip_size, consent, labels_raw, sampler_raw, tool_version, frames, report,
                   players=None):
    from videoanalyst.labeling_app.apply import apply_match
    from videoanalyst.labeling_app.common import now_iso, read_json_file, write_json
    from videoanalyst.labeling_app.drafts import save_draft, submit_draft
    from videoanalyst.labeling_app.frames import clean_set_fields, frame_id_for, write_exporter_manifest, write_png
    from videoanalyst.labeling_app.registry import add_set, create_match
    unknown = "unknown"
    notes = (f"Contributor intake {zip_sha}. Handle: {consent['contributor_handle']}. "
             f"Match date: {consent['match_date'] or unknown}. Declared pitch: "
             f"{consent.get('pitch_length_m', {}).get('value') or unknown} x "
             f"{consent.get('pitch_width_m', {}).get('value') or unknown} m (not used; catalog is 100x70). "
             f"Review status: {report['review_status']}. {LICENCE_NOTE}.")
    first = frames[0]
    video = {"path": f"contributor_supplied/{match_id}", "size_bytes": zip_size, "sha256": zip_sha,
             "sha256_source": "contribution zip", "width": first["width"], "height": first["height"], "fps": 0.0,
             "frame_count": 0, "contributor_supplied": True,
             "note": "no local video; frames came from the contributor's own footage"}
    create_match(ctx, {"id": match_id, "filmer": consent["filmer"], "ground": consent["ground"], "role": role,
                       "notes": notes[:1000], "pitch_length_m": unknown, "pitch_width_m": unknown,
                       "in_goal_depth_a_m": unknown, "in_goal_depth_b_m": unknown}, video=video)
    folder = ctx.frames_dir(match_id) / SET_ID
    records, status = [], {r["frame_id"]: r["status"] for r in report["frames"]}
    for f in sorted(frames, key=lambda f: f["frame_index"]):
        name = f"t{f['time_seconds']:010.2f}-f{f['frame_index']:06d}.png"
        digest = write_png(folder / name, f["image"])
        records.append({"frame_id": frame_id_for(f["frame_index"]), "frame_index": f["frame_index"],
                        "time_seconds": f["time_seconds"], "width": f["width"], "height": f["height"],
                        "visibility": "open", "origin": "contributor_supplied", "image": f"{SET_ID}/{name}",
                        "image_sha256": digest, "source_jpeg_sha256": f["image_sha256"],
                        "read": {"method": "contributor_supplied_jpeg_decoded_to_png"}})
    fields = clean_set_fields({"set_id": SET_ID, "label": "Contributor frames",
                               "purpose": "Frames labelled by the contributor in the browser tool",
                               "restrictions": [LICENCE_NOTE]})
    add_set(ctx, match_id, {**fields, "kind": "contributor_supplied", "frames": records})
    write_exporter_manifest(ctx, match_id)
    by_id = {r["frame_id"]: r for r in records}
    for f in frames:
        rec = by_id[frame_id_for(f["frame_index"])]
        usable = status[f["frame_id"]] == "usable"
        points = [{"name": p["name"], "pixel": p["pixel"], "obstructed": p["obstructed"]} for p in f["points"]]
        reason = f["skip_reason"] or "skipped by contributor" if f["skipped"] else "fewer than 4 points with a known position"
        saved = save_draft(ctx, match_id, SET_ID, rec["frame_id"], {
            "points": points if usable else [], "pitch_usable": True if usable else False,
            "unusable_reason": "" if usable else reason, "seconds_delta": 0, "base_revision": 0,
            "image_sha256": rec["image_sha256"]})
        submit_draft(ctx, match_id, SET_ID, rec["frame_id"], {"base_revision": saved["draft"]["revision"]})
    result = apply_match(ctx, match_id, {"confirm": True})
    corpus = read_json_file(ctx.corpus_path(match_id))
    corpus["intake"] = {"intake_id": zip_sha, "review_status": report["review_status"], "flags": report["flags"],
                        "contributor_handle": consent["contributor_handle"], "tool_version": tool_version,
                        "licence_statement_version": consent["licence_statement_version"],
                        "granted": consent["granted"], "ingested_at": now_iso()}
    write_json(ctx.corpus_path(match_id), corpus)
    keep = ctx.match_dir(match_id)
    (keep / "contribution" / "frames").mkdir(parents=True, exist_ok=True)
    (keep / "contribution" / "labels.json").write_bytes(labels_raw)
    (keep / "contribution" / "sampler.json").write_bytes(sampler_raw)
    write_json(keep / "contribution" / "consent.json", consent)
    if players is not None:  # kept beside the clicks; not merged into the pitch corpus
        write_json(keep / "contribution" / "players.json", players)
    for f in frames:
        (keep / "contribution" / "frames" / f"{f['frame_id']}.jpg").write_bytes(f["jpeg"])
    write_json(keep / "intake-report.json", {**report, "match_id": match_id, "role": role, "apply": result})
    return result


def rollback(ctx, match_id, registry_before):
    for key, path in intake_paths(ctx.root, match_id).items():
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()
    if registry_before is None:
        ctx.registry_path.unlink(missing_ok=True)
    else:
        ctx.registry_path.write_bytes(registry_before)


def ingest(zip_path, root, role="train", dry_run=False):
    from videoanalyst.labeling_app.common import AppError, Context
    from videoanalyst.labeling_app.registry import ROLES, catalog_for
    if role not in ROLES:
        raise Rejected(f"role must be one of {ROLES}")
    zip_path = Path(zip_path)
    zip_bytes = zip_path.read_bytes()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    match_id = f"contrib-{zip_sha[:16]}"
    ctx = Context(root, Path(root))
    files = read_zip(zip_path)
    consent = check_consent(load_json(files, "consent.json"))
    try:
        sampler_raw = files["sampler.json"]
        json.loads(sampler_raw.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError):
        raise Rejected("sampler.json is not valid JSON")
    catalog = catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}})
    tool_version, frames = check_labels(load_json(files, "labels.json"), files, catalog)
    report = quality_report(frames, catalog, zip_sha)
    players = check_players(load_json(files, "players.json"), frames) if "players.json" in files else None
    if players is not None:
        report["players"] = player_counts(players)
    if Path(root).exists() and (Path(root) / "registry.json").exists() and already_ingested(ctx, match_id):
        return {"status": "already_ingested", "match_id": match_id, "intake_id": zip_sha}
    if dry_run:
        return {"status": "dry_run_ok", "match_id": match_id, "role": role, "report": report}
    before = ctx.registry_path.read_bytes() if ctx.registry_path.is_file() else None
    ctx.root.mkdir(parents=True, exist_ok=True)
    try:
        result = load_into_root(ctx, role, match_id, zip_sha, len(zip_bytes), consent, files["labels.json"], sampler_raw,
                                tool_version, frames, report, players)
    except (AppError, OSError) as exc:
        rollback(ctx, match_id, before)
        raise Rejected(f"could not load into the registry (rolled back): {getattr(exc, 'message', exc)} "
                       f"{getattr(exc, 'details', '') or ''}")
    except Exception:
        rollback(ctx, match_id, before)
        raise
    return {"status": "ingested", "match_id": match_id, "role": role, "intake_id": zip_sha,
            "review_status": report["review_status"], "flags": report["flags"], "apply": result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("zip", type=Path)
    parser.add_argument("--root", type=Path, required=True, help="labeling-app root to load into (no default, on purpose)")
    parser.add_argument("--role", choices=("train", "test_holdout"), default="train")
    parser.add_argument("--dry-run", action="store_true", help="validate and report; write nothing")
    args = parser.parse_args(argv)
    try:
        result = ingest(args.zip, args.root, args.role, args.dry_run)
    except Rejected as exc:
        print(json.dumps({"status": "rejected", "problems": exc.problems}, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 3 if result["status"] == "already_ingested" else 0


if __name__ == "__main__":
    sys.exit(main())
