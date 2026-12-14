"""Append-only ledger and round config for the detector loop (docs/DETECTOR_RUBRIC.md, DRAFT: sections 1, 3, 4, 5).

One JSON object per line. Lines are only ever appended; each holds the sha256 of the line before it, so an edited,
removed or reordered line is detected (cutting lines off the END is not; commit or copy the head hash for that).
No default path and no command line: the caller names every file. The sealed-use rule holds per ledger file, so one
project must use one ledger.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .detection_testset import _write, sha256_text

ROUND_CONFIG_SCHEMA = "detector-round-config-v1"
# Rubric section 5 "Round config". dict = required nested keys; None = any non-empty value.
INFERENCE_FIELDS = ("image_size", "confidence", "nms_iou", "agnostic_nms", "max_detections", "class_mapping", "tiling",
                    "device", "threads", "library_versions")
ROUND_CONFIG_FIELDS = {
    "rubric_version": None, "grid_version": None, "loop_id": None, "round": None, "attempt": None, "hypothesis": None,
    "one_change": None, "parent_dataset_sha256": None, "parent_weights_sha256": None, "baseline_id": None,
    "baseline_weights_sha256": None, "training_manifest_sha256": None, "training_zip_sha256": None,
    "starting_weights_sha256": None,
    "training": {k: None for k in ("script_sha256", "image_size", "epochs", "batch", "patience", "seed",
                                   "deterministic", "library_versions")},
    "checkpoint_rule": None, "inference": {k: None for k in INFERENCE_FIELDS}, "testsets": None, "split": None,
    # Same names as the on-pitch filter report, so it can be compared with the limits file's "filter" block.
    "filter": {"filter_version": None, "calibration_sha256": None,
               "config": {k: None for k in ("band_half_width_m", "cut_off_rule", "cut_off_margin_px",
                                            "unmatched_in_band", "uncalibrated_frames", "count_conf", "ground_point",
                                            "ball_filtered")}},
    "limits_sha256": None, "primary_measure": None, "bootstrap": {"seed": None, "draws": None},
    "approval_references": None}
TESTSET_FIELDS = ("testset_id", "manifest_sha256", "ground_truth_sha256")
SEALED_IDENTITY_HASHES = ("challenger_weights_sha256", "baseline_weights_sha256", "inference_config_sha256",
                          "calibration_sha256", "limits_sha256")
SEALED_IDENTITY_MAPS = ("testset_manifest_sha256", "ground_truth_sha256")  # {testset id: sha256}
SEALED_OUTCOMES = ("confirmed", "not_confirmed", "not_measurable")
CALL_FIELDS = ("loop_id", "round", "attempt", "challenger_id", "challenger_weights_sha256", "baseline_id",
               "baseline_weights_sha256", "split", "input_hashes")


class LedgerError(ValueError):
    pass


class SealedUseRefused(LedgerError):
    pass


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _require_sha(value, name):
    if not _is_sha(value):
        raise LedgerError(f"{name} must be a lower-case sha256")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


# ---------------------------------------------------------------- the file

def read_entries(path):
    """All entries, with the hash chain checked. A missing file is an empty ledger."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if raw and not raw.endswith(b"\n"):
        raise LedgerError(f"{path}: the last line is incomplete")
    entries, previous = [], None
    for number, line in enumerate(raw.split(b"\n")[:-1], 1):
        try:
            entry = json.loads(line)
            ok = entry["seq"] == number and entry["prev_sha256"] == previous
        except (ValueError, KeyError, TypeError) as exc:
            raise LedgerError(f"{path}: line {number} is not a ledger entry") from exc
        if not ok:
            raise LedgerError(f"{path}: line {number} breaks the chain (edited, removed or reordered)")
        entries.append(entry)
        previous = hashlib.sha256(line).hexdigest()
    return entries


@contextmanager
def _locked(path, timeout=10.0):
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):  # Windows reports a lock being removed as PermissionError
            if time.monotonic() > deadline:
                raise LedgerError(f"{lock} exists; another writer, or a crashed one (check, then delete it)")
            time.sleep(0.02)
    try:
        yield
    finally:
        os.close(handle)
        lock.unlink()


def _write_line(path, entries, kind, data):
    previous = None
    if entries:
        last = Path(path).read_bytes().replace(b"\r\n", b"\n").split(b"\n")[-2]
        previous = hashlib.sha256(last).hexdigest()
    entry = {"seq": len(entries) + 1, "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "kind": kind, "prev_sha256": previous, "data": data}
    line = _canonical(entry)
    with open(path, "ab") as handle:
        handle.write(line + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    return entry


def append_entry(path, kind, data, guard=None):
    """Append one line. guard(entries), run under the same lock, may raise to stop the append."""
    _canonical(data)  # refuse NaN or unserialisable data before touching the file
    with _locked(path):
        entries = read_entries(path)
        if guard:
            guard(entries)
        return _write_line(path, entries, kind, data)


def _of_kind(entries, kind):
    return [e for e in entries if e["kind"] == kind]


# ---------------------------------------------------------------- round config

def _check_fields(value, spec, where):
    if not isinstance(value, dict):
        raise LedgerError(f"{where} must be an object")
    missing, extra = sorted(set(spec) - set(value)), sorted(set(value) - set(spec))
    if missing or extra:
        raise LedgerError(f"{where}: missing {missing}, unknown {extra}")
    for key, nested in spec.items():
        if nested is not None:
            _check_fields(value[key], nested, f"{where}.{key}")
        elif value[key] is None or (isinstance(value[key], (str, dict)) and not value[key]):
            raise LedgerError(f"{where}.{key} is empty")


def validate_round_config(config):
    config = dict(config)
    if config.pop("schema", None) != ROUND_CONFIG_SCHEMA:
        raise LedgerError(f"round config schema must be {ROUND_CONFIG_SCHEMA}")
    _check_fields(config, ROUND_CONFIG_FIELDS, "round config")
    for name in ("parent_dataset_sha256", "parent_weights_sha256", "baseline_weights_sha256",
                 "training_manifest_sha256", "training_zip_sha256", "starting_weights_sha256", "limits_sha256"):
        _require_sha(config[name], name)
    _require_sha(config["training"]["script_sha256"], "training.script_sha256")
    _require_sha(config["filter"]["calibration_sha256"], "filter.calibration_sha256")
    for name in ("round", "attempt"):
        if isinstance(config[name], bool) or not isinstance(config[name], int) or config[name] < 1:
            raise LedgerError(f"{name} must be a positive integer")
    if config["split"] != "open":
        raise LedgerError("a loop round reads only the open split (P6)")
    if not isinstance(config["testsets"], list) or not config["testsets"]:
        raise LedgerError("testsets must be a non-empty list")
    for testset in config["testsets"]:
        _check_fields(testset, {k: None for k in TESTSET_FIELDS}, "testsets[]")
        for name in TESTSET_FIELDS[1:]:
            _require_sha(testset[name], f"testsets[].{name}")
    if not isinstance(config["approval_references"], list):  # may be empty: the upload approval can come later
        raise LedgerError("approval_references must be a list")


def write_round_config(config, config_path, ledger_path):
    """Write the config to a NEW file and log its hash. One config per loop, round and attempt."""
    validate_round_config(config)
    _canonical(config)
    config_path = Path(config_path)
    key = {k: config[k] for k in ("loop_id", "round", "attempt")}

    def unused(entries):
        if config_path.exists():
            raise LedgerError(f"{config_path} exists; a round config is never overwritten")
        if any(all(e["data"][k] == v for k, v in key.items()) for e in _of_kind(entries, "round_config")):
            raise LedgerError(f"the ledger already has a round config for {key}")

    with _locked(ledger_path):
        entries = read_entries(ledger_path)
        unused(entries)
        _write(config_path, config)
        digest = sha256_text(config_path)
        _write_line(ledger_path, entries, "round_config",
                    {**key, "config_sha256": digest, "config_path": config_path.as_posix(),
                     "limits_sha256": config["limits_sha256"]})
    return digest


# ---------------------------------------------------------------- P1 and P12 lines

def record_limits(ledger_path, limits_sha256, grid_version):
    _require_sha(limits_sha256, "limits_sha256")
    return append_entry(ledger_path, "limits_frozen", {"limits_sha256": limits_sha256, "grid_version": grid_version})


def record_baseline(ledger_path, baseline_id, baseline_record_sha256, baseline_weights_sha256):
    _require_sha(baseline_record_sha256, "baseline_record_sha256")
    _require_sha(baseline_weights_sha256, "baseline_weights_sha256")
    return append_entry(ledger_path, "baseline_record",
                        {"baseline_id": baseline_id, "baseline_record_sha256": baseline_record_sha256,
                         "baseline_weights_sha256": baseline_weights_sha256})


def record_freeze(ledger_path, model_id, *, weights_sha256, inference_config_sha256, dataset_manifest_sha256):
    data = {"model_id": model_id, "weights_sha256": weights_sha256,
            "inference_config_sha256": inference_config_sha256, "dataset_manifest_sha256": dataset_manifest_sha256}
    for name, value in data.items():
        if name != "model_id":
            _require_sha(value, name)
    return append_entry(ledger_path, "freeze", data)


def record_predictions(ledger_path, model_id, predictions_sha256):
    """predictions_sha256: {testset id: sha256 of the saved predictions file}."""
    if not predictions_sha256:
        raise LedgerError("no prediction hashes given")
    for testset_id, value in predictions_sha256.items():
        _require_sha(value, f"predictions_sha256[{testset_id}]")
    return append_entry(ledger_path, "predictions", {"model_id": model_id, "predictions_sha256": dict(predictions_sha256)})


def _check(status, evidence):
    return {"status": status, "evidence": evidence}


def check_p1(entries, call_seq, model_id, *, weights_sha256, inference_config_sha256, dataset_manifest_sha256,
             predictions_sha256):
    """Compare what the scoring call (ledger line call_seq) used with the lines written before it."""
    used = {"weights_sha256": weights_sha256, "inference_config_sha256": inference_config_sha256,
            "dataset_manifest_sha256": dataset_manifest_sha256}
    before = [e for e in entries if e["seq"] < call_seq and e["data"].get("model_id") == model_id]
    predictions = _of_kind(before, "predictions")
    if not predictions:
        return _check("invalid", f"no predictions line for {model_id} before scoring call line {call_seq}")
    last = predictions[-1]
    freezes = [e for e in _of_kind(before, "freeze") if e["seq"] < last["seq"]]
    if not freezes:
        return _check("invalid", f"no freeze line for {model_id} before its predictions line {last['seq']}")
    freeze = freezes[-1]
    wrong = [k for k, v in used.items() if freeze["data"][k] != v]
    if last["data"]["predictions_sha256"] != dict(predictions_sha256):
        wrong.append("predictions_sha256")
    if wrong:
        return _check("disqualified", f"hash mismatch against lines {freeze['seq']} and {last['seq']}: {wrong}")
    return _check("pass", f"freeze line {freeze['seq']}, predictions line {last['seq']}, scoring line {call_seq}")


def check_p12(entries, model_id, *, loop_id, round_number, attempt, limits_sha256, baseline_record_sha256):
    """The challenger's ledger line is the EARLIEST of its round config and its first freeze line."""
    configs = [e for e in _of_kind(entries, "round_config")
               if (e["data"]["loop_id"], e["data"]["round"], e["data"]["attempt"]) == (loop_id, round_number, attempt)]
    own = configs + [e for e in _of_kind(entries, "freeze") if e["data"]["model_id"] == model_id]
    if not own:
        return _check("invalid", f"no ledger line for challenger {model_id}")
    first = min(e["seq"] for e in own)
    problems = []
    for kind, key, expected in (("limits_frozen", "limits_sha256", limits_sha256),
                                ("baseline_record", "baseline_record_sha256", baseline_record_sha256)):
        earlier = [e for e in _of_kind(entries, kind) if e["seq"] < first]
        if not earlier:
            problems.append(f"no {kind} line before challenger line {first}")
        elif earlier[-1]["data"][key] != expected:
            problems.append(f"{key} differs from line {earlier[-1]['seq']}")
    problems += [f"round config line {e['seq']} names another limits file" for e in configs
                 if e["data"]["limits_sha256"] != limits_sha256]
    if problems:
        return _check("invalid", "; ".join(problems))
    return _check("pass", f"limits and baseline lines predate challenger line {first}")


# ---------------------------------------------------------------- scoring calls

class ScoringCall:
    def __init__(self, seq):
        self.seq, self.invalid_reasons, self.verdict = seq, [], None

    def mark_invalid(self, reason):
        self.invalid_reasons.append(str(reason))


@contextmanager
def scoring_call(ledger_path, call, sealed_use_seq=None):
    """Log a call BEFORE any scoring starts, and log how it ended: completed or invalid, repeats included.
    Read ground truth only inside this block. An exception is logged, then raised again."""
    if sorted(call) != sorted(CALL_FIELDS):
        raise LedgerError(f"a scoring call needs exactly {sorted(CALL_FIELDS)}")
    if call["split"] not in ("open", "sealed"):
        raise LedgerError("split must be open or sealed")
    if (call["split"] == "sealed") != (sealed_use_seq is not None):
        raise SealedUseRefused("a sealed call needs a sealed-use record, and an open call must not have one")

    def guard(entries):
        if sealed_use_seq is None:
            return
        use = next((e for e in _of_kind(entries, "sealed_use") if e["seq"] == sealed_use_seq), None)
        finished = any(e["data"]["use_seq"] == sealed_use_seq for e in _of_kind(entries, "sealed_use_finished"))
        used = any(e["data"].get("sealed_use_seq") == sealed_use_seq for e in _of_kind(entries, "scoring_call_started"))
        identity = use["data"]["identity"] if use else {}
        if (use is None or finished or used or
                any(call[k] != identity[k] for k in ("challenger_weights_sha256", "baseline_weights_sha256"))):
            raise SealedUseRefused("the sealed-use record is missing, already used, or names other weights")

    entry = append_entry(ledger_path, "scoring_call_started", {**call, "sealed_use_seq": sealed_use_seq}, guard)
    handle = ScoringCall(entry["seq"])
    try:
        yield handle
    except BaseException as exc:
        append_entry(ledger_path, "scoring_call_finished",
                     {"call_seq": handle.seq, "status": "invalid", "verdict": None,
                      "reasons": handle.invalid_reasons + [f"{type(exc).__name__}: {exc}"]})
        raise
    append_entry(ledger_path, "scoring_call_finished",
                 {"call_seq": handle.seq, "status": "invalid" if handle.invalid_reasons else "completed",
                  "verdict": handle.verdict, "reasons": handle.invalid_reasons})


def open_scoring_counts(entries):
    """Cumulative open-split exposure. Every started call counts, finished or not."""
    calls = [e["data"] for e in _of_kind(entries, "scoring_call_started") if e["data"]["split"] == "open"]
    return {"calls": len(calls), "challengers": len({c["challenger_weights_sha256"] for c in calls})}


def append_result_record(ledger_path, record):
    """One result record per scoring call."""
    def guard(entries):
        if not any(e["seq"] == record["call_seq"] for e in _of_kind(entries, "scoring_call_started")):
            raise LedgerError("the result record names no scoring call in this ledger")
        if any(e["data"]["call_seq"] == record["call_seq"] for e in _of_kind(entries, "result_record")):
            raise LedgerError("this scoring call already has a result record")

    return append_entry(ledger_path, "result_record", record, guard)


# ---------------------------------------------------------------- sealed split (used once)

def validate_sealed_identity(identity):
    """Hashes only, so no sealed frame, label or score can be written into the record."""
    if sorted(identity) != sorted(SEALED_IDENTITY_HASHES + SEALED_IDENTITY_MAPS):
        raise LedgerError(f"sealed identity needs exactly {sorted(SEALED_IDENTITY_HASHES + SEALED_IDENTITY_MAPS)}")
    for name in SEALED_IDENTITY_HASHES:
        _require_sha(identity[name], name)
    for name in SEALED_IDENTITY_MAPS:
        if not isinstance(identity[name], dict) or not identity[name]:
            raise LedgerError(f"{name} must map test set id to sha256")
        for key, value in identity[name].items():
            _require_sha(value, f"{name}[{key}]")


def record_sealed_approval(ledger_path, approval_reference, identity):
    validate_sealed_identity(identity)
    if not str(approval_reference or "").strip():
        raise LedgerError("an owner approval reference is required")
    return append_entry(ledger_path, "sealed_approval",
                        {"approval_reference": approval_reference, "identity": identity})


def _sealed_refusal(entries, identity):
    if not any(e["data"]["identity"] == identity for e in _of_kind(entries, "sealed_approval")):
        return "no recorded owner approval for exactly these hashes (P6)"
    finished = {e["data"]["use_seq"]: e["data"] for e in _of_kind(entries, "sealed_use_finished")}
    for use in _of_kind(entries, "sealed_use"):
        end = finished.get(use["seq"])
        if end is None:
            return f"sealed use at line {use['seq']} has no recorded end; whether a score was shown is unknown"
        if not (end["invalid"] is True and end["score_shown"] is False):
            return f"the sealed split was already used (line {use['seq']}); it is used once"
        if use["data"]["identity"] != identity:
            return f"an invalid sealed run (line {use['seq']}) may be repeated only with identical hashes"
    return None


def begin_sealed_use(ledger_path, identity):
    """Write the sealed-use record BEFORE any sealed file is read. Refusals are logged too."""
    validate_sealed_identity(identity)
    with _locked(ledger_path):
        entries = read_entries(ledger_path)
        reason = _sealed_refusal(entries, identity)
        entry = _write_line(ledger_path, entries, "sealed_refused" if reason else "sealed_use",
                            {"identity": identity, **({"reason": reason} if reason else {})})
    if reason:
        raise SealedUseRefused(reason)
    return entry["seq"]


def finish_sealed_use(ledger_path, use_seq, *, invalid, score_shown, outcome):
    if not isinstance(invalid, bool) or not isinstance(score_shown, bool):
        raise LedgerError("invalid and score_shown must be true or false")
    if outcome is not None and outcome not in SEALED_OUTCOMES:
        raise LedgerError(f"outcome must be one of {SEALED_OUTCOMES} or None")

    def guard(entries):
        if not any(e["seq"] == use_seq for e in _of_kind(entries, "sealed_use")):
            raise LedgerError("no such sealed-use record")
        if any(e["data"]["use_seq"] == use_seq for e in _of_kind(entries, "sealed_use_finished")):
            raise LedgerError("this sealed use is already finished")

    return append_entry(ledger_path, "sealed_use_finished",
                        {"use_seq": use_seq, "invalid": invalid, "score_shown": score_shown, "outcome": outcome}, guard)
