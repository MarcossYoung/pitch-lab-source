"""Synthetic data only."""
import hashlib
import json

import pytest

from videoanalyst import detector_ledger as dl
from videoanalyst.detection_testset import sha256_text


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def round_config(**changes):
    config = {key: ({k: "x" for k in nested} if nested else "x") for key, nested in dl.ROUND_CONFIG_FIELDS.items()}
    for key in config:
        if key.endswith("_sha256"):
            config[key] = h(key)
    config["filter"]["config"] = {k: "x" for k in dl.ROUND_CONFIG_FIELDS["filter"]["config"]}
    config["training"]["script_sha256"] = h("script")
    config["filter"]["calibration_sha256"] = h("calibration")
    config.update(schema=dl.ROUND_CONFIG_SCHEMA, round=1, attempt=1, split="open", approval_references=[],
                  limits_sha256=h("limits"),
                  testsets=[{"testset_id": "t", "manifest_sha256": h("m"), "ground_truth_sha256": h("g")}])
    config.update(changes)
    return config


def test_entries_are_chained_and_tampering_is_detected(tmp_path):
    path = tmp_path / "ledger.jsonl"
    assert dl.read_entries(path) == []
    for i in range(3):
        dl.append_entry(path, "note", {"i": i})
    before = path.read_bytes()
    dl.append_entry(path, "note", {"i": 3})
    assert path.read_bytes().startswith(before) and b"\r" not in path.read_bytes()
    lines = path.read_bytes().split(b"\n")[:-1]
    for broken in ([lines[0].replace(b'"i":0', b'"i":9'), *lines[1:]], [lines[0], *lines[2:]],
                   [lines[1], lines[0], *lines[2:]]):
        path.write_bytes(b"\n".join(broken) + b"\n")
        with pytest.raises(dl.LedgerError):
            dl.read_entries(path)
        with pytest.raises(dl.LedgerError):
            dl.append_entry(path, "note", {})
    path.write_bytes(b"\n".join(lines))  # last line cut short
    with pytest.raises(dl.LedgerError, match="incomplete"):
        dl.read_entries(path)
    path.write_bytes(b"\r\n".join(lines) + b"\r\n")  # a CRLF checkout keeps the chain
    assert len(dl.read_entries(path)) == 4


def test_nan_is_refused_and_a_held_lock_blocks(tmp_path):
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError):
        dl.append_entry(path, "note", {"x": float("nan")})
    assert not path.exists()
    (tmp_path / "ledger.jsonl.lock").write_text("")
    with pytest.raises(dl.LedgerError, match="lock"):
        with dl._locked(path, timeout=0.05):
            pass


def test_round_config_is_written_once_and_hashed(tmp_path):
    ledger, target = tmp_path / "ledger.jsonl", tmp_path / "round-1.json"
    digest = dl.write_round_config(round_config(), target, ledger)
    entry = dl.read_entries(ledger)[0]
    assert digest == sha256_text(target) == entry["data"]["config_sha256"] and entry["kind"] == "round_config"
    with pytest.raises(dl.LedgerError, match="never overwritten"):
        dl.write_round_config(round_config(attempt=2), target, ledger)
    with pytest.raises(dl.LedgerError, match="already has"):
        dl.write_round_config(round_config(), tmp_path / "other.json", ledger)
    assert not (tmp_path / "other.json").exists()
    dl.write_round_config(round_config(attempt=2), tmp_path / "round-1b.json", ledger)


@pytest.mark.parametrize("change", [
    {"split": "sealed"}, {"limits_sha256": "abc"}, {"hypothesis": ""}, {"round": 0}, {"testsets": []},
    {"approval_references": "yes"}, {"surprise": 1}, {"inference": {"image_size": 1280}},
    {"schema": "other"}])
def test_round_config_refusals(tmp_path, change):
    with pytest.raises(dl.LedgerError):
        dl.write_round_config(round_config(**change), tmp_path / "c.json", tmp_path / "l.jsonl")
    assert not (tmp_path / "c.json").exists() and not (tmp_path / "l.jsonl").exists()


def test_round_config_needs_every_rubric_field(tmp_path):
    for key in dl.ROUND_CONFIG_FIELDS:
        config = round_config()
        del config[key]
        with pytest.raises(dl.LedgerError):
            dl.validate_round_config(config)


def call(challenger="c1", split="open"):
    return {"loop_id": "L", "round": 1, "attempt": 1, "challenger_id": challenger,
            "challenger_weights_sha256": h(challenger), "baseline_id": "e1", "baseline_weights_sha256": h("e1"),
            "split": split, "input_hashes": {"limits": h("limits")}}


def test_every_scoring_call_is_logged_including_invalid_and_repeated(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    with dl.scoring_call(ledger, call()) as handle:
        assert dl.read_entries(ledger)[-1]["kind"] == "scoring_call_started"  # logged before any scoring
        handle.verdict = "NO HARM"
    with dl.scoring_call(ledger, call()) as handle:
        handle.mark_invalid("filter missing")
    with pytest.raises(RuntimeError):
        with dl.scoring_call(ledger, call()):
            raise RuntimeError("scorer broke")
    with pytest.raises(KeyboardInterrupt):
        with dl.scoring_call(ledger, call("c2")):
            raise KeyboardInterrupt
    ends = [e["data"] for e in dl.read_entries(ledger) if e["kind"] == "scoring_call_finished"]
    assert [e["status"] for e in ends] == ["completed", "invalid", "invalid", "invalid"]
    assert "scorer broke" in ends[2]["reasons"][0]
    assert dl.open_scoring_counts(dl.read_entries(ledger)) == {"calls": 4, "challengers": 2}


def test_one_result_record_per_call(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    with pytest.raises(dl.LedgerError, match="no scoring call"):
        dl.append_result_record(ledger, {"call_seq": 1})
    with dl.scoring_call(ledger, call()) as handle:
        pass
    dl.append_result_record(ledger, {"call_seq": handle.seq})
    with pytest.raises(dl.LedgerError, match="already"):
        dl.append_result_record(ledger, {"call_seq": handle.seq})


def p1_ledger(tmp_path, freeze=True, predictions=True, predictions_first=False):
    ledger = tmp_path / "ledger.jsonl"

    def do_freeze():
        dl.record_freeze(ledger, "c1", weights_sha256=h("w"), inference_config_sha256=h("i"),
                         dataset_manifest_sha256=h("d"))

    steps = [do_freeze] if freeze else []
    if predictions:
        steps.insert(0 if predictions_first else len(steps), lambda: dl.record_predictions(ledger, "c1", {"t": h("p")}))
    for step in steps:
        step()
    with dl.scoring_call(ledger, call()) as handle:
        pass
    return ledger, handle.seq


USED = {"weights_sha256": h("w"), "inference_config_sha256": h("i"), "dataset_manifest_sha256": h("d"),
        "predictions_sha256": {"t": h("p")}}


def test_p1_pass_and_mismatch(tmp_path):
    ledger, seq = p1_ledger(tmp_path)
    entries = dl.read_entries(ledger)
    assert dl.check_p1(entries, seq, "c1", **USED)["status"] == "pass"
    for key in USED:
        wrong = {**USED, key: {"t": h("z")} if key == "predictions_sha256" else h("z")}
        assert dl.check_p1(entries, seq, "c1", **wrong)["status"] == "disqualified"


@pytest.mark.parametrize("kwargs", [{"freeze": False}, {"predictions": False}, {"predictions_first": True}])
def test_p1_missing_or_out_of_order_is_invalid(tmp_path, kwargs):
    ledger, seq = p1_ledger(tmp_path, **kwargs)
    assert dl.check_p1(dl.read_entries(ledger), seq, "c1", **USED)["status"] == "invalid"


def test_p1_lines_written_after_the_scoring_call_do_not_count(tmp_path):
    ledger, seq = p1_ledger(tmp_path, freeze=False, predictions=False)
    dl.record_freeze(ledger, "c1", weights_sha256=h("w"), inference_config_sha256=h("i"), dataset_manifest_sha256=h("d"))
    dl.record_predictions(ledger, "c1", {"t": h("p")})
    assert dl.check_p1(dl.read_entries(ledger), seq, "c1", **USED)["status"] == "invalid"


def p12(ledger, **changes):
    kwargs = {"loop_id": "x", "round_number": 1, "attempt": 1, "limits_sha256": h("limits"),
              "baseline_record_sha256": h("base"), **changes}
    return dl.check_p12(dl.read_entries(ledger), "c1", **kwargs)["status"]


def test_p12_limits_and_baseline_must_predate_the_challenger(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    assert p12(ledger) == "invalid"
    dl.record_limits(ledger, h("limits"), "v2")
    dl.record_baseline(ledger, "e1", h("base"), h("e1"))
    dl.write_round_config(round_config(), tmp_path / "c.json", ledger)
    assert p12(ledger) == "pass"
    assert p12(ledger, limits_sha256=h("other")) == "invalid"
    assert p12(ledger, baseline_record_sha256=h("other")) == "invalid"


def test_p12_late_limits_are_invalid(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    dl.record_baseline(ledger, "e1", h("base"), h("e1"))
    dl.write_round_config(round_config(), tmp_path / "c.json", ledger)
    dl.record_limits(ledger, h("limits"), "v2")
    dl.record_freeze(ledger, "c1", weights_sha256=h("w"), inference_config_sha256=h("i"), dataset_manifest_sha256=h("d"))
    assert p12(ledger) == "invalid"


def identity(**changes):
    out = {k: h(k) for k in dl.SEALED_IDENTITY_HASHES}
    out.update({k: {"t": h(k)} for k in dl.SEALED_IDENTITY_MAPS})
    out.update(changes)
    return out


def sealed_call(ledger):
    return {**call(split="sealed"), "challenger_weights_sha256": identity()["challenger_weights_sha256"],
            "baseline_weights_sha256": identity()["baseline_weights_sha256"]}


def test_sealed_needs_approval_and_is_used_once(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    with pytest.raises(dl.SealedUseRefused, match="approval"):
        dl.begin_sealed_use(ledger, identity())
    dl.record_sealed_approval(ledger, "owner note 1", identity())
    other = identity(challenger_weights_sha256=h("runner-up"))
    with pytest.raises(dl.SealedUseRefused, match="approval"):
        dl.begin_sealed_use(ledger, other)
    use = dl.begin_sealed_use(ledger, identity())
    with pytest.raises(dl.SealedUseRefused, match="unknown"):  # crashed or unfinished: refuse
        dl.begin_sealed_use(ledger, identity())
    dl.finish_sealed_use(ledger, use, invalid=False, score_shown=True, outcome="not_confirmed")
    with pytest.raises(dl.SealedUseRefused, match="already used"):
        dl.begin_sealed_use(ledger, identity())
    dl.record_sealed_approval(ledger, "owner note 2", other)  # no runner-up, even with a new approval
    with pytest.raises(dl.SealedUseRefused, match="already used"):
        dl.begin_sealed_use(ledger, other)
    kinds = [e["kind"] for e in dl.read_entries(ledger)]
    assert kinds.count("sealed_use") == 1 and kinds.count("sealed_refused") == 5


@pytest.mark.parametrize("invalid,shown,same,allowed", [
    (True, False, True, True), (True, True, True, False), (False, False, True, False), (True, False, False, False)])
def test_sealed_repeat_only_for_an_invalid_unseen_run_with_identical_hashes(tmp_path, invalid, shown, same, allowed):
    ledger = tmp_path / "ledger.jsonl"
    second = identity() if same else identity(calibration_sha256=h("new"))
    dl.record_sealed_approval(ledger, "a", identity())
    dl.record_sealed_approval(ledger, "b", second)
    use = dl.begin_sealed_use(ledger, identity())
    dl.finish_sealed_use(ledger, use, invalid=invalid, score_shown=shown, outcome=None)
    if allowed:
        assert dl.begin_sealed_use(ledger, second) > use
    else:
        with pytest.raises(dl.SealedUseRefused):
            dl.begin_sealed_use(ledger, second)


def test_sealed_record_accepts_hashes_only_and_a_sealed_call_needs_it(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    for bad in (identity(ground_truth_sha256={"t": "a box"}), {**identity(), "frames": [1]}):
        with pytest.raises(dl.LedgerError):
            dl.record_sealed_approval(ledger, "a", bad)
    with pytest.raises(dl.SealedUseRefused):
        with dl.scoring_call(ledger, sealed_call(ledger)):
            pass
    with pytest.raises(dl.SealedUseRefused):
        with dl.scoring_call(ledger, sealed_call(ledger), sealed_use_seq=99):
            pass
    dl.record_sealed_approval(ledger, "a", identity())
    use = dl.begin_sealed_use(ledger, identity())
    with dl.scoring_call(ledger, sealed_call(ledger), sealed_use_seq=use):
        pass
    with pytest.raises(dl.SealedUseRefused):  # one scoring call per sealed use
        with dl.scoring_call(ledger, sealed_call(ledger), sealed_use_seq=use):
            pass
    assert dl.open_scoring_counts(dl.read_entries(ledger)) == {"calls": 0, "challengers": 0}
    assert "approval_reference" in json.dumps(dl.read_entries(ledger))
