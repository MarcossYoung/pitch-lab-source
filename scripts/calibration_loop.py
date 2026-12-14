"""Bounded, gated harness for iterative calibration-pipeline improvement.

This script does not originate code changes. A human/agent makes one
targeted edit under ``src/videoanalyst/`` per iteration; this harness's job
is purely mechanical: run the test suite, run the benchmark, decide
keep-or-revert against the config's own quality gates, log the outcome, and
report whether the loop should continue.

Workflow:
    calibration_loop.py init --config <benchmark-config.json>
    # ... make one edit under src/videoanalyst/ ...
    calibration_loop.py gate --note "what changed"
    # repeat gate for each further edit
    calibration_loop.py status
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from videoanalyst.benchmark import (  # noqa: E402
    EXIT_INVALID_INPUT,
    EXIT_RUNTIME_FAILURE,
    BenchmarkInputError,
    run_benchmark,
)
from videoanalyst import auto_calibration  # noqa: E402

LOOP_LOG_DIR = REPO_ROOT / "benchmark" / "reports" / "loop_log"
STATE_PATH = LOOP_LOG_DIR / "state.json"

PROTECTED_PREFIXES = (
    "benchmark/annotations/",
    "benchmark/anchors/",
    "benchmark/datasets/",
    "benchmark/configs/",
)

MAX_ITERATIONS = 10
MAX_NO_IMPROVEMENT_STREAK = 3

EXIT_OK = 0
EXIT_STOPPED = 1
EXIT_PRECONDITION = 2


class LoopError(RuntimeError):
    """A precondition failed; nothing was run."""


def _git(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd if cwd is not None else REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.rstrip("\n")


def _current_branch() -> str:
    return _git("rev-parse", "--abbrev-ref", "HEAD")


def _head_sha() -> str:
    return _git("rev-parse", "HEAD")


def _path_exists_at_commit(commit: str, path: str) -> bool:
    result = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}:{path}"],
        cwd=REPO_ROOT,
        capture_output=True,
    )
    return result.returncode == 0


def _stage_paths(paths: list[str]) -> None:
    """Stage exactly these paths -- never `git add -A`, which would also sweep in
    unrelated untracked files sitting in the repo for reasons that have nothing to
    do with this iteration's edit."""

    if paths:
        _git("add", "--", *paths)


def _revert_paths(paths: list[str], baseline_commit: str) -> None:
    """Undo exactly these paths back to `baseline_commit`, touching nothing else.

    Deliberately not `git reset --hard`: that resets the *entire* working tree to
    the target commit, which would delete any unrelated untracked file (e.g. a
    scratch note someone left in the repo) that happened to get staged by
    `_stage_paths` sweeping only the changed set -- or, worse, by a future bug that
    stages more broadly. Scoping revert to the same explicit path list as staging
    keeps the blast radius identical in both directions.
    """

    for path in paths:
        full = REPO_ROOT / path
        if _path_exists_at_commit(baseline_commit, path):
            _git("checkout", baseline_commit, "--", path)
        elif full.is_file():
            full.unlink()
        elif full.is_dir():
            shutil.rmtree(full)
    _git("reset", "--", *paths) if paths else None


def _changed_paths() -> list[str]:
    """Paths (relative, posix) with any working-tree change since HEAD."""

    raw = _git("status", "--porcelain=v1", "--untracked-files=all")
    paths: list[str] = []
    for line in raw.splitlines():
        if not line:
            continue
        body = line[3:]
        if " -> " in body:
            body = body.split(" -> ", maxsplit=1)[1]
        paths.append(body.strip('"'))
    return paths


def _protected_hits(paths: list[str]) -> list[str]:
    return [p for p in paths if any(p.replace("\\", "/").startswith(prefix) for prefix in PROTECTED_PREFIXES)]


def _run_full_test_suite() -> tuple[bool, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT)
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    passed = result.returncode == 0
    tail = "\n".join((result.stdout + result.stderr).splitlines()[-40:])
    return passed, tail


def _load_state() -> dict[str, Any] | None:
    if not STATE_PATH.is_file():
        return None
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def _save_state(state: dict[str, Any]) -> None:
    LOOP_LOG_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _load_report(report_path: str) -> dict[str, Any]:
    return json.loads(Path(report_path).read_text(encoding="utf-8"))


def _metrics_of(report: dict[str, Any]) -> dict[str, float]:
    aggregate = report["metrics"]["aggregate"]
    if "median_pixel_error" in aggregate:
        return {
            "coverage": aggregate["coverage"],
            "median_pixel_error": aggregate["median_pixel_error"],
            "p95_pixel_error": aggregate["p95_pixel_error"],
        }
    # auto_calibration.py's full-image benchmark reports the raw aggregate
    # (includes unreviewed frames) alongside the reviewed_unobstructed_* subset,
    # the only one with confirmed ground truth. Gate on that subset, matching the
    # config's own quality_gates.
    median = aggregate["reviewed_unobstructed_median_pvsclm_px"]
    p95 = aggregate["reviewed_unobstructed_p95_pvsclm_px"]
    return {
        "coverage": aggregate["reviewed_unobstructed_coverage"],
        "median_pixel_error": median if median is not None else float("inf"),
        "p95_pixel_error": p95 if p95 is not None else float("inf"),
    }


# auto_calibration.py's full-image benchmark names its gates after the
# reviewed_unobstructed_* metrics above; map them onto the same canonical
# threshold names the KLT-propagation benchmark uses so cmd_gate's comparisons
# don't need to know which benchmark produced them.
_FULL_IMAGE_GATE_NAME_ALIASES = {
    "minimum_reviewed_unobstructed_coverage": "minimum_landmark_coverage",
    "maximum_reviewed_unobstructed_median_pvsclm_px": "maximum_median_pixel_error",
    "maximum_reviewed_unobstructed_p95_pvsclm_px": "maximum_p95_pixel_error",
}


def _gate_thresholds(report: dict[str, Any]) -> dict[str, float]:
    gates = report.get("quality_gates", {})
    thresholds: dict[str, float] = {}
    for result in gates.get("results", []):
        if result.get("threshold") is not None:
            thresholds[result["name"]] = result["threshold"]
    for check in gates.get("checks", []):
        if check.get("threshold") is not None:
            name = _FULL_IMAGE_GATE_NAME_ALIASES.get(check["name"], check["name"])
            thresholds[name] = check["threshold"]
    return thresholds


def _run_configured_benchmark(config_path: str) -> tuple[int, dict[str, Any]]:
    """Dispatch to the benchmark runner matching this config's schema.

    KLT-propagation configs (benchmark.py) nest their inputs under `inputs.*`.
    auto_calibration.py's full-image leave-one-anchor-out configs put
    `anchor_corpus` at the top level instead and have no `inputs` section.
    Detecting on that shape keeps a single `--config` flag working for either
    benchmark without the caller having to say which one it is.
    """

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if "inputs" not in config and "anchor_corpus" in config:
        return auto_calibration.run(Path(config_path))
    return run_benchmark(config_path)


def _run_benchmark_or_raise(config_path: str) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """Run the benchmark; raise LoopError only on precondition-level break."""

    try:
        exit_code, summary = _run_configured_benchmark(config_path)
    except BenchmarkInputError as exc:
        raise LoopError(f"benchmark config is invalid: {exc}") from exc
    if exit_code in (EXIT_INVALID_INPUT, EXIT_RUNTIME_FAILURE):
        raise LoopError(
            f"benchmark run did not produce a scoreable report (exit {exit_code}): "
            f"{summary.get('failures')}"
        )
    report = _load_report(summary["report"])
    return exit_code, summary, report


def cmd_init(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        print(json.dumps({"status": "error", "message": f"config not found: {config_path}"}))
        return EXIT_PRECONDITION

    # gate's revert can only safely undo *exactly* what an iteration changed if it
    # started from a tree with nothing else pending -- otherwise a stray uncommitted
    # file that predates the loop entirely (a scratch note, someone else's WIP) looks
    # indistinguishable from something this iteration created, and a revert could
    # discard it. Require a clean tree up front rather than guess.
    dirty = _changed_paths()
    if dirty:
        print(
            json.dumps(
                {
                    "status": "error",
                    "message": "working tree is not clean; commit or remove these before init",
                    "paths": dirty,
                }
            )
        )
        return EXIT_PRECONDITION

    current_branch = _current_branch()
    if current_branch in ("main", "master"):
        branch = args.branch or f"calibration-loop/{config_path.stem}-{date.today().isoformat()}"
        _git("checkout", "-b", branch)
    else:
        branch = current_branch

    passed, tail = _run_full_test_suite()
    if not passed:
        print(json.dumps({"status": "error", "message": "test suite failed before baseline", "output_tail": tail}))
        return EXIT_PRECONDITION

    try:
        _, summary, report = _run_benchmark_or_raise(str(config_path))
    except LoopError as exc:
        print(json.dumps({"status": "error", "message": str(exc)}))
        return EXIT_PRECONDITION

    baseline = _metrics_of(report)
    thresholds = _gate_thresholds(report)

    state = {
        "config": str(config_path),
        "branch": branch,
        "baseline_commit": _head_sha(),
        "baseline": baseline,
        "quality_gate_thresholds": thresholds,
        "iteration": 0,
        "history": [],
        "consecutive_no_improvement": 0,
        "stopped": False,
        "stop_reason": None,
    }
    _save_state(state)
    LOOP_LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOOP_LOG_DIR / "iteration-0-baseline.report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )

    print(json.dumps({"status": "baseline_recorded", "branch": branch, "iteration": 0, **baseline}))
    return EXIT_OK


def _decision_phase(baseline: dict[str, float], thresholds: dict[str, float]) -> str:
    """"unsafe" while either accuracy gate still fails against `baseline`, else "safe"."""

    median_threshold = thresholds.get("maximum_median_pixel_error", float("inf"))
    p95_threshold = thresholds.get("maximum_p95_pixel_error", float("inf"))
    if baseline["median_pixel_error"] <= median_threshold and baseline["p95_pixel_error"] <= p95_threshold:
        return "safe"
    return "unsafe"


def _evaluate_candidate(
    baseline: dict[str, float], candidate: dict[str, float], thresholds: dict[str, float]
) -> dict[str, Any]:
    """Decide keep/revert for one candidate iteration under the two-phase policy.

    Unsafe phase (baseline still fails an accuracy gate): coverage must stay at
    or above the minimum gate, neither error metric may regress, and at least
    one error metric must improve. This is safety-first -- it forbids trading
    coverage away for nothing, but explicitly allows trading coverage for a
    real accuracy improvement. An unconditional "coverage must not drop" rule
    would instead block that trade forever once baseline coverage already
    sits near 100% on predictions the accuracy gates say are unsafe, which is
    exactly the trap a full-image predictor that never declines to output
    starts in.

    Safe phase (baseline passes both accuracy gates): both accuracy gates must
    keep passing, and coverage must improve. This is the original
    only-get-better policy, which is correct once accuracy is no longer the
    problem -- it also prevents an empty-output "solution", since coverage
    can only rise from here.
    """

    coverage_threshold = thresholds.get("minimum_landmark_coverage", 0.0)
    median_threshold = thresholds.get("maximum_median_pixel_error", float("inf"))
    p95_threshold = thresholds.get("maximum_p95_pixel_error", float("inf"))
    phase = _decision_phase(baseline, thresholds)

    if phase == "unsafe":
        coverage_safe = candidate["coverage"] >= coverage_threshold
        no_error_regression = (
            candidate["median_pixel_error"] <= baseline["median_pixel_error"]
            and candidate["p95_pixel_error"] <= baseline["p95_pixel_error"]
        )
        error_improved = (
            candidate["median_pixel_error"] < baseline["median_pixel_error"]
            or candidate["p95_pixel_error"] < baseline["p95_pixel_error"]
        )
        keep = coverage_safe and no_error_regression and error_improved
        if not coverage_safe:
            reason = "coverage_below_minimum"
        elif not no_error_regression:
            reason = "error_regressed"
        elif not error_improved:
            reason = "no_error_improvement"
        else:
            reason = "unsafe_phase_error_improved"
    else:
        accuracy_passing = (
            candidate["median_pixel_error"] <= median_threshold
            and candidate["p95_pixel_error"] <= p95_threshold
        )
        coverage_improved = candidate["coverage"] > baseline["coverage"]
        keep = accuracy_passing and coverage_improved
        if not accuracy_passing:
            reason = "accuracy_regressed"
        elif not coverage_improved:
            reason = "no_coverage_improvement"
        else:
            reason = "safe_phase_coverage_improved"

    return {"phase": phase, "keep": keep, "reason": reason}


def _stop_condition(state: dict[str, Any]) -> str | None:
    thresholds = state["quality_gate_thresholds"]
    baseline = state["baseline"]
    coverage_target = thresholds.get("minimum_landmark_coverage")
    median_target = thresholds.get("maximum_median_pixel_error")
    p95_target = thresholds.get("maximum_p95_pixel_error")
    target_reached = (
        coverage_target is not None
        and median_target is not None
        and p95_target is not None
        and baseline["coverage"] >= coverage_target
        and baseline["median_pixel_error"] <= median_target
        and baseline["p95_pixel_error"] <= p95_target
    )
    if target_reached:
        return "target_reached"
    if state["iteration"] >= MAX_ITERATIONS:
        return "iteration_limit"
    if state["consecutive_no_improvement"] >= MAX_NO_IMPROVEMENT_STREAK:
        return "no_improvement_streak"
    return None


def cmd_gate(args: argparse.Namespace) -> int:
    state = _load_state()
    if state is None:
        print(json.dumps({"status": "error", "message": "no loop state; run init first"}))
        return EXIT_PRECONDITION
    if state["stopped"]:
        print(json.dumps({"status": "already_stopped", "stop_reason": state["stop_reason"]}))
        return EXIT_STOPPED
    if _current_branch() != state["branch"]:
        print(json.dumps({"status": "error", "message": f"not on loop branch {state['branch']!r}"}))
        return EXIT_PRECONDITION

    changed = _changed_paths()
    hits = _protected_hits(changed)
    if hits:
        print(json.dumps({"status": "error", "message": "protected paths touched", "paths": hits}))
        return EXIT_PRECONDITION

    _stage_paths(changed)
    diff_text = _git("diff", "--cached", "--", *changed) if changed else ""

    iteration = state["iteration"] + 1
    baseline_commit = state["baseline_commit"]

    def _finish(status: str, *, kept: bool, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        entry = {
            "iteration": iteration,
            "status": status,
            "kept": kept,
            "note": args.note,
            "changed_paths": changed,
        }
        if extra:
            entry.update(extra)
        LOOP_LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOOP_LOG_DIR / f"iteration-{iteration}.diff").write_text(diff_text, encoding="utf-8")
        (LOOP_LOG_DIR / f"iteration-{iteration}.json").write_text(
            json.dumps(entry, indent=2, sort_keys=True), encoding="utf-8"
        )
        return entry

    passed, tail = _run_full_test_suite()
    if not passed:
        _revert_paths(changed, baseline_commit)
        _finish("test_failure", kept=False, extra={"output_tail": tail})
        state["iteration"] = iteration
        state["consecutive_no_improvement"] += 1
        state["stopped"] = True
        state["stop_reason"] = "test_failure"
        state["history"].append({"iteration": iteration, "status": "test_failure", "kept": False})
        _save_state(state)
        print(json.dumps({"iteration": iteration, "kept": False, "stopped": True, "stop_reason": "test_failure"}))
        return EXIT_STOPPED

    try:
        _, summary, report = _run_benchmark_or_raise(state["config"])
    except LoopError as exc:
        _revert_paths(changed, baseline_commit)
        _finish("benchmark_error", kept=False, extra={"message": str(exc)})
        state["iteration"] = iteration
        state["consecutive_no_improvement"] += 1
        state["stopped"] = True
        state["stop_reason"] = "benchmark_error"
        state["history"].append({"iteration": iteration, "status": "benchmark_error", "kept": False})
        _save_state(state)
        print(json.dumps({"iteration": iteration, "kept": False, "stopped": True, "stop_reason": "benchmark_error"}))
        return EXIT_STOPPED

    metrics = _metrics_of(report)
    thresholds = state["quality_gate_thresholds"]
    decision = _evaluate_candidate(state["baseline"], metrics, thresholds)
    keep = decision["keep"]

    if keep:
        _git("commit", "-m", f"calibration-loop iter {iteration}: {args.note}")
        state["baseline"] = metrics
        state["baseline_commit"] = _head_sha()
        state["consecutive_no_improvement"] = 0
        status = "kept"
    else:
        _revert_paths(changed, baseline_commit)
        state["consecutive_no_improvement"] += 1
        status = "reverted"

    _finish(
        status,
        kept=keep,
        extra={"metrics": metrics, "phase": decision["phase"], "reason": decision["reason"]},
    )
    state["iteration"] = iteration
    state["history"].append(
        {
            "iteration": iteration,
            "status": status,
            "kept": keep,
            "metrics": metrics,
            "phase": decision["phase"],
            "reason": decision["reason"],
        }
    )

    stop_reason = _stop_condition(state)
    state["stopped"] = stop_reason is not None
    state["stop_reason"] = stop_reason
    _save_state(state)

    print(
        json.dumps(
            {
                "iteration": iteration,
                "kept": keep,
                "phase": decision["phase"],
                "reason": decision["reason"],
                "coverage": metrics["coverage"],
                "median_pixel_error": metrics["median_pixel_error"],
                "p95_pixel_error": metrics["p95_pixel_error"],
                "consecutive_no_improvement": state["consecutive_no_improvement"],
                "stopped": state["stopped"],
                "stop_reason": stop_reason,
            }
        )
    )
    return EXIT_OK


def cmd_status(args: argparse.Namespace) -> int:
    state = _load_state()
    if state is None:
        print(json.dumps({"status": "not_initialized"}))
        return EXIT_STOPPED
    print(
        json.dumps(
            {
                "status": "stopped" if state["stopped"] else "running",
                "stop_reason": state["stop_reason"],
                "branch": state["branch"],
                "iteration": state["iteration"],
                "baseline": state["baseline"],
                "consecutive_no_improvement": state["consecutive_no_improvement"],
            }
        )
    )
    return EXIT_OK


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bounded, gated calibration-pipeline improvement loop.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Record baseline metrics and open a dedicated branch.")
    init_parser.add_argument("--config", required=True)
    init_parser.add_argument("--branch", default=None)

    gate_parser = subparsers.add_parser("gate", help="Test, benchmark, and keep-or-revert the pending edit.")
    gate_parser.add_argument("--note", required=True)

    subparsers.add_parser("status", help="Print current loop state.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.command == "init":
            return cmd_init(args)
        if args.command == "gate":
            return cmd_gate(args)
        if args.command == "status":
            return cmd_status(args)
    except LoopError as exc:
        print(json.dumps({"status": "error", "message": str(exc)}))
        return EXIT_PRECONDITION
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
