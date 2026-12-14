import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "calibration_loop.py"
_SPEC = importlib.util.spec_from_file_location("calibration_loop", _SCRIPT_PATH)
calibration_loop = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(calibration_loop)


def _run_git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _write_report(path: Path, *, coverage: float, median: float, p95: float) -> None:
    report = {
        "metrics": {
            "aggregate": {
                "coverage": coverage,
                "median_pixel_error": median,
                "p95_pixel_error": p95,
            }
        },
        "quality_gates": {
            "results": [
                {"name": "minimum_landmark_coverage", "metric": "coverage", "threshold": 0.85},
                {"name": "maximum_median_pixel_error", "metric": "median_pixel_error", "threshold": 5.0},
                {"name": "maximum_p95_pixel_error", "metric": "p95_pixel_error", "threshold": 12.0},
            ]
        },
    }
    path.write_text(json.dumps(report), encoding="utf-8")


class CalibrationLoopGitTestCase(unittest.TestCase):
    """Base class that builds a throwaway git repo per test."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._reports_tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name)
        self.reports_dir = Path(self._reports_tmp.name)
        self.addCleanup(self._reports_tmp.cleanup)

        _run_git(self.repo, "init")
        _run_git(self.repo, "symbolic-ref", "HEAD", "refs/heads/main")
        _run_git(self.repo, "config", "user.email", "test@example.com")
        _run_git(self.repo, "config", "user.name", "Test")

        (self.repo / "src" / "videoanalyst").mkdir(parents=True)
        (self.repo / "src" / "videoanalyst" / "pipeline.py").write_text("VALUE = 1\n", encoding="utf-8")
        (self.repo / "benchmark" / "annotations").mkdir(parents=True)
        (self.repo / "benchmark" / "annotations" / "seg1.json").write_text("{}", encoding="utf-8")
        (self.repo / "benchmark" / "configs").mkdir(parents=True)
        config_path = self.repo / "benchmark" / "configs" / "seg1.json"
        config_path.write_text("{}", encoding="utf-8")
        (self.repo / ".gitignore").write_text("benchmark/reports/loop_log/\n", encoding="utf-8")
        _run_git(self.repo, "add", "-A")
        _run_git(self.repo, "commit", "-m", "initial")

        self.config_path = config_path

        self._patches = [
            patch.object(calibration_loop, "REPO_ROOT", self.repo),
            patch.object(calibration_loop, "LOOP_LOG_DIR", self.repo / "benchmark" / "reports" / "loop_log"),
            patch.object(calibration_loop, "STATE_PATH", self.repo / "benchmark" / "reports" / "loop_log" / "state.json"),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

        self.addCleanup(self._tmp.cleanup)

    def _init(self, *, coverage=0.30, median=2.0, p95=10.0):
        report_path = self.reports_dir / "report.json"
        _write_report(report_path, coverage=coverage, median=median, p95=p95)
        summary = {"report": str(report_path)}
        with patch.object(calibration_loop, "_run_full_test_suite", return_value=(True, "")):
            with patch.object(calibration_loop, "run_benchmark", return_value=(3, summary)):
                exit_code = calibration_loop.cmd_init(
                    calibration_loop.build_arg_parser().parse_args(
                        ["init", "--config", str(self.config_path)]
                    )
                )
        self.assertEqual(exit_code, calibration_loop.EXIT_OK)


class InitTests(CalibrationLoopGitTestCase):
    def test_init_switches_off_main_and_records_baseline(self):
        self._init(coverage=0.30, median=2.0, p95=10.0)

        self.assertNotEqual(calibration_loop._current_branch(), "main")
        state = calibration_loop._load_state()
        self.assertEqual(state["iteration"], 0)
        self.assertAlmostEqual(state["baseline"]["coverage"], 0.30)
        self.assertEqual(state["quality_gate_thresholds"]["minimum_landmark_coverage"], 0.85)
        self.assertFalse(state["stopped"])

        baseline_copy = calibration_loop.LOOP_LOG_DIR / "iteration-0-baseline.report.json"
        self.assertTrue(baseline_copy.is_file())


class GateDecisionTests(CalibrationLoopGitTestCase):
    def _gate(self, *, coverage, median=2.0, p95=10.0, note="edit"):
        report_path = self.reports_dir / "gate_report.json"
        _write_report(report_path, coverage=coverage, median=median, p95=p95)
        summary = {"report": str(report_path)}
        with patch.object(calibration_loop, "_run_full_test_suite", return_value=(True, "")):
            with patch.object(calibration_loop, "run_benchmark", return_value=(3, summary)):
                return calibration_loop.cmd_gate(
                    calibration_loop.build_arg_parser().parse_args(["gate", "--note", note])
                )

    def test_gate_keeps_change_when_coverage_improves_and_gates_hold(self):
        self._init(coverage=0.30)
        (self.repo / "src" / "videoanalyst" / "pipeline.py").write_text("VALUE = 2\n", encoding="utf-8")

        exit_code = self._gate(coverage=0.45, median=3.0, p95=11.0)

        self.assertEqual(exit_code, calibration_loop.EXIT_OK)
        state = calibration_loop._load_state()
        self.assertEqual(state["iteration"], 1)
        self.assertTrue(state["history"][-1]["kept"])
        self.assertAlmostEqual(state["baseline"]["coverage"], 0.45)
        self.assertEqual(state["consecutive_no_improvement"], 0)

        log = json.loads((calibration_loop.LOOP_LOG_DIR / "iteration-1.json").read_text(encoding="utf-8"))
        self.assertEqual(log["status"], "kept")
        self.assertEqual(log["phase"], "safe")
        self.assertEqual(log["reason"], "safe_phase_coverage_improved")
        self.assertEqual(state["history"][-1]["phase"], "safe")
        self.assertEqual(state["history"][-1]["reason"], "safe_phase_coverage_improved")

        log_head = subprocess.run(
            ["git", "log", "-1", "--pretty=%s"], cwd=self.repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        self.assertIn("calibration-loop iter 1", log_head)

    def test_gate_reverts_when_coverage_does_not_improve(self):
        self._init(coverage=0.30)
        (self.repo / "src" / "videoanalyst" / "pipeline.py").write_text("VALUE = 2\n", encoding="utf-8")

        exit_code = self._gate(coverage=0.30, median=2.0, p95=10.0)

        self.assertEqual(exit_code, calibration_loop.EXIT_OK)
        state = calibration_loop._load_state()
        self.assertFalse(state["history"][-1]["kept"])
        self.assertEqual(state["consecutive_no_improvement"], 1)
        self.assertAlmostEqual(state["baseline"]["coverage"], 0.30)

        content = (self.repo / "src" / "videoanalyst" / "pipeline.py").read_text(encoding="utf-8")
        self.assertEqual(content, "VALUE = 1\n")

    def test_init_refuses_when_working_tree_is_not_clean(self):
        """Regression test: gate's revert can only be scoped correctly to `changed_paths`
        computed at gate time if nothing was already dirty at init -- otherwise a stray
        pre-existing uncommitted file (unrelated to any loop iteration) is
        indistinguishable from something an iteration created, and a revert could
        destroy it. init must refuse rather than silently adopt pre-existing mess."""

        bystander = self.repo / "unrelated_scratch_note.txt"
        bystander.write_text("do not touch me\n", encoding="utf-8")

        with patch.object(calibration_loop, "_run_full_test_suite", return_value=(True, "")):
            exit_code = calibration_loop.cmd_init(
                calibration_loop.build_arg_parser().parse_args(
                    ["init", "--config", str(self.config_path)]
                )
            )

        self.assertEqual(exit_code, calibration_loop.EXIT_PRECONDITION)
        self.assertIsNone(calibration_loop._load_state())
        self.assertTrue(bystander.is_file())
        self.assertEqual(bystander.read_text(encoding="utf-8"), "do not touch me\n")

    def test_gate_reverts_when_gate_threshold_exceeded_despite_coverage_gain(self):
        self._init(coverage=0.30)
        (self.repo / "src" / "videoanalyst" / "pipeline.py").write_text("VALUE = 2\n", encoding="utf-8")

        exit_code = self._gate(coverage=0.50, median=6.0, p95=10.0)

        self.assertEqual(exit_code, calibration_loop.EXIT_OK)
        state = calibration_loop._load_state()
        self.assertFalse(state["history"][-1]["kept"])

    def test_gate_aborts_on_protected_path_change_without_running_tests(self):
        self._init(coverage=0.30)
        (self.repo / "benchmark" / "annotations" / "seg1.json").write_text('{"tampered": true}', encoding="utf-8")

        with patch.object(calibration_loop, "_run_full_test_suite") as mock_tests:
            exit_code = calibration_loop.cmd_gate(
                calibration_loop.build_arg_parser().parse_args(["gate", "--note", "edit"])
            )
            mock_tests.assert_not_called()

        self.assertEqual(exit_code, calibration_loop.EXIT_PRECONDITION)
        state = calibration_loop._load_state()
        self.assertEqual(state["iteration"], 0)

    def test_gate_stops_loop_on_test_failure_and_reverts(self):
        self._init(coverage=0.30)
        (self.repo / "src" / "videoanalyst" / "pipeline.py").write_text("VALUE = 2\n", encoding="utf-8")

        with patch.object(calibration_loop, "_run_full_test_suite", return_value=(False, "boom")):
            exit_code = calibration_loop.cmd_gate(
                calibration_loop.build_arg_parser().parse_args(["gate", "--note", "edit"])
            )

        self.assertEqual(exit_code, calibration_loop.EXIT_STOPPED)
        state = calibration_loop._load_state()
        self.assertTrue(state["stopped"])
        self.assertEqual(state["stop_reason"], "test_failure")

        content = (self.repo / "src" / "videoanalyst" / "pipeline.py").read_text(encoding="utf-8")
        self.assertEqual(content, "VALUE = 1\n")

        # further gate calls refuse to run once stopped
        exit_code_again = calibration_loop.cmd_gate(
            calibration_loop.build_arg_parser().parse_args(["gate", "--note", "edit"])
        )
        self.assertEqual(exit_code_again, calibration_loop.EXIT_STOPPED)

    def test_gate_decision_log_records_phase_and_reason_in_unsafe_phase(self):
        """Item 7: decision logs record the phase and keep/revert reason."""

        self._init(coverage=0.99, median=22.0, p95=607.0)
        (self.repo / "src" / "videoanalyst" / "pipeline.py").write_text("VALUE = 2\n", encoding="utf-8")

        exit_code = self._gate(coverage=0.88, median=22.0, p95=250.0)

        self.assertEqual(exit_code, calibration_loop.EXIT_OK)
        state = calibration_loop._load_state()
        self.assertTrue(state["history"][-1]["kept"])
        self.assertEqual(state["history"][-1]["phase"], "unsafe")
        self.assertEqual(state["history"][-1]["reason"], "unsafe_phase_error_improved")

        log = json.loads((calibration_loop.LOOP_LOG_DIR / "iteration-1.json").read_text(encoding="utf-8"))
        self.assertEqual(log["phase"], "unsafe")
        self.assertEqual(log["reason"], "unsafe_phase_error_improved")

    def test_gate_refuses_without_prior_init(self):
        exit_code = calibration_loop.cmd_gate(
            calibration_loop.build_arg_parser().parse_args(["gate", "--note", "edit"])
        )
        self.assertEqual(exit_code, calibration_loop.EXIT_PRECONDITION)


class StopConditionTests(unittest.TestCase):
    def _state(self, **overrides):
        state = {
            "baseline": {"coverage": 0.5, "median_pixel_error": 10.0, "p95_pixel_error": 20.0},
            "quality_gate_thresholds": {
                "minimum_landmark_coverage": 0.85,
                "maximum_median_pixel_error": 5.0,
                "maximum_p95_pixel_error": 12.0,
            },
            "iteration": 1,
            "consecutive_no_improvement": 0,
        }
        state.update(overrides)
        return state

    def test_target_reached_requires_all_three_gates(self):
        state = self._state(baseline={"coverage": 0.90, "median_pixel_error": 4.0, "p95_pixel_error": 10.0})
        self.assertEqual(calibration_loop._stop_condition(state), "target_reached")

    def test_coverage_alone_does_not_reach_target(self):
        """Item 5 / coverage-alone regression: a full-image predictor that never
        declines to output can sit at ~99% coverage while both accuracy gates fail
        by an order of magnitude. Coverage passing must not stop the loop there."""

        state = self._state(baseline={"coverage": 0.99, "median_pixel_error": 22.0, "p95_pixel_error": 607.0})
        self.assertIsNone(calibration_loop._stop_condition(state))

    def test_accuracy_gates_alone_do_not_reach_target(self):
        state = self._state(baseline={"coverage": 0.40, "median_pixel_error": 4.0, "p95_pixel_error": 10.0})
        self.assertIsNone(calibration_loop._stop_condition(state))

    def test_missing_error_gate_thresholds_do_not_reach_target(self):
        state = self._state(
            baseline={"coverage": 0.90, "median_pixel_error": 4.0, "p95_pixel_error": 10.0},
            quality_gate_thresholds={"minimum_landmark_coverage": 0.85},
        )
        self.assertIsNone(calibration_loop._stop_condition(state))

    def test_iteration_limit(self):
        state = self._state(iteration=10)
        self.assertEqual(calibration_loop._stop_condition(state), "iteration_limit")

    def test_no_improvement_streak(self):
        state = self._state(consecutive_no_improvement=3)
        self.assertEqual(calibration_loop._stop_condition(state), "no_improvement_streak")

    def test_no_stop_when_progressing(self):
        state = self._state()
        self.assertIsNone(calibration_loop._stop_condition(state))


class PolicyDecisionTests(unittest.TestCase):
    """Pure unit tests for the two-phase keep/revert policy (`_evaluate_candidate`),
    independent of the git/benchmark plumbing `cmd_gate` wraps it in."""

    THRESHOLDS = {
        "minimum_landmark_coverage": 0.85,
        "maximum_median_pixel_error": 5.0,
        "maximum_p95_pixel_error": 12.0,
    }

    @staticmethod
    def _metrics(coverage, median, p95):
        return {"coverage": coverage, "median_pixel_error": median, "p95_pixel_error": p95}

    def test_unsafe_phase_kept_when_coverage_and_p95_both_improve_within_floor(self):
        """Item 1: coverage 99% -> 88% and p95 607 -> 250 is kept."""

        baseline = self._metrics(0.99, 22.0, 607.0)
        candidate = self._metrics(0.88, 22.0, 250.0)
        decision = calibration_loop._evaluate_candidate(baseline, candidate, self.THRESHOLDS)
        self.assertEqual(decision["phase"], "unsafe")
        self.assertTrue(decision["keep"])
        self.assertEqual(decision["reason"], "unsafe_phase_error_improved")

    def test_unsafe_phase_reverted_when_coverage_falls_below_minimum(self):
        """Item 2: coverage falling below 85% is reverted, even with a large error win."""

        baseline = self._metrics(0.99, 22.0, 607.0)
        candidate = self._metrics(0.80, 10.0, 50.0)
        decision = calibration_loop._evaluate_candidate(baseline, candidate, self.THRESHOLDS)
        self.assertEqual(decision["phase"], "unsafe")
        self.assertFalse(decision["keep"])
        self.assertEqual(decision["reason"], "coverage_below_minimum")

    def test_unsafe_phase_reverted_when_p95_improves_but_median_regresses(self):
        """Item 3: a p95 improvement paired with a median regression is reverted."""

        baseline = self._metrics(0.90, 10.0, 600.0)
        candidate = self._metrics(0.90, 12.0, 100.0)
        decision = calibration_loop._evaluate_candidate(baseline, candidate, self.THRESHOLDS)
        self.assertEqual(decision["phase"], "unsafe")
        self.assertFalse(decision["keep"])
        self.assertEqual(decision["reason"], "error_regressed")

    def test_unsafe_phase_reverted_when_metrics_are_unchanged(self):
        """Item 4: unchanged metrics are reverted -- a tie is not an improvement."""

        baseline = self._metrics(0.90, 10.0, 100.0)
        candidate = self._metrics(0.90, 10.0, 100.0)
        decision = calibration_loop._evaluate_candidate(baseline, candidate, self.THRESHOLDS)
        self.assertEqual(decision["phase"], "unsafe")
        self.assertFalse(decision["keep"])
        self.assertEqual(decision["reason"], "no_error_improvement")

    def test_safe_phase_kept_when_coverage_improves_and_gates_still_pass(self):
        """Item 6: once accuracy gates pass, a coverage improvement is kept."""

        baseline = self._metrics(0.85, 4.0, 10.0)
        candidate = self._metrics(0.90, 4.5, 11.0)
        decision = calibration_loop._evaluate_candidate(baseline, candidate, self.THRESHOLDS)
        self.assertEqual(decision["phase"], "safe")
        self.assertTrue(decision["keep"])
        self.assertEqual(decision["reason"], "safe_phase_coverage_improved")

    def test_safe_phase_reverted_when_accuracy_gate_regresses(self):
        baseline = self._metrics(0.85, 4.0, 10.0)
        candidate = self._metrics(0.95, 6.0, 10.0)
        decision = calibration_loop._evaluate_candidate(baseline, candidate, self.THRESHOLDS)
        self.assertEqual(decision["phase"], "safe")
        self.assertFalse(decision["keep"])
        self.assertEqual(decision["reason"], "accuracy_regressed")

    def test_safe_phase_reverted_when_coverage_does_not_improve(self):
        baseline = self._metrics(0.85, 4.0, 10.0)
        candidate = self._metrics(0.85, 4.0, 10.0)
        decision = calibration_loop._evaluate_candidate(baseline, candidate, self.THRESHOLDS)
        self.assertEqual(decision["phase"], "safe")
        self.assertFalse(decision["keep"])
        self.assertEqual(decision["reason"], "no_coverage_improvement")


class StatusCommandTests(CalibrationLoopGitTestCase):
    def test_status_not_initialized(self):
        exit_code = calibration_loop.cmd_status(argparse_namespace_stub())
        self.assertEqual(exit_code, calibration_loop.EXIT_STOPPED)

    def test_status_running(self):
        self._init(coverage=0.30)
        exit_code = calibration_loop.cmd_status(argparse_namespace_stub())
        self.assertEqual(exit_code, calibration_loop.EXIT_OK)


def argparse_namespace_stub():
    return calibration_loop.build_arg_parser().parse_args(["status"])


if __name__ == "__main__":
    unittest.main()
