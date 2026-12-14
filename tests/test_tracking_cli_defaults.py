import unittest
from pathlib import Path

from videoanalyst import tracking


class TrackingCliDefaultTests(unittest.TestCase):
    def parse(self, *extra):
        return tracking.build_arg_parser().parse_args(["manifest.json", "--output-json", "out.json", *extra])

    def test_defaults_are_the_rugby_preset(self):
        a = self.parse()
        self.assertEqual((a.confidence, a.tracker_stride, a.agnostic_nms), (0.10, 3, True))
        self.assertTrue(Path(a.tracker_config).is_file())
        self.assertIn("botsort", Path(a.tracker_config).read_text())

    def test_preset_yaml_values(self):
        text = Path(tracking.RUGBY_TRACKER_CONFIG).read_text()
        for needle in ("match_thresh: 0.9", "with_reid: False", "gmc_method: sparseOptFlow", "track_low_thresh: 0.1"):
            self.assertIn(needle, text)

    def test_old_behaviour_is_still_reachable(self):
        a = self.parse("--tracker-config", "bytetrack.yaml", "--confidence", "0.25", "--tracker-stride", "1", "--no-agnostic-nms")
        self.assertEqual((a.tracker_config, a.confidence, a.tracker_stride, a.agnostic_nms), ("bytetrack.yaml", 0.25, 1, False))

    def test_python_api_defaults_are_unchanged(self):
        import inspect
        sig = inspect.signature(tracking.run_tracking_on_manifest).parameters
        self.assertEqual((sig["tracker_config"].default, sig["confidence"].default, sig["tracker_stride"].default), ("bytetrack.yaml", 0.25, 1))


if __name__ == "__main__":
    unittest.main()
