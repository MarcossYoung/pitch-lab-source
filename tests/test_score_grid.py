import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from grid_predictions import choose_floor  # noqa: E402
from score_blind_teams import score_predictions  # noqa: E402
from score_grid import BUCKETS, evaluate, gates, load_pair, main, markdown, pool, sha256, tally  # noqa: E402

N = 10000      # 1 observation = 0.01 point


def counts(right, wrong, players=N, nonplayers=N, given=0):
    return {"players": players, "right": right, "wrong": wrong, "none": players - right - wrong, "segments": 1, "segments_not_right": 0,
            "referee": nonplayers, "referee_given": given, "other": 0, "other_given": 0,
            "buckets": {b: {"players": 0, "right": 0, "wrong": 0, "none": 0} for b in BUCKETS}}


def judge(right=8000, wrong=100, given=1000, base=(8000, 100, 1000)):
    return gates({"a": counts(base[0], base[1], given=base[2])}, {"a": counts(right, wrong, given=given)})


class GateBoundaryTests(unittest.TestCase):
    def test_t1_exactly_three_points_passes_and_one_observation_less_is_no_harm(self):
        self.assertEqual(judge(right=8300)["verdict"], "PASS")
        below = judge(right=8299)
        self.assertEqual((below["gates"]["T1"], below["verdict"]), (False, "NO HARM"))

    def test_t1_exact_boundary_is_not_lost_to_float_rounding(self):
        base, new = counts(700, 0, players=1000), counts(730, 0, players=1000)
        self.assertTrue(gates({"a": base}, {"a": new})["gates"]["T1"])

    def test_no_harm_lower_edge(self):
        self.assertEqual(judge(right=7900)["verdict"], "NO HARM")
        self.assertEqual(judge(right=7899)["verdict"], "FAIL")

    def test_t2_wrong_limit(self):
        self.assertEqual(judge(right=8300, wrong=200)["verdict"], "PASS")
        over = judge(right=8300, wrong=201)
        self.assertEqual((over["gates"]["T2"], over["verdict"]), (False, "FAIL"))
        self.assertEqual(judge(wrong=201)["verdict"], "FAIL")             # also sinks NO HARM

    def test_t3_non_player_limit(self):
        self.assertEqual(judge(right=8300, given=1500)["verdict"], "PASS")
        over = judge(right=8300, given=1501)
        self.assertEqual((over["gates"]["T3"], over["verdict"]), (False, "FAIL"))
        self.assertEqual(judge(given=1501)["verdict"], "FAIL")

    def test_t3_counts_referee_and_other_together_and_passes_with_none(self):
        base, new = counts(8000, 0, nonplayers=50), counts(8300, 0, nonplayers=50)
        new.update(other=50, other_given=6)
        base.update(other=50)
        self.assertEqual(gates({"a": base}, {"a": new})["nonplayer_rise"], Fraction(6, 100))
        self.assertTrue(gates({"a": counts(8000, 0, nonplayers=0)}, {"a": counts(8300, 0, nonplayers=0)})["gates"]["T3"])

    def test_t4_single_clip_limit(self):
        base = {"a": counts(8000, 0), "b": counts(8000, 0)}
        ok = gates(base, {"a": counts(9000, 0), "b": counts(7800, 0)})
        self.assertEqual((ok["gates"]["T4"], ok["verdict"]), (True, "PASS"))
        bad = gates(base, {"a": counts(9000, 0), "b": counts(7799, 0)})
        self.assertEqual((bad["gates"]["T4"], bad["worst_clip"], bad["verdict"]), (False, "b", "FAIL"))

    def test_baseline_ceiling(self):
        at = judge(right=10000, wrong=0, base=(9700, 100, 1000))
        self.assertEqual((at["baseline_above_ceiling"], at["verdict"]), (False, "PASS"))
        above = judge(right=10000, wrong=0, base=(9701, 100, 1000))
        self.assertEqual((above["baseline_above_ceiling"], above["verdict"]), (True, "NO HARM"))

    def test_pooling_is_weighted_by_observations(self):
        base = {"big": counts(800, 0, players=1000), "small": counts(50, 0, players=100)}
        new = {"big": counts(800, 0, players=1000), "small": counts(100, 0, players=100)}
        self.assertEqual(gates(base, new)["gain"], Fraction(50, 1100))


OBS = [{"segment_id": s, "frame_index": f, "colour_current": a, "challenger": b} for s, f, a, b in (
    ("t1", 0, 0, 0), ("t1", 1, 0, 1), ("t2", 0, 1, 1), ("t2", 1, None, 1), ("r", 0, None, 0), ("o", 0, 1, None), ("m", 0, 0, 0), ("s", 0, 0, 0))]
VERDICTS = {"t1": "team0", "t2": "team1", "r": "referee", "o": "other", "m": "mixed", "s": "skip"}


class TallyTests(unittest.TestCase):
    def test_counts_height_buckets_and_segments(self):
        heights = {("t1", 0): 24.9, ("t1", 1): 25.0, ("t2", 0): 39.9, ("t2", 1): 40.0}
        c = tally(OBS, VERDICTS, "colour_current", heights)
        self.assertEqual([c[k] for k in ("players", "right", "wrong", "none")], [4, 3, 0, 1])
        self.assertEqual([c["buckets"][b]["players"] for b in BUCKETS], [1, 2, 1, 0])
        self.assertEqual((c["referee"], c["referee_given"], c["other"], c["other_given"]), (1, 0, 1, 1))
        self.assertEqual((c["segments"], c["segments_not_right"]), (2, 1))        # half right counts as mostly not right

    def test_agrees_with_score_blind_teams_and_ignores_team_naming(self):
        swapped = [{**o, "challenger": None if o["challenger"] is None else 1 - o["challenger"]} for o in OBS]
        for observations in (OBS, swapped):
            reference = score_predictions(observations, VERDICTS)["challenger"]
            c = tally(observations, VERDICTS, "challenger")
            self.assertEqual(round(c["right"] / c["players"], 4), reference["right"])
        self.assertEqual(tally(swapped, VERDICTS, "challenger")["right"], 3)
        self.assertEqual(pool([tally(OBS, VERDICTS, "challenger")] * 2)["players"], 8)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pair(self, clip, good=True, verdicts=VERDICTS, review_clip=None):
        predictions, review = self.root / f"{clip}.json", self.root / f"{clip}-review.json"
        observations = [{**o, "challenger": 0 if o["segment_id"] == "t1" else 1 if good and o["segment_id"] == "t2" else None} for o in OBS]
        predictions.write_text(json.dumps({"clip": clip, "observations": observations}), encoding="utf-8")
        review.write_text(json.dumps({"teams_file": f"none/clip_hindu_{review_clip or clip}/tracks.json", "verdicts": verdicts}), encoding="utf-8")
        return str(predictions), str(review)

    def ledger(self, *pairs, labels="none"):
        path = self.root / "ledger.txt"
        path.write_text("".join(f"{sha256(p)} x 2026-01-01T00:00:00Z labels_at_record={labels} {p}\n" for p, _ in pairs), encoding="utf-8")
        return path

    def test_same_segment_ids_in_two_clips_are_not_mixed(self):
        flipped = {**VERDICTS, "t1": "team1", "t2": "team0"}
        ev = evaluate([load_pair(*self.pair("100_120")), load_pair(*self.pair("608_638", verdicts=flipped))], "development", ledger=None)
        self.assertEqual(ev["pooled"]["challenger"]["right"], 8)

    def test_a_test_block_passes_only_with_a_ledger_sha_recorded_before_labels(self):
        pair = self.pair("100_120")
        frozen = evaluate([load_pair(*pair)], "test", self.ledger(pair))
        self.assertTrue(frozen["all_frozen"])
        self.assertEqual(frozen["results"]["challenger"]["shown"], "PASS")
        for ledger in (None, self.ledger(pair, labels="present")):
            late = evaluate([load_pair(*pair)], "test", ledger)
            self.assertEqual(late["results"]["challenger"]["shown"], "CANNOT PASS (after labels)")
            self.assertIn("AFTER LABELS", markdown(late))
        ledger = self.ledger(pair)
        Path(pair[0]).write_text(Path(pair[0]).read_text(encoding="utf-8") + " ", encoding="utf-8")
        self.assertFalse(evaluate([load_pair(*pair)], "test", ledger)["all_frozen"])

    def test_refusals(self):
        with self.assertRaises(SystemExit):                       # development clip in a test block
            evaluate([load_pair(*self.pair("1854_1872"))], "test", None)
        with self.assertRaises(SystemExit):                       # review of another clip
            load_pair(*self.pair("100_120", review_clip="608_638"))
        with self.assertRaises(SystemExit):                       # reviewed segment without predictions
            load_pair(*self.pair("100_120", verdicts={**VERDICTS, "absent": "team0"}))
        with self.assertRaises(SystemExit):                       # same clip twice
            evaluate([load_pair(*self.pair("100_120"))] * 2, "development", None)

    def test_append_keeps_earlier_blocks(self):
        board = self.root / "experiments/leaderboard.md"
        pair = self.pair("100_120")
        for title in ("first", "second"):
            main(["--kind", "development", "--pair", *pair, "--append", str(board), "--title", title, "--ledger", str(self.root / "no")])
        text = board.read_text(encoding="utf-8")
        self.assertEqual(text.count("DEVELOPMENT:"), 2)
        self.assertLess(text.index("first"), text.index("second"))


class FloorRuleTests(unittest.TestCase):
    @staticmethod
    def row(score, rise, ok):
        return {"right_minus_wrong": score, "nonplayer_rise": rise, "t3": ok}

    def test_best_score_among_floors_meeting_t3(self):
        self.assertEqual(choose_floor({30: self.row(.90, .01, True), 25: self.row(.95, .04, True), 20: self.row(.99, .2, False)}), 25)

    def test_tie_goes_to_the_higher_floor(self):
        self.assertEqual(choose_floor({30: self.row(.9, .0, True), 25: self.row(.9, .0, True), 20: self.row(.8, .0, True)}), 30)

    def test_none_meets_t3_takes_the_smallest_rise_then_the_higher_floor(self):
        self.assertEqual(choose_floor({30: self.row(.5, .2, False), 25: self.row(.9, .1, False), 20: self.row(.99, .3, False)}), 25)
        self.assertEqual(choose_floor({30: self.row(.5, .1, False), 25: self.row(.9, .1, False), 20: self.row(.99, .3, False)}), 30)


if __name__ == "__main__":
    unittest.main()


def test_substitute_verdicts_count_as_other():
    from score_grid import tally
    observations = [{"segment_id": s, "frame_index": 0, "m": v} for s, v in (("p", 0), ("a", 0), ("b", None))]
    counts = tally(observations, {"p": "team0", "a": "sub_team0", "b": "sub_team1"}, "m")
    assert (counts["players"], counts["other"], counts["other_given"]) == (1, 2, 1)
