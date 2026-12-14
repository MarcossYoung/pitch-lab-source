# Decisions needed before pitch calibration and loop training (2026-11-30)

Answer by number. "ok" accepts the recommendation. Recommendations are proposals, not decisions. Nothing here changes `SCORING_GRID.md` or the draft rubrics until you answer.

## Owner answers (2026-12-01)

| # | Owner answer | Open point |
|---|---|---|
| A1 | The owner does all calibration clicks | Assumed unchanged from the question: sealed frames included, no model output shown |
| A2 | Minimum 4 intersections per frame; the average is above 6 | A 4-point fit has no spare point, so its fit error cannot check it. Proposed: keep such frames as fit-only, marked unverified. Needs owner "ok" |
| A3 | Intersection review happens on another day, by the owner or an external tester | **Deferred.** No click-error floor yet, so no numeric calibration pass limit or A7 band. Proposed: the reviewer re-clicks without seeing the first clicks |

- **Priority:** the pitch detector (`PITCH_DETECTOR_PRIORITY.md`). Each match may be filmed by a different person, so a fixed-camera setup is not the route.
- **Compute:** testing runs on GPU. A full match may run on GPU only after tests pass on new 30 s clips with no calibration or labels.
- This does not approve any upload (D2) or commit (D4). A4-A10 are still open.

### Follow-up (2026-12-01)
- **Sealed frames (confirmed):** the owner does all player-detection and ground-calibration labels for the tests, sealed frames included. Showing no model output on them remains the working rule.
- **New footage:** the owner can supply many more frames and full matches; they may all be used on Kaggle and for training. This replaces "no match footage is uploaded" in older plans, for this new footage.
- **Applied boundary:** test frames, sealed frames, matches or clips held out for G2/G3, and grading clicks stay out of training and training uploads. Per-upload approval (`DETECTOR_RUBRIC.md` P9) is unchanged unless the owner changes it.
- **Constraint:** the owner is currently the only labeler.
- **A2:** the tool will say "no check possible" for a 4-point fit. No frame in either current corpus has only 4 points (minimum 6).

## A. Before any calibration click

| #   | Question                                                                                                         | Options                                                                                                                           | Recommendation                                                                                                                                                                                   | My opinions                                                                                                                                                                                                                              |
| --- | ---------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A1  | Will you click calibrations on all 50 test frames, including the 15 sealed ones, with no model output shown?<br> | per-frame clicks on the saved test image / video anchor chain                                                                     | Per-frame clicks, sealed included. Sealed frames stay out of all loop review. No click page has been prepared or checked for this yet; it is built after A1-A3                                   | I will calibrate the 50 test frames.                                                                                                                                                                                                     |
| A2  | How many points per frame?<br>                                                                                   | choose minimum fit and check points                                                                                               | At least 6 fit points and 2 separate check points, with 1 check on a boundary line near people. At least 4 fit points are mathematically needed. A frame that cannot meet the minimum follows A4 | Minimun 4 but in average it has been 6+                                                                                                                                                                                                  |
| A3  | How to measure your own click error?<br>review intersections another day.                                        | none / re-click some frames                                                                                                       | Click 5 open frames twice, on different days if practical                                                                                                                                        | review intersections another day.                                                                                                                                                                                                        |
| A4  | A test frame that cannot be calibrated. <br>                                                                     | (a) whole run is "not measurable" / (b) drop the frame from truth and detections in a new test-set version, before e1 is measured | (b), report the count, recheck minimum numbers. The new pass/fail code currently treats any excluded frame as not measurable, so under (b) the frame must leave the test set itself              | There should not be frames that are not posible to calibrate.                                                                                                                                                                            |
| A5  | In-goal depths for Hindu and Old Glory; Miami side B (one sample),<br>                                           | tape or official ground drawing / dead-ball clicks                                                                                | Drawing or tape if you can get it; otherwise dead-ball clicks with sample count and spread. Never assumed                                                                                        | This will be recalibrated in the test frames.                                                                                                                                                                                            |
| A6  | Do Old Glory video anchors need clicking now?                                                                    | now / later                                                                                                                       | Later. Per-frame calibration covers its test frames; anchors are needed only to run the pipeline on Old Glory                                                                                    | now, so we can start propagating the players inside the pitch and start working on only picking up players inside the pitch.                                                                                                             |
| A7  | Boundary band: how wide, and what happens to people in it                                                        | fixed width now / derive from measured error                                                                                      | Derive from A2-A3 error. Look at counts for several widths on truth only, then freeze one. Truth in the band, and its match, is neutral                                                          | lets derive it from measured error, see how many people fit in the bound, most likely only one person should be part of the measurement, side ref, rest will most likely end up being subs or medical team(which is not in our interest) |
| A8  | Box cut off by the image edge: when is it "cut off", what margin in pixels, and what then                        | keep if feet can be placed / always neutral                                                                                       | Neutral when the bottom edge or a side leaves the feet unplaceable; otherwise keep. Fix the pixel margin from truth boxes only. The new code never counts the top edge as cut off                | work with recommendation.                                                                                                                                                                                                                |
| A9  | A detection with no matching truth box that falls in the band                                                    | neutral / false alarm                                                                                                             | Neutral, with its count always reported                                                                                                                                                          | false alarm                                                                                                                                                                                                                              |
| A10 | Officials and substitutes at the touchline                                                                       | same position rule as everyone / special rule                                                                                     | Same position rule. Officials just off the pitch drop out of referee counts                                                                                                                      | officials should be counted even of they are on the boundary, substitutes should have the same as everyone else.                                                                                                                         |

## B. Before grid v2 (settle B1-B6 before e1 is measured on filtered frames)

| # | Question | Options | Recommendation |
|---|---|---|---|
| B1 | **Referee count.** Open frames hold exactly 50 referee boxes; the proposed minimum is 50. One removed by the filter makes the whole verdict "not measurable" | label more referee frames / make referee report-only if short | Decide now: label more frames if you want a referee guard; otherwise report-only whenever the filtered count is under 50 |
| B2 | Primary measure | player AP50 / other | Player AP50. Referee AP50 is not computed today. Fact to weigh: at the rubric's 300-detection cap, 3 of the 28 first-set open frames reached the cap with e1 (the Old Glory open frames peaked at 296), so low-confidence detections beyond 300 on those frames are left out of AP50 |
| B3 | Labels started from e1's suggestions, which favours e1 | accept as a stated limitation / box some frames blind / relabel | Box a few new frames per match blind to measure the disagreement. Any change to test truth needs a new version before e1 is measured |
| B4 | The grid says predictions are frozen before labels exist. That is impossible for these sets | replacement rule: freeze weights and settings before scoring, plus leakage checks / relabel | The replacement rule; record that suggestions were visible |
| B5 | **Speed limit: which machine, and how much slower is acceptable?** | laptop CPU, ratio at most 1.10 / larger ratio / GPU timing | Decide before round 1. By published model sizes, YOLOv8m does roughly 2.5-3 times the computation of YOLOv8s, so it would likely fail a 1.10 limit (not timed here) |
| B6 | Round 1's one change | YOLOv8m / same model with different data / other | YOLOv8m only if B5 allows the slowdown. Otherwise keep YOLOv8s and change the data, for example referee examples. Own-footage frames need every person and visible ball boxed and must be 10 s clear of test frames |
| B7 | **Near-duplicate cut-offs** (check P4) | accept proposed / add a manual look / another method | Accept as proposed with the stated limit, and look through a sample of the `jfc` images for footage from your league. See "Screen result" below |
| B8 | **Replacing e1.** The grid asks for 1,000 player observations; sealed has 275 | exempt detectors with a stated rule / add footage | Prefer a fourth match with 50+ sealed referees before the first replacement |
| B9 | Sealed confirmation on 15 frames | direction check only / require more data | Direction check only, using the rubric's rule. Not built yet |
| B10 | When the loop stops | as rubric section 3 | At most 3 rounds, stop at the first completed round that is not a pass; also stop after 2 invalid attempts or a refused upload |

## C. Pass/fail rules the draft leaves unclear (approve as a block, or name exceptions)

| # | Rule | Recommendation (in code today unless marked **setting**) |
|---|---|---|
| C1 | Zero detections (step 3) | Count after filtering at confidence 0.25, including detections on substitutes |
| C2 | A model with no referee class | Run is invalid ("not measurable"), not a zero-detection fail |
| C3 | Minimum numbers | Pooled gates need 50 pooled; only the per-match gate needs 20 per match |
| C4 | Per-match gate where e1 has no value despite enough truth (**setting**) | Not measurable |
| C5 | Noise (**settings** for the last two) | Spread of the pooled measure across draws; sample standard deviation; refuse undefined draws. Frames are resampled within a match; three videos cannot give a true by-clip estimate |
| C6 | Speed spread v (**supplied in the limits file**) | (slowest - fastest) / median over at least 3 repeat e1 runs; not computed by code yet |
| C7 | File freeze check (P1) | Record training and test manifests; the baseline needs its own freeze entry |
| C8 | Limits-must-come-first check (P12) | Limits must predate the earlier of the challenger's round settings and first freeze |
| C9 | A check that was not run | Invalid. A missing or false "everything boxed" declaration disqualifies |
| C10 | Calibration grades missing or filter not frozen | Invalid |
| C11 | Wrong-class overlaps; leaderboard "worst match" | A wrong-class box is filtered by its own foot position; show the worst per-match gate with its name |
| C12 | A second sealed set later | Today any earlier sealed use blocks all later ones. Give each sealed set its own ID, one use each (needs a code change) |

## D. Kaggle, records and saving

| # | Question | Recommendation |
|---|---|---|
| D1 | How to use the 30 GPU hours | Run the one-clip pipeline test (estimate under 1 h, unmeasured). Try the pinned training install in a short session. Hold full training until grid v2. An earlier run is possible but cannot be scored on our test frames or count as round 1. Check on the account page when the quota resets |
| D2 | Training upload approval | Approve `pilot-v3.zip`, sha256 `05fc21feac03edcc98491f5d31a36ca3c7da3fb92faa860f2bd733536dde279a`, and the new `train_gpu.py`, sha256 `1dc1c66e31284034c23ceafd84d5d6fe0f37ff8066fcd7365843801c158daafd`. If the dataset is already on Kaggle, check that it holds the same data |
| D3 | A subagent saw some sealed-frame details | While reading the test manifests, one subagent saw frame details (IDs, times, at least one scene note) for sealed Old Glory frames. A search also matched the description line in the sealed label files. It reported seeing no sealed images, boxes or labels. Recommendation: record it and carry on |
| D4 | Commit | Test labels and the new code are not in git. Approve a commit after a file-size and privacy check. The new training manifest is about 1.25 MB |

## Screen result behind B7

- All 2,498 images in `pilot-v3` were compared with all 50 test frames: **0 flagged**. Highest feature-match count on any training image: 9, against cut-offs of 20 and 35. Closest picture hash: 8, against a cut-off of 6 (a thin margin).
- On made-up copies of test footage, the near-duplicate tier found 175/175 exact moments but only 621/875 within 1 s. It cannot reliably tell footage near a test frame from footage 60 s or more away, and was not shown to catch other camera angles or rotated copies.
- The cut-offs were chosen and measured on the same samples; one tier was added after the first results. They stay **proposed** until you answer B7.
- The 10-second time check cannot cover public images, which have no timestamps. "0 flagged" does not prove the data is clean. The same limits apply to e1, whose link to this zip rests on its name and date only.

## Not built yet (no decision needed)

The pitch filter, run log and pass/fail code are not connected to the scorer. Nothing turns e1's noise results into a limits file. The sealed confirmation rule, timing adapter, IoU 0.4 and matched-IoU reports and some result-record tables are missing. The pass/fail code accepts only made-up data until the rubric is in force. The click page for test-frame calibration comes after A1-A3.
