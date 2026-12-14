# Tracking: proxy-metric comparison (2026-11-13)

No continuous identity labels exist, so tracker settings are compared with proxy metrics over identical cached detections. Proxies flag *probable* problems; they are not identity accuracy.

Detections: e1 (YOLOv8s, 1280 px, class-agnostic NMS, conf >= 0.10, player+referee classes) on every native frame of 544-574 s (frames 16320-17220, 901 frames),
cached by `python -m videoanalyst.tracking_proxy cache ...` (cache untracked, 2.7 MB). Grid: `python -m videoanalyst.tracking_proxy grid --cache ... --video ... --output-dir <fresh>`; results in `output/tracking_proxy/grid-20261113c/results.json`.

Metrics: IDs; median track length; probable broken links (a track starting <= 1 s after another ended, within 1 box height, similar size); implausible jumps (raw and camera-compensated:
median box motion between sampled frames subtracted); frames with duplicate tracks (IoU >= 0.7); share of observations in tracks >= 3 s.

| Config | IDs | Median track (s) | Probable broken links | Duplicate-track frames | Obs in >=3 s tracks |
| --- | --- | --- | --- | --- | --- |
| ByteTrack 10 fps, conf >= .25 (approximates current pipeline) | 206 | 1.75 | 83 | 5 | 0.83 |
| ByteTrack 10 fps, conf >= .10 | 208 | 1.80 | 87 | 4 | 0.84 |
| ByteTrack 30 fps (native) | 277 | 1.20 | 148 | 38 | 0.80 |
| ByteTrack 5 fps | 173 | 1.80 | 64 | 3 | 0.80 |
| ByteTrack 10 fps, memory 6 s | 202 | 1.90 | 89 | 1 | 0.86 |
| ByteTrack 10 fps, match_thresh .9 (looser) | 131 | 3.20 | 26 | 6 | 0.91 |
| ByteTrack 10 fps, match_thresh .95 | 107 | 4.90 | 14 | 8 | 0.94 |
| BoT-SORT + camera-motion compensation, 10 fps | 164 | 2.30 | 65 | 4 | 0.87 |
| **BoT-SORT + GMC, 10 fps, match_thresh .9** | **102** | **3.80** | **17** | 6 | 0.92 |

Findings
- Native frame rate is the worst setting (277 IDs, 38 duplicate-track frames); 5-10 fps tracking is better for this detector.
- Looser association is the largest single gain (208 -> 131 IDs); camera-motion compensation helps further (BoT-SORT loose: 102 IDs, median 3.8 s).
- Jump metrics are ~0 for every setting even after camera compensation (1 flag at match_thresh .95/6 s memory), so the proxies cannot see ID swaps. Looser matching trades fragmentation
  for possible swaps and nothing here measures that. Do not read the broken-link counts as identity quality.
- Visual check (`grid-20261113c/pack-ids-compare.jpg`, 569-572 s): open-field players keep one ID across the four seconds in both baseline and candidate; inside the ruck/pack neither keeps stable IDs.
- Still ~100 IDs for ~30 players over 30 s; those include referees, touchline staff and pack players tracked in fragments.
- Bug caught on the way: the first BoT-SORT run silently fell back to no motion compensation (detections wrapper lacked `xyxy`); fixed and tested before any BoT-SORT number was used.
- Working choice (provisional): BoT-SORT with GMC, ReID off, 10 fps tracker rate, detections >= 0.10, match_thresh 0.9. Not yet wired into `videoanalyst.tracking`, which still runs default ByteTrack.

## Wired into `videoanalyst.tracking` (2026-11-18)

The tracking command now defaults to the provisional preset: BoT-SORT with camera-motion compensation (`src/videoanalyst/trackers/botsort_gmc_loose.yaml`),
detector confidence 0.10, tracker stride 3 (10 fps), class-agnostic NMS. Python API defaults (used by `visualize.py` and tests) are unchanged; reproduce the old behaviour with
`--tracker-config bytetrack.yaml --confidence 0.25 --tracker-stride 1 --no-agnostic-nms`. Pinned by `tests/test_tracking_cli_defaults.py`.

Check: `python -m videoanalyst.tracking output/clip_544_574/frames/manifest.json --output-json ... --model output/finetune/e1-v8s-1280/best.pt --image-size 1280 --classes 0 1`
gave 100 IDs, median track 4.0 s, 19 probable broken links, 3 duplicate-track frames (offline grid for the same setting: 102 / 3.8 s / 17 / 6).

## Identity spot-check (human review)

`python -m videoanalyst.track_review build --tracks <tracks.json> --video <video> --output-dir <fresh> --clip-start-seconds 544 --first-frame 16320`
writes a standalone page: (A) one strip of crops per track in the least-overlapped 10 s window (judge: same player throughout / different players / unusable),
(B) the probable broken-link pairs from the whole clip (same player / different / can't tell). Export the JSON and run `python -m videoanalyst.track_review score <export.json>`.
Swap rate = tracks judged "different" / tracks judged same or different (measures merges/swaps, the risk of loose matching).
Link precision = pairs judged "same" / pairs judged same or different (how many broken-link flags are real fragmentation).
Built page: `output/track_review/e1-preset-20261118/index.html` (window 3-13 s of the clip, i.e. 547-557 s; 23 tracks, 19 link pairs). The window avoids packs by design, so it cannot validate in-pack identity.

## Identity spot-check results (2026-11-18, one reviewer)

Review file: `benchmark/annotations/track-identity/review-e1-preset-20261118.json` (tracks hash matches `output/track_review/e1-preset-20261118`; window 547-557 s; tracker = the rugby preset on e1 detections).

| Measure | Result |
| --- | --- |
| Tracks reviewed | 23 of 23 |
| Same player throughout | 13 |
| Different players (swap or merge) | 4 (tracks 6, 7, 8, 16) |
| Unusable (not a player / outside the pitch / too small) | 6 (tracks 13, 18, 20, 21, 22, 28) |
| Swap rate among judged tracks | 4 / 17 = 0.24 |
| Broken-link pairs reviewed | 19 of 19 |
| Same player (real fragmentation) | 8 |
| Different players | 6 |
| Can't tell | 5 |
| Link precision among judged pairs | 8 / 14 = 0.57 |

- **All four "different" tracks are scrum/ruck cases.** Each starts on one standing player (e.g. a white-shirted player, a blue player) and, when that player goes into the pack, the box
  stays on the track but then covers a mass of several players (see `different-tracks.jpg`). The 13 "same" tracks are open-field players held for 10 s. So loose matching does not swap
  open-field players here, but it keeps IDs through contact where the identity is no longer meaningful.
- **Six of 23 tracks are not players** (two are outside the pitch per the reviewer: tracks 18 and 21). Tracks need a pitch/people filter like the detections got.
- **The broken-link proxy overstates fragmentation.** Of 19 flagged pairs only 8 are confirmed same-player; 6 are different players, 5 are undecidable. Linking pairs by that rule would merge different players,
  so do not auto-merge on it. Real recoverable fragmentation in this clip is roughly 8 to 13 links, not 19.
- Limits: one reviewer, one 10 s window (which still contains a scrum at its start), the baseline tracker was not reviewed, so this does not show the loose preset is better than the old one; it shows where the preset fails.
- Reviewer note outside the export: "track 7 and 33 are the same player". The page had no track 33; the only link involving track 7 is 7 -> 66, which the export records as same.
