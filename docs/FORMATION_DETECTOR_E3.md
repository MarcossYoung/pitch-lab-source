# Formation detector e3 (YOLOv8s, 1280 px, 100 epochs, Kaggle T4; `pilot-v4-formations`, 7 classes) - scored 2026-11-20

Weights and `results.csv`: `output/finetune/e3-v8s-1280-formations/` (untracked). Scoring: `scoring/public-splits.json`.

## Public splits (same sources as the training data, so optimistic)
| class | valid AP50 (n inst.) | test AP50 (n inst.) | test recall |
|---|---|---|---|
| player | 0.86 | 0.88 | 0.78 |
| referee | 0.83 | 0.88 | 0.75 |
| ball | 0.25 | 0.41 | 0.39 |
| ruck | 0.79 (51) | 0.63 (36) | 0.38 |
| maul | 0.77 (33) | 0.82 (13) | 0.69 |
| scrum | 0.97 (54) | 0.97 (24) | 0.92 |
| lineout | 0.68 (34) | 0.89 (25) | 0.84 |
Overall mAP50 0.735 (valid) / 0.783 (test). Test counts for maul, lineout and scrum are 13-25 instances: wide error bars.

## Our footage (the real test): does not transfer
`scripts/detect_formations.py` on `clip_544_574` and `clip_1456_1486` (151 frames each, conf >= 0.15): **zero ruck / maul / scrum / lineout boxes**, and none even at conf 0.01 on three frames that contain obvious contact. Players, referees and the ball are detected normally (ball up to 0.8, unscored; the ball class is weak on public data). Training formation boxes are about 4-8% of the image width, so scale alone does not explain it; the likely cause is the domain gap (camera angle, resolution, play type) between the public footage and the fixed wide camera.

Decision: public data is not enough for stages B-D on this camera. Labels from our own footage are needed (roadmap M4); contact episodes from `player_linking` can pre-propose the boxes so the owner only assigns the type.

## Follow-up 2026-11-21: zoomed tiles and a stand-in gate (scored on the owner's 31 labelled frames of clip_544_574: 18 scrum, 4 ruck boxes)
- Labelled scrum boxes are small: median 11% of image width x 5% of height (about 215 x 57 px of 1920 x 1080).
- Tiled inference (`scripts/tile_formations.py`, half-overlapping tiles, 1280 px per tile, conf 0.05, IoU >= 0.3): **960x540 tiles find 7/18 scrums and 2/4 rucks** (full frame: 0). Cost: 11 ruck + 17 scrum detections, 15 of them match no label (some may be unlabelled formations). 3.7 min for 31 frames on CPU. Output `06_formations/tiles-e3-960x540-c05.json`.
- **640x360 tiles (2x zoom) find 13/18 scrums and 3/4 rucks** (72% / 75%), 54 detections of which 27 match no label (18 of them rucks); 9.8 min for 31 frames on CPU. Output `06_formations/tiles-e3-640x360-c05.json`. More zoom helps, at 2.7x the cost and more ruck false alarms.
- Zoom helps a lot, but ruck precision is poor and it is slow; retraining on our own labels is still the main fix.
- Stand-in gate (`src/videoanalyst/formation_gate.py`): the tracker gives only 4-9 boxes inside a 16-player scrum (packed players merge into contact-group boxes), so it follows groups that stay put >= 2 s instead of counting players. Result on the labelled frames: **22/22 formation frames flagged, 4/9 non-formation frames correctly clear**. The 5 false alarms are mixed: frames 135, 150 are ground-level tackle/rucks that were not labelled, frame 100 is a loose line of players after the scrum. Compactness (spread of boxes) did not separate them, so it was not added. Thresholds come from this one clip. Treat the gate as a candidate generator for contact linking (M3), not as a scrum/ruck classifier. `06_formations/gate-v2.json` (both clips; the second clip has no labels yet, 8 episodes).
- Owner's scrum-half/referee idea (each team's scrum-half on one side, referee on either side) is not used yet: it needs player labels around the scrum, see the training-set plan.

## Second clip (clip_1456_1486), owner labels 2026-11-24: 31 frames, 18 ruck boxes, 13 frames without a formation
- 640x360 tiles, conf 0.05: **11/18 rucks** found; 49 detections, 36 match no label (27 ruck, 9 scrum; no scrum is labelled on this clip). Over both clips: scrum 13/18, ruck 14/22.
- Stand-in gate (first untuned test): 16/18 formation frames flagged but only 2/13 empty frames clear, **barely better than flagging every frame**. First clip with corrected teams: unchanged (22/22, 4/9).

