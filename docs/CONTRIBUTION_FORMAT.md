# contribution-v1: the zip a contributor sends

One zip, produced by the browser tool, read by `scripts/ingest_contribution.py`. The ingest rejects anything that does not
match this page exactly. Strictness is deliberate: unknown fields and files are refused, not ignored.

```
contribution.zip
  labels.json
  consent.json
  sampler.json
  players.json       (optional)
  frames/            (optional folder entry)
    f<number>.jpg    1 to 30 files
```

`<number>` is the frame number, or the time in milliseconds when the browser cannot know the frame number: digits only,
1 to 9 of them, no sign, no padding needed (`f1234`, `f90250`). It is the frame's identity inside the contribution and
becomes `frame_index` in our corpus. `f12` and `f012` are the same index and count as a duplicate. Names are lower case.

## Zip limits (any breach rejects the whole zip)
- At most 40 entries; at most 30 frames.
- Names: only the patterns above. No absolute paths, `..`, backslashes, drive letters (`:`), empty parts, control
  characters, duplicates, symlinks, encrypted entries; compression must be stored or deflate.
- Each entry at most 15 MB uncompressed; whole zip at most 120 MB uncompressed. The real decompressed size must equal the
  declared size.
- Compression ratio above 100:1 (entry over 64 KB, or the whole archive) is refused.
- JSON size caps: `labels.json` 1 MB, `consent.json` 64 KB, `sampler.json` 256 KB, `players.json` 1 MB. JSON must be UTF-8, no `NaN`/`Infinity`.
- Images: real JPEG (`FF D8 FF`), each side at most 8192 px, at most 40 megapixels.

## labels.json (required)
```json
{
  "schema": "contribution-v1",
  "tool_version": "pitch-lab-0.1.0",
  "frames": [
    {
      "frame_id": "f1234",
      "time_seconds": 41.1333,
      "width": 1280, "height": 720,
      "image_sha256": "<64 hex, sha256 of frames/f1234.jpg exactly as stored in the zip>",
      "points": [{"name": "halfway_x_touchline_a", "pixel": {"x": 612.4, "y": 301.0}, "obstructed": false}],
      "position_unknown_points": [{"name": "dead_ball_line_a_x_touchline_a", "pixel": {"x": 20.5, "y": 410.2}}],
      "skipped": false,
      "skip_reason": ""
    }
  ]
}
```
Required: `schema`, `tool_version` (text), `frames` (1-30), and per frame `frame_id`, `time_seconds` (finite, >= 0), `width`,
`height`, `image_sha256`, `points`. Optional per frame: `position_unknown_points` (default `[]`), `skipped` (default
`false`), `skip_reason` (default `""`, max 300 chars). `obstructed` is optional per point (default `false`); it means a player
covers the spot. Unknown keys anywhere in this file are refused.

### Optional per-frame `fit` (tool_version `pitch-lab-0.2.0` and later)
The camera fit the page itself made from the clicks and draws the pitch with. Additive: the schema stays `contribution-v1`
(a new optional key, nothing renamed or removed), and zips without it ingest exactly as before. A zip *with* it is refused by
an ingest older than this change (it rejects unknown fields), so deploy the ingest first. Sent only for frames where the page
has a fit (4+ points with a known position that pin a homography down); absent otherwise.
```json
"fit": {
  "model": "homography-dlt-lm-v1",
  "image_to_pitch_homography": [[h00, h01, h02], [h10, h11, h12], [h20, h21, 1]],
  "pitch_to_image_homography": [[...], [...], [...]],
  "rms_m": 0.21, "n_points": 7, "n_points_used": 7,
  "pitch_length_m": 100, "pitch_width_m": 70, "in_goal_depth_known": false,
  "mirrored": false, "status": "checked"
}
```
- `image_to_pitch_homography`: 3x3, row-major, scaled so `[2][2] = 1`. Maps a full-resolution image pixel `(x, y, 1)` (origin top
  left, x right, y down, as in `points[].pixel`) to pitch metres: `(X/W, Y/W)` of `H @ (x, y, 1)`. It is the same matrix the page
  uses to draw the pitch lines over the frame (OpenCV-style DLT + Levenberg-Marquardt, like `cv2.findHomography(.., 0)`).
- `pitch_to_image_homography`: its inverse, same scaling; optional (the ingest does not need it).
- Pitch axes, metres, the catalog's: origin at the corner where goal line A meets touchline A; `x` runs along the pitch from goal
  line A (0) to goal line B (100); `y` runs across from touchline A (0) to touchline B (70). Always 100 x 70 (the catalog
  assumption); `pitch_length_m`/`pitch_width_m` echo that, not the contributor's declared size.
- `in_goal_depth_known`: always `false` for this tool (in-goal depth is unknown, so dead-ball points are never fitted).
- `n_points`: clicks with a known pitch position; `n_points_used`: how many the fit used (all of them today).
- `rms_m`: RMS pixel->pitch residual in metres over the used points; `null` when there are fewer than 5 (nothing to check against).
- `mirrored`: the page's check that the fit reverses handedness (true usually means points named the wrong way round).
- `status`: `checked` (5+ points) or `no_check_possible` (exactly 4).
The ingest validates shape and ranges (finite non-singular matrices, `rms_m` 0-1000, counts 0-120 with used <= n, 20-300 m
length, 20-200 m width, known statuses). Any malformed `fit` rejects the zip.

Rules checked by the ingest:
- `frame_id` is `f` + digits and `frames/<frame_id>.jpg` must exist. Every image in `frames/` needs a labels entry.
- The JPEG decodes at exactly `width` x `height`; `image_sha256` matches; no two frames share an image.
- `points[].name` is a name in the app catalog (`labeling_app.registry.catalog_for`): the 54 line crossings
  (`<x_line>_x_<y_line>`) and `goal_post_a..d`. The in-goal depth of a contributor's match is always unknown, so the four
  `dead_ball_line_{a,b}_x_touchline_{a,b}` names go in `position_unknown_points`, never in `points`, and nothing else
  goes there.
- Pixels are finite numbers with `0 <= x < width`, `0 <= y < height`, in full-resolution image pixels (not screen pixels).
- No point name twice in a frame (across both lists).
- A frame is usable when `skipped` is false and it has at least 4 `points` (known pitch position). A frame with 1-3 points
  that is not skipped is accepted but recorded as unusable (its clicks are not used). A `skipped` frame keeps its image
  but no clicks are used. At least one usable frame is required.

## consent.json (required)
```json
{
  "schema": "contribution-v1",
  "contributor_handle": "sam_h",
  "contact": "sam@example.org",
  "filmer": "Sam's club videographer",
  "ground": "Oak Park, pitch 2",
  "match_date": "2026-11-14",
  "pitch_length_m": {"known": false, "value": null},
  "pitch_width_m": {"known": true, "value": 68},
  "licence_statement_version": "2026-12-a",
  "granted": {"training": true, "publish_frames": false},
  "accepted_at": "2026-12-11T09:30:00Z"
}
```
Required: `schema`, `contributor_handle` (max 80), `filmer` (max 200, free text, `unknown` is fine), `ground` (max 200, free
text), `licence_statement_version`, `granted` (both booleans present), `accepted_at` (text, ISO 8601 recommended), and
`granted.training` must be `true`. Optional: `contact`, `match_date` (text, `YYYY-MM-DD` recommended), `pitch_length_m`,
`pitch_width_m` (each `{known: bool, value: positive number or null}`; recorded for reference only, our catalog assumes
100 x 70 m). `publish_frames` is stored as given; `false` means the frames never leave our team.

## sampler.json (required file, free-form)
Any JSON object (the sampler settings used to pick the frames). Stored untouched next to the data; only validity and the
size cap are checked.

## players.json (optional)
Sent only when the contributor marked players or ran "Find players" on a ticked frame. Zips without it are still valid.
```json
{
  "schema": "players-v1",
  "model": {"name": "e1-v8s-1280-fp16", "confidence_threshold": 0.25, "nms_iou": 0.6},
  "teams": {"A": {"name": "Sharks", "shirt_rgb": [150, 190, 230]}, "B": {"name": "", "shirt_rgb": null}},
  "frames": [{"frame_id": "f1234", "reviewed": true, "detection": {"off_pitch_dropped": 4},
    "players": [{"source": "detected", "team": "A", "suggested_team": "A", "review": "confirmed",
                 "feet": {"x": 612.4, "y": 301.0}, "box": [600.0, 250.0, 625.0, 301.0],
                 "confidence": 0.81, "model_class": "player"}]}]
}
```
- `model` is null when detection was never run. `detection` is null for a frame it was not run on.
- `source`: `detected` (has `box`, `confidence`, `model_class`) or `manual` (those three are null).
- `team`: `A`, `B`, `referee`, or null (unsure, or removed). `suggested_team` is what the shirt colour said.
- `review` says who is behind the label. **Only `confirmed`, `changed`, `added` and `removed` are human labels.**
  `unreviewed` is raw model output: never train or test on it as ground truth.
  `confirmed`: the contributor pressed "Players are right" for the frame, or set the suggested team themself.
  A confirmed player with `team` null was accepted as a person whose team is unknown.
  `changed`: they gave a different team. `removed`: they said it is not a player. `added`: they placed it by hand.
- `reviewed` true means the contributor said the whole frame's players are right, so it can be treated as complete.
  Otherwise players may be missing.
- `model_class` is the detector's own guess and is often wrong for referees.

## What the ingest does with it
- The zip's sha256 is the intake id; the match is `contrib-<first 16 hex>`. Ingesting the same zip twice is refused (exit 3).
- Match role comes from the `--role` flag (default `train`), never from the zip. It is locked at creation.
- Frames are decoded and stored as lossless PNG in the app's layout; the original JPEG sha is kept as `source_jpeg_sha256`.
- Clicks become submitted drafts and are merged by `apply_match` into the corpus with `manual_provenance: "contributor_clicked"`.
- `players.json` is validated and stored beside the clicks (`contribution/players.json`); the report counts labels by `review`.
  It is not merged into the pitch corpus.
- `intake-report.json` (next to the match data) lists per-frame point counts and homography fit residual (RMS metres, when
  at least 5 non-dead-ball points). A contribution is `needs_review` when any usable frame has fewer than 4 points
  (recorded as unusable), RMS above 1.5 m, or the mean points per usable frame is 6 or fewer. `needs_review` data is still
  ingested; the flag is also written to the corpus under `intake.review_status`.
- A frame's `fit`, when present, is kept with `labels.json` and **cross-checked, never trusted**: the ingest refits from the
  clicks itself (that refit is what the corpus and `fit_rms_m` use), then maps the clicked pixels through both homographies.
  If they differ by more than 0.5 m anywhere, or the declared `rms_m` differs from the refit RMS by more than 0.1 m, the
  frame gets a flag ("exported fit disagrees with our refit"), the contribution becomes `needs_review`, and the report row
  carries `exported_fit` (`agrees`, `max_disagreement_m`, `rms_declared_m`, `rms_refit_m`). Rows for frames without a fit
  have no `exported_fit` key.
