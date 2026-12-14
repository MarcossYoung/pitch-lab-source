# Pitch Lab: contributor experience spec (Phase 0)

Date: 2026-12-11. Status: **proposed, for owner review.** No code written.
Builds on: `docs/CONTRIBUTOR_TOOL_PLAN.md` (Phase 0), `docs/LABELING_APP_UX_SPEC.md` (the owner labeler's rules),
`src/videoanalyst/labeling_app/static/{calibrate.html,calibrate.js,core.js,style.css}` and `labeling_app/checks.py`.

## 0. What Pitch Lab is, in one paragraph

A single web page that anyone with the link can open. A person who has never seen our tools (a club analyst, a parent who
films matches, a coach) picks a rugby match video from their own computer. The page chooses about 12 frames
automatically. On each frame they click a few places where painted pitch lines cross and say which crossing it is. The page
then draws the whole pitch over their video so they can see it worked. At the end they download one zip and email it to us.
**The video never leaves their computer.** The only thing that leaves is the zip, and only if they send it.

Target: a first-time person finishes in **about 15 minutes** with labels we can train on.

### Hard constraints (from the platform and the plan)
- Static page, published as one artifact. No server, no accounts, no analytics, no `fetch()` to our hosts. Libraries only
  from cdnjs / jsdelivr / unpkg (JSZip). The download goes through the `downloads` capability.
- **Desktop browsers only.** Chrome, Edge and Firefox (current versions) are supported. Safari 17+ is best effort. Phones and
  tablets are refused with a friendly message (section 4). Minimum window **1280 x 720**. Designed at 1366 x 768 and 1920 x 1080.
- **Rugby union and sevens pitches only** (they have 22 m lines). Rugby league, football and others: say so on the Welcome
  screen.
- Nothing the page records is sent anywhere. Every measurement (section 8) goes only into the zip, and the zip has a
  plain-text README listing what is in it.

### Rules kept from the owner labeler (do not break these when porting)
| Rule | Where it comes from | In Pitch Lab |
|---|---|---|
| One window. The page never scrolls. The top bar and bottom bar are fixed. Only the point list and dialogs scroll inside themselves. | `style.css` (`html,body{overflow:hidden}`), `core.pageScrollKey`, scroll pin | Same on every screen, not only on Calibrate. |
| Click the image first, then name the point. No name is ever pre-selected. | UX spec item 1, `calibrate.js` pending marker | Same. |
| The pitch-diagram picker is a fixed to-scale map, the same for every frame. Placed points are filled. | `core.pitchLayout`, `diagramCells` | Same map and geometry. Changes: dead-ball corners are removed, "Flip view" is removed, labels are camera-relative (section 2). |
| 4x loupe with a centre cross. Arrow keys nudge 1 px (Shift: 5 px). | `loupeRect`, `nudge` | Same. |
| Plain-language names everywhere. Code names never shown. | `core.plainName` | New plain-name table (section 2.3). The stored names do not change. |
| Shortcuts ignored while typing. A focused button does not block them. | `core.shortcut`, `typingTarget` | Same keys, small changes (section 7). |
| Marker style: small centre dot, thin arms with a gap, number label. Worst point in red **plus** the words "check this one". | UX spec item 4, `calibrate.js` | Same. |
| A low error does not prove the clicks are right. | `checks.CAVEAT` | Kept, in contributor words (section 3). |
| All text inserted with `textContent`. | `calibrate.js el()` | Same. Contributor-typed text (name, ground) is never inserted as HTML. |
| Active time counts only while the tab is visible and was touched in the last 30 s. | `core.countsAsWorking` | Same, used for the measurements. |

Dropped for contributors: blind mode, holdout badges, Apply/corpus, server saves, depth set-up, dead-ball corners, the
"Hidden by player" flag in the tutorial (it stays as the `H` key, see section 2.6).

---

## 1. Screen flow and layout

### 1.1 Flow

```
Welcome + consent ──> Load video ──> Picking frames ──> Practice (optional, ~90 s)
                                                              │
                               ┌──────────────────────────────┘
                               v
                  Calibrate frame k of N  <──────────────┐
                    (tutorial overlay on first frame)   │
                               │ Done (Ctrl+Enter)       │ Next frame (Enter)
                               v                         │
                  After-frame card (same window) ────────┘
                               │ after the last frame, or "Finish now" at any time after 1 done frame
                               v
                  Results (overlay on every frame) ──> Export + how to send
```

- Back moves are always allowed. From Results, click any frame to edit it. From Export, go "Back to results". Frames are
  never locked (these are training frames, not grading frames).
- A step indicator sits in the top bar on every screen: `1 Agree  2 Video  3 Frames  4 Label  5 Check  6 Send`. The current
  step is bold and the finished ones have a tick. It is not clickable before a step is reached.
- **Resume:** frames (as JPEG blobs) and clicks are saved in the browser's own storage (IndexedDB) after every change, so a
  reload or closed tab does not lose work and the video does not need loading again. On return:
  "Welcome back. You have 5 of 12 frames done. [Continue] [Start over (deletes the saved frames from this browser)]".
  If IndexedDB is unavailable inside the artifact sandbox, the page shows the "storage unavailable" warning (section 4) and
  warns on `beforeunload`. **Engineer: check IndexedDB in the sandbox during the build; it changes this paragraph only.**

### 1.2 Common frame (every screen)

```
+--------------------------------------------------------------------------------------------+
| PITCH LAB   1 Agree ✓ 2 Video ✓ 3 Frames ✓ [4 Label] 5 Check 6 Send          [?] Help      |  46 px
+--------------------------------------------------------------------------------------------+
|                                                                                            |
|                               screen body (never scrolls)                                  |
|                                                                                            |
+--------------------------------------------------------------------------------------------+
| secondary actions                                                         [ Primary  ]    |  54 px
+--------------------------------------------------------------------------------------------+
```
Same dark theme, colours, 16 px base text, yellow 3 px focus ring and dialog style as `style.css`. Text screens (Welcome,
Load, Export) centre a single card, max 760 px wide. If a card's text does not fit at 720 px tall, the card body scrolls
inside itself and the bars stay fixed.

### 1.3 Welcome and consent (step 1)

```
+-------------------------------------------- card ------------------------------------------+
|  Help us teach a computer to see rugby pitches                                             |
|                                                                                            |
|  [ example: frame ]  ->  [ same frame with the pitch drawn on it ]   <- static illustration|
|                                                                                            |
|  What you do (about 15 minutes):                                                           |
|   1. Pick a match video from your computer. It is NOT uploaded.                            |
|   2. We choose about 12 frames from it.                                                    |
|   3. On each frame, click 4 to 6 places where pitch lines cross.                           |
|   4. See the pitch drawn over your video.                                                  |
|   5. Download one small zip (about 5-10 MB) and email it to us.                            |
|                                                                                            |
|  What you get: your frames with the full pitch drawn on them, to keep.                     |
|  Works for: rugby union and sevens, filmed from the side of the pitch, on a computer.      |
|                                                                                            |
|  > Read what we collect and how we use it  (expands the consent text, section 6)           |
|  [ ] I filmed this video, or I have permission from whoever did.                           |
|  [ ] I have read what is collected and agree to it being used as described.                |
|  [ ] I am 18 or older.                                                                     |
+--------------------------------------------------------------------------------------------+
| Your video stays on your computer.                                     [ Start (Enter) ]   |
+--------------------------------------------------------------------------------------------+
```
- "Start" stays disabled until all three boxes are ticked. A short line under the button says which box is missing.
- The illustration is a **drawn** pitch (rendered by the page, no real people), not a real frame. Do not ship a real frame
  with identifiable people in the page.
- The consent text is collapsed by default, and the first box cannot be ticked until it has been expanded once. Expanding
  it moves focus to its heading.
- The optional "may we show your frames outside the team" box is **not** on this screen. It is asked at Export, unticked
  by default (section 6).

### 1.4 Load video (step 2)

```
+-------------------------------------------- card ------------------------------------------+
|  Choose your match video                                                                   |
|                                                                                            |
|   +----------------------------------------------------------------------------------+     |
|   |        Drag a video file here, or   [ Choose a video file... ]                   |     |
|   |        MP4 works best. Large files are fine: nothing is uploaded.                |     |
|   +----------------------------------------------------------------------------------+     |
|                                                                                            |
|  After choosing:  match.mp4  1h 22m  1920 x 1080   ✓ Pictures read correctly                |
|                   [ small first-frame preview ]                                            |
|                                                                                            |
|  > My video will not open  (expands the help below)                                        |
+--------------------------------------------------------------------------------------------+
| < Back                                                         [ Find frames (Enter) ]     |
+--------------------------------------------------------------------------------------------+
```
What the page checks, in this order (exact texts in section 4):
1. The file type is a video (`type` starts with `video/`, or the extension is mp4/mov/m4v/webm/mkv). Otherwise E-VID-1.
2. Metadata loads (`loadedmetadata`) within 15 s. Otherwise E-VID-2.
3. `videoWidth > 0` and a test frame at 10 % of the duration is not uniformly black (mean brightness < 8/255 and variance
   ~0). This catches "audio plays but no picture", the usual sign of an HEVC/H.265 file in a browser that cannot decode it.
   Otherwise E-VID-3.
4. Duration < 60 s: warning W-VID-1 (fewer frames). Height < 720: warning W-VID-2. Neither blocks.

Help text under "My video will not open" (static text, no links needed beyond HandBrake's site):
> **Large files.** Any size is fine. The page reads only the moments it needs, straight from your disk. A two-hour file just
> takes a little longer to find frames in (up to about 3 minutes).
>
> **Formats.** MP4 (H.264) opens in every browser. MOV and MKV usually work. Some cameras and iPhones record in HEVC
> (H.265), which Firefox and some Windows computers cannot show: you hear the sound but see no picture. Camcorder files
> (.MTS, .M2TS), .AVI and .WMV do not open in browsers.
>
> **How to convert (free, about 10-30 minutes for a full match):** install HandBrake (handbrake.fr), open your video,
> choose the preset "Fast 1080p30", make sure the format says MP4, and press Start. Then choose the new file here.
> You only need part of the match: in HandBrake you can convert just the first half.
>
> **Next time on an iPhone:** Settings > Camera > Formats > "Most Compatible" records MP4 that opens everywhere.

### 1.5 Picking frames (step 3)

```
+--------------------------------------------------------------------------------------------+
|  Finding good frames in your video                                                         |
|  Looking at moment 47 of 120   [##########----------------]   about 40 s left              |
|                                                                                            |
|  Chosen so far (they change as better ones turn up):                                       |
|  [thumb][thumb][thumb][thumb][thumb][thumb][    ][    ][    ][    ][    ][    ]            |
|                                                                                            |
|  We look for frames that are sharp, show plenty of pitch, have no replays or big graphics, |
|  and come from different parts of the match so the camera angles differ.                   |
+--------------------------------------------------------------------------------------------+
| [ Cancel and choose another video ]                                  [ Start labelling ]   |
+--------------------------------------------------------------------------------------------+
```
- The sampler itself (scores, farthest-point selection, time spread) is specified elsewhere (`static/sampler.js`, plan
  section Phase 0 step 2). This screen only shows its progress. "Moment k of 120" counts seeks. The time left comes from the
  average seek time so far and is shown only after 10 seeks ("about a minute left" before that).
- "Start labelling" becomes active when picking finishes. If a seek takes longer than 10 s, that candidate is skipped. If
  more than 20 are skipped, show W-PICK-2 with "[Use the N frames found]".
- Frames are captured to JPEG (quality 0.92) **at native size up to 1920 px wide**. Wider videos are scaled down to
  1920 px at capture time. All clicks are made on the saved image, so pixels always match the file in the zip.
- N = 12 by default. Videos shorter than 60 s: N = max(4, round(duration / 5 s)), capped at 12.

### 1.6 Practice (optional, recommended, about 90 s)

A prompt appears once, before frame 1: "Try a 90-second practice on a drawn pitch first? It shows you exactly what to do.
[Practise (Enter)] [Skip, I'll learn as I go]".

- The page draws a synthetic pitch in perspective (green, white lines, no people) from a fixed homography, so the right
  answer is known.
- The steps are the same as the tutorial (1.7). After each point the page says right or wrong straight away:
  "Right: that is the halfway line x far touchline." / "Close, but that crossing is the left 22 x far touchline. Look at
  which line it is on."
- Practice ends after 4 correct points or 2 minutes. Its result is recorded (section 8) but **never exported as a frame**.

### 1.7 Calibrate frame k of N (step 4)

The owner labeler layout, nearly unchanged (`LABELING_APP_UX_SPEC.md` (c)):

```
+--------------------------------------------------------------------------------------------+
| Frame 3 of 12 | 2 done, 0 skipped | 5 points (min 4, aim 6) | about 9 min left |  [?]       |
+------------------------------------------------------------+-------------------------------+
| [notice line: one sentence, see section 3]                 | LOUPE 4x  | tip text          |
|                                                            | +-------+ |                   |
|                                                            | |   +   | |                   |
|          FRAME (fit to area; +/- zoom; Space-drag pan)     | +-------+ |                   |
|          click = yellow marker, then name it on the map    |-------------------------------|
|                                                            | "Click the crossing on the    |
|                                                            |  map that matches the marker" |
|                                                            |   FAR TOUCHLINE               |
|                                                            |  +---+--+---+--+---+--+---+   |
|                                                            |  o   :  o   :  o   :  o   o   |
|                                                            |  |  map (to scale, 58 shapes) |
|                                                            |   NEAR TOUCHLINE (camera)     |
|                                                            |  [Easy crossings | All]       |
|                                                            |-------------------------------|
|                                                            | POINTS (5)         (scrolls)  |
|                                                            | 1 halfway x far t.  spot on x |
|                                                            | 2 left 22 x far t.  close   x |
|                                                            | 3 ...       CHECK THIS ONE  x |
+------------------------------------------------------------+-------------------------------+
| feedback line: "Good spread. Add a 6th point to be sure."                                  |
+--------------------------------------------------------------------------------------------+
| Undo (Z) | < Prev (P) | Next (N) > | Skip this frame (U) | Swap frame     [ Done (Ctrl+Enter) ] |
+--------------------------------------------------------------------------------------------+
```

Differences from the owner page:
- Status bar: no "Saved", no BLIND badge, no seconds timer (time pressure hurts beginners). It shows "about X min left",
  worked out as (frames left) x (their median active seconds per finished frame, or 60 s before the first frame is done),
  rounded to whole minutes, never below 1. It is hidden on frame 1.
- The feedback line (`#checkBox` slot, 1-2 lines) shows the live check language from section 3.
- **Map header:** "FAR TOUCHLINE" above the map and "NEAR TOUCHLINE (camera side)" below it. "LEFT END" and "RIGHT END"
  sit at the sides. No Flip button (section 2.2 explains why).
- **"Easy crossings" / "All" toggle** on the map, default Easy. Easy shows the starter set (section 2.1) at full strength
  and dims the rest to 30 % opacity. Dimmed shapes can still be clicked. The toggle is a display filter only and never
  depends on the frame (the map still never hints at a likely or missing crossing). The choice is remembered.
- **Done** is enabled when there are 4 or more points spanning at least 2 lines each way. At exactly 4 points it opens the
  4-point prompt (section 3.2) instead of finishing. No "this locks" confirm (nothing locks).
- **Skip this frame (U)** opens a small inline chooser with one-click reasons (section 2.5). Then "Swap frame" is offered.
- **Swap frame** replaces the current frame with the next-best candidate near the same time (no reason needed). It is
  disabled when no candidates are left ("No more frames to swap in").
- The dead-ball corner shapes and the `D` chord are gone.

**Tutorial overlay (first labelled frame only; "?" shows it again).** Four coach marks, each pointing at a region, with
[Next] and "Skip tutorial". The page stays usable behind them (no blocking modal). Each mark goes away when the user does
the action it describes.
1. Points at the image: "This is a frame from your video. Find a spot where two **painted** lines cross: for example where
   the halfway line meets the far touchline."
2. Points at the loupe: "Click exactly on the middle of the crossing. The magnifier shows where you are. Arrow keys move
   the marker by one pixel."
3. Points at the map: "Now click the **same crossing** on this map. The map is the pitch seen from above, with your camera
   at the bottom."
4. Points at the feedback line and Done: "Do this 4 to 6 times, on crossings spread around the picture, not all on one
   line. Then press Done. Skipping a frame is fine."

### 1.8 After-each-frame feedback (same window, no new screen)

When Done succeeds, the image pane shows the frame with the fitted pitch lines drawn over it (all painted-line positions
from the frame's own fit, thin cyan, drawn only over the image), and a card sits over the lower third of the image:

```
+----------------------------------------------------------------+
|  ✓ Frame 3 done: good fit                     6 points · 52 s  |
|  The drawn lines sit on the painted lines.                      |
|  Check the lines far from your clicks too: they should match.  |
|  [ Fix points (E) ]                         [ Next frame (Enter) ]|
+----------------------------------------------------------------+
```
- The grade wording is in section 3.4. For "Check this frame", the card says which point to look at and the main button
  becomes "Fix points".
- The status bar progress updates at once. Every 4th frame the card adds one encouraging, true line, for example
  "4 of 12 done. Your average is under a minute per frame."
- After the last frame, the button reads "See all your frames (Enter)" and goes to Results.
- "Finish now" (bottom bar, secondary) is available any time after 1 frame is done. It asks: "Finish with 5 frames done?
  More frames help more, but 5 is useful. [Keep going] [Finish now]".

### 1.9 Results (step 5)

```
+--------------------------------------------------------------------------------------------+
| Results: 9 frames labelled, 3 skipped. 8 good fit, 1 to check.          Lines: [On] (V)    |
+-------------------------------------------------------+------------------------------------+
|                                                       |  [t1 ✓][t2 ✓][t3 !][t4 ✓]          |
|            LARGE: selected frame + drawn pitch        |  [t5 ✓][t6 –][t7 ✓][t8 ✓]          |
|                                                       |  [t9 ✓][t10–][t11✓][t12–]          |
|                                                       |  ✓ good fit  ! check  – skipped    |
|                                                       |------------------------------------|
|                                                       |  What "good fit" means:            |
|                                                       |  (text below)                      |
+-------------------------------------------------------+------------------------------------+
| < Back to labelling   Edit this frame (E)   P/N: previous/next     [ Download zip (Enter) ]|
+--------------------------------------------------------------------------------------------+
```
- The thumbnail grid is 3 or 4 columns and always fits (12 thumbnails max). Badges use both a symbol and a word (tooltip
  and screen-reader text: "good fit", "check this frame", "skipped").
- "What good fit means" (fixed text):
  > The cyan lines are where the page thinks every painted line is, worked out only from your clicks. **Good fit:** the
  > cyan lines sit on top of the painted lines across the whole picture, including lines you did not click. **Check:** a
  > cyan line runs beside a painted line, or crosses it at an angle. That usually means one click is on the wrong crossing
  > or has the wrong name. Small gaps far from the camera are normal.
- "To check" frames can still be exported; the page does not force fixes. It shows once: "1 frame may have a wrong click.
  Fixing it takes about 30 seconds. [Fix it] [Send as it is]".
- **What you keep:** "Save my pictures" (secondary) downloads a zip of the frames with lines drawn on them (PNG, for the
  contributor, not for us). It is offered here and again on Export.

### 1.10 Export and send (step 6)

```
+-------------------------------------------- card ------------------------------------------+
|  Send your labels                                                                          |
|                                                                                            |
|  These frames go in the zip (untick any you'd rather not send):                            |
|  [x][t1] [x][t2] [x][t3] [x][t4] [x][t5] [x][t7] [x][t8] [x][t9] [x][t11]                  |
|                                                                                            |
|  About the match (helps us; all optional):                                                 |
|   Your name or nickname [____________]   Email for questions [____________]                |
|   Ground / club [____________]   Match date [__/__/____]   Level ( ) Senior ( ) Junior/U18 |
|   Pitch size if you know it: length [___] m  width [___] m                                 |
|   Who filmed it?  ( ) Me   ( ) Someone else, with their permission                         |
|                                                                                            |
|  [ ] You may also show my frames outside the project team (for example in a talk or post). |
|                                                                                            |
|  Your contribution code: PL-7K3Q-92XD  [Copy]   Keep it: you need it to ask for deletion.  |
+--------------------------------------------------------------------------------------------+
| < Back to results     Save my pictures                     [ Download zip (Enter) ]  6.8 MB |
+--------------------------------------------------------------------------------------------+
```
After the download starts, the card is replaced by:
```
|  ✓ Downloaded: pitchlab-PL-7K3Q-92XD.zip (6.8 MB), in your Downloads folder.              |
|                                                                                            |
|  Last step: email it to us.                                                                |
|   1. [ Open an email ]  (opens your mail app with the address and subject filled in)       |
|   2. Attach pitchlab-PL-7K3Q-92XD.zip from your Downloads folder.                          |
|   3. Send.                                                                                 |
|   Or send it to [OWNER: ADDRESS] yourself, subject "Pitch Lab PL-7K3Q-92XD".   [Copy]      |
|                                                                                            |
|  Thank you. 9 frames from a new ground is a real help: our model has seen only 2 grounds.  |
|  [ Delete everything from this browser ]   (your video file itself is never touched)       |
```
- The email button is a `mailto:` link (no server). mailto cannot attach files, so step 2 is said plainly.
  **Owner to fill in the address or a shared-folder link** (plan decision 2).
- The contribution code is random and created in the browser (8 characters from an unambiguous alphabet, no 0/O/1/I).
- The zip contents and names are listed in a `README.txt` inside the zip and on screen under "What's in the zip?" (fold):
  `frames/frame_01.jpg ...`, `labels.json`, `consent.json`, `session.json` (section 8), `sampler.json`, `README.txt`.
  Schemas are owned by the ingest script (`scripts/ingest_contribution.py`). This spec only fixes what the person sees.
- Unticked frames are left out of the zip entirely (image and clicks). Skipped frames never have their image exported. Only
  their time in the video and skip reason go into `session.json`.
- If the zip is over 20 MB, it says: "This zip is 23 MB, which some email services refuse (the limit is often 20-25 MB).
  Untick a few frames, or send it through a file-sharing link." That should be rare at 1920 px.

---

## 2. Teaching non-experts which crossings to click

### 2.1 The minimum viable teaching: a starter set

Contributors are taught only these, in this order. The tutorial, practice and "Easy crossings" all use the same set.

| Order | Landmarks | Why it is easy |
|---|---|---|
| 1 | **Halfway line x far touchline**, **halfway x near touchline** | Solid lines, the middle of the pitch, nearly always in view. |
| 2 | **Left and right 22 x far/near touchline** | Solid lines. The 22 is the long line between halfway and goal. |
| 3 | **10 m dashes x touchlines** | The dashed line 10 m either side of halfway meets the touchline clearly. |
| 4 | **15 m dashes x halfway / 22 / 10 m** | The short dashes 15 m in from each touchline. These give the **second line along the pitch**, which a side camera usually needs because the near touchline is often out of shot. |
| 5 | **Corners (try line x touchline)** and **goal post bases** | Clear when the end of the pitch is in shot. Post base = where the post (or its padding) meets the ground. |

Easy set = halfway, both 22s and both 10 m lines, each crossed with the far touchline, near touchline, far 15 m dashes and near 15 m
dashes (5 x 4 = 20), plus the 4 try-line corners and the 4 post bases: **28 shapes**. The 5 m dashes and 5 m-line
crossings are shown under "All" only.

The one geometric idea taught (tutorial step 4, practice, and the "spread" warning): **"Pick points that make a box, not a
row."** You need at least two lines running along the pitch (for example the far touchline and the far 15 m dashes) **and** at
least two lines running across it (for example halfway and a 22). Help shows a two-picture strip: a good spread (a box) and
a bad one (all on the far touchline, crossed out).

### 2.2 Which end and which side: one rule, relative to the camera

The stored names keep `_a` / `_b`. The contributor never sees A or B. The page uses a fixed, camera-relative convention:

- **Far touchline = touchline A** (top of the map). **Near touchline (camera side) = touchline B** (bottom).
- **Left end = end A**, **right end = end B**, as seen from where the camera stands.

This matches the existing map (A on the left, touchline A at the top) if the camera is imagined at the bottom, so the map
code needs no change and "Flip view" is removed. It is a 180-degree turn of the owner's naming at worst, never a mirror
image, so the fit is valid either way (owner to confirm; see decisions).

When a frame shows only one end of the pitch, the person still has to tell left from right. The rule shown in help and in
the "Which end is this?" tip (a link in the map header):
> **Which end is this?** Look at which way the pitch carries on. If the rest of the pitch (halfway, the other 22) is to the
> **right** of the try line you can see, it is the **left end**. If the pitch carries on to the **left**, it is the
> **right end**. The camera does not move, so the left end stays the left end even when the camera turns.

If they still cannot tell: "Only click lines you are sure of, such as the halfway line and touchlines. If you can't tell
which 22 it is, skip the frame. That's fine."

**Mirror check (safety net).** With 5 or more points, the page checks whether the fit is a mirror image: the pitch-to-image
mapping changes handedness, which a camera standing beside the pitch cannot produce. If it is, it shows W-FIT-3 (section
3.5). Engineer: test this on the owner's corpus frames (all should pass) and on their name-swapped copies (all should
trigger) before using it.

**Cameras behind a goal** (end-on views) do not fit the far/near rule. Skip-reason chip: "Camera is behind a goal". These
frames are skipped in Phase 0.

### 2.3 Plain names (contributor version of `plainName`)

| Stored part | Contributor words |
|---|---|
| `touchline_a` / `touchline_b` | far touchline / near touchline |
| `fifteen_m_touch_a` / `_b` | far 15 m dashes / near 15 m dashes |
| `five_m_touch_a` / `_b` | far 5 m dashes / near 5 m dashes |
| `goal_line_a` / `_b` | left try line / right try line |
| `five_m_a` / `_b` | left 5 m line / right 5 m line |
| `twenty_two_a` / `_b` | left 22 / right 22 |
| `ten_m_a` / `_b` | left 10 m line / right 10 m line |
| `halfway` | halfway line |
| `goal_post_a`, `_b`, `_c`, `_d` | left goal, far post base / left goal, near post base / right goal, far post base / right goal, near post base |

A crossing reads "[line across] x [line along]", e.g. "left 22 x far touchline". Try line x touchline also gets the alias
"left corner, far side". The filter box matches these words and the stored names (as `filterCrossings` already does).

### 2.4 Partly visible pitch

- "You don't need the whole pitch. 4 to 6 crossings anywhere in the picture is enough, as long as they make a box."
- "Click a crossing only if you can see where both lines meet. If a player stands on it, leave it out, unless you can see
  the lines on both sides and are sure where they meet."
- Off-image crossings cannot be clicked (`toNative` returns null): "That spot is outside the picture."

### 2.5 Skip this frame, and why skipping is fine

Text on the skip chooser:
> **Skip this frame?** Skipping is fine. A frame you're unsure about is worth less than no frame. Why are you skipping?
> [Can't see enough lines] [Too blurry] [Replay, close-up or graphics] [Can't tell which lines they are]
> [Camera is behind a goal] [Other]
> then: [Swap in a different frame] [Just skip]

- One click on a reason skips the frame. "Other" skips without asking for text (an optional text box appears, never
  required).
- Skips count towards progress ("3 of 12 handled"), so skipping never feels like falling behind.
- Skipped frames are not exported as images (section 1.10).

### 2.6 Points we do not accept: in-goal and dead-ball

- Dead-ball corners are **not on the map**. In-goal depth is unknown for contributor grounds, so those points cannot be
  placed on the pitch and would never count.
- Help line: "We only use the field of play: the try lines, touchlines, the lines between them, and the goal post bases.
  Lines behind the try line (the dead-ball line) are not used, because every ground's in-goal area is a different depth."
- Touch-in-goal x try line *is* the corner (try line x touchline), which is accepted.
- `H` ("hidden by player, but I'm sure where it is") stays available for experts. It is listed in help, not taught.

### 2.7 The points rule: at least 4, aim for 6

- Status bar: "5 points (min 4, aim 6)". At 6 or more: "7 points ✓".
- Done is blocked below 4 (E-FIT-1), allowed with a prompt at 4 (3.2), allowed at 5, and praised at 6 or more.
- Why, in help: "4 points are enough to draw the pitch, but cannot show a wrong click. From 5 points the page can spot a click
  that disagrees with the others. With 6 or more it can usually tell you which one."

---

## 3. Live feedback language

General rules: one sentence in the feedback line, changing as points change. Say what to do, not what went wrong
mathematically. Numbers are optional detail (small grey text, or a tooltip). Colour is never the only signal.

### 3.1 By number of points (replaces the `checks.py` summaries on this page)

| State | Feedback line |
|---|---|
| 0 points | "Click a spot where two painted lines cross." |
| Marker placed, no name yet | "Now click the same crossing on the map (or press Esc to cancel)." |
| 1-3 points | "3 of 4 points. Keep going: pick crossings spread around the picture." |
| 4+ points, not spanning (all on one line, or < 2 lines each way) | "These points are all on one line. Add one on a different line, for example the 15 m dashes or a 22." |
| Exactly 4, spanning | "4 points: enough to draw the pitch, but a wrong click would go unnoticed. Add a 5th so the page can check." |
| 5, all agree | "5 points agree. Add a 6th to be sure." |
| 5, one disagrees | "One of your points disagrees with the others. Add a 6th point and the page can tell you which." |
| 6+, all agree | "Good: your 7 points agree. Press Done, or add more if you like." |
| 6+, one disagrees | "Check point 3 (left 22 x far touchline): it is about 2 m away from where your other points put it." |
| 6+, name swap would fix it (3.3) | "Point 3 fits much better as the **left 10 m line x far touchline**. Did you pick the wrong line? [Rename it] [No, it's right]" |

Per-point status words in the Points list (from the leave-one-out distance in metres, same numbers as `checks.py`):

| Distance (pitch metres) | Word | Shown |
|---|---|---|
| < 0.75 m | spot on | green text "spot on" |
| 0.75 m to 2 m | close | plain text "close" |
| > 2 m, or the worst point when 6+ | check this one | red row + bold "CHECK THIS ONE" (same as owner page) |
| unknown (< 5 points) | (blank) | nothing |

The tooltip on the word gives the number: "About 1.3 m from where your other points put it." The caveat line, in small text
under the feedback line from 5 points on, replaces `CAVEAT`:
> "Agreeing points are a good sign, not proof: a point with the wrong name can still agree."

**Thresholds are placeholders.** Set them from the owner's corpus (the distribution of leave-one-out errors on the owner's
own clicks) before launch, so that about 90 % of the owner's points read "spot on". Far-side points have larger metre errors
for the same pixel error. If that makes far points always "close", switch the cut-off to a per-point pixel equivalent.

### 3.2 The exactly-4-points prompt (Done pressed at 4)

> **Can you add one more point?** With 4 points the pitch can always be drawn, even if one click is wrong, so the page
> cannot check them. A 5th point lets it spot a mistake.
> [Add another point (Enter)] [Done anyway]

"Done anyway" is fine and is recorded (`done_at_4: true` in `session.json`).

### 3.3 The worst-point hint (5+ points)

- **At 5 points**, leave-one-out can show that *something* is off, but not reliably *what* (`checks.py` notes the
  `rms_without_m` signal needs 6+). So at 5 the page says "one point disagrees" and does **not** name a point.
- **At 6 or more**, name the worst point (the `rms_without_m` rule, as in `checks.py`): red row, red marker with the word
  label "check this one", and the feedback line from the table.
- **Name-swap hint** (6+ only, page-side): for the worst point, try each neighbouring name (one line along or across, and
  the left/right twin). If one swap brings that point under the "close" cut-off **and** lowers the overall error by at least
  half, offer it as in 3.1. The person decides. A rename is recorded as a click edit, never as a projected point.
- **No ghost marker.** The page never draws where the fit expects the point, and never offers "move it there". That would
  turn the clicks into copies of the fit. The person re-checks against the painted lines with the loupe. (Moves made after a
  hint are counted, section 8.)

### 3.4 Frame grade (after-frame card and Results)

| Grade | Rule (placeholder, set from owner data like 3.1) | Card text |
|---|---|---|
| Good fit | 6+ points, no point at "check this one" | "Good fit. The drawn lines should sit on the painted lines." |
| Good fit (unchecked) | 4 points | "Done, but unchecked: 4 points can't reveal a wrong click. If the drawn lines look right, it's fine." |
| Probably fine | 5 points, all agree | "Probably fine. Look at the drawn lines: do they match the painted lines?" |
| Check this frame | any "check this one", or 5 points with one disagreeing | "One point looks off: point 3 (left 22 x far touchline). The drawn lines will show it. [Fix points]" |

### 3.5 Warnings for common mistakes (one at a time, in the feedback line, amber, with the ⚠ sign)

| Id | Trigger | Text |
|---|---|---|
| W-FIT-1 | 4+ points not spanning | (from 3.1) "These points are all on one line..." |
| W-FIT-2 | Worst point > 5 m away (6+ points) | "Point 3 is far from where your other points put it. The usual cause: a 22 mixed up with a 10 m line, or left and right swapped." |
| W-FIT-3 | Mirror check fails (2.2) | "Your points look mirrored: left and right may be swapped. Left end = the end on your left as seen from the camera. Far touchline = the one away from the camera." |
| W-FIT-4 | A new point within 15 image px of an existing point | "This is very close to point 2. Did you mean to click the same crossing twice?" |
| W-FIT-5 | A goal-post base is more than 60 px above the lowest point of the nearby try line in the picture (cheap test: post click above the try line's image position from the fit, 6+ points) | "Goal posts: click where the post meets the ground, not higher up the post or padding." |
| W-FIT-6 | 3+ points all on the far touchline and the frame has no other line | "Tip: the short dashes 15 m in from the touchline count as a line too. They give you the second line you need." |

No warning about speed. Never nag twice for the same point: a dismissed warning stays dismissed for that point.

---

## 4. Error and empty states (exact text)

| Id | When | Message (title, then body) | Actions |
|---|---|---|---|
| E-DEV-1 | Touch-only device, or the window is under 1024 x 640 at load | **Pitch Lab needs a computer.** Please open this link on a laptop or desktop with a mouse or trackpad. Clicking pitch lines accurately is not possible on a phone. | [Copy link] |
| E-DEV-2 | Window shrunk below 1280 x 720 during use | **Your window is a bit small.** Make the browser window bigger (or press F11 for full screen). Nothing is lost. | (goes away on resize) |
| E-BR-1 | Missing APIs: canvas `toBlob`, `crypto.getRandomValues`, `crypto.subtle`, `Blob`, `File`, `<dialog>` | **This browser is too old for Pitch Lab.** Please use a current version of Chrome, Edge or Firefox. | [Copy link] |
| W-STORE-1 | IndexedDB unavailable | ⚠ **Keep this tab open.** This browser won't let the page save your progress, so closing or reloading the tab will lose your clicks. | [OK] |
| E-VID-1 | Not a video file | **That doesn't look like a video.** Choose a video file such as .mp4, .mov or .mkv. | [Choose another file] |
| E-VID-2 | Metadata did not load / `error` event | **Your browser can't open this video.** It may use a format browsers don't support (camcorder .MTS, .AVI and .WMV files often don't). See "My video will not open" below for a free way to convert it to MP4. | [Choose another file] [Show how to convert] |
| E-VID-3 | No picture (width 0 or black test frames) | **We can hear this video but can't see the picture.** This usually means it was recorded in HEVC (H.265), which this browser can't show. Try it in Chrome or Edge, or convert it to MP4 (H.264): see "My video will not open". | [Choose another file] [Show how to convert] |
| W-VID-1 | Duration < 60 s | ⚠ This video is short (45 s), so we'll pick fewer frames (9). A full half gives better variety. | [Use it anyway] [Choose another file] |
| W-VID-2 | Height < 720 px | ⚠ This video is low resolution (640 x 360). Lines may be hard to see. It still helps if you can make out the lines. | [Use it anyway] [Choose another file] |
| W-PICK-1 | Fewer than 4 candidates look like a pitch (green fraction low) | **We found only 3 frames that look like a rugby pitch.** Is this a match filmed from the side? You can label these 3, or try another video. | [Label these 3] [Choose another video] |
| W-PICK-2 | More than 20 seeks timed out | ⚠ **Your video is slow to search** (large files on a USB or network drive can be). We found 8 good frames. | [Use the 8 frames] [Keep looking] |
| E-PICK-1 | Zero usable candidates | **We couldn't find any frames showing a pitch.** Pitch Lab needs a rugby match filmed from the side, with the pitch lines visible. | [Choose another video] |
| E-FIT-1 | Done pressed with < 4 points | Place at least 4 points before pressing Done (you have 3), or skip this frame. | (feedback line, focus stays) |
| E-FIT-2 | Done pressed, points not spanning / fit fails | The pitch can't be drawn from these points: they are all on one line. Add a point on a different line (along **and** across the pitch). | (feedback line) |
| E-PT-1 | Name already used | "Left 22 x far touchline" is already placed (point 2). Delete it first if you want to click it again. | (from `core.addPoint`) |
| E-PT-2 | Leaving the frame (Next/Prev/Results) with a marker that has no name | You have a marker without a name. [Name it] [Throw it away] | |
| W-NAV-1 | Closing the tab during labelling with storage working | (browser's standard "leave page?" prompt only if a marker is unnamed; otherwise nothing, work is saved) | |
| EMPTY-RES-1 | Results opened with 0 frames done | **No frames labelled yet.** Label at least one frame to see the pitch drawn on it. | [Go to labelling] |
| EMPTY-EXP-1 | Export with all frames unticked | Tick at least one frame to make a zip. | (Download disabled) |
| E-EXP-1 | Zip creation throws (out of memory) | **We couldn't build the zip.** Close other tabs and try again. If it keeps failing, untick some frames and send two smaller zips. | [Try again] |
| E-EXP-2 | Download blocked by the browser | **Your browser blocked the download.** Look for a blocked-download icon in the address bar and allow downloads from this page, then press Download again. | [Download again] |
| W-EXP-1 | Zip > 20 MB | (text in 1.10) | |
| RESUME-1 | Saved session found on open | **Welcome back.** You have 5 of 12 frames done from "your earlier video". [Continue] [Start over] — "Start over deletes the saved frames and clicks from this browser." | |
| DEL-1 | "Delete everything from this browser" | **Delete your frames and clicks from this browser?** Your video file is not touched. A zip you already downloaded is not affected. [Cancel] [Delete] → "Deleted." | |

Tone rules: no blame ("you did it wrong"), no codes or jargon (no "homography", "residual", "codec" in titles; "HEVC
(H.265)" only in body text where people need it to search for help). Every error has a next step.

---

## 5. Motivation: what makes someone finish

1. **Show the payoff before asking for work.** The Welcome illustration shows frame -> drawn pitch. The first after-frame
   card shows *their* frame with the pitch drawn on it within about 3 minutes of starting.
2. **Honest progress.** Count frames handled (done + skipped) out of N. Time left comes from their own pace (1.7). Never a
   fake percentage. The step bar shows how far through the whole job they are.
3. **Small, finishable units.** One frame is about a minute. "Finish now" is offered after any frame, so stopping early still
   sends something useful, without guilt: "5 frames is useful."
4. **Skipping is normal.** Said in the tutorial, on the skip chooser and in help. Skips count as progress.
5. **Something to keep.** "Save my pictures" gives them their frames with the pitch drawn on them.
6. **Why it matters, said once, truthfully:** "Our model has learned from only 2 grounds so far. Every new ground and
   camera helps more than more frames from the same one." (Owner to keep this number current, or remove it.)
7. **No promises we can't keep without a server.** Nothing like "we'll send you your player map" unless the owner commits
   to doing it by hand (decision below).

Time budget for a first session (target total 15 min):

| Step | Target |
|---|---|
| Welcome + consent | 1 min |
| Load video | 0.5 min |
| Picking frames | 0.5-3 min (waiting, shows thumbnails) |
| Practice (optional) | 1.5 min |
| Frame 1 with tutorial | 2-3 min |
| Frames 2-12 | 11 x 45-60 s = 8-11 min (with ~2-3 skips, less) |
| Results + export + email | 1.5 min |

If the first dry runs show more than 20 minutes, cut N to 8 before cutting teaching.

---

## 6. Consent screen text

> **DRAFT FOR THE OWNER AND A LAWYER TO REVIEW, NOT LEGAL ADVICE.**
> Placeholders in [BRACKETS] must be filled in by the owner. The page shows this text in the expandable section on Welcome.
> `consent.json` stores the text version id, its hash, the ticked boxes and the time.

**What Pitch Lab collects, and what we do with it** (version [v0.1-draft], [date])

**Who we are.** Pitch Lab is part of [PROJECT NAME], a project run by [OWNER NAME / ORGANISATION], [COUNTRY]. Contact:
[EMAIL].

**Your video stays on your computer.** This page opens your video inside your own browser. The video is never uploaded,
by this page or by us. We never receive your full video.

**What we receive, and only if you send it.** At the end, the page makes one zip file on your computer. Nothing is sent
automatically: we only receive it if you email or share it with us. The zip contains:
- the frames (still pictures, about 12) that you chose to keep. You can untick any frame before making the zip;
- your clicks on those frames (positions and the names of pitch lines);
- the details you choose to type in (all optional): a name or nickname, an email, the ground, the match date, the level
  (senior or junior), the pitch size, and who filmed it;
- simple facts about your session: how long each frame took, how many points you placed, and how well they agreed; the
  video's length and picture size; your browser name and window size. Not the video's file name.

**What the frames may show.** Match frames can show players, referees, coaches and spectators, and these may include
**children**. People in the frames may be recognisable, as may kit, sponsors and the ground.

**How we use it.** To train and test computer models that find the pitch lines and players in rugby video. We may keep
frames out of training to test the models. We will not use the frames to identify any person, and we will not sell them.
[OWNER: confirm whether frames may also be used for: (a) research publications, (b) releasing a public dataset. If not,
say "We will not publish your frames or share them outside the project team."]

**Who can see it.** [OWNER NAME] and the people working on the project ([NUMBER / ROLES]), on [WHERE STORED, e.g.
"our own computers and a private cloud folder"]. We show frames outside the project team (for example in a talk or post)
**only** if you tick the separate box when you make the zip. Even then, we [blur faces / use only frames without
recognisable children: OWNER/LAWYER TO DECIDE].

**How long we keep it.** [UNTIL YOU ASK US TO DELETE IT / UNTIL THE PROJECT ENDS / N YEARS].

**Deleting your contribution.** Email [EMAIL] with your contribution code (shown when you make the zip, for example
PL-7K3Q-92XD). We will delete your frames, clicks and details within [30] days and confirm by email. A model that was
already trained using your frames cannot "forget" them, but we will not use them in any new training after your request.

**What you confirm by ticking the boxes.**
- [ ] I filmed this video, or I have permission from the person or club who filmed it to share frames from it for this use.
- [ ] I have read what is collected and agree to it being used as described above. Where the frames show other people,
  including children, I am entitled to share them for this use (for example under my club's filming policy, or with
  parents' agreement). [LAWYER: is this confirmation adequate for minors under the applicable law?]
- [ ] I am 18 or older.

Separate, optional, unticked by default, asked at Export:
- [ ] You may also show my frames outside the project team (for example in a talk, article or social post).

**Your rights.** [LAWYER: applicable data protection law (e.g. UK/EU GDPR, Argentina Law 25.326, other), the legal basis,
the right to access and correct, the right to complain to a regulator, and any cross-border transfer statement.]

---

## 7. Accessibility and keyboard

### 7.1 Basics
- Contrast and type as in `style.css`: 16 px body, 14 px minimum anywhere, muted text `#c2d0de` on `#0f1620`, yellow
  3 px focus ring on every focusable element.
- Never colour alone: point states use words ("spot on", "close", "check this one"). The worst marker also gets a ring
  shape and a "check this one" label. Thumbnails use ✓ / ! / – plus words.
- Every screen can be done from the keyboard except the clicks on the image (a visual pointing task). After a click, the
  marker can be placed precisely with the arrow keys and named fully from the keyboard (1-9 then 1-6, G then 1-4, or the filter
  box). The map shapes are focusable buttons with their plain names as accessible names (as in `calibrate.js`).
- Live regions: the feedback line is `role="status"` (polite). Errors that block an action are `role="alert"`. Coach marks
  are announced when shown and can be closed with Esc.
- Dialogs are native `<dialog>` with focus moved to the main action and restored afterwards.
- `prefers-reduced-motion`: no animated progress bars or thumbnail transitions. Counts update in text.
- Language is plain English, short sentences, no idioms. All strings live in one table (no translation in Phase 0, but
  translation stays possible).
- Honest limit, said in help: "Pitch Lab needs you to see the video and point at lines. If that is hard for you, a
  helper can do the clicking while you identify the lines."

### 7.2 Shortcuts (owner labeler keys reused; ignored while typing; focused buttons do not block them)

Calibrate screen:

| Key | Action | Change from owner labeler |
|---|---|---|
| Z or Ctrl+Z | undo last point or edit | same |
| Esc | cancel the unnamed marker / close a coach mark | same (+ coach mark) |
| Delete | remove the selected point | same |
| Arrow keys | nudge marker 1 px (Shift: 5 px) | same |
| 1-9 then 1-6 | name the marker: line across (1 = left try line ... 9 = right try line), then line along (1 = far touchline ... 6 = near touchline). Numbers are drawn on the map. | same keys; help wording camera-relative |
| G then 1-4 | goal post base: 1 left-far, 2 left-near, 3 right-far, 4 right-near | same mapping (A-D) |
| D then 1-4 | (removed: dead-ball corners not used) | removed |
| H | "hidden by player, but I'm sure" on the pending/selected point | same, not taught |
| + / - / 0 / 1 | zoom in / out / fit / 100 % (digits name a crossing while a marker is pending) | same |
| Space + drag | pan | same |
| P / N or [ / ] | previous / next frame | same |
| U | skip this frame (opens the reason chooser) | was "pitch not usable" |
| Ctrl+Enter | Done with this frame | was "Submit"; no lock confirm |
| ? | help, shortcuts and the tutorial again | same |

After-frame card: Enter = next frame, E = fix points. Results: P / N = previous / next frame, E = edit this frame, V = lines
on/off, Enter = go to Export. Text screens: Enter = primary button (when enabled).

---

## 8. Things we will measure (recorded locally, only inside the zip)

No analytics, no network calls. Everything goes in `session.json`, shown under "What's in the zip?". Times are seconds from
session start, not wall-clock dates (except the export date in `consent.json`).

| Measure | How | Answers |
|---|---|---|
| Steps reached | timestamps for: consent, video loaded, picking done, practice done/skipped, first frame done, results opened, export | where people slow down (completion rate itself = zips received / links sent, counted by the owner, since the page can't report people who quit) |
| Active time per frame | `countsAsWorking` seconds, per frame | time per frame, first-frame vs later learning curve |
| Points per frame | count, plus how many were in the easy set | points per frame; whether "aim 6" works |
| Fit error per frame | RMS and worst leave-one-out distance (m), grade | label quality, threshold tuning |
| Edits | undo count, deletes, nudges, renames, moves after a worst-point hint, name-swap hints accepted/declined | whether hints help or lead people to chase the fit |
| Done at 4 | true/false per frame | whether the 4-point prompt works |
| Skips | frame time in the video, reason chip, swapped or not | which views people can't label; sampler tuning |
| Warnings shown | ids from 3.5, per frame | which mistakes are common |
| Tutorial and practice | completed / skipped; practice right/wrong per point | whether teaching pays off |
| Video facts | duration, width x height, picking seconds, seeks timed out | sampler speed on real files |
| Environment | browser name + major version, window size, device pixel ratio | layout problems |
| Frames unticked at export | count | privacy comfort |

Not recorded: the video file name or path, any face or person data, mouse paths, keystrokes typed in text boxes, IP or
location.

---

## 9. Decisions the owner must confirm before the build

1. **Camera-relative A/B naming** (2.2): far touchline = A, left end = A as seen from the camera, with no Flip button.
   This is safe for the fit (a 180-degree turn of the owner's naming at worst, never a mirror). Confirm it matches how the
   training exporter and pitch model treat `_a`/`_b` across matches. Behind-the-goal views are skipped in Phase 0.
2. **Grade and per-point thresholds** (3.1, 3.4): 0.75 m / 2 m are placeholders, to be set from the owner's own
   leave-one-out errors. Far-side points may need a pixel-based cut-off.
3. **Feedback that never shows the expected position** (3.3): no ghost marker, but a name-swap suggestion at 6+ points.
   Swap suggestions are clicks renamed by a hint. Confirm they still count as `contributor_clicked`.
4. **What leaves in the zip** (1.10, 6): only the labelled frames the person keeps ticked; skipped frames only as a time
   and reason, no image; frames capped at 1920 px wide. Some training uses would want "not usable" images too.
5. **Consent terms** (6): use limited to training/testing; showing frames outside the team only with a separate opt-in;
   contributor must be 18+; deletion cannot un-train a model; the minors confirmation. All need the owner and a lawyer.

Fill-ins needed before sharing: the email address or shared folder (1.10), the consent placeholders (6), and the "only 2
grounds" line (5).
