# Labeling app: UX review and spec (M1 polish)

Date: 2026-12-03. Reviewer: UX pass, no app code changed.

## (a) What was done, and what could not be verified

- **No browser tool was available** in this session (only a page-fetch tool that cannot open localhost). So there are no screenshots and no real clicking at 1920x1080 or 1366x768.
- **Observed:** I started the server and read its answers (match list, 54-name catalog, frame lists). The catalog is a 9 x 6 grid: 9 lines along the pitch (goal line A, 5 m, 22 m, 10 m, halfway, and the mirror) by 6 lines across (touchline, 5 m, 15 m, and the mirror). `development-trial` has 11 frames, `detection-open` has 7, all not started. The server is stopped and port 8801 is closed.
- **From code:** everything else (all of home/calibrate HTML, JS, CSS, drafts.py, checks.py). Every finding below is **from code** unless marked "observed". Screen-size judgements are arithmetic: at 1366 px wide the image area is about 920 px, so a 1920 px frame is shown at about 48%, and the right-hand column (360 px, five cards) runs below the fold.
- Nothing was submitted or applied. No sealed files were opened.

## (b) Top 10 problems, ranked by time lost or risk of wrong labels

1. **Name-first picking, with a silent default.** The dropdown always has a name selected (the first one left, such as `goal_line_a_x_touchline_a`). Clicking the image places whatever is selected, with no warning. After each point the selection jumps back to the first remaining name. A tired user will click the right spot and label it with the wrong name, and the 4-point/blind check cannot catch that. *Fix:* click the image first. A small marker appears, and the user then picks the name from a pitch diagram (see c). Never pre-select a name. If a name was picked first, the next click uses it and then clears it.
2. **54 snake_case names in a one-line dropdown.** Names like `five_m_a_x_fifteen_m_touch_b` are slow to read and easy to mix up. *Fix:* pick from a 9 x 6 diagram of the pitch crossings (rows = lines across the pitch, columns = lines along it). Hover shows the plain name ("5 m line, far 15 m line"). Placed crossings are filled in. The diagram is a fixed map of the catalog, so it is not a suggestion and is allowed in blind mode. Keep the filter box as a fallback.
3. **No magnifier.** At fit zoom (about 48% on a laptop) one screen pixel is about 2 image pixels. Zooming means Ctrl+wheel or +/- and then panning with Space-drag, which loses sight of the whole frame. *Fix:* a fixed loupe (about 200 px square, 4x) next to the image that follows the pointer, with a centre crosshair. Click uses the loupe's centre. Arrow keys nudge the last point by 1 image pixel.
4. **Marker hides what you are clicking.** The marker is an unfilled circle with long cross arms at a fixed screen size, which covers the crossing. Point numbers are drawn, names are not. *Fix:* small centre dot with thin arms and a gap, so the crossing stays visible. Show the name on hover or selection, and keep numbers.
5. **Layout does not fit a laptop.** Toolbar wraps to two lines, then a heading, then the image, and the right column needs scrolling to reach Points, Check and Submit. Save state, and the Submit button, sit at the very bottom. *Fix:* one-screen layout (see c), page does not scroll, image gets the full height.
6. **Keyboard is almost missing.** Only Ctrl+Z, Delete and Space-pan exist. Also, Space is blocked even when a button has focus. There is no next/previous frame, no zoom key, no submit key. Mouse trips between image, dropdown and links are the main time cost over hours. *Fix:* see (d).
7. **Apply is one click with no confirmation.** The Apply button always sends `confirm: true`. It is the only way anything reaches the corpus, yet it has no dialog, and it sits on the frame-list page next to the sampling form. *Fix:* a dialog that says what will be written ("3 frames, 24 points, backup made") with a typed word or a second button. Move it to its own "Finish" area.
8. **Progress and state are hard to see.** The workspace does not say "frame 3 of 7", how many are done, or points placed against the minimum. "Saved (revision 12)" is jargon and at the bottom of the page. Home shows counts only in a table cell. *Fix:* a top bar: "Frame 3 of 7 - 2 submitted - 9 points - Saved 14:02:11 - 3:21 on this frame". A "Next unfinished frame" button. After Submit, offer "Next frame".
9. **Check messages are jargon and the 4-point message is thin.** "No check possible, add another point" does not say why, or that 5 is the first count that gives a check. The Error column shows "0.45 (fit 0.30)" and talks about fits and "leave one out". *Fix:* "4 points is the minimum to submit. With 5 or more the app can check your clicks after you submit." After submit, show one column "off by (m)" with the worst point in red plus the word "check this one". Keep the caveat that a low error does not prove clicks are right. Move the maths text into a "How is this calculated?" fold.
10. **Locked and error states are unexplained, and blind mode is not explained to build trust.** Buttons just grey out; the lock note is at the bottom. Blind submit locks for good, and the confirm text only says "It locks". Errors like "draft changed elsewhere (revision mismatch); reload" are not actionable. *Fix:* a banner on a locked frame ("Submitted at 14:02. Locked: blind frames cannot be edited. Next frame ->"). A short blind explainer on the frame page ("Blind: no lines, no hints, no model output. After you submit you see how far each point is off, and you cannot change it. This keeps the test honest."). Rewrite messages so each says what happened and the one thing to do ("Your frame was changed in another tab. Press Reload; your points are safe on disk").

Smaller items. Contrast and size: body text 13-14 px; muted grey on dark is borderline; raise to 15-16 px. Marker states rely on colour only (green, orange for hidden, red worst, cyan selected): add shape or text (dashed ring for "hidden by a player", "worst" label). No custom focus ring (browser default only): add a visible one. Home page puts a long "New match" form (four sources, unknown boxes) above the work, and the frame page's first screen is the sampling form: hide both behind "Set up" so the first thing seen is the frame list. Leaving the page uses an unreliable save on `beforeunload` (the save is asynchronous): save on every point already happens, so only the last 15 s of timer is at risk, but use `keepalive` for it.

Clicks and scrolling from launch to first point (from code): open home (0), click "Pitch calibration" (1), find the set and click the frame link (2; frame list is below nothing but the page header, so no scroll on a laptop), open dropdown and choose a name (3-4), click image (5). Target after fixes: open home, click "Continue" (lands on next unfinished frame), click image, click diagram dot = 3 actions.

## (c) Proposed calibration screen (1366x768, no page scroll)

```
+--------------------------------------------------------------------------------+
| < Frames | Frame 3 of 7 | 2 submitted | 9 points (min 4) | Saved 14:02 | 3:21   | BLIND (required) [?]
+------------------------------------------------------------+-------------------+
|                                                            | LOUPE 4x          |
|                                                            | +---------------+ |
|            FRAME (fills the area, fit to height/width)     | |      +        | |
|            click = drop marker, then pick its name         | +---------------+ |
|                                                            | PITCH DIAGRAM     |
|                                                            |  . . . . . .      |
|                                                            |  . o . . x .  9x6 |
|                                                            |  . . . . . .      |
|                                                            |  (o placed)       |
|                                                            | POINTS (scrolls)  |
|                                                            |  1 5m x 15m  [x]  |
+------------------------------------------------------------+-------------------+
| Z undo | N next | Hidden by player [H] | Pitch not usable [U]    [ Submit (Enter) ]
+--------------------------------------------------------------------------------+
```

Notes: the top bar and bottom bar are fixed; the loupe, diagram and point list are in a right column of about 300 px (the diagram about 260 x 160 px). The Points list scrolls inside its own box. "Hidden by player" is set when placing, not afterwards in a table. Submit is in the bottom bar and needs a confirm showing point count and "this locks". A one-screen "?" panel explains blind mode and shortcuts.

## (d) Shortcuts (ignored while typing in a text box; never captured when a button has focus)

| Key | Action |
|---|---|
| Ctrl+Z / Z | undo last point or edit |
| Esc | cancel the pending marker |
| Delete | remove selected point |
| Arrow keys | nudge selected/pending point 1 image px (Shift = 5) |
| 1-9 then 1-6 (row, column) or type in filter + Enter | pick a crossing for the pending marker |
| H | toggle "hidden by player" on the selected point |
| + / - / 0 / 1 | zoom in / out / fit / 100% |
| Space (hold) + drag | pan |
| [ and ] or P / N | previous / next frame |
| U | toggle "pitch not usable" |
| Ctrl+Enter | Submit (still shows the confirm) |
| ? | show shortcuts |

## (e) Must-keep rules

- Blind frames (`detection-open`, and any grading set): no grid, no suggestions, no projected lines, no per-point error before submit. Submit locks for good. The server computes nothing it returns before submit (`reveal=False`). The new diagram must be a fixed map of all catalog names, never highlighting "likely" or "missing" crossings.
- Nothing goes to the corpus except through the explicit Apply.
- Role (train / test holdout) is locked after creation. Draft points are checked against image hash, names, pixels inside the image, no duplicates. Never move a click.
- The app shows only open frames; sealed frames, labels and predictions stay out of the app.
- Local only (127.0.0.1), all server text inserted with `textContent` (no HTML injection), the caveat that a low error does not prove clicks are right stays.
- Loupe, diagram and nudging must work from the same on-screen image already served; no extra files.
- Seconds-spent keeps counting only when the tab is visible and recently touched.

## (f) Split

**M1 polish now:** items 1-10 above, the diagram picker, loupe, one-screen layout, shortcuts, top status bar, Apply confirmation, locked banner and plain-English messages, bigger text and focus rings, hide the set-up forms, "Continue / next unfinished frame" on home, warn when leaving with a pending (unnamed) marker.

**Later with assisted mode (M2, only on non-blind training frames):** suggested crossings after 4 points, drawn expected lines, confirm-or-move with `projected_confirmed` vs `clicked` kept apart, a clear "assisted" badge in a different colour from "BLIND", an assisted-vs-blind speed comparison, batch review of confirmed points.

## (g) Backend/API changes the fixes need (everything else is front-end only)

- **None for:** diagram picker, loupe, marker style, layout, shortcuts, messages, focus and contrast, hiding set-up forms, nudging (all use the existing catalog, frame view and draft calls).
- **Small additions:**
  - Pitch-click-before-name: the draft currently needs each point to have a name. Keep pending markers on the page only (not saved). No server change.
  - "Next unfinished frame": add `next_unfinished` (frame id or null) to the frame view and set detail answers, or compute it on the page from the set-detail list (no server change needed; the list is already there).
  - Apply confirmation: add a dry-run (`POST .../apply` with `{"dry_run": true}`) that returns the counts without writing. The page then shows the dialog. This is the one real server change.
  - Plain-English check messages: either rewrite `message` and `explain` text in `checks.py`, or map them on the page. Prefer a new short `summary` field so the existing fields stay for tests.
  - Reliable last save on leaving: no server change (use `fetch` with `keepalive: true`).
  - Show the points-needed number: the minimum (4) is in the server code only; expose it as `min_points` in the frame view so the page does not hard-code it.
