# One-clip GPU test of the pipeline on Kaggle (free tier)

Miami v Houston 544-574 s through `videoanalyst.match_pipeline` with the e1 weights, to compare GPU stage times, memory and results with the
local CPU run `output/pipeline/p0-miami-544-574-run1`. It is **manual-assisted** like the local run (anchor clicks are an input).
It trains nothing. `docs/KAGGLE_RUN.md` (training) is separate and unchanged.

**This upload contains match footage, manual labels and model weights.** It is not like the training upload, which held only public data.
Nothing is uploaded by any script here: the owner uploads by hand, after reading the file list.

## What is in `output/kaggle_package/gpu-test-p0/`

| File | Use |
|---|---|
| `gpu-test-p0.zip` (about 65 MB) | the private dataset |
| `gpu-test-p0.ipynb` | the notebook to import; built together with this zip (it checks the manifest hash) |
| `UPLOAD_LIST.md` | what leaves the laptop, in words and file by file. **Read before uploading** |
| `MANIFEST.json` | the same file list with sizes and sha256 (a copy is inside the zip) |
| `frame-proof.json` | evidence that the packaged segment decodes to the same pixels as the full video (stays local) |

Rebuild (new folder only): `PYTHONPATH=src .venv/Scripts/python.exe scripts/package_gpu_test.py --output output/kaggle_package/gpu-test-p0`.
Code changes after a build are not in the package; rebuild and use the new notebook.

## Frame numbers

The segment is a stream copy of the original H.264 packets from the keyframe at 544.0 s (no re-encode, no audio). Its first picture is
full-video frame 16320, stated as `video_first_frame` in the packaged config. All outputs keep full-video frame numbers and times, so the
anchor clicks apply unchanged. `video_first_frame` is absent (0) in the normal configs and changes nothing there.
On the laptop all 901 frames 16320-17220 decode bit-exact to the original (read forward and the direct seeks the camera uses).
On Kaggle a different OpenCV / FFmpeg build decodes them: the notebook compares every frame's hash again before the pipeline starts.
It **stops without running** if the pictures are not aligned (wrong frame count, or an anchor picture differs by more than the existing 0.5
limit). Frames that are aligned but not bit-exact are counted and reported, and the run continues.

## Pre-upload checklist

- [ ] You have the right to upload this footage to a third-party service: check where the video came from, and the terms or permission of the
      club, league or camera operator. Identifiable people appear in it. If unsure, do not upload.
- [ ] You accept Kaggle's terms for the data, and that the manual labels and e1 weights are stored on Kaggle too.
- [ ] You read `UPLOAD_LIST.md`.
- [ ] You approve this exact zip (note its sha256: PowerShell `Get-FileHash output\kaggle_package\gpu-test-p0\gpu-test-p0.zip`), naming the
      match footage in the approval (`docs/DETECTOR_RUBRIC.md` asks for this before every Kaggle upload).
- [ ] The dataset visibility is **Private**, no collaborators, and the notebook is **Private**.

## Steps

1. kaggle.com: sign in. GPUs and notebook Internet need a phone-verified account.
2. Open your account settings / quota page and note the GPU hours remaining this week. In a notebook, the session panel and the accelerator
   menu also show GPU usage. Menu names on Kaggle change; follow what the page shows.
3. Datasets -> New Dataset -> upload only `gpu-test-p0.zip`. Name it e.g. `rugby-gpu-test-p0`. Visibility **Private** (check it, do not
   assume). Kaggle usually unzips it; the notebook handles both cases.
4. New Notebook -> File -> Import Notebook -> `gpu-test-p0.ipynb`. Set it Private. Add your private dataset as input.
5. Session options: Accelerator = a GPU. T4 is the one to pick if offered (with "T4 x2" only the first GPU is used). Some third-party pages
   say P100 was retired; this test relies on neither. The first cell fails early if torch cannot use the GPU. Internet = **On** (needed for
   `pip` only). Persistence = off.
6. Run the cells **one by one, interactively**. Do not use "Save Version" / "Save & Run All": that runs everything again in a new GPU
   session and keeps the outputs and cell logs in a notebook version.
7. Download `gpu-test-p0-result.zip` from `/kaggle/working` (Output panel). It holds JSON, markdown and logs only: no weights, frames or
   video. To also get `preview.mp4` (match footage), add `'--include-preview'` to the runner's arguments before running that cell.
8. **Stop the session** (power button). An idle session with a GPU attached keeps using quota. Re-check remaining hours.
9. Optional clean-up: delete the dataset (dataset page -> settings -> delete) and the notebook with any saved versions and outputs.
   Deleting removes your copy from your account; what Kaggle retains is governed by its terms.
10. Compare locally. Extract the zip into a new, empty folder, then:

```
PYTHONPATH=src .venv/Scripts/python.exe scripts/compare_gpu_run.py output/kaggle_results/gpu-test-p0-<date> output/pipeline/p0-miami-544-574-run1 --output-dir output/kaggle_results/compare-<date>
```

It reports per-stage seconds and speedup, box matches by IoU (counts, confidence, track correspondence), camera status and matrix differences
(also as pixels and ground metres), position differences in metres, and team counts (cluster numbers 0/1 may swap and are aligned first).
Differences are expected and are only measured; the local run is not ground truth. The two runs use the same defaults but not the same code
files (this run adds the device and offset options), library builds or operating system; the report lists them.

### If something fails
- **pip cannot fetch the pinned OpenCV**: nothing has been changed yet. Stop the session and report the message.
- **Import check fails** (for example a numpy version conflict): stop and report. Do not reinstall torch.
- **Frame check stops the run** (exit code 3): download the result zip (it has `frame-check.json`) and report. Do not loosen the limit.
- **A stage fails** (exit code 1): the result zip has `run/.../stage.log`. Report it.

## What the timings can and cannot tell
- Only the detector uses the GPU: the tracking stage's detection and the camera's detection cache. Video decoding, BoT-SORT motion
  compensation, the SIFT camera chain, calibration, teams and preview run on Kaggle's CPU, which may be slower than the laptop's. Camera
  parts (`detection_cache`, `chain`, `calibrate`) are timed separately in the GPU run; the local reference only has the stage total.
- One run each, first-call GPU warm-up included. Not a benchmark.
- Memory: peak RSS is sampled every 0.05 s for the pipeline process; torch's peak allocated / reserved memory is recorded for tracking and
  camera; `nvidia-smi` is sampled every 2 s for the whole card. The local reference recorded no memory.

## Free-tier budget: verify on your own account
| Figure | Value | Source |
|---|---|---|
| GPU quota | about 30 h per week | **mostly third-party guides; check your own Kaggle settings page** |
| Session length | 12 h | official docs |
| `/kaggle/working` | 20 GB | official docs |

**Expected usage (a guess, UNMEASURED on any GPU):** 15-30 minutes of session time with the GPU attached, mostly setup and your own clicks.
The local CPU reference took about 11 minutes of stage time, much of it detection. Allow up to 1 GPU hour. Quota counts session time with an
accelerator on, not only the time the model runs. **Stop the session as soon as the zip is downloaded.**

### Local usage ledger
Keep `output/kaggle_usage_ledger.csv` (local). One line per session, header:

```
date,run,accelerator,session_gpu_hours,quota_hours_left_after,notes
```

`date` is YYYY-MM-DD; `run` is a short name such as `gpu-test-p0`; `session_gpu_hours` is start to stop (not pipeline seconds);
`quota_hours_left_after` is what Kaggle shows. Include failed sessions. This is a usage log, not the evaluation ledger of the detector rubric.

## Before any TRAINING run (separate from this test)
This package is for inference only. Kaggle is also meant for training later; before that:
- **Grid v2** must be in place, in the order of `docs/DETECTOR_RUBRIC.md` section 7: versioned test truth, on-pitch filter, scorer and timing
  checked, e1 measured, noise and limits computed, owner approval and a hashed limits file. The rubric is a draft today, and
  `docs/SCORING_GRID.md` stays authoritative.
- **Training manifest and leakage screen** (rubric checks P2-P4, and P7 for own footage): every image listed with hash and source (own footage
  with video hash and time), the near-duplicate screen built, run and resolved, and e1's own training data checked too.
- **Never train on a frame within `training_exclusion_seconds` (now 10 s, inclusive) of any open or sealed test frame**, including crops,
  tiles and augmented copies of such frames. Videos are identified by content, not file name.
- **Owner approval of the exact training zip** (sha256) before each upload, naming any match footage (rubric P9).
- This test's segment and stills must not be reused as training data without passing the same screen.
