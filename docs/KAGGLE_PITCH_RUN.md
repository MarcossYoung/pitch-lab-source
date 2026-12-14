# Running the pitch-keypoint trainer on Kaggle

**Standing approval (owner, 2026-12-09):** Kaggle is the GPU platform; no per-upload question for pitch *training* packages.
Still never uploaded: locked `test_holdout` matches (Old Glory), the reserved test frames, grading clicks, sealed frames.
`package_pitch_gpu.py` refuses never-train manifests; check the zip contents before each upload.

## Build the package (local)
```
./.venv/Scripts/python.exe scripts/package_pitch_gpu.py output/pitch_detector/dataset-38/manifest.json output/pitch_detector/gpu-package-<date>
```
Result: `pitch_gpu_package.zip` (27 train + 6 validation frames, Miami + Hindu, about 65 MB, no dependencies on this repo).

## One-time setup (owner, on kaggle.com; this machine has no Kaggle CLI or login)
1. Datasets -> New Dataset -> upload `pitch_gpu_package.zip`, name it `pitch-gpu-package`, set **Private**. (Kaggle unzips it.)
2. New Notebook -> add the dataset. Settings: Accelerator = GPU, Internet = Off is fine (only torch, numpy and opencv are used, all preinstalled).

## Each run (one notebook cell each)
Find the folder with `!ls /kaggle/input/pitch-gpu-package` (the package folder may sit one level down).
```
!python /kaggle/input/pitch-gpu-package/pitch_gpu_package/kaggle_pitch_run.py --data /kaggle/input/pitch-gpu-package/pitch_gpu_package --out /kaggle/working/run-A-baseline --epochs 5
!python /kaggle/input/pitch-gpu-package/pitch_gpu_package/kaggle_pitch_run.py --data /kaggle/input/pitch-gpu-package/pitch_gpu_package --out /kaggle/working/run-B-long --epochs 200 --size 768 432
!pip freeze > /kaggle/working/pip-freeze.txt
```
- **Run A** repeats the CPU baseline (5 epochs, 384x216) on GPU. It should match the CPU numbers roughly: if not, the standalone runner differs from the repo code and must be fixed first.
- **Run B** is the first real G1 attempt: more epochs and a larger image. Change one thing per run and give each a new `--out` name.

## Download and report
Download `report.json`, `best.pt` and `pip-freeze.txt` from each run folder into `output/pitch_detector/kaggle-<date>/<run>/`, then stop the session. Tell Claude where they are.
The report's `g1` block compares the model with the average-position guess on the same 6 validation frames. That is development validation only: it says nothing about an unseen match. G2 (Old Glory) is scored locally with `scripts/score_pitch_holdout.py` on the downloaded `best.pt` (it needs the checkpoint format adapted: Claude does this after the first GPU result).

## Not in this runner yet
Pretrained backbone, augmentation, higher-resolution output, presence/visibility. Add them after run A and B show what the plain network does.
