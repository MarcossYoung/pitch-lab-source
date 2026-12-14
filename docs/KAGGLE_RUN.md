# Running the detector training on Kaggle (free tier)

Uploads only the public CC BY training set (`pilot-v3.zip`, ~218 MB) and `train_gpu.py`. No match footage, no reviewed labels.

## Before a run
- **Approval:** the owner approves the exact `pilot-v3.zip` (sha256) before each upload or round (`DETECTOR_RUBRIC.md` P9). If an earlier Kaggle dataset is reused, check that its data is the same.
- **Does it count as a round?** Only if grid v2 is frozen and the round's settings are recorded *before* training. Otherwise it is exploratory: do not score its weights on our test frames, and it does not count as round 1.
- **Quota:** check the remaining GPU hours on Kaggle (owner, 2026-11-30: 30 h left). Measured on this setup (YOLOv8s, 1280, batch 8, 100 epochs): e1 about 3.5 h and e3 about 3.7 h of training time (`results.csv`; setup time is extra). Other models are not timed. The one-clip pipeline test uses the same quota.

## One-time setup (owner)
1. kaggle.com: create/verify an account (phone verification is required to enable GPUs and Internet in notebooks).
2. Datasets -> New Dataset -> upload `output/kaggle_package/pilot-v3.zip` and `output/kaggle_package/train_gpu.py`; name it `rugby-detector-v3`; set it **Private**. (Kaggle unzips zip uploads automatically.) If the dataset already exists, upload the current `train_gpu.py` as a new version: older copies write no run record.

## Each run
1. New Notebook -> add the `rugby-detector-v3` dataset. Settings: Accelerator = GPU, Internet = On, Persistence = Files only.
2. Install. e1's weights record Ultralytics **8.4.212**, so training is pinned to it, and Kaggle's own torch is left in place. This pinned install has **not been run on Kaggle yet**. If it fails, stop the session and report the message; do not switch to an unpinned install.
```
import subprocess, sys, torch
before = torch.__version__
def pip(*args): subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *args], check=True)
pip('--no-deps', 'ultralytics==8.4.212')
pip('ultralytics-thop', 'polars>=0.20.0', 'nvidia-ml-py>=12.0.0', 'filelock>=3.16.1')
out = subprocess.run([sys.executable, '-c', 'import torch, ultralytics; print(torch.__version__, ultralytics.__version__, torch.cuda.is_available())'], capture_output=True, text=True)
print(out.stdout, out.stderr)
assert out.stdout.split()[-3:] == [before, '8.4.212', 'True'], 'stop: wrong versions or no GPU'
```
   The second install may change other packages; the run record and `pip freeze` show what was actually used. e1's torch version was not recorded.
3. Train. This example repeats e1's settings; change **one** thing per round and give each run a new name.
```
!cp -r /kaggle/input/rugby-detector-v3/pilot-v3 /kaggle/working/pilot-v3
!python /kaggle/input/rugby-detector-v3/train_gpu.py /kaggle/working/pilot-v3 yolov8s.pt RUN_NAME 1280 100 8
!pip freeze > /kaggle/working/runs/RUN_NAME.pip-freeze.txt
```
   (Check the exact input folder names in the notebook's file browser; paths can differ by one level.)
4. When finished, find the run folder printed after `run record:`. If the name was already used, it has a number added (e.g. `RUN_NAME-2`). Download from that folder: `weights/best.pt`, `results.csv`, `args.yaml`, `run-record.json`; also download `runs/RUN_NAME.pip-freeze.txt`. Put them in `output/finetune/<that folder's name>/`. Then **stop the session**.
5. Report where the files are. Scoring follows `docs/DETECTOR_RUBRIC.md`, uses the **open** split only, and starts only once grid v2 exists. The sealed split is not used per run: it is used once, to confirm one final candidate, with the owner's approval.

## Notes
- Sessions are limited (about 12 h) and the free GPU quota is about 30 h/week. Both can change, so go by the account page.
- `last.pt` is saved every epoch, so an interrupted run can be resumed from it. An interrupted run leaves its starting record at `runs/RUN_NAME.run-record.json`.
- A larger model (e.g. `yolov8m.pt`) takes more time and may need batch 4; a changed batch is part of the recorded change.
- Keep CC BY attribution (CREDITS.md in the dataset) with any shared weights.
