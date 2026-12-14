"""GPU training entry point for Kaggle/Colab. Usage: python train_gpu.py <dataset_dir> <model.pt> <run_name> [imgsz] [epochs] [batch]
Copy the dataset to a writable folder first (Kaggle inputs are read-only). Saves best.pt/last.pt, results.csv, args.yaml and
run-record.json (settings, library versions, GPU, file hashes) under runs/<run_name>."""
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from ultralytics import YOLO


def sha256(path):
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


d = Path(sys.argv[1]).resolve(); weights = sys.argv[2]; name = sys.argv[3]
imgsz = int(sys.argv[4]) if len(sys.argv) > 4 else 1280; epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 100; batch = int(sys.argv[6]) if len(sys.argv) > 6 else 16
dev = 0 if torch.cuda.is_available() else "cpu"
print("device", dev, "imgsz", imgsz, "epochs", epochs, "batch", batch, flush=True)
model = YOLO(weights)   # may download the stock starting weights, so they are hashed after loading
settings = dict(data=str(d/"data.yaml"), imgsz=imgsz, epochs=epochs, batch=batch, device=dev, patience=25, seed=0, deterministic=False,
                close_mosaic=10, project=str(Path("runs").resolve()), name=name, exist_ok=False, plots=False, workers=2, cache=False)
packages = ("ultralytics", "ultralytics-thop", "torch", "torchvision", "numpy", "opencv-python", "opencv-python-headless")
record = {"schema": "train-run-record-v1", "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "argv": sys.argv[1:], "train_settings": settings,
          "versions": {"python": platform.python_version(), **{p: installed(p) for p in packages}, "cuda": torch.version.cuda},
          "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
          "sha256": {"train_gpu.py": sha256(__file__), "starting_weights": sha256(getattr(model, "ckpt_path", None) or weights),
                     "data.yaml": sha256(d/"data.yaml"), "train.txt": sha256(d/"train.txt")}}
# Written beside the run folder first, so an interrupted run keeps its record. If runs/<name> already exists, Ultralytics saves to
# a numbered folder instead (e.g. <name>-2); the final record goes in the folder actually used.
Path("runs").mkdir(exist_ok=True)
pending = Path("runs")/f"{name}.run-record.json"
pending.write_text(json.dumps(record, indent=1))
model.train(**settings)
run = Path(model.trainer.save_dir)
record["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
record["run_dir"] = str(run)
record["sha256"]["best.pt"] = sha256(run/"weights"/"best.pt")
(run/"run-record.json").write_text(json.dumps(record, indent=1))
print("run record:", run/"run-record.json", flush=True)
