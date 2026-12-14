"""CPU pilot fine-tune on a random per-source subset of the merged set. Usage: train_pilot.py <name> [per_source_train] [per_source_val] [hours]"""
import os, random, shutil, sys
from pathlib import Path
from ultralytics import YOLO

name = sys.argv[1]; n_tr = int(sys.argv[2]) if len(sys.argv) > 2 else 100; n_va = int(sys.argv[3]) if len(sys.argv) > 3 else 30
hours = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
SRC = Path("output/training_sets/pilot-v2").resolve(); DST = Path("output/training_sets")/f"subset-{name}"; DST.mkdir(parents=True, exist_ok=False)
rng = random.Random(3)
for split, n in (("train", n_tr), ("valid", n_va)):
    (DST/split/"images").mkdir(parents=True); (DST/split/"labels").mkdir(parents=True)
    for tag in ("jfc", "evid", "tokyo"):
        imgs = sorted((SRC/split/"images").glob(f"{tag}_*.jpg")); rng.shuffle(imgs)
        for im in imgs[:n]:
            for sub, p in (("images", im), ("labels", SRC/split/"labels"/(im.stem+".txt"))):
                try: os.link(p, DST/split/sub/p.name)
                except OSError: shutil.copy2(p, DST/split/sub/p.name)
(DST/"data.yaml").write_text(f"path: {DST.resolve().as_posix()}\ntrain: train/images\nval: valid/images\nnc: 3\nnames: ['player', 'referee', 'ball']\n")
print("subset", {s: len(list((DST/s/"images").glob("*.jpg"))) for s in ("train", "valid")}, flush=True)
model = YOLO("yolov8n.pt")
model.train(data=str(DST/"data.yaml"), epochs=15, time=hours, imgsz=960, batch=4, workers=2, device="cpu", project=str(Path("output/finetune").resolve()),
            name=name, exist_ok=False, patience=50, plots=False, amp=False, seed=0, deterministic=False)
