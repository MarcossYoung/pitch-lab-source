"""Merge jfc, evidence-informed and Tokyo Roboflow exports into one YOLO set: classes player/referee/ball.
Polygons -> boxes; other classes dropped; Tokyo/others: frames with no kept box are removed except a small random share
kept as negatives. Original splits are preserved (train/valid/test). Files are hardlinked when possible."""
import json, os, random, re, shutil, sys
from pathlib import Path
import yaml

ROOT = Path("output/external_datasets"); OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
SOURCES = {"jfc": "jfc__rugby-matches", "evid": "evidence-informed-performance__rugby-referee", "tokyo": "university-of-tokyo-eqewd__rugby-model", "ana": "ana-workspace__rugby-9wam6"}
# ana-workspace: only source videos that are rugby AND not already in the Tokyo set (20 of its 24 rugby videos are the same footage as Tokyo;
# the Play-*/TrainVideo/TrainingVideo/numeric groups are American football).
ANA_KEEP = {"IMG_1005-HD-2", "IMG_1010-HD-2", "IMG_1390", "IMG_1403"}
KEEP = {"player": 0, "referee": 1, "ball": 2}
FORMATIONS = {"ruck": 3, "maul": 4, "scrum": 5, "lineout": 6}   # added when the second argument is "formations"
ALIAS = {"line out": "lineout"}
if len(sys.argv) > 2 and sys.argv[2] == "formations":
    KEEP = {**KEEP, **FORMATIONS}
NEG_SHARE = 0.05
DEDUPE = {"jfc", "tokyo", "ana"}  # Roboflow augmentation copies: keep one per original image (evid is unaugmented)
rng = random.Random(11)

def convert(line, names):
    p = line.split()
    if len(p) < 5: return None
    cls = names[int(p[0])] if int(p[0]) < len(names) else None
    cls = ALIAS.get(cls, cls)
    if cls not in KEEP: return None
    v = [float(x) for x in p[1:]]
    if len(p) > 5:  # polygon -> box
        xs, ys = v[0::2], v[1::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); cx, cy, w, h = (x0+x1)/2, (y0+y1)/2, x1-x0, y1-y0
    else: cx, cy, w, h = v
    if w <= 0 or h <= 0: return None
    return f"{KEEP[cls]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}", cls

report = {}
for tag, folder in SOURCES.items():
    names = yaml.safe_load((ROOT/folder/"data.yaml").read_text())["names"]
    report[tag] = {}
    for split in ("train", "valid", "test"):
        imgs = sorted((ROOT/folder/split/"images").glob("*.jpg"))
        if tag == "ana":
            imgs = [i for i in imgs if re.sub(r"[-_ ]?\d+$", "", re.sub(r"_jpg$", "", re.sub(r"\.rf\..*", "", i.name))) in ANA_KEEP]
        if tag in DEDUPE:
            groups = {}
            for im in imgs: groups.setdefault(re.sub(r"\.rf\..*", "", im.name), []).append(im)
            def nlab(im):
                lab = ROOT/folder/split/"labels"/(im.stem+".txt")
                return sum(1 for l in (lab.read_text().splitlines() if lab.exists() else []) if (len(l.split()) >= 5 and int(l.split()[0]) < len(names) and ALIAS.get(names[int(l.split()[0])], names[int(l.split()[0])]) in KEEP))
            imgs = [max(g, key=lambda i: (nlab(i), i.name)) for g in groups.values()]  # most labels avoids crop copies
        (OUT/split/"images").mkdir(parents=True, exist_ok=True); (OUT/split/"labels").mkdir(parents=True, exist_ok=True)
        stat = {"source_images": len(imgs), "kept": 0, "dropped_empty": 0, "negatives_kept": 0, "boxes": {k: 0 for k in KEEP}}
        for im in imgs:
            lab = ROOT/folder/split/"labels"/(im.stem+".txt")
            rows = [r for r in (convert(l, names) for l in (lab.read_text().splitlines() if lab.exists() else [])) if r]
            if not rows:
                if rng.random() >= NEG_SHARE: stat["dropped_empty"] += 1; continue
                stat["negatives_kept"] += 1
            stem = f"{tag}_{im.stem}"
            dst = OUT/split/"images"/(stem+".jpg")
            try: os.link(im, dst)
            except OSError: shutil.copy2(im, dst)
            (OUT/split/"labels"/(stem+".txt")).write_text("\n".join(r[0] for r in rows)+("\n" if rows else ""))
            stat["kept"] += 1
            for _, c in rows: stat["boxes"][c] += 1
        report[tag][split] = stat
yaml_text = ("# no path key: resolves relative to this file\n" "train: train/images\n" "val: valid/images\n" "test: test/images\n"
             f"nc: {len(KEEP)}\n" f"names: {list(KEEP)}\n")
(OUT/"data.yaml").write_text(yaml_text)
(OUT/"BUILD_REPORT.json").write_text(json.dumps({"sources": SOURCES, "neg_share": NEG_SHARE, "seed": 11, "report": report,
    "licenses": "all CC BY 4.0 (see each SOURCE.json for attribution)", "dedupe": "one copy per original for jfc/tokyo (most labelled copy); rotations in Tokyo copies not detected", "excluded": "ana-workspace groups other than ANA_KEEP (American football, or same videos as Tokyo), formation/signal classes (ruck, maul, scrum, lineout, tackle, penalty, ...)"}, indent=1))
for tag, r in report.items():
    for s, st in r.items(): print(tag, s, st)
