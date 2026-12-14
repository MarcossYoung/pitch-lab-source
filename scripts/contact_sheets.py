"""One contact sheet per external dataset: 20 random valid images (fixed seed), with GT boxes drawn. For human review of camera style."""
import random, sys
from pathlib import Path
import cv2, yaml
ROOT = Path("output/external_datasets"); OUT = Path("output/external_datasets_review")
COL = {"player": (0, 140, 255), "referee": (255, 0, 255), "ball": (0, 0, 255)}
for ds in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    names = yaml.safe_load((ds/"data.yaml").read_text())["names"]
    imgs = sorted((ds/"valid"/"images").glob("*.jpg")) or sorted((ds/"train"/"images").glob("*.jpg"))
    random.Random(7).shuffle(imgs); tiles = []
    for im in imgs[:20]:
        a = cv2.imread(str(im)); H, W = a.shape[:2]; lab = im.parents[1]/"labels"/(im.stem+".txt")
        if lab.exists():
            for l in lab.read_text().splitlines():
                p = l.split()
                if len(p) < 5: continue
                n = names[int(p[0])] if int(p[0]) < len(names) else "?"; v = [float(x) for x in p[1:]]
                if "pitch" in ds.name:  # bbox + keypoints (x y visibility)
                    cx, cy, w, h = v[:4]
                    for k in range(4, len(v)-2, 3): cv2.circle(a, (int(v[k]*W), int(v[k+1]*H)), 3, (0, 0, 255), -1)
                elif len(p) > 5:  # polygon -> bounding box
                    xs, ys = v[0::2], v[1::2]; cx, cy, w, h = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2, max(xs)-min(xs), max(ys)-min(ys)
                else: cx, cy, w, h = v
                cv2.rectangle(a, (int((cx-w/2)*W), int((cy-h/2)*H)), (int((cx+w/2)*W), int((cy+h/2)*H)), COL.get(n, (0, 200, 0)), 1)
        t = cv2.resize(a, (384, int(384*H/W))); tiles.append(cv2.copyMakeBorder(t, 0, 384-t.shape[0] if t.shape[0] < 384 else 0, 0, 0, cv2.BORDER_CONSTANT))
    tiles = [t[:384] for t in tiles]
    while len(tiles) % 5: tiles.append(tiles[0]*0)
    rows = [cv2.hconcat(tiles[i:i+5]) for i in range(0, len(tiles), 5)]
    cv2.imwrite(str(OUT/(ds.name+".jpg")), cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, 80]); print(ds.name, len(imgs))
