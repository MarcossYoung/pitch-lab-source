"""Standalone pitch-keypoint trainer for a GPU notebook (G1: same validation frames as the CPU baseline).

Same network, loss and scoring as src/videoanalyst/pitch_detector.py, but runs on CUDA and takes epochs/size from flags.
Needs torch, numpy, opencv (and torchvision for --backbone resnet18, which downloads ImageNet weights). Reads samples.json next to it (relative image paths). Never sees Old Glory
or the reserved test frames. Usage: python kaggle_pitch_run.py --data <package dir> --out <dir> [--epochs 5 --size 384 216]
"""
import argparse, json, random
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F


class Net(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers, inc = [], 3
        for out, stride, dil in ((16, 2, 1), (32, 2, 1), (48, 2, 1), (48, 1, 2), (48, 1, 4), (48, 1, 8)):
            layers += [nn.Conv2d(inc, out, 3, stride=stride, padding=dil, dilation=dil), nn.GroupNorm(4, out), nn.ReLU()]
            inc = out
        self.features, self.head = nn.Sequential(*layers), nn.Conv2d(48, classes, 1)

    def forward(self, x):
        return F.interpolate(self.head(self.features(x)), size=(x.shape[-2] // 2, x.shape[-1] // 2),
                             mode="bilinear", align_corners=False)


class PretrainedNet(nn.Module):
    """ImageNet ResNet-18 features merged top-down into a stride-4 heatmap."""
    def __init__(self, classes, weights="DEFAULT"):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.stages = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.lateral = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in (64, 128, 256, 512)])
        self.head = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.ReLU(),
                                  nn.Conv2d(128, classes, 1))
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def train(self, mode=True):
        super().train(mode)
        for m in list(self.stem.modules()) + list(self.stages.modules()):
            if isinstance(m, nn.BatchNorm2d):
                m.eval()  # tiny batches: keep the ImageNet statistics
        return self

    def forward(self, x):
        x = self.stem((x - self.mean) / self.std)
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        y = self.lateral[3](feats[3])
        for i in (2, 1, 0):
            y = self.lateral[i](feats[i]) + F.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
        return self.head(y)


def augment(image, xy, mask, rng):
    """Random zoom/rotate/shift/tilt plus colour changes. Points move with the image; those leaving it are ignored.
    No horizontal flip: it would swap which side each named landmark belongs to."""
    img = (image.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    h, w = img.shape[:2]
    for _ in range(10):
        m = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), rng.uniform(.7, 1.6)), [0, 0, 1]])
        m[0, 2] += rng.uniform(-.2, .2) * w
        m[1, 2] += rng.uniform(-.2, .2) * h
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        jitter = np.float32(corners + rng.uniform(-.05, .05, (4, 2)) * [w, h])
        m = cv2.getPerspectiveTransform(corners, jitter) @ m
        pts = xy.numpy() * [w, h]
        moved = cv2.perspectiveTransform(pts[None].astype(np.float64), m)[0] / [w, h]
        inside = torch.from_numpy(((moved >= 0) & (moved < 1)).all(1)) & mask
        if int(inside.sum()) >= min(4, int(mask.sum())):
            break
    else:
        m, moved, inside = np.eye(3), xy.numpy(), mask
    img = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-10, 10)) % 180
    hsv[..., 1] *= rng.uniform(.6, 1.4)
    hsv[..., 2] = hsv[..., 2] * rng.uniform(.6, 1.4) + rng.uniform(-20, 20)
    img = cv2.cvtColor(np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2RGB)
    if rng.random() < .3:
        img = cv2.GaussianBlur(img, (5, 5), rng.uniform(.5, 1.5))
    img = np.clip(img + rng.normal(0, rng.uniform(0, 6), img.shape), 0, 255)
    out = torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255
    return out, torch.from_numpy(np.where(inside.numpy()[:, None], moved, 0)).float(), inside


def read(path, size):
    im = cv2.cvtColor(cv2.resize(cv2.imread(str(path)), tuple(size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(im.transpose(2, 0, 1).copy()).float() / 255


def targets(sample, n):
    xy, mask = torch.zeros(n, 2), torch.zeros(n, dtype=torch.bool)
    for l in sample["labels"]:
        if l["supervised"]:
            xy[l["class_id"]] = torch.tensor([(l["pixel"]["x"] + .5) / sample["width"], (l["pixel"]["y"] + .5) / sample["height"]])
            mask[l["class_id"]] = True
    return xy, mask


def loss_fn(logits, xy, mask, sigma=1.0):
    _, _, h, w = logits.shape
    gx = torch.arange(w, device=logits.device)[None, None, None, :]
    gy = torch.arange(h, device=logits.device)[None, None, :, None]
    c = xy * xy.new_tensor([w, h]) - .5
    t = torch.exp(-((gx - c[..., 0, None, None]) ** 2 + (gy - c[..., 1, None, None]) ** 2) / (2 * sigma ** 2)).flatten(2)
    t = t / t.sum(-1, keepdim=True).clamp_min(1e-12)
    return (-(t * logits.flatten(2).log_softmax(-1)).sum(-1))[mask].mean()


def prior_of(samples, n):
    pts = [[] for _ in range(n)]
    for s in samples:
        for l in s["labels"]:
            if l["supervised"]:
                pts[l["class_id"]].append([(l["pixel"]["x"] + .5) / s["width"], (l["pixel"]["y"] + .5) / s["height"]])
    return [np.mean(v, axis=0) if v else None for v in pts]


def summ(e, total):
    return {"eligible_points": total, "localized": len(e), "median_px": float(np.median(e)) if e else None,
            "p95_px": float(np.percentile(e, 95)) if e else None,
            "within_12px": sum(x <= 12 for x in e) / total if total else None}


@torch.no_grad()
def evaluate(model, samples, size, prior, dev):
    model.eval()
    me, pe = [], []
    total = 0
    for s in samples:
        lg = model(read(s["image"], size)[None].to(dev))[0].cpu()
        hh, ww = lg.shape[-2:]
        idx = lg.flatten(-2).softmax(-1).argmax(-1)
        for l in s["labels"]:
            if not l["supervised"]:
                continue
            total += 1
            if prior[l["class_id"]] is None:
                continue
            c = l["class_id"]
            xy = np.array([((idx[c] % ww).item() + .5) * s["width"] / ww - .5, ((idx[c] // ww).item() + .5) * s["height"] / hh - .5])
            tr = np.array([l["pixel"]["x"], l["pixel"]["y"]])
            px = prior[c] * [s["width"], s["height"]] - .5
            k = 1920 / s["width"]
            me.append(float(np.linalg.norm(xy - tr)) * k)
            pe.append(float(np.linalg.norm(px - tr)) * k)
    return {"model_1920": summ(me, total), "prior_1920": summ(pe, total)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--size", type=int, nargs=2, default=[384, 216])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backbone", choices=["small", "resnet18"], default="small")
    ap.add_argument("--no-weights", action="store_true", help="resnet18 without ImageNet weights (offline smoke test only)")
    ap.add_argument("--augment", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    d = json.loads((a.data / "samples.json").read_text())
    classes, n = d["classes"], len(d["classes"])
    fix = lambda ss: [dict(s, image=str(a.data / s["image"])) for s in ss]
    train, val = fix(d["train"]), fix(d["validation"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    prior = prior_of(train, n)
    rng = np.random.default_rng(a.seed)
    sigma = 1.0
    if a.backbone == "small":
        model = Net(n).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
        sched = None
    else:
        model = PretrainedNet(n, None if a.no_weights else "DEFAULT").to(dev)
        sigma = 2.0
        new = [p for k, p in model.named_parameters() if k.startswith(("lateral", "head"))]
        old = [p for k, p in model.named_parameters() if not k.startswith(("lateral", "head"))]
        opt = torch.optim.AdamW([{"params": old, "lr": a.lr / 10}, {"params": new, "lr": a.lr}], weight_decay=.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    cache = [(read(s["image"], a.size), *targets(s, n)) for s in train]
    hist, best, best_ep = [], float("inf"), None
    print("device", dev, "train", len(train), "val", len(val), flush=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        order = list(range(len(cache))); random.shuffle(order)
        tot, cnt = 0., 0
        for i in range(0, len(order), a.batch):
            b = [cache[j] for j in order[i:i + a.batch]]
            if a.augment:
                b = [augment(*item, rng) for item in b]
            if not any(bool(item[2].any()) for item in b):
                continue
            im, xy, mk = (torch.stack(z).to(dev) for z in zip(*b))
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(im), xy, mk, sigma)
            loss.backward(); opt.step()
            m = int(mk.sum()); tot += float(loss.detach()) * m; cnt += m
        if sched:
            sched.step()
        ev = evaluate(model, val, a.size, prior, dev)
        if ep % 25 == 0 or ep == a.epochs:
            ev["training_frames"] = evaluate(model, train, a.size, prior, dev)["model_1920"]
        hist.append({"epoch": ep, "train_loss": tot / cnt, **ev})
        print(json.dumps(hist[-1]), flush=True)
        sc = ev["model_1920"]["median_px"]
        ck = {"state_dict": model.state_dict(), "classes": classes, "prior": [None if p is None else p.tolist() for p in prior],
              "size": a.size, "epoch": ep, "backbone": a.backbone}
        if sc is not None and sc < best:
            best, best_ep = sc, ep
            torch.save(ck, a.out / "best.pt")
        if ep == a.epochs:
            torch.save(ck, a.out / "last.pt")
    rep = {"args": {k: str(v) for k, v in vars(a).items()}, "device": str(dev), "best_epoch": best_ep, "history": hist,
           "last_epoch": {k: hist[-1][k] for k in ("model_1920", "training_frames")},
           "g1": {"model_median_px": best, "prior_median_px": hist[-1]["prior_1920"]["median_px"],
                  "note": "development validation only; not an unseen-match result"}}
    (a.out / "report.json").write_text(json.dumps(rep, indent=1))
    print("G1", rep["g1"])


main()
