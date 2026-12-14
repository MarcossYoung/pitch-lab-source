"""Score ways of deciding a player's team against the owner's reviewed labels, on identical observations.

Truth: non-contact observations with a reviewed team0/team1 verdict (teams-v10 / seg3 teams-v3).
Methods (settings fixed before scoring, not tuned on the scores):
  colour_current        the shipped per-clip kit-colour clustering (teams-v9 / seg3 teams-v2)
  <model>_cluster       ImageNet model embeddings, k-means k=2 on per-track means of that clip (no labels)
  <model>_trained       logistic regression on embeddings, trained on the OTHER clip's reviewed labels
  colourhist_trained    same, on a torso Lab chroma histogram (separates "has labels" from "has a model")
Each new method is reported per crop (raw) and with a +-4 observation majority vote inside the track (voted).
Cluster-to-team naming for *_cluster uses the better of the two namings (naming is free).
Usage: compare_team_methods.py <out.json>   (run from the repo root with PYTHONPATH=src)
"""
import json
import sys
import time
from collections import Counter

import cv2
import numpy as np
import torch
import torchvision

from videoanalyst.team_colour import MIN_OBSERVATIONS, VOTE_WINDOW, kmeans, pixel_features, torso_pixels

CLIPS = {"clip_544_574": ("teams-v9", "teams-v10"), "clip_1456_1486": ("teams-v2", "teams-v3")}
MODELS = {"mobilenet_v3_small": (torchvision.models.mobilenet_v3_small, torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
          "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.IMAGENET1K_V1)}


def load(clip):
    old, new = CLIPS[clip]
    before = json.load(open(f"output/{clip}/04_teams/{old}.json"))["tracks"]
    after = json.load(open(f"output/{clip}/04_teams/{new}.json"))["tracks"]
    paths = [f["path"] for f in json.load(open(f"output/{clip}/frames/manifest.json"))["frames"]]
    use, truth, current = [], {}, {}
    for a, b in zip(before, after):
        assert (a["frame_index"], a["track_id"]) == (b["frame_index"], b["track_id"])
        if a["role_hint"] == "contact_group":
            continue
        scored = b.get("review_verdict") in ("team0", "team1") and b.get("team") in (0, 1)
        on_pitch_player = a["role_hint"] == "pitch_participant"     # what the pipeline itself would hand to a team step
        if not (scored or on_pitch_player):
            continue
        i = len(use)
        use.append({**a, "fit": on_pitch_player})
        if scored:
            truth[i] = b["team"]
            current[i] = a["team"] if on_pitch_player else None
    return use, truth, current, paths


def crops_of(use, paths):
    out, hists = [None] * len(use), np.zeros((len(use), 64))
    by_frame = {}
    for i, r in enumerate(use):
        by_frame.setdefault(r["frame_index"], []).append(i)
    for fi, ids in sorted(by_frame.items()):
        img = cv2.imread(paths[fi])
        for i in ids:
            x1, y1, x2, y2 = (int(round(v)) for v in use[i]["bbox_xyxy"])
            p = img[max(0, y1):y2, max(0, x1):x2]
            s = max(p.shape[:2])
            square = np.full((s, s, 3), 114, np.uint8)
            top, left = (s - p.shape[0]) // 2, (s - p.shape[1]) // 2
            square[top:top + p.shape[0], left:left + p.shape[1]] = p
            out[i] = cv2.cvtColor(cv2.resize(square, (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
            px = torso_pixels(img, use[i]["bbox_xyxy"])
            if px is not None:
                lab = px.astype(float)
                h = np.histogram2d(lab[:, 1], lab[:, 2], bins=8, range=[[96, 160], [96, 160]])[0].ravel()
                hists[i] = np.sqrt(h / max(1, h.sum()))
    return out, hists


def embed(name, crops):
    ctor, weights = MODELS[name]
    model = ctor(weights=weights).eval()
    if name.startswith("resnet"):
        model.fc = torch.nn.Identity()
    else:
        model.classifier = torch.nn.Identity()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out, t0 = [], time.time()
    with torch.no_grad():
        for k in range(0, len(crops), 64):
            x = torch.from_numpy(np.stack(crops[k:k + 64])).permute(0, 3, 1, 2).float() / 255
            out.append(model((x - mean) / std))
    e = torch.nn.functional.normalize(torch.cat(out), dim=1).numpy()
    return e, (time.time() - t0) / len(crops) * 1000


def cluster(e, use, truth):
    by_track = {}
    for i, r in enumerate(use):
        if r["fit"]:
            by_track.setdefault(r["track_id"], []).append(i)
    points = np.array([e[ids].mean(0) for ids in by_track.values() if len(ids) >= MIN_OBSERVATIONS])
    centres, _ = kmeans(points, 2)
    pred = np.argmin(((e[:, None] - centres[None]) ** 2).sum(2), axis=1)
    if sum(pred[i] == t for i, t in truth.items()) < len(truth) / 2:
        pred = 1 - pred
    return pred


def fit_logistic(x, y):
    torch.manual_seed(0)
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    lin = torch.nn.Linear(x.shape[1], 1)
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    weight = torch.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(x)[:, 0], y, weight=weight) + 1e-3 * (lin.weight ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)

    def predict(z):
        with torch.no_grad():
            return (lin(torch.tensor(z, dtype=torch.float32))[:, 0] > 0).int().numpy()
    return predict


def vote(pred, use):
    by_track = {}
    for i, r in enumerate(use):
        by_track.setdefault(r["track_id"], []).append(i)
    out = np.array(pred)
    for ids in by_track.values():
        ids.sort(key=lambda i: use[i]["frame_index"])
        for k, i in enumerate(ids):
            top = Counter(int(pred[ids[j]]) for j in range(max(0, k - VOTE_WINDOW), min(len(ids), k + VOTE_WINDOW + 1))).most_common(2)
            out[i] = pred[i] if len(top) > 1 and top[0][1] == top[1][1] else top[0][0]
    return out


def score(pred, truth):
    n = len(truth)
    none = sum(pred[i] is None for i in truth)
    right = int(sum(pred[i] is not None and pred[i] == t for i, t in truth.items()))
    return {"n": n, "right": round(right / n, 4), "wrong": round((n - right - none) / n, 4), "unassigned": round(none / n, 4)}


def main():
    data = {c: load(c) for c in CLIPS}
    feats, speed = {c: {} for c in CLIPS}, {}
    for c, (use, truth, current, paths) in data.items():
        crops, hist = crops_of(use, paths)
        feats[c]["colourhist"] = hist
        for name in MODELS:
            feats[c][name], speed[name] = embed(name, crops)
    results, preds = {}, {}
    for c, (use, truth, current, _) in data.items():
        other = next(k for k in CLIPS if k != c)
        res = {"colour_current": score(current, truth)}
        preds[c] = {"colour_current": current}
        runs = {f"{m}_cluster": cluster(feats[c][m], use, truth) for m in MODELS}
        for m in ("colourhist", *MODELS):
            other_truth = data[other][1]
            idx = sorted(other_truth)
            runs[f"{m}_trained"] = fit_logistic(feats[other][m][idx], [other_truth[i] for i in idx])(feats[c][m])
        for k, p in runs.items():
            for suffix, q in (("raw", p), ("voted", vote(p, use))):
                res[f"{k}/{suffix}"] = score(q, truth)
                preds[c][f"{k}/{suffix}"] = {i: int(q[i]) for i in truth}
        results[c] = res
    out = {"results": results, "ms_per_crop_cpu": {k: round(v, 1) for k, v in speed.items()},
           "predictions": {c: [{"frame_index": data[c][0][i]["frame_index"], "track_id": data[c][0][i]["track_id"],
                                "segment_id": data[c][0][i]["segment_id"], "truth": t,
                                **{m: preds[c][m][i] for m in preds[c]}} for i, t in data[c][1].items()] for c in CLIPS}}
    with open(sys.argv[1], "w") as fh:
        json.dump(out, fh)
    print(f"{'method':34s}" + "".join(f"{c:>34s}" for c in CLIPS))
    for m in results["clip_544_574"]:
        print(f"{m:34s}" + "".join(f"   right {results[c][m]['right']:>6.1%} wrong {results[c][m]['wrong']:>6.1%}   " for c in CLIPS))
    print({c: results[c]["colour_current"]["n"] for c in CLIPS}, out["ms_per_crop_cpu"])


if __name__ == "__main__":
    main()
