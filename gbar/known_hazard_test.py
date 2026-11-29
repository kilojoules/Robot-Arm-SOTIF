#!/usr/bin/env python3
"""Known-hazard test: monitor and distance score on a family that IS in the training data.

Question: on a hazard family the monitor was trained on, does the trained monitor beat the
label-free distance score? This is Table 3 of the paper. The other results in the paper
test only families that were held out.

Design, fixed before any result was seen
  Features   frozen ImageNet ResNet-18 in eval mode, 512 numbers per frame (224x224, ImageNet
             mean and std). The same features feed the monitor head and the distance score.
  Monitor    the paper's head (512 -> 64, ReLU, dropout 0.3 -> 1), BCE with failures weighted
             by n_success_frames / n_failure_frames of the training set, Adam, lr 1e-3, batch
             32, ONE pass. Three seeds (42, 123, 456). Trained here on the stored features;
             unlike the paper's runs no 20% validation split is removed.
  Distance   mean Euclidean distance from a frame to its 5 nearest reference frames, averaged
             over the episode's ten frames. Reference = the frames the monitor was trained on.
  Test data  the saved evaluation episodes (loo_analysis_frozen_evalcap), 50 per family.
  Scene holdout  Training and evaluation episodes share ten starting positions and ten
             occlusion draws, indexed by episode number 0..9. To keep a test episode's twin
             out of the training data, episode numbers are split into five pairs
             (0-1, 2-3, 4-5, 6-7, 8-9). For each pair, models are trained on the training
             episodes with the other eight numbers and tested on the evaluation episodes with
             the two held-out numbers. Every evaluation episode is tested exactly once.
  Conditions, both with the same scene holdout
    known    trained on all nine families' training files; the tested family is in training.
    unknown  trained on the other eight families' training files (leave-one-family-out).
  Reported   AUROC of the monitor score and of the distance score: pooled over all episodes,
             and per family, for each condition; mean and SD over the three seeds for the
             monitor. Also alarms at the 0.5 threshold.

Writes results/known_hazard_test.json (features cached in results/known_hazard_features.npz).
Run from the repo root:  python gbar/known_hazard_test.py
"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

FAMS = ["rain", "fingerprint", "defocus_blur", "dust_camera", "motion_blur", "gaussian_noise", "glare", "jpeg", "low_light"]
MAIN = Path("results/loo_rerun_nov26/loo_analysis_frozen")
CAP = Path("results/loo_rerun_nov26/loo_analysis_frozen_evalcap")
CACHE = Path("results/known_hazard_features.npz")
OUT = Path("results/known_hazard_test.json")
SEEDS = [42, 123, 456]
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
K = 5


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def features():
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    from torchvision import models, transforms
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(dev)
    tf = transforms.Compose([transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    @torch.no_grad()
    def feats(imgs):
        out = []
        for i in range(0, len(imgs), 32):
            out.append(net(torch.stack([tf(np.ascontiguousarray(im)) for im in imgs[i:i + 32]]).to(dev)).cpu().numpy().astype(np.float32))
        return np.concatenate(out)

    d = {}
    for fi, f in enumerate(FAMS):
        meta = json.loads((MAIN / "loo_data" / f"{f}.json").read_text())["samples"]
        with zipfile.ZipFile(MAIN / "loo_data" / f"{f}.npz") as zc:
            with zc.open("images.npy") as src:
                raw = np.load(io.BytesIO(src.read()), allow_pickle=False)
        lab = ["success (label = not success)"]
        d[f"tr_X_{f}"] = feats(raw)
        d[f"tr_y_{f}"] = np.array([int(not m["success"]) for m in meta])
        d[f"tr_num_{f}"] = np.array([int(m["episode"]) for m in meta])
        d[f"tr_bud_{f}"] = np.array([float(m["budget"]) for m in meta])
        d[f"tr_clean_{f}"] = np.array([m["occlusion_type"] != f for m in meta])
        del raw
        with np.load(CAP / f"loo_fold_{f}" / f"eval_frames_{f}.npz") as z:
            d[f"ev_X_{f}"] = feats(z["images"])
            d[f"ev_y_{f}"] = z["actual_failure"].astype(int)
            d[f"ev_num_{f}"] = z["episode"].astype(int)
            d[f"ev_bud_{f}"] = np.round(z["budget"].astype(float), 1)
        print("features:", f, "label key", lab[0], flush=True)
    np.savez(CACHE, **d)
    return d


def train_head(X, y, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    head = torch.nn.Sequential(torch.nn.Linear(512, 64), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    pw = torch.tensor(float((y == 0).sum() / max(1, (y == 1).sum())))
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    head.train()
    perm = torch.randperm(len(Xt), generator=g)
    for i in range(0, len(Xt), 32):
        b = perm[i:i + 32]
        opt.zero_grad(); loss(head(Xt[b]).squeeze(1), yt[b]).backward(); opt.step()
    head.eval()
    return head


@torch.no_grad()
def predict(head, X):
    return torch.sigmoid(head(torch.from_numpy(X)).squeeze(1)).numpy()


def knn(Q, R):
    D = torch.cdist(torch.from_numpy(Q), torch.from_numpy(R))
    return torch.topk(D, K, dim=1, largest=False).values.mean(dim=1).numpy()


def main():
    d = features()
    rows = []   # one per (condition, family, seed, episode)
    for pair in PAIRS:
        tr = {f: ~np.isin(d[f"tr_num_{f}"], pair) for f in FAMS}
        ev = {f: np.isin(d[f"ev_num_{f}"], pair) for f in FAMS}
        for cond in ("known", "unknown"):
            for F in FAMS if cond == "unknown" else [None]:
                src = [f for f in FAMS if f != F]
                X = np.concatenate([d[f"tr_X_{f}"][tr[f]] for f in src]); y = np.concatenate([d[f"tr_y_{f}"][tr[f]] for f in src])
                heads = {s: train_head(X, y, s) for s in SEEDS}
                for T in (FAMS if cond == "known" else [F]):
                    Q = d[f"ev_X_{T}"][ev[T]]; num = d[f"ev_num_{T}"][ev[T]]; bud = d[f"ev_bud_{T}"][ev[T]]; yy = d[f"ev_y_{T}"][ev[T]]
                    dist = knn(Q, X)
                    preds = {s: predict(heads[s], Q) for s in SEEDS}
                    for b in sorted(set(bud.tolist())):
                        for e in pair:
                            m = (bud == b) & (num == e)
                            if not m.any():
                                continue
                            for s in SEEDS:
                                rows.append({"cond": cond, "family": T, "seed": s, "budget": float(b), "episode": int(e),
                                             "failed": int(yy[m][0]), "p": float(preds[s][m].mean()), "distance": float(dist[m].mean())})
        print("scene pair", pair, "done", flush=True)

    res = {"method": __doc__, "conditions": {}}
    for cond in ("known", "unknown"):
        R = [r for r in rows if r["cond"] == cond]
        c = {"pooled": {}, "families": {}}
        per = {"monitor": [], "caught": [], "false_alarms": []}
        for s in SEEDS:
            S = [r for r in R if r["seed"] == s]
            y = np.array([r["failed"] for r in S]); p = np.array([r["p"] for r in S])
            per["monitor"].append(auc(p, y)); per["caught"].append(int(((p >= 0.5) & (y == 1)).sum())); per["false_alarms"].append(int(((p >= 0.5) & (y == 0)).sum()))
        S = [r for r in R if r["seed"] == SEEDS[0]]
        c["pooled"] = {"episodes": len(S), "failures": int(sum(r["failed"] for r in S)),
                       "monitor_auroc_by_seed": per["monitor"], "monitor_auroc_mean": float(np.mean(per["monitor"])),
                       "distance_auroc": auc([r["distance"] for r in S], [r["failed"] for r in S]),
                       "caught_at_0.5_by_seed": per["caught"], "false_alarms_at_0.5_by_seed": per["false_alarms"]}
        for f in FAMS:
            Sf = [r for r in S if r["family"] == f]
            ms = [auc([r["p"] for r in R if r["seed"] == s and r["family"] == f], [r["failed"] for r in R if r["seed"] == s and r["family"] == f]) for s in SEEDS]
            c["families"][f] = {"failures": int(sum(r["failed"] for r in Sf)),
                                "monitor_auroc_mean": None if ms[0] is None else float(np.mean(ms)),
                                "monitor_auroc_sd": None if ms[0] is None else float(np.std(ms)),
                                "distance_auroc": auc([r["distance"] for r in Sf], [r["failed"] for r in Sf]),
                                "mean_distance": float(np.mean([r["distance"] for r in Sf]))}
        res["conditions"][cond] = c
    res["episodes"] = rows
    OUT.write_text(json.dumps(res, indent=1))
    for cond in ("known", "unknown"):
        c = res["conditions"][cond]; p = c["pooled"]
        print(f"\n== {cond}: {p['failures']} failures of {p['episodes']}; pooled AUROC monitor {p['monitor_auroc_mean']:.3f} {np.round(p['monitor_auroc_by_seed'], 3).tolist()}"
              f"  distance {p['distance_auroc']:.3f}; caught@0.5 {p['caught_at_0.5_by_seed']} false alarms {p['false_alarms_at_0.5_by_seed']}")
        for f in FAMS:
            x = c["families"][f]
            if x["failures"]:
                print(f"   {f:15s} fail {x['failures']:2d}  monitor {x['monitor_auroc_mean']:.2f}±{x['monitor_auroc_sd']:.2f}  distance {x['distance_auroc']:.2f}  mean d {x['mean_distance']:.1f}")
            else:
                print(f"   {f:15s} fail  0  mean d {x['mean_distance']:.1f}")


if __name__ == "__main__":
    main()
