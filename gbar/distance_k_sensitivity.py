#!/usr/bin/env python3
"""Sensitivity of the distance score to k (number of nearest reference images).

Same setting as the paper's flag results: leave-one-family-out, reference = the 4,800 training
images of the other eight families, raw (un-normalised) frozen ResNet-18 features, Euclidean
distance, episode score = mean over its ten images, no starting-position exclusion for test
episodes. Threshold = 95th percentile of the reference images' own scores, each scored against
reference images from other starting positions. Also reports the same with L2-normalised features.
Uses the cached features in results/known_hazard_features.npz. Writes results/distance_k_sensitivity.json.
"""
import json
import numpy as np
import torch
from scipy.stats import rankdata

FAMS = ["rain", "fingerprint", "defocus_blur", "dust_camera", "motion_blur", "gaussian_noise", "glare", "jpeg", "low_light"]
z = np.load("results/known_hazard_features.npz")


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    n1, n0 = y.sum(), len(y) - y.sum()
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def knn(Q, R, k, qn=None, rn=None):
    D = torch.cdist(torch.from_numpy(Q), torch.from_numpy(R))
    if qn is not None:
        D[torch.from_numpy(qn[:, None] == rn[None, :])] = float("inf")
    return torch.topk(D, k, dim=1, largest=False).values.mean(dim=1).numpy()


out = {}
for norm in (False, True):
    def X(key):
        a = z[key].astype(np.float32)
        return a / np.linalg.norm(a, axis=1, keepdims=True) if norm else a
    for k in (1, 3, 5, 10, 20, 50):
        s_all, y_all, flag_all = [], [], []
        for F in FAMS:
            R = np.concatenate([X(f"tr_X_{f}") for f in FAMS if f != F])
            Rn = np.concatenate([z[f"tr_num_{f}"] for f in FAMS if f != F])
            tau = np.quantile(knn(R, R, k, Rn, Rn), 0.95)
            d = knn(X(f"ev_X_{F}"), R, k)
            num, bud, y = z[f"ev_num_{F}"], z[f"ev_bud_{F}"], z[f"ev_y_{F}"]
            for b in sorted(set(bud.tolist())):
                for e in sorted(set(num.tolist())):
                    m = (bud == b) & (num == e)
                    if m.any():
                        s_all.append(d[m].mean()); y_all.append(int(y[m][0])); flag_all.append(d[m].mean() > tau)
        s_all, y_all, flag_all = np.array(s_all), np.array(y_all), np.array(flag_all)
        r = {"auroc": auc(s_all, y_all), "caught": int((flag_all & (y_all == 1)).sum()), "false_positives": int((flag_all & (y_all == 0)).sum()),
             "episodes": len(y_all), "failures": int(y_all.sum())}
        out[f"{'l2norm' if norm else 'raw'}_k{k}"] = r
        print("l2norm" if norm else "raw   ", f"k={k:2d}", f"AUROC {r['auroc']:.3f}  caught {r['caught']}/{r['failures']}  false positives {r['false_positives']}/{r['episodes'] - r['failures']}")
json.dump(out, open("results/distance_k_sensitivity.json", "w"), indent=1)
