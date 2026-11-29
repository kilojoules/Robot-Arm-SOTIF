#!/usr/bin/env python3
"""Fig. 6 (v14, distance scored against the whole reference set, no starting-position exclusion): monitor alone, distance score alone, and both with thresholds moved together.

Tie rule: both alarms are given the same alarm rate. For a rate q, the monitor's threshold is
the value its top q share of evaluation episodes exceed, and likewise for the distance score.
An episode is interrupted if either alarm fires. Equivalent to one score: the larger of the
episode's two percentile ranks (ranks taken within each seed's 450 evaluation episodes, no
outcome labels used). Monitor: frozen, one epoch, three seeds. Distances as in Fig. 6.
Writes paper/aiaa/figures/flag_operating_curves_v14.{png,pdf}. Also prints the counts at the
fixed thresholds (Table 2 of the paper) and the flag's per-family counts.
Run from the repo root:  python gbar/plot_flag_operating_curves_v14.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMS = ["rain", "fingerprint", "defocus_blur", "dust_camera", "motion_blur", "gaussian_noise", "glare", "jpeg", "low_light"]
D = json.loads(Path("results/flag_analyses/flag_distance_to_training.json").read_text())["folds"]
dist = {(f, e["budget"], e["episode"]): e["distance"] / D[f]["threshold"] for f in FAMS for e in D[f]["as_is"]["episodes"]}
y, p, d, seed = [], [], [], []
for f in FAMS:
    for s in (42, 123, 456):
        r = json.loads(Path(f"results/backbone_robot/frozen_evalbn__{f}__seed{s}__pw-full__val-episode.json").read_text())
        for e in r["checkpoints"]["epoch1"]["episodes"]:
            y.append(e["failed"]); p.append(e["score"]); d.append(dist[(f, round(e["budget"], 1), e["episode"])]); seed.append(s)
y, p, d, seed = map(np.array, (y, p, d, seed))
rp, rd = np.zeros(len(y)), np.zeros(len(y))
for s in (42, 123, 456):
    m = seed == s
    rp[m] = rankdata(p[m]) / m.sum(); rd[m] = rankdata(d[m]) / m.sum()
tied = np.maximum(rp, rd)


def auroc(sc, m=None):
    m = np.ones(len(y), bool) if m is None else m
    r = rankdata(sc[m]); yy = y[m]; n1, n0 = (yy == 1).sum(), (yy == 0).sum()
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc(sc):
    pts = [(0.0, 0.0)]
    for t in sorted(set(sc.tolist()), reverse=True):
        f = sc >= t
        pts.append((float((f & (y == 0)).sum() / (y == 0).sum()), float((f & (y == 1)).sum() / (y == 1).sum())))
    return pts


plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.2, 3.9), layout="constrained")
for lab, sc, col, ls in (("Monitor alone", p, "0.25", "-"), ("Distance score alone", d, "#e08a1e", "--"), ("Monitor with distance flag", tied, "#2a78d6", "-")):
    ax.step(*zip(*roc(sc)), where="post", color=col, ls=ls, lw=1.8, label=f"{lab} (AUROC {auroc(sc):.2f})")
    print(lab, "pooled", round(auroc(sc), 3), "by seed", [round(auroc(sc, seed == s), 3) for s in (42, 123, 456)])
ax.plot([0, 1], [0, 1], ls=":", c="gray", lw=1)
ax.set_xlabel("False positive rate\n(share of successful episodes interrupted)"); ax.set_ylabel("True positive rate\n(share of failed episodes caught)")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=9, loc="lower right")
Path("paper/aiaa/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("paper/aiaa/figures/flag_operating_curves_v14.png", dpi=200)
fig.savefig("paper/aiaa/figures/flag_operating_curves_v14.pdf")
for x in (0.05, 0.10, 0.15, 0.20, 0.25):
    best = lambda sc: max(b for a, b in roc(sc) if a <= x)
    print(f"at <= {x:.2f} interrupted: monitor {best(p):.2f}  distance {best(d):.2f}  tied {best(tied):.2f}")
# per-family AUROC of the distance score (seed-independent) and the fixed-threshold counts
fam = np.array([f for f in FAMS for s in (42, 123, 456) for _ in range(50)])
for f in FAMS:
    m = (fam == f) & (seed == 42)
    if y[m].sum():
        print(f, "distance AUROC", round(auroc(d, m), 2), "monitor", round(float(np.mean([auroc(p, (fam == f) & (seed == s)) for s in (42, 123, 456)])), 2))
flag = d > 1.0
mon = p >= 0.5
for name, fire in (("monitor", mon), ("flag", flag), ("both", mon | flag)):
    print(name, "caught by seed", [int((fire & (y == 1) & (seed == s)).sum()) for s in (42, 123, 456)], "false positives", [int((fire & (y == 0) & (seed == s)).sum()) for s in (42, 123, 456)],
          "fingerprint caught", [int((fire & (y == 1) & (seed == s) & (fam == "fingerprint")).sum()) for s in (42, 123, 456)])
m = seed == 42
print("flag on successes:", {f: int((flag & (y == 0) & m & (fam == f)).sum()) for f in FAMS})
