#!/usr/bin/env python3
"""Numbers and figure added in response to the internal review (28 Nov 2026).

Monitor: fully frozen, one pass (frozen_evalbn, epoch1), three seeds, 450 evaluation episodes.
  * distance flag with and without the same-starting-position exclusion
  * flag alone, monitor alone, both, at the fixed thresholds; monitor alone at a threshold
    chosen afterwards to match the combined system's interruptions (descriptive only)
  * first-frame alarm of the monitor (uses only the first frame of an episode)
  * number of distinct starting-position/draw combinations with a failure, per family
  * Table 1 AUROC under the validation-loss checkpoint, for comparison
  * Fig. 6 redrawn with the distance score divided by its fold's threshold (the 95th
    percentile of the training frames' distance scores), so that the fixed threshold
    (ratio = 1) is one point of the swept curve. v9: the marker at that point is not drawn.
    This is an earlier version of Fig. 6. The paper's Fig. 6 is drawn by
    gbar/plot_flag_operating_curves_v14.py.
Writes results/review_followups.json and paper/aiaa/figures/flag_operating_curves_v12.{pdf,png}.
Run from the repo root:  python gbar/review_followups.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMS = ["rain", "fingerprint", "defocus_blur", "dust_camera", "motion_blur", "gaussian_noise", "glare", "jpeg", "low_light"]
SEEDS = [42, 123, 456]
D = json.loads(Path("results/flag_analyses/flag_distance_to_training.json").read_text())["folds"]
thr = {f: D[f]["threshold"] for f in FAMS}
dist = {v: {(f, e["budget"], e["episode"]): e["distance"] for f in FAMS for e in D[f][v]["episodes"]} for v in ("primary", "as_is")}
rows = []
for f in FAMS:
    for s in SEEDS:
        r = json.loads(Path(f"results/backbone_robot/frozen_evalbn__{f}__seed{s}__pw-full__val-episode.json").read_text())
        for e in r["checkpoints"]["epoch1"]["episodes"]:
            k = (f, round(e["budget"], 1), e["episode"])
            rows.append(dict(family=f, seed=s, y=e["failed"], p=e["score"], p1=e["first_frame"], episode=e["episode"],
                             d=dist["primary"][k], d_asis=dist["as_is"][k], t=thr[f]))
A = {k: np.array([r[k] for r in rows]) for k in ("y", "p", "p1", "d", "d_asis", "t", "seed")}
y = A["y"]


def auroc(sc, m=None):
    m = np.ones(len(y), bool) if m is None else m
    yy, ss = y[m], sc[m]; r = rankdata(ss); n1, n0 = (yy == 1).sum(), (yy == 0).sum()
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def point(fire):
    out = []
    for s in SEEDS:
        m = A["seed"] == s
        out.append((int((fire & (y == 1) & m).sum()), int((fire & (y == 0) & m).sum())))
    return {"caught_by_seed": [a for a, _ in out], "interrupted_by_seed": [b for _, b in out],
            "caught_mean": float(np.mean([a for a, _ in out])), "interrupted_mean": float(np.mean([b for _, b in out])),
            "interrupted_share": float(np.mean([b for _, b in out]) / 396)}


res = {"method": __doc__, "failures": 54, "successes": 396}
mon = A["p"] >= 0.5
for name, dd in (("with_exclusion", A["d"]), ("without_exclusion", A["d_asis"])):
    fl = dd > A["t"]
    res[name] = {"flag_alone": point(fl), "monitor_or_flag": point(mon | fl), "distance_auroc": auroc(dd),
                 "flag_on_successes_by_family": {f: int(sum(r["y"] == 0 and (r["d"] if name == "with_exclusion" else r["d_asis"]) > r["t"] and r["seed"] == 42 for r in rows if r["family"] == f)) for f in FAMS},
                 "flag_on_failures_by_family": {f: int(sum(r["y"] == 1 and (r["d"] if name == "with_exclusion" else r["d_asis"]) > r["t"] and r["seed"] == 42 for r in rows if r["family"] == f)) for f in FAMS}}
res["monitor_alone_0.5"] = point(mon)
res["monitor_first_frame_0.5"] = point(A["p1"] >= 0.5)
res["monitor_first_frame_auroc_by_seed"] = [auroc(A["p1"], A["seed"] == s) for s in SEEDS]
# monitor alone at a threshold matched (afterwards, per seed) to the combined system's interruptions
matched = []
for i, s in enumerate(SEEDS):
    m = A["seed"] == s
    target = res["with_exclusion"]["monitor_or_flag"]["interrupted_by_seed"][i]
    ps = np.sort(A["p"][m & (y == 0)])[::-1]
    t = ps[target - 1]
    matched.append(int(((A["p"] >= t) & (y == 1) & m).sum()))
res["monitor_alone_matched_interruptions_caught_by_seed"] = matched
res["distinct_failing_combinations"] = {f: len({r["episode"] for r in rows if r["family"] == f and r["y"] == 1}) for f in FAMS}
V = json.loads(Path("results/fully_frozen_summary.json").read_text())["families"]
res["auroc_validation_rule"] = {f: (None if V[f]["auroc"] is None else [round(V[f]["auroc"]["mean"], 3), round(V[f]["auroc"]["sd"], 3)]) for f in FAMS}

# figure: distance relative to the fold's threshold
ratio = A["d"] / A["t"]
combined = np.where(A["p"] >= 0.5, 1e6 + A["p"], ratio)


def roc(score):
    pts = [(0.0, 0.0)]
    for t in sorted(set(score.tolist()), reverse=True):
        fire = score >= t
        pts.append((float((fire & (y == 0)).sum() / (y == 0).sum()), float((fire & (y == 1)).sum() / (y == 1).sum())))
    return pts


plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.2, 3.9), layout="constrained")
res["auroc_fig6"] = {}
for lab, sc, col, ls in (("Monitor alone", A["p"], "0.25", "-"), ("Distance score alone", ratio, "#e08a1e", "--")):
    a = auroc(sc); res["auroc_fig6"][lab] = a
    ax.step(*zip(*roc(sc)), where="post", color=col, ls=ls, lw=1.8, label=f"{lab} (AUROC {a:.2f})", zorder=2)
# combined system: monitor threshold held at 0.5, distance threshold varied. The curve starts at the
# monitor's own operating point at 0.5 and is not a full ROC curve, so it has no AUROC.
pts = []
for t in [np.inf] + sorted(set(ratio.tolist()), reverse=True):
    f = mon | (ratio >= t)
    pts.append((float((f & (y == 0)).sum() / (y == 0).sum()), float((f & (y == 1)).sum() / (y == 1).sum())))
# Area under the combined curve: the standard ROC convention joins the origin to the first operating
# point with a straight line; from there the stepped curve is followed to (1, 1).
xs = [p[0] for p in pts] + [1.0]; ys = [p[1] for p in pts] + [1.0]
area = 0.5 * xs[0] * ys[0] + sum((xs[i + 1] - xs[i]) * ys[i] for i in range(len(xs) - 1))
ax.plot([0, pts[0][0]], [0, pts[0][1]], color="#2a78d6", lw=1.2, ls=":", zorder=3)
ax.step(*zip(*pts), where="post", color="#2a78d6", lw=1.8, label=f"Monitor at 0.5 with distance flag (AUROC {area:.2f})", zorder=3)
res["combined_curve_start"] = pts[0]; res["auroc_fig6"]["Monitor at 0.5 with distance flag"] = area
fire = mon | (ratio > 1)
pt = (float((fire & (y == 0)).sum() / (y == 0).sum()), float((fire & (y == 1)).sum() / (y == 1).sum()))
ax.plot([0, 1], [0, 1], ls=":", c="gray", lw=1)
ax.set_xlabel("False positive rate\n(share of successful episodes interrupted)"); ax.set_ylabel("True positive rate\n(share of failed episodes caught)")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=9, loc="lower right")
o = Path("paper/aiaa/figures/flag_operating_curves_v12")
o.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(o.with_suffix(".pdf")); fig.savefig(o.with_suffix(".png"), dpi=200)
res["fig6_marker"] = pt
Path("results/review_followups.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "method"}, indent=1))
