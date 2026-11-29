#!/usr/bin/env python3
"""All leave-one-out numbers and figures for the FULLY FROZEN monitor.

Monitor: treatment frozen_evalbn of gbar/backbone_robot.py (ImageNet ResNet-18 kept in eval
mode, so neither its weights nor its normalization running averages change; only the
32,897-parameter head trains). Checkpoint: with the argument epoch1, the monitor after one
epoch, which is the paper's monitor (Table 1 first AUROC column, Fig. 5, text of Sec. IV.B).
With no argument, the epoch with the lowest validation loss (early stopping; Table 1 second
AUROC column; called paper_rule_best_val in the result files, a name from an earlier draft).
Three seeds (42, 123, 456). Evaluation: the 450 saved evaluation episodes
(loo_analysis_frozen_evalcap; nine held-out families, five budgets, ten episodes each).

Episode score = mean P(fail) over the episode's ten frames. Per-seed quantities are computed
for each seed and reported as mean and population standard deviation over the three seeds.
Figures pool the three seeds (each episode appears once per seed).

Distance flag: episode distance scores and per-fold thresholds are taken unchanged from
results/flag_analyses/flag_operating_curves.json and flag_distance_to_training.json (they do
not depend on the monitor). The 20 clean episodes are not in the operating curves because
the fully frozen monitors were not saved and so could not score them; the flag's own result
on them is reported.

Writes results/fully_frozen_summary.json,
paper/aiaa/figures/loo_calibration_fullyfrozen_v1.{pdf,png} and
paper/aiaa/figures/flag_operating_curves_v3.{pdf,png}.
Run from the repo root:  python gbar/fully_frozen_results.py [checkpoint]
(checkpoint: paper_rule_best_val, the default, or epoch1 = after one pass; outputs get the suffix _epoch1)
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("results/backbone_robot")
FAMS = ["rain", "fingerprint", "defocus_blur", "dust_camera", "motion_blur", "gaussian_noise",
        "glare", "jpeg", "low_light"]
SEEDS = [42, 123, 456]
BUDGETS = [0.1, 0.3, 0.5, 0.7, 0.9]
import sys
CK = sys.argv[1] if len(sys.argv) > 1 else "paper_rule_best_val"   # or "epoch1"
TAG = "" if CK == "paper_rule_best_val" else "_" + CK
FIGS = Path("paper/aiaa/figures")
FIGS.mkdir(parents=True, exist_ok=True)


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ms(v):
    v = [x for x in v if x is not None]
    return None if not v else {"mean": float(np.mean(v)), "sd": float(np.std(v)), "values": [float(x) for x in v]}


flag = json.loads(Path("results/flag_analyses/flag_operating_curves.json").read_text())
thr = {k: v["threshold"] for k, v in json.loads(Path("results/flag_analyses/flag_distance_to_training.json").read_text())["folds"].items()}
dist = {(e["fold"], e["budget"], e["episode"]): e["distance"] for e in flag["episodes"] if e["group"] != "clean"}
clean_flagged = sum(e["distance"] > thr[e["fold"]] for e in flag["episodes"] if e["group"] == "clean")

rows = []   # one per (family, seed, episode)
best_epochs = []
for f in FAMS:
    for s in SEEDS:
        d = json.loads((RES / f"frozen_evalbn__{f}__seed{s}__pw-full__val-episode.json").read_text())
        best_epochs.append(d["training"]["best_epoch_paper_rule"])
        for e in d["checkpoints"][CK]["episodes"]:
            b = round(float(e["budget"]), 1)
            rows.append({"family": f, "seed": s, "budget": b, "episode": int(e["episode"]), "failed": int(e["failed"]),
                         "p": float(e["score"]), "p_first": float(e["first_frame"]),
                         "distance": dist[(f, b, int(e["episode"]))],
                         "flag": bool(dist[(f, b, int(e["episode"]))] > thr[f])})


def sel(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


out = {"method": __doc__, "checkpoint": CK,
       "best_epoch_counts_0_based": {str(k): best_epochs.count(k) for k in sorted(set(best_epochs))},
       "families": {}, "flag_fires_on_clean_episode_rows": [int(clean_flagged), 180]}
for f in FAMS:
    per = {k: [] for k in ("auroc", "auroc_budget_only", "auroc_first_frame", "spearman", "caught", "false_alarms",
                           "caught_with_flag", "interrupted_with_flag")}
    wb = {str(b): [] for b in BUDGETS}
    byb = {str(b): {"mean_pred": [], "fail_rate": None} for b in BUDGETS}
    for s in SEEDS:
        R = sel(family=f, seed=s)
        y = np.array([r["failed"] for r in R]); p = np.array([r["p"] for r in R]); b = np.array([r["budget"] for r in R])
        fl = np.array([r["flag"] for r in R])
        per["auroc"].append(auc(p, y)); per["auroc_budget_only"].append(auc(b, y))
        per["auroc_first_frame"].append(auc([r["p_first"] for r in R], y))
        mp = [p[b == x].mean() for x in BUDGETS]; fr = [y[b == x].mean() for x in BUDGETS]
        per["spearman"].append(None if np.std(fr) == 0 else float(spearmanr(mp, fr)[0]))
        per["caught"].append(int(((p >= 0.5) & (y == 1)).sum())); per["false_alarms"].append(int(((p >= 0.5) & (y == 0)).sum()))
        per["caught_with_flag"].append(int((((p >= 0.5) | fl) & (y == 1)).sum()))
        per["interrupted_with_flag"].append(int((((p >= 0.5) | fl) & (y == 0)).sum()))
        for x in BUDGETS:
            wb[str(x)].append(auc(p[b == x], y[b == x]))
            byb[str(x)]["mean_pred"].append(float(p[b == x].mean())); byb[str(x)]["fail_rate"] = float(y[b == x].mean())
    R = sel(family=f, seed=SEEDS[0])
    y = np.array([r["failed"] for r in R])
    out["families"][f] = {"failures": int(y.sum()), "successes": int((y == 0).sum()),
                          **{k: ms(v) for k, v in per.items()},
                          "within_budget_auroc": {k: ms(v) for k, v in wb.items()},
                          "by_budget": {k: {"mean_pred": float(np.mean(v["mean_pred"])), "fail_rate": v["fail_rate"]} for k, v in byb.items()},
                          "flag_fires_on_failures": int(sum(r["flag"] and r["failed"] for r in R)),
                          "flag_fires_on_successes": int(sum(r["flag"] and not r["failed"] for r in R)),
                          "failures_per_episode_number": {str(i): int(sum(r["failed"] for r in R if r["episode"] == i)) for i in range(10)}}

withfail = [f for f in FAMS if out["families"][f]["failures"] > 0]
pool = {k: [] for k in ("mean_pred", "caught", "false_alarms", "caught_with_flag", "interrupted_with_flag", "pooled_auroc",
                        "mean_auroc", "mean_auroc_budget_only", "missed_fingerprint")}
for s in SEEDS:
    R = sel(seed=s)
    y = np.array([r["failed"] for r in R]); p = np.array([r["p"] for r in R]); fl = np.array([r["flag"] for r in R])
    pool["mean_pred"].append(float(p.mean())); pool["pooled_auroc"].append(auc(p, y))
    pool["caught"].append(int(((p >= 0.5) & (y == 1)).sum())); pool["false_alarms"].append(int(((p >= 0.5) & (y == 0)).sum()))
    pool["caught_with_flag"].append(int((((p >= 0.5) | fl) & (y == 1)).sum()))
    pool["interrupted_with_flag"].append(int((((p >= 0.5) | fl) & (y == 0)).sum()))
    pool["missed_fingerprint"].append(int(sum(r["failed"] and r["p"] < 0.5 and r["family"] == "fingerprint" for r in R)))
    pool["mean_auroc"].append(float(np.mean([out["families"][f]["auroc"]["values"][SEEDS.index(s)] for f in withfail])))
    pool["mean_auroc_budget_only"].append(float(np.mean([out["families"][f]["auroc_budget_only"]["values"][SEEDS.index(s)] for f in withfail])))
R = sel(seed=SEEDS[0])
out["pooled"] = {"episodes": len(R), "failures": int(sum(r["failed"] for r in R)), "successes": int(sum(not r["failed"] for r in R)),
                 "fail_rate": float(np.mean([r["failed"] for r in R])), "families_with_failures": withfail,
                 "flag_alone_caught": int(sum(r["flag"] and r["failed"] for r in R)),
                 "flag_alone_interrupted": int(sum(r["flag"] and not r["failed"] for r in R)),
                 **{k: ms(v) for k, v in pool.items()}}

# ---- operating curves, three seeds pooled
y = np.array([r["failed"] for r in rows]); p = np.array([r["p"] for r in rows]); dd = np.array([r["distance"] for r in rows])


def curve(score, base):
    pts = []
    for t in [np.inf] + sorted(set(score.tolist()), reverse=True):
        fire = base | (score >= t)
        pts.append((float((fire & (y == 0)).sum() / (y == 0).sum()), float((fire & (y == 1)).sum() / (y == 1).sum())))
    return pts


c_mon = curve(p, np.zeros(len(rows), bool)); c_fl = curve(dd, p >= 0.5)
xs = [a for a, _ in c_mon] + [1.0]; ys = [b for _, b in c_mon] + [1.0]
out["operating_curves"] = {"monitor_alone": c_mon, "monitor_with_distance_flag": c_fl,
                           "area_monitor_alone": float(np.trapz(ys, xs)),
                           "first_all_failures_caught_at": next((a for a, b in c_fl if b >= 1 - 1e-9), None)}
Path(f"results/fully_frozen_summary{TAG}.json").write_text(json.dumps(out, indent=1))

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(4.6, 3.9), layout="constrained")
ax.step(*zip(*c_mon), where="post", color="0.25", lw=1.8, label="Monitor alone")
ax.step(*zip(*c_fl), where="post", color="#2a78d6", lw=1.8, label="Monitor with distance flag")
ax.plot([0, 1], [0, 1], ls=":", c="gray", lw=1)
ax.set_xlabel("Share of successful episodes interrupted"); ax.set_ylabel("Share of failed episodes caught")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.savefig(FIGS / f"flag_operating_curves_v3{TAG}.pdf"); fig.savefig(FIGS / f"flag_operating_curves_v3{TAG}.png", dpi=200)

# ---- predicted versus observed failure rate, ten equal-width bins, three seeds pooled
fig, ax = plt.subplots(figsize=(4.2, 3.9), layout="constrained")
bins = np.minimum((p * 10).astype(int), 9)
cal = []
for k in range(10):
    m = bins == k
    if m.sum():
        cal.append({"bin": k, "n": int(m.sum()), "mean_pred": float(p[m].mean()), "fail_rate": float(y[m].mean())})
ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1.4, label="perfect calibration")
ax.scatter([c["mean_pred"] for c in cal], [c["fail_rate"] for c in cal], s=[30 + 2.2 * c["n"] for c in cal],
           color="#2a78d6", alpha=0.7, edgecolor="#1b3a5c", linewidth=1.0, label="bin (area $\\propto$ count)", zorder=3)
ax.set_xlabel("Predicted P(failure)"); ax.set_ylabel("Observed failure rate")
ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.grid(alpha=.3)
lg = ax.legend(frameon=False, fontsize=8.5, loc="upper left")
lg.legend_handles[1].set_sizes([40])
fig.savefig(FIGS / f"loo_calibration_fullyfrozen_v1{TAG}.pdf"); fig.savefig(FIGS / f"loo_calibration_fullyfrozen_v1{TAG}.png", dpi=200)
out["calibration_bins"] = cal
Path(f"results/fully_frozen_summary{TAG}.json").write_text(json.dumps(out, indent=1))

f3 = lambda m: "--" if m is None else f"{m['mean']:.2f}±{m['sd']:.2f}"
print("best epoch counts (0-based):", out["best_epoch_counts_0_based"])
for f in FAMS:
    x = out["families"][f]
    print(f"{f:15s} fail {x['failures']:2d} AUROC {f3(x['auroc'])} budget {f3(x['auroc_budget_only'])} first-frame {f3(x['auroc_first_frame'])} "
          f"rho {f3(x['spearman'])} caught {x['caught']['values']} FA {x['false_alarms']['values']} flagF {x['flag_fires_on_failures']} flagS {x['flag_fires_on_successes']}")
    print("      within-budget", {k: (None if v is None else round(v['mean'], 2)) for k, v in x["within_budget_auroc"].items()},
          "by budget", {k: (round(v['mean_pred'], 2), v['fail_rate']) for k, v in x["by_budget"].items()})
print(json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items()}) for k, v in out["pooled"].items()}, indent=1))
print("area", out["operating_curves"]["area_monitor_alone"], "all caught at", out["operating_curves"]["first_all_failures_caught_at"],
      "clean flagged", out["flag_fires_on_clean_episode_rows"])
print("fingerprint failures per episode number", out["families"]["fingerprint"]["failures_per_episode_number"])
print(cal)
