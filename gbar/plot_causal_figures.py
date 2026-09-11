#!/usr/bin/env python3
"""Paper-ready figures for the frozen / fine-tuned / from-scratch control.

Reads results/causal_proxy/causal_sweep_n*.json (per-seed results) and writes
two standalone figures to docs/figures/:

  causal_auroc_vs_data.png   held-out corruption AUROC vs. number of training
                             images, one line per backbone treatment (headline)
  causal_forgetting.png      retained ImageNet AUC (original fc re-attached)
                             vs. number of training images (why fine-tuning
                             wins with more data: it overwrites the features)

Run from the repo root:  python gbar/plot_causal_figures.py
"""
import json, re, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path("results/causal_proxy")
OUT = Path("docs/figures")
TREATMENTS = [("frozen", "Frozen backbone", "C0"),
              ("finetune", "Fine-tuned end-to-end", "C1"),
              ("scratch", "From scratch", "C2")]

files = sorted(SRC.glob("causal_sweep_n*.json"),
               key=lambda p: int(re.search(r"n(\d+)\.", p.name).group(1)))
ns, D, baseline = [], {t: {} for t, _, _ in TREATMENTS}, None
for f in files:
    ns.append(int(re.search(r"n(\d+)\.", f.name).group(1)))
    d = json.loads(f.read_text())
    baseline = d.get("imagenet_baseline_auc", baseline)
    for t in D:
        seeds = d[t]["per_seed"]
        for key, field in (("auc", "mean_auroc"), ("img", "mean_imagenet_auc")):
            vals = [s[field] for s in seeds]
            D[t].setdefault(key, []).append(st.mean(vals))
            D[t].setdefault(key + "_sd", []).append(st.pstdev(vals))

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

def panel(key, ylabel, fname, extra=None):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for t, label, c in TREATMENTS:
        ax.errorbar(ns, D[t][key], yerr=D[t][key + "_sd"], marker="o", ms=5,
                    capsize=3, lw=1.8, label=label, color=c)
    if extra:
        extra(ax)
    ax.set(xscale="log", xlabel="Training images", ylabel=ylabel)
    ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off(); ax.grid(alpha=.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=300)
    fig.savefig(OUT / fname.replace(".png", ".pdf"))
    print("wrote", OUT / fname, "and .pdf")

panel("auc", "Held-out corruption AUROC", "causal_auroc_vs_data.png")

def forgetting_lines(ax):
    if baseline:
        ax.axhline(baseline, ls="--", c="gray", lw=1, label=f"Pretrained baseline ({baseline:.3f})")
    ax.axhline(0.5, ls=":", c="gray", lw=1, label="Chance")
panel("img", "Retained ImageNet AUC", "causal_forgetting.png", forgetting_lines)
