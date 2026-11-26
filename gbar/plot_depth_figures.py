#!/usr/bin/env python3
"""Paper-ready figures for the ResNet-depth sweep of the causal control.

Reads results/causal_depth/<backbone>_n<N>.json (frozen + finetune) and
results/causal_depth_scratch/<backbone>_n<N>.json (scratch) and writes to
docs/figures/:

  depth_auroc_vs_data.png   held-out corruption AUROC vs. training images,
                            one panel per treatment, one line per backbone depth
  depth_forgetting.png      retained ImageNet AUC after fine-tuning vs.
                            training images, one line per backbone depth

Run from the repo root:  python gbar/plot_depth_figures.py
"""
import json, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

OUT = Path("docs/figures")
BACKBONES = ["resnet18", "resnet34", "resnet50", "resnet101"]
LABELS = {"resnet18": "ResNet-18", "resnet34": "ResNet-34",
          "resnet50": "ResNet-50", "resnet101": "ResNet-101"}
# ordinal depth -> one hue, light -> dark (monotone lightness), plus a marker
# per depth so identity never rests on colour alone.
COLORS = {b: cm.Blues(x) for b, x in zip(BACKBONES, [0.55, 0.7, 0.85, 1.0])}
MARKERS = {"resnet18": "o", "resnet34": "s", "resnet50": "^", "resnet101": "D"}
TREATMENTS = [("frozen", "Frozen backbone", Path("results/causal_depth")),
              ("finetune", "Fine-tuned end-to-end", Path("results/causal_depth")),
              ("scratch", "From scratch", Path("results/causal_depth_scratch"))]
NS = [30, 100, 300, 1000]


def load(src, bb, treat, key):
    """Return (mean, sd) per n for one backbone/treatment, skipping missing cells."""
    xs, ms, sds = [], [], []
    for n in NS:
        f = src / f"{bb}_n{n}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if treat not in d:
            continue
        vals = [s[key] for s in d[treat]["per_seed"]]
        xs.append(n); ms.append(st.mean(vals)); sds.append(st.pstdev(vals))
    return xs, ms, sds


plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# --- Figure 1: AUROC vs n, one panel per treatment -------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, (treat, title, src) in zip(axes, TREATMENTS):
    for bb in BACKBONES:
        xs, ms, sds = load(src, bb, treat, "mean_auroc")
        if not xs:
            continue
        ax.errorbar(xs, ms, yerr=sds, marker=MARKERS[bb], ms=5, capsize=3, lw=1.8,
                    color=COLORS[bb], label=LABELS[bb])
    ax.axhline(0.5, ls=":", c="gray", lw=1)
    ax.set(xscale="log", xlabel="Training images", title=title)
    ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
    ax.minorticks_off(); ax.grid(alpha=.3)
axes[0].set_ylabel("Held-out corruption AUROC")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "depth_auroc_vs_data.png", dpi=300)
fig.savefig(OUT / "depth_auroc_vs_data.pdf")
print("wrote", OUT / "depth_auroc_vs_data.png", "and .pdf")

# --- Figure 2: forgetting after fine-tuning, one line per depth ------------
fig, ax = plt.subplots(figsize=(5.2, 3.8))
baseline = None
for bb in BACKBONES:
    xs, ms, sds = load(Path("results/causal_depth"), bb, "finetune", "mean_imagenet_auc")
    if not xs:
        continue
    f = Path("results/causal_depth") / f"{bb}_n{xs[0]}.json"
    baseline = json.loads(f.read_text()).get("imagenet_baseline_auc", baseline)
    ax.errorbar(xs, ms, yerr=sds, marker=MARKERS[bb], ms=5, capsize=3, lw=1.8,
                color=COLORS[bb], label=LABELS[bb])
if baseline:
    ax.axhline(baseline, ls="--", c="gray", lw=1, label=f"Pretrained baseline ({baseline:.2f})")
ax.axhline(0.5, ls=":", c="gray", lw=1, label="Chance")
ax.set(xscale="log", xlabel="Training images", ylabel="Retained ImageNet AUC (fine-tuned)")
ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
ax.minorticks_off(); ax.grid(alpha=.3)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "depth_forgetting.png", dpi=300)
fig.savefig(OUT / "depth_forgetting.pdf")
print("wrote", OUT / "depth_forgetting.png", "and .pdf")

# --- Console table ----------------------------------------------------------
print("\nheld-out AUROC (mean over 3 seeds)")
print(f"{'backbone':10s} {'treat':9s} " + " ".join(f"n={n:<5d}" for n in NS))
for bb in BACKBONES:
    for treat, _, src in TREATMENTS:
        xs, ms, _ = load(src, bb, treat, "mean_auroc")
        row = {x: m for x, m in zip(xs, ms)}
        print(f"{bb:10s} {treat:9s} " + " ".join(f"{row[n]:.3f}  " if n in row else "  -    " for n in NS))
