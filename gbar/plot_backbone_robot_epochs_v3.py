#!/usr/bin/env python3
"""Fig. 4 of the paper: frozen, fine-tuned and from-scratch monitors on the robot frames.

Three panels: frozen, fine-tuned, from scratch. x = checkpoint (untrained, then after
1, 5, 10, 25 and 50 passes through the training data, equally spaced). y = held-out episode
AUROC. One line per held-out family for rain, fingerprint and defocus blur (the three
families with at least 5 failures in the capture pass); marker = mean over seeds 42, 123 and
456, error bar = standard deviation over the three seeds (population SD, ddof = 0).
Dotted line: chance (0.5). A short horizontal tick per family at the right of each panel:
the budget-only baseline (episodes ranked by damage budget alone).
v3: no budget-only ticks and no footnote inside the figure (the caption carries it).
v2: the frozen panel shows only the frozen monitor with BatchNorm statistics held fixed
(treatment frozen_evalbn). The fine-tuned and from-scratch monitors train their BatchNorm
layers by definition, so they have no held-fixed version.

Input: results/backbone_robot/*.json. Writes paper/aiaa/figures/backbone_robot_epochs_v3.pdf and .png.
Run from the repo root:  python gbar/plot_backbone_robot_epochs_v3.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("results/backbone_robot")
OUT = Path("paper/aiaa/figures/backbone_robot_epochs_v3")
SEEDS = [42, 123, 456]
FAMS = ["rain", "fingerprint", "defocus_blur"]
NAME = {"rain": "rain", "fingerprint": "fingerprint", "defocus_blur": "defocus blur"}
CKS = [("untrained", "untrained"), ("epoch1", "1"), ("epoch5", "5"), ("epoch10", "10"),
       ("epoch25", "25"), ("epoch50", "50")]
PANELS = [("frozen_evalbn", "Frozen"), ("finetune", "Fine-tuned"), ("scratch", "From scratch")]
# categorical slots 1-3 of the validated reference palette, fixed order; markers add a second cue
COLORS = {"rain": "#257de0", "fingerprint": "#f47230", "defocus_blur": "#00b894"}
MARKERS = {"rain": "o", "fingerprint": "s", "defocus_blur": "^"}


def curve(treat, fam):
    vals = []
    for s in SEEDS:
        d = json.loads((RES / f"{treat}__{fam}__seed{s}__pw-full__val-episode.json").read_text())
        vals.append([d["checkpoints"][ck]["metrics"]["auroc_episode"] for ck, _ in CKS])
    v = np.array(vals, float)
    return v.mean(axis=0), v.std(axis=0), d


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    x = np.array([-0.5, 1, 2, 3, 4, 5], float)   # untrained set apart from the trained checkpoints
    xb = 6.0                                    # where the budget-only ticks sit
    fails, budget = {}, {}
    for fam in FAMS:
        _, _, d = curve("frozen", fam)
        m = d["checkpoints"]["untrained"]["metrics"]
        fails[fam], budget[fam] = m["failures"], m["auroc_budget_only"]

    for ax, (treat, title) in zip(axes, PANELS):
        ax.axhline(0.5, color="#888888", lw=0.8, ls=":", zorder=1)
        for k, fam in enumerate(FAMS):
            off = (k - 1) * 0.07                # small horizontal offset so error bars do not sit on top of each other
            mu, sd, _ = curve(treat, fam)
            ax.errorbar(x + off, mu, yerr=sd, color=COLORS[fam], marker=MARKERS[fam], ms=3.5, lw=1.4,
                        elinewidth=0.8, capsize=1.8, zorder=3,
                        label=f"{NAME[fam]} ({fails[fam]} failures)")
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks(list(x))
        ax.set_xticklabels(["un-\ntrained"] + [c for _, c in CKS[1:]], fontsize=6.8)
        ax.set_xlim(-0.9, 5.4)
        ax.set_ylim(0.0, 1.03)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("held-out episode AUROC")
    fig.supxlabel("passes through the training data", fontsize=8, y=0.02)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=6.8, frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    print(f"wrote {OUT}.pdf and .png")


if __name__ == "__main__":
    main()
