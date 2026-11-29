#!/usr/bin/env python3
"""Seed sensitivity of the unknown-hazard flag's similarity score.

The paper's score (results/similarity_recheck/feature_similarity_task_clean_base.json)
comes from one run: one clean base frame, and 15 corrupted images per family
(5 budgets x 3 samples) drawn with a fixed random seed. This script repeats the
same computation over many seeds and reports, per family, the mean and spread of
the score and how often each family has the lowest score.

It follows the paper's own code path (adversarial_dust.feature_similarity):
the same corruption models, the same five budgets, three samples per budget,
frozen ResNet-18 features, the delta centroid of each family against the clean
base frame, and the score s = max_j cosine(delta, delta^(j)) over the other
families.

Run from the repo root:
  PYTHONPATH="$PWD:$PWD/camera_occlusion" python gbar/score_seed_sensitivity.py \
      --base paper/aiaa/figures/task_clean.png --seeds 20 --out results/flag_analyses
"""
# Note (29 Nov 2026). The similarity score studied here is from an earlier draft. The paper
# uses the distance score instead. This file is kept because gbar/corruption_strength.py and
# gbar/flag_operating_curves.py import make_corruption from it.
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import models, transforms

from adversarial_dust.config import EnvelopeExperimentConfig, FingerprintConfig, GlareConfig
from adversarial_dust.digital_corruption import (
    GaussianNoiseModel, JPEGCompressionModel, MotionBlurModel,
    DefocusBlurModel, LowLightModel)
from adversarial_dust.dust_camera_model import DustCameraModel
from adversarial_dust.fingerprint_model import FingerprintSmudgeModel
from adversarial_dust.glare_model import AdversarialGlareModel
from adversarial_dust.feature_similarity import ALL_TYPES


def make_corruption(name, budget, shape):
    """One occlusion model per family, built the way the paper's scripts build them."""
    if name == "gaussian_noise":
        return GaussianNoiseModel(budget_level=budget, image_shape=shape)
    if name == "jpeg":
        return JPEGCompressionModel(budget_level=budget, image_shape=shape)
    if name == "motion_blur":
        return MotionBlurModel(budget_level=budget, image_shape=shape)
    if name == "defocus_blur":
        return DefocusBlurModel(budget_level=budget, image_shape=shape)
    if name == "low_light":
        return LowLightModel(budget_level=budget, image_shape=shape)
    if name == "dust_camera":
        return DustCameraModel(budget_level=budget, image_shape=shape)
    if name == "fingerprint":
        return FingerprintSmudgeModel(FingerprintConfig(), shape, budget)
    if name == "glare":
        return AdversarialGlareModel(GlareConfig(), shape, budget)
    if name == "rain":
        from adversarial_dust.rain_model import RainOcclusionModel  # needs camera_occlusion
        return RainOcclusionModel(budget_level=budget, image_shape=shape)
    raise ValueError(name)


def cosine_max(delta, refs, name):
    """s = max over the other families of the cosine between delta and their deltas."""
    best = -1.0
    d_norm = float(np.linalg.norm(delta))
    for other, ref in refs.items():
        if other == name:
            continue
        c = float(np.dot(delta, ref) / (d_norm * float(np.linalg.norm(ref)) + 1e-12))
        best = max(best, c)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="paper/aiaa/figures/task_clean.png")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=3, help="corrupted images per budget")
    ap.add_argument("--out", type=Path, default=Path("results/flag_analyses"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    base = cv2.cvtColor(cv2.imread(args.base), cv2.COLOR_BGR2RGB)
    budgets = [0.1, 0.3, 0.5, 0.7, 0.9]
    families = list(ALL_TYPES)

    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    resnet.fc = torch.nn.Identity()
    resnet.eval()
    tf = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    @torch.no_grad()
    def feats(imgs):
        out = []
        for im in imgs:
            out.append(resnet(tf(im).unsqueeze(0)).numpy().flatten())
        return np.array(out, dtype=np.float64)

    clean = feats([base] * 5).mean(axis=0)

    per_seed = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        deltas, norms = {}, {}
        for fam in families:
            imgs = []
            for b in budgets:
                model = make_corruption(fam, b, base.shape)
                for _ in range(args.n_samples):
                    imgs.append(model.apply(base.copy(), model.get_random_params(rng), timestep=0))
            centroid = feats(imgs).mean(axis=0)
            deltas[fam] = centroid - clean
            norms[fam] = float(np.linalg.norm(deltas[fam]))
        scores = {fam: cosine_max(deltas[fam], deltas, fam) for fam in families}
        per_seed.append({"seed": seed, "score": scores, "delta_norm": norms})
        order = sorted(families, key=scores.get)
        print(f"seed {seed:2d}: lowest {order[0]} ({scores[order[0]]:.3f}), "
              f"then {order[1]} ({scores[order[1]]:.3f})", flush=True)

    summary = {}
    for fam in families:
        s = np.array([p["score"][fam] for p in per_seed])
        summary[fam] = {
            "mean": float(s.mean()), "sd": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
            "min": float(s.min()), "max": float(s.max()),
            "times_lowest": int(sum(sorted(families, key=p["score"].get)[0] == fam
                                   for p in per_seed)),
            "times_second_lowest": int(sum(sorted(families, key=p["score"].get)[1] == fam
                                          for p in per_seed)),
            "delta_norm_mean": float(np.mean([p["delta_norm"][fam] for p in per_seed])),
        }

    # How often is the paper's own reading of the middle of the ranking true?
    pairs = {}
    for a, b in (("rain", "jpeg"), ("dust_camera", "jpeg"), ("low_light", "gaussian_noise"),
                 ("rain", "dust_camera"), ("motion_blur", "defocus_blur")):
        pairs[f"{a}<{b}"] = int(sum(p["score"][a] < p["score"][b] for p in per_seed))

    res = {"base": str(args.base), "n_samples": args.n_samples, "budgets": budgets,
           "n_seeds": args.seeds, "per_family": summary, "order_counts": pairs,
           "per_seed": per_seed}
    out = args.out / "score_seed_sensitivity.json"
    out.write_text(json.dumps(res, indent=2))

    print("\nfamily            mean    sd     min    max   lowest  2nd-lowest")
    for fam, v in sorted(summary.items(), key=lambda kv: kv[1]["mean"]):
        print(f"{fam:16s} {v['mean']:.3f} {v['sd']:.3f} {v['min']:.3f} {v['max']:.3f}"
              f"   {v['times_lowest']:3d}      {v['times_second_lowest']:3d}")
    print("\nhow often a scores below b, out of", args.seeds)
    for k, v in pairs.items():
        print(f"  {k:32s} {v}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
