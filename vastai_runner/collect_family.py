#!/usr/bin/env python3
"""Collect-only worker for the LOO data stage.

Writes <out>/loo_data/<family>.npz and .json exactly as run_safety_predictor.py
--loo does, so several workers can fill loo_data/ in parallel against one policy
server while the main --loo process skips any family whose .npz already exists.

    python vastai_runner/collect_family.py --config configs/safety_predictor.yaml \
        --out results/loo_analysis_frozen --families low_light dust_camera
"""
import argparse, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--families", nargs="+", required=True)
ap.add_argument("--budget-levels", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
ap.add_argument("--episodes-per-condition", type=int, default=10)
ap.add_argument("--frame-stride", type=int, default=10)
args = ap.parse_args()

from adversarial_dust.config import load_envelope_config
from adversarial_dust.run_envelope import create_policy, get_image_shape
from adversarial_dust.collect_training_data import collect_episodes

config = load_envelope_config(args.config)
image_shape = get_image_shape(config)
policy = create_policy(config)
data_dir = Path(args.out) / "loo_data"
data_dir.mkdir(parents=True, exist_ok=True)

for fam in args.families:
    final = data_dir / f"{fam}.npz"
    if final.exists():
        print(f"{fam}: exists, skipping", flush=True)
        continue
    print(f"\n=== collecting {fam} ===", flush=True)
    images, labels, metadata = collect_episodes(
        config=config, policy=policy, image_shape=image_shape,
        occlusion_types=[fam], budget_levels=args.budget_levels,
        episodes_per_condition=args.episodes_per_condition,
        frame_stride=args.frame_stride, adversarial_results_dirs={},
        adversarial_episodes=0)
    # write to a temp name first so the main process never sees a partial file
    tmp = data_dir / f"{fam}.partial.npz"
    np.savez_compressed(str(tmp), images=images, labels=labels)
    (data_dir / f"{fam}.json").write_text(json.dumps({
        "occlusion_type": fam, "n_samples": len(labels),
        "n_failures": int(labels.sum()), "samples": metadata}, indent=2))
    tmp.rename(final)
    print(f"{fam}: {len(labels)} samples, {int(labels.sum())} failures -> {final}", flush=True)
print("COLLECT_WORKER_DONE", flush=True)
