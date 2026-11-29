#!/usr/bin/env python3
"""Clean-condition reference for the LOO monitors.

Runs N episodes with NO corruption (run_episode(None)), records the policy's
success rate, and scores the clean frames with every per-fold monitor in
--loo-dir so "no failures under corruption X" can be compared against the
clean baseline and against the monitor's clean false-alarm level.

    python vastai_runner/clean_eval.py --config configs/safety_predictor.yaml \
        --loo-dir results/loo_analysis_frozen --episodes 20 --frame-stride 10 \
        --out results/loo_analysis_frozen/clean_reference.json
"""
import argparse, json, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--loo-dir", required=True)
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--frame-stride", type=int, default=10)
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", required=True)
args = ap.parse_args()

from adversarial_dust.config import load_envelope_config
from adversarial_dust.run_envelope import create_policy, get_image_shape
from adversarial_dust.envelope_predictor import make_occlusion_model
from adversarial_dust.simpler_env_evaluator import SimplerEnvEvaluator
from adversarial_dust.safety_predictor import SafetyPredictorCNN

config = load_envelope_config(args.config)
image_shape = get_image_shape(config)
policy = create_policy(config)
# any model works here: params=None makes run_episode skip the corruption
evaluator = SimplerEnvEvaluator(config.env, policy,
                                make_occlusion_model("fingerprint", config, image_shape, 0.1))

monitors = {}
for d in sorted(Path(args.loo_dir).glob("loo_fold_*")):
    p = d / "model" / "best_model.pt"
    if p.exists():
        m = SafetyPredictorCNN(); m.load(str(p)); m.to(args.device)
        monitors[d.name.replace("loo_fold_", "")] = m
print(f"loaded {len(monitors)} fold monitors: {sorted(monitors)}", flush=True)

episodes = []
saved_frames, saved_ep, saved_step = [], [], []   # sampled frames, for scene-variation tests
for ep in range(args.episodes):
    t0 = time.time()
    success, clean_frames, dirty_frames = evaluator.run_episode(None, record=True)
    frames = (clean_frames or dirty_frames)[::args.frame_stride]
    saved_frames += frames; saved_ep += [ep] * len(frames)
    saved_step += list(range(0, len(frames) * args.frame_stride, args.frame_stride))
    rec = {"episode": ep, "actual_success": bool(success), "n_frames_scored": len(frames),
           "scores": {}}
    for name, m in monitors.items():
        if frames:
            p = m.predict_batch(frames)
            rec["scores"][name] = {"mean": float(np.mean(p)), "max": float(np.max(p))}
    episodes.append(rec)
    print(f"  clean ep {ep+1}/{args.episodes}: {'OK' if success else 'FAIL'} "
          f"{time.time()-t0:.1f}s " +
          " ".join(f"{k}={v['mean']:.2f}" for k, v in rec['scores'].items()), flush=True)

sr = float(np.mean([e["actual_success"] for e in episodes]))
summary = {name: {"mean_of_means": float(np.mean([e["scores"][name]["mean"] for e in episodes if name in e["scores"]])),
                  "mean_of_max": float(np.mean([e["scores"][name]["max"] for e in episodes if name in e["scores"]]))}
           for name in monitors}
out = {"n_episodes": args.episodes, "clean_success_rate": sr,
       "per_fold_monitor_on_clean": summary, "episodes": episodes}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(out, indent=2))
np.savez_compressed(str(Path(args.out).with_name("clean_reference_frames.npz")),
                    images=np.array(saved_frames, dtype=np.uint8), episode=np.array(saved_ep),
                    step=np.array(saved_step),
                    success=np.array([e["actual_success"] for e in episodes]))
print(f"clean success rate {sr:.2f}; wrote {args.out}", flush=True)
