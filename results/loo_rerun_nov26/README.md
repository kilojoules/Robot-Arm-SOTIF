# LOO rerun, 27–28 Nov 2026

Rerun of the leave-one-family-out robot study, made to keep per-episode data
for every fold. All numbers in the paper come from this rerun.

Vast.ai RTX 4090 (driver 535.129.03), nvidia/vulkan:1.3-470 image,
InternVLA-M1 policy (InternRobotics/InternVLA-M1-Pretrain-RT-1-Bridge,
steps_50000), SimplerEnv google_robot_pick_coke_can. Scripts:
`vastai_runner/{slim_setup.sh, run_loo_rerun.sh, collect_family.py, run_folds.sh, run_capture.sh, run_finish.sh, clean_eval.py}`.
Settings: 9 families (fingerprint glare rain gaussian_noise jpeg motion_blur
defocus_blur dust_camera low_light), budgets 0.1/0.3/0.5/0.7/0.9,
10 random-parameter episodes per budget for collection and for evaluation,
frame stride 10 (10 scored frames per 100-step episode). The pipeline's own
monitors: 50 epochs, frozen ImageNet ResNet-18 + 64-unit head.

## What is in the git repository

Only the small text files: this README, `provenance.txt`,
`loo_data/<family>.json`, `fold_results.json` for both evaluation runs,
`training_log.json` and `clean_reference.json`. The camera images (`*.npz`)
and the pipeline's trained monitors (`*.pt`), about 4.9 GB in total, are too
large for GitHub and are not included. The descriptions below cover the full
local folder.

## Two evaluation runs, and which one the paper uses

The 450 evaluation episodes were run twice, with the same starting positions
and the same occlusion parameter draws.

- First run: `loo_analysis_frozen/loo_fold_<family>/fold_results.json`
  (called the "main pass" in the logs and scripts). Its evaluation images
  were not stored.
- Second run: `loo_analysis_frozen_evalcap/` (the "capture pass"). Every
  scored image was stored.

**The paper's evaluation episodes are the second run.** It is the one with
stored images, so it is the only one that monitors trained afterwards
(`gbar/backbone_robot.py`) can be evaluated on. The policy and the simulator
are not exactly repeatable, and rain and dust place their drops and specks at
random on every frame, so the two runs differ in 17 of 450 outcomes:

| Family | Failures, first run | Failures, second run (paper) | Same outcome (of 50) |
|---|:---:|:---:|:---:|
| Rain | 23 | 26 | 47 |
| Fingerprint | 13 | 16 | 47 |
| Defocus blur | 7 | 5 | 48 |
| Dust | 2 | 3 | 49 |
| Motion blur | 6 | 2 | 46 |
| Gaussian noise | 0 | 2 | 48 |
| Glare | 1 | 0 | 49 |
| JPEG compression | 0 | 0 | 50 |
| Low light | 1 | 0 | 49 |
| All | 53 | 54 | 433 of 450 |

The monitor predictions inside both `fold_results.json` files come from the
pipeline's own monitors (50 epochs, lowest validation loss, normalization
statistics updating during training). They are not the paper's monitors. The
paper's monitors are trained afterwards on the stored images by
`gbar/backbone_robot.py`, and their per-episode scores are in
`results/backbone_robot/`.

## loo_analysis_frozen/  (training data and the first evaluation run)
- `provenance.txt` — nvidia-smi, pip freeze, project git hash. The run used
  that commit plus the `--save-eval-frames` and `--loo-folds` options of
  `adversarial_dust/run_safety_predictor.py`, which were committed afterwards.
- `loo_data/<family>.npz` — `images (600, 512, 640, 3) uint8` policy-input RGB
  at native render size, `labels (600,) float32` (1 = episode failed). Rows:
  5 budgets × 10 episodes × 10 frames (steps 0,10,…,90), then 10 clean
  episodes × 10 frames. `<family>.json` has aligned `samples` metadata
  (occlusion_type, budget, episode, success, param_source). The occlusion
  parameter vector of each episode is reproducible:
  `np.random.default_rng(42 + condition_idx)` then
  `model.get_random_params(rng)` per episode (collect_training_data.py). The
  images are not: rain and dust redraw drop and speck positions on every frame
  from an unseeded generator.
- `loo_fold_<family>/fold_results.json` — training families, per-budget
  `actual_success_rate`, `mean_predicted_p_failure`, and every evaluation
  episode of the first run (`predicted_p_failure_mean/max`, `actual_failure`,
  `n_frames_scored`); Spearman rho with bootstrap CI; episode AUROC.
- `loo_fold_<family>/model/best_model.pt` (45 MB) — the pipeline's trained
  monitor; `training_log.json` — 50 epochs of train/val loss, acc, P/R/F1.
- `loo_summary.json` — aggregate (the last fold worker to finish writes a
  partial one; recompute from fold_results.json). Not in git.
- `clean_reference.json` — 20 clean episodes, success rate, and each fold
  monitor's mean/max P(fail) on clean frames; `clean_reference_frames.npz`
  (images, episode, step, success).

## loo_analysis_frozen_evalcap/  (second evaluation run = the paper's evaluation episodes)
- `loo_fold_<family>/eval_frames_<family>.npz` — every scored evaluation
  frame: `images (500, 512, 640, 3)`, `budget`, `episode`, `step`,
  `params` (the occlusion parameter vector used for that episode),
  `p_fail` (the pipeline monitor's per-frame prediction), `actual_failure`.
  Evaluation parameters are drawn from `np.random.default_rng(123)`, reset at
  every budget, so the ten parameter vectors are the same at every budget and
  the same as in the first run. They differ from the training draws. The
  episodes themselves are fresh rollouts.
- `loo_fold_<family>/fold_results.json` — the second run's per-episode
  outcomes (the outcomes the paper uses) and the pipeline monitor's
  predictions.

## logs (not in git)
`run_loo_rerun.log` (setup + fingerprint collection), `worker_[A-D].log`
(parallel collection), `fold_[1-5].log` (training + evaluation),
`capture_[1-5].log`, `run_finish.log`, `server.log` (policy server).
