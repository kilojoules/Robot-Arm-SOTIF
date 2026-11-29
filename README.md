# Robot-Arm-SOTIF

Code and results for the paper **"Cross-Corruption Safety Monitoring for Vision-Based Robot Manipulation"** by Julian Quick and Yi Guo (in preparation).

**Can a small safety monitor predict, from the camera image alone, when an occluded camera will make a robot policy fail, including for kinds of occlusion it was never trained on? And can the system tell when it faces conditions the monitor has never seen?**

<p align="center">
  <img src="docs/figures/corruption_grid.png" alt="The nine occlusion families at high severity" width="900">
</p>

## The study in brief

- **Task.** The InternVLA-M1 vision-language-action policy ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)) picks up a coke can in simulation ([SimplerEnv](https://github.com/simpler-env/SimplerEnv) `google_robot_pick_coke_can`, SAPIEN). The can starts from one of ten positions. An episode runs for 100 steps and succeeds if the can is grasped and lifted at least 1 cm. Without occlusion the policy succeeded in all 110 episodes we ran.
- **Occlusions.** Nine families: rain, fingerprint, defocus blur, dust, motion blur, Gaussian noise, glare, JPEG compression and low light. Each has a budget between 0 and 1 that scales or bounds its severity.
- **Episodes.** For each family, 60 training episodes (ten at each of the budgets 0.1, 0.3, 0.5, 0.7 and 0.9, plus ten without occlusion) and 50 evaluation episodes (ten at each budget). That gives 540 training and 450 evaluation episodes. Every tenth camera image is kept, ten per episode.
- **Safety monitor, for known hazards.** A frozen ImageNet-pretrained ResNet-18 followed by a 32,897-parameter head that predicts failure from one camera image. It is trained leave-one-family-out: each family is tested by a monitor trained on the other eight. Three training seeds, one training epoch.
- **Unknown-hazard flag.** It uses no failure labels. The distance score of an image is its mean distance, in the backbone's feature space, to the 5 nearest of the monitor's 4,800 training images. The flag fires when the mean score of an episode's ten images is above the 95th percentile of the training images' own scores.

<p align="center">
  <img src="docs/figures/architecture.png" alt="Monitor architecture: frozen ResNet-18 and a small trainable head" width="700">
</p>

The two-level structure follows [ISO 21448 (SOTIF)](https://www.iso.org/standard/77490.html): the monitor covers known hazardous scenarios, and the flag marks conditions that are unknown to the monitor.

## Results

All numbers below are the paper's. They are held-out results unless stated otherwise: each family is scored by a monitor that never saw it.

### The monitor on occlusion families it was not trained on (Table 1)

| Held-out family | Failed episodes (of 50) | AUROC, one epoch | AUROC, early stopping |
|---|:---:|:---:|:---:|
| Rain | 26 | 0.99 ± 0.00 | 0.98 ± 0.01 |
| Fingerprint | 16 | 0.91 ± 0.01 | 0.85 ± 0.06 |
| Defocus blur | 5 | 0.99 ± 0.00 | 0.99 ± 0.01 |
| Dust | 3 | 0.95 ± 0.01 | 0.95 ± 0.01 |
| Motion blur | 2 | 0.94 ± 0.00 | 0.91 ± 0.03 |
| Gaussian noise | 2 | 0.70 ± 0.03 | 0.70 ± 0.03 |
| Glare, JPEG compression, low light | 0 | – | – |

Mean ± standard deviation over the three training seeds (the standard deviation divides by 3, not 2). The choice of one epoch was made using the held-out episodes, so that column is somewhat optimistic. The early-stopping column keeps the epoch with the lowest validation loss and does not use them. Dust, motion blur and Gaussian noise rest on two or three failed episodes each.

The monitor ranks episodes much better than its alarm at a fixed threshold works. With a threshold of 0.5, the three seeds catch 43, 35 and 28 of the 54 failed episodes, and 7, 0 and 7 of the 16 fingerprint failures. On average the monitor predicts failure somewhat more often than it occurs: the mean predicted failure probability is 0.18 against an observed failure rate of 0.12 (Fig. 5).

<p align="center">
  <img src="docs/figures/paper_fig5_calibration.png" alt="Predicted failure probability against observed failure rate" width="380">
</p>

### Frozen, fine-tuned and from-scratch backbones (Fig. 4)

<p align="center">
  <img src="docs/figures/paper_fig4_backbone_comparison.png" alt="Held-out AUROC of frozen, fine-tuned and from-scratch monitors against training epochs" width="900">
</p>

Held-out AUROC for the three families with at least five failures. Markers are the mean over three seeds and error bars the standard deviation. Pretraining matters: the from-scratch monitor is unreliable on held-out rain. Fine-tuning brings no consistent benefit over the frozen backbone.

### Adding the unknown-hazard flag (Table 2, Fig. 6)

Both thresholds fixed in advance: 0.5 for the monitor, and the 95th percentile of the training images' own distance scores for the flag.

| System | Failures caught (of 54) | Fingerprint failures caught (of 16) | False positives (of 396) |
|---|:---:|:---:|:---:|
| Monitor alone | 35 | 5 | 19 |
| Distance flag alone | 49 | 16 | 78 |
| Monitor with distance flag | 52 | 16 | 88 |

Means over the three seeds. The flag catches every fingerprint failure, and it does not depend on the training seed. It is not a failure prediction: it also fires on 17 of the 24 successful rain episodes, 23 of the 34 successful fingerprint episodes, 20 of the 47 successful dust episodes and 14 of the 50 low-light episodes, none of which failed.

<p align="center">
  <img src="docs/figures/paper_fig6_operating_curves.png" alt="Share of failures caught against share of successful episodes interrupted" width="620">
</p>

### Known and unknown families (Table 3)

Here the test episodes' starting positions are also held out of training, so the values differ a little from Table 1. The monitors for this table are retrained on stored backbone features for one epoch, without a validation split.

| Family | Failed episodes | Known: monitor | Known: distance | Unknown: monitor | Unknown: distance |
|---|:---:|:---:|:---:|:---:|:---:|
| Rain | 26 | 0.99 | 0.63 | 0.92 | 1.00 |
| Fingerprint | 16 | 0.92 | 0.56 | 0.89 | 0.77 |
| Defocus blur | 5 | 0.99 | 0.69 | 0.98 | 0.99 |
| Dust | 3 | 0.99 | 0.87 | 0.96 | 0.93 |
| Motion blur | 2 | 0.95 | 0.80 | 0.92 | 0.96 |
| Gaussian noise | 2 | 0.85 | 0.66 | 0.74 | 0.74 |
| All episodes | 54 | 0.98 | 0.85 | 0.95 | 0.93 |

AUROC. "Known" means the tested family is in the training data. When it is, the monitor is far better than the distance score. When it is held out, the two are close, even though the distance score uses no failure labels.

## Reproducing the tables and figures

No GPU and no simulator are needed. The scripts read the per-episode results stored in `results/`. They need Python with numpy, scipy and matplotlib (the pixi environment of this repository has them). The last two also need PyTorch.

```bash
# from the repository root
python gbar/fully_frozen_results.py epoch1      # Table 1 (one epoch), Fig. 5, numbers quoted in the text
python gbar/fully_frozen_results.py             # Table 1 (early stopping)
python gbar/plot_backbone_robot_epochs_v3.py    # Fig. 4
python gbar/plot_flag_operating_curves_v14.py   # Fig. 6 and Table 2
python gbar/known_hazard_test.py                # Table 3, about half a minute on a laptop
python gbar/distance_k_sensitivity.py           # the distance score for k = 1 to 50
```

Figures are written to `paper/aiaa/figures/`. Each script prints its numbers and starts with a description of what it computes.

| Stored result | Content | Written by |
|---|---|---|
| `results/backbone_robot/` | One file per trained monitor (162 files): treatment, held-out family and seed. Each holds the training history and the score of every evaluation episode at seven checkpoints (untrained, after 1, 5, 10, 25 and 50 epochs, and lowest validation loss). | `gbar/backbone_robot.py` |
| `results/flag_analyses/flag_distance_to_training.json` | Distance score of every evaluation episode and the threshold of every fold. | `gbar/flag_distance_to_training.py` |
| `results/known_hazard_features.npz` | ResNet-18 features of all 5,400 training and 4,500 evaluation images (20 MB). | `gbar/known_hazard_test.py` |
| `results/known_hazard_test.json` | Table 3, with every episode's scores. | `gbar/known_hazard_test.py` |
| `results/fully_frozen_summary_epoch1.json`, `results/fully_frozen_summary.json` | Table 1 and the per-family and per-budget numbers. | `gbar/fully_frozen_results.py` |
| `results/review_followups.json`, `results/distance_k_sensitivity.json` | Checks quoted in the text: first-image alarms, the two ways of scoring the distance, the choice of k. | `gbar/review_followups.py`, `gbar/distance_k_sensitivity.py` |
| `results/flag_analyses/corruption_strength.json` | Mean pixel change of each family at each budget. | `gbar/corruption_strength.py` |
| `results/flag_analyses/flag_operating_curves.json` | An earlier analysis. `fully_frozen_results.py` reads distance scores from it. | `gbar/flag_operating_curves.py` |
| `results/loo_rerun_nov26/` | Outcome of every simulated episode, with its own [README](results/loo_rerun_nov26/README.md). | `vastai_runner/` |

The camera images (about 4.9 GB) and the trained weights are too large for this repository and are not included. Three scripts need the images and so cannot be rerun from the repository alone: `gbar/backbone_robot.py` (trains the monitors), `gbar/flag_distance_to_training.py` and `gbar/flag_operating_curves.py` (compute the features and distance scores). `gbar/corruption_strength.py` needs the stored images without occlusion.

## Things to know before using the results

**The evaluation episodes were run twice, and the paper uses the second run.** Both runs use the same starting positions and the same occlusion parameter draws. Only the second run stored its camera images, so it is the only one that monitors trained afterwards can be evaluated on. The policy and the simulator are not exactly repeatable, and 433 of the 450 outcomes are the same in both runs:

| Family | Failures, first run | Failures, second run (paper) |
|---|:---:|:---:|
| Rain | 23 | 26 |
| Fingerprint | 13 | 16 |
| Defocus blur | 7 | 5 |
| Dust | 2 | 3 |
| Motion blur | 6 | 2 |
| Gaussian noise | 0 | 2 |
| Glare | 1 | 0 |
| JPEG compression | 0 | 0 |
| Low light | 1 | 0 |
| All | 53 | 54 |

So which families cause no failure at all depends on the run. The file and folder names call the first run the "main pass" and the second the "capture pass".

**Occlusion draws.** Each episode draws a random parameter vector for its family (for example the density and size of rain drops). Training episodes draw from one seeded generator and evaluation episodes from another, so the two sets differ. In the evaluation episodes the generator is reset at every budget, so the same ten parameter vectors are used at all five budgets. Rain and dust also place their drops and specks at random on every image, from an unseeded generator, so their images cannot be regenerated exactly.

**Two "frozen" treatments are stored.** `frozen_evalbn` is the paper's frozen monitor: the backbone's weights and the running averages of its normalization layers are both fixed. In `frozen`, the weights are fixed but the running averages update during training, which is what the simulation pipeline's own trainer does. That variant is not used in the paper. On held-out fingerprints it reaches an AUROC of 0.73 after one epoch, against 0.91 for the paper's monitor. Rain and defocus blur are about the same.

**Two ways of scoring the distance are stored.** The threshold comes from the training images' own scores, each compared only with training images from other starting positions. The paper compares an evaluation image with all training images (`as_is` in `flag_distance_to_training.json`). The alternative also leaves out training images with the evaluation image's starting position (`primary`). With it, the flag alone catches 50 failures with 81 false positives (the paper: 49 and 78), and the combined system catches 52 with 91 (the paper: 52 and 88). The flag fields inside `fully_frozen_summary*.json` use `primary`. Table 2 and Fig. 6 use `as_is` and come from `gbar/plot_flag_operating_curves_v14.py`.

**Two resize calls.** The monitors of Tables 1 and 2 resize the camera image with OpenCV (`cv2.resize`). The distance score and the monitors of Table 3 resize it with PIL (torchvision `Resize`). The two give slightly different features for the same image. We did not measure the effect on the results.

**Names from earlier drafts.** In the result files, `paper_rule_best_val` is the checkpoint with the lowest validation loss, which the paper calls early stopping. The paper's monitor is the checkpoint `epoch1`.

## Limits

- One task, one policy and ten starting positions. The evaluation episodes use the same ten starting positions as the training episodes.
- The monitor configuration (frozen backbone, one epoch) was chosen using the held-out episodes.
- Three of the six families with failures have only two or three failed episodes.
- The alarms are evaluated on recorded episodes. No episode was actually stopped.

## Running the simulation again

The episodes were generated on a rented RTX 4090 (driver 535.129.03, `nvidia/vulkan:1.3-470` image) with the scripts in `vastai_runner/`. They assume everything lives under `/root` on that machine.

1. `slim_setup.sh` installs the environment and checks that SimplerEnv renders.
2. `run_loo_rerun.sh` starts the policy server and runs `adversarial_dust/run_safety_predictor.py --loo`, which collects the training episodes, trains the pipeline's own monitors and runs the first evaluation run. `collect_family.py` and `run_folds.sh` split the collection and the folds over parallel workers.
3. `run_capture.sh` runs the evaluation episodes a second time with `--save-eval-frames`, which stores every scored image.
4. `run_finish.sh` and `clean_eval.py` run the episodes without occlusion and pack the results.

The paper's monitors are then trained on the stored images with `gbar/backbone_robot.py`.

## Earlier version of this study

The repository also holds an earlier version of the study from mid-2026. Its per-episode data were not kept, which is why the episodes were run again in November 2026. **Its numbers are not the paper's** and differ from the tables above. What remains from it:

- `results/loo_analysis_v3/`, `results/loo_analysis/` and `results/safety_predictor/`: summaries of the earlier leave-one-out run.
- `notebooks/tutorial.ipynb`: a walk through the earlier results.
- `results/causal_proxy/`, `results/causal_depth*/`, `results/causal_lown/` and `gbar/stage_*.py`: a frozen, fine-tuned and from-scratch comparison on natural images (STL-10) instead of robot images. The paper's comparison (Fig. 4) uses the robot images.
- `paper/main.tex`: an earlier draft.
- The animations below, recorded during the earlier runs. Each shows ten episodes with the occluded images the policy sees. The success rates in the captions are those of the recordings.

| | | | | |
|:---:|:---:|:---:|:---:|:---:|
| ![Clean](docs/figures/demo_clean.gif) | ![Fingerprint](docs/figures/demo_fingerprint.gif) | ![Rain](docs/figures/demo_rain.gif) | ![Glare](docs/figures/demo_glare.gif) | ![Defocus Blur](docs/figures/demo_defocus_blur.gif) |
| **Clean** (100%) | **Fingerprint** 90% (100%) | **Rain** 50% (60%) | **Glare** 90% (100%) | **Defocus Blur** 90% (60%) |
| ![Motion Blur](docs/figures/demo_motion_blur.gif) | ![Gaussian Noise](docs/figures/demo_gaussian_noise.gif) | ![Dust/Mud](docs/figures/demo_dust_camera.gif) | ![Low-Light](docs/figures/demo_low_light.gif) | ![JPEG](docs/figures/demo_jpeg.gif) |
| **Motion Blur** 90% (80%) | **Gauss. Noise** 90% (100%) | **Dust/Mud** 90% (80%) | **Low-Light** 90% (80%) | **JPEG** 90% (100%) |

> Format: **Family** budget (success rate).

The README of the earlier version is in the git history: `git show 4e1ab7a:README.md`.

## Citation

```bibtex
@unpublished{quick2026crosscorruption,
  title  = {Cross-Corruption Safety Monitoring for Vision-Based Robot Manipulation},
  author = {Quick, Julian and Guo, Yi},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```
