#!/usr/bin/env python3
"""Two facts about the corruption models, measured on a real clean frame.

1. How much each family changes the image at each budget (mean absolute pixel
   change over `draws` random draws), with fingerprint in the robot study's
   configuration and in the library default.
2. Whether the budget matters for a family: ratio of the change at 0.9 to 0.3.

Writes results/flag_analyses/corruption_strength.json.  Run from the repo root:
  PYTHONPATH="$PWD:$PWD/camera_occlusion" python <this file>
"""
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from adversarial_dust.config import FingerprintConfig
from adversarial_dust.fingerprint_model import FingerprintSmudgeModel
from gbar.score_seed_sensitivity import make_corruption

BUDGETS = [0.1, 0.3, 0.5, 0.7, 0.9]
FAMILIES = ["glare", "rain", "gaussian_noise", "jpeg", "motion_blur",
            "defocus_blur", "dust_camera", "low_light"]
DRAWS = 30
OUT = Path("results/flag_analyses/corruption_strength.json")


def robot_fingerprint_config():
    d = yaml.safe_load(open("configs/safety_predictor.yaml"))["fingerprint"]
    return FingerprintConfig(num_prints=d["num_prints"], max_opacity=d["max_opacity"],
                             smudge_color=tuple(d["smudge_color"]),
                             dirty_threshold=d["dirty_threshold"],
                             scale_range=tuple(d["scale_range"]),
                             freq_range=tuple(d["freq_range"]))


def main():
    z = np.load("results/loo_rerun_nov26/loo_analysis_frozen/clean_reference_frames.npz")
    base = np.ascontiguousarray(z["images"][0])           # a real clean frame
    res = {"base": "clean_reference_frames.npz, frame 0 (real clean simulator frame)",
           "draws": DRAWS, "families": {}}

    def measure(model_factory):
        rows = {}
        for b in BUDGETS:
            m = model_factory(b)
            rng = np.random.default_rng(0)
            v = [float(np.abs(m.apply(base.copy(), m.get_random_params(rng), timestep=0).astype(float)
                             - base.astype(float)).mean()) for _ in range(DRAWS)]
            rows[str(b)] = {"mean": float(np.mean(v)), "sd": float(np.std(v))}
        return rows

    robot = robot_fingerprint_config()
    res["fingerprint_config"] = {
        "robot_study_yaml": {k: getattr(robot, k) for k in ("num_prints", "max_opacity", "smudge_color",
                                                            "dirty_threshold", "scale_range")},
        "library_default": {k: getattr(FingerprintConfig(), k) for k in ("num_prints", "max_opacity", "smudge_color",
                                                                        "dirty_threshold", "scale_range")}}
    res["families"]["fingerprint_robot_config"] = measure(lambda b: FingerprintSmudgeModel(robot, base.shape, b))
    res["families"]["fingerprint_library_default"] = measure(lambda b: FingerprintSmudgeModel(FingerprintConfig(), base.shape, b))
    for fam in FAMILIES:
        res["families"][fam] = measure(lambda b, fam=fam: make_corruption(fam, b, base.shape))
    for fam, rows in res["families"].items():
        r = rows["0.9"]["mean"] / rows["0.3"]["mean"] if rows["0.3"]["mean"] else float("nan")
        rows["ratio_0.9_to_0.3"] = r
    OUT.write_text(json.dumps(res, indent=1))

    print("Mean absolute pixel change on a real clean frame (SD over draws in brackets).")
    print("| Family | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.9 / 0.3 |")
    print("|---|---|---|---|---|---|---|")
    for fam, rows in res["families"].items():
        print(f"| {fam} | " + " | ".join(f"{rows[str(b)]['mean']:.1f} ({rows[str(b)]['sd']:.1f})" for b in BUDGETS)
              + f" | {rows['ratio_0.9_to_0.3']:.2f} |")
    print()
    print("fingerprint config, robot study:", res["fingerprint_config"]["robot_study_yaml"])
    print("fingerprint config, library default:", res["fingerprint_config"]["library_default"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
