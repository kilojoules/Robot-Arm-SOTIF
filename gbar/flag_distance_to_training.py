#!/usr/bin/env python3
"""Distance-to-training test, all nine leave-one-family-out folds.

For held-out family F, the reference set is what F's monitor was trained on: the other
eight families' training files (loo_analysis_frozen/loo_data/<family>.npz), damaged
episodes at all five budgets plus the clean episodes in each file (8 x 600 = 4,800 frames).
Features: frozen ImageNet ResNet-18, 512 numbers per frame, 224x224, ImageNet mean and std.

Score of a frame: mean Euclidean distance to its 5 nearest reference frames.
Score of an episode: mean over its frames.

Threshold: the 95th percentile of the reference frames' own scores, each reference frame
scored against the reference frames whose episode NUMBER (0..9, the starting scene) is
different, across all eight families and all budgets. Fixed before any held-out frame is
scored.

Scored: the capture-pass frames of F (loo_analysis_frozen_evalcap), 50 episodes, 10 frames
each, with the paper's monitor's P(fail) per frame. An episode is "flagged" if its score is
above the threshold. The monitor's alarm is mean P(fail) over the episode >= 0.5.

The capture episodes start from the same ten scenes as the training files. Two scorings,
both fixed before the numbers were seen:
  primary     each capture episode is scored with the reference frames of the same episode
              number removed, the same rule as the threshold (so the threshold and the
              scores are on the same footing)
  as_is       scored against the whole reference set (the episode's own starting scene is in
              the reference, so this under-flags)

Pass test (stated by the author in advance): the flag catches at least three quarters of
the fingerprint failures the monitor misses, and flags at most a quarter of the successful
rain and defocus-blur episodes.

Writes results/flag_analyses/flag_distance_to_training.json.
Run from the repo root:  python gbar/flag_distance_to_training.py
"""
# Note (29 Nov 2026). "The paper's monitor" above is the simulation pipeline's own monitor,
# whose per-frame P(fail) is stored with the frames. The paper's final monitor is trained by
# gbar/backbone_robot.py. The paper uses only the distances and thresholds written by this
# script, which do not depend on the monitor, and it uses the "as_is" scoring (Table 2,
# Fig. 6). The docstring is left as it was because it is stored in the result file.
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torchvision import models, transforms

FAMILIES = ["fingerprint", "glare", "rain", "gaussian_noise", "jpeg",
            "motion_blur", "defocus_blur", "dust_camera", "low_light"]
BUDGETS = [0.1, 0.3, 0.5, 0.7, 0.9]
MAIN = Path("results/loo_rerun_nov26/loo_analysis_frozen")
CAP = Path("results/loo_rerun_nov26/loo_analysis_frozen_evalcap")
OUT = Path("results/flag_analyses/flag_distance_to_training.json")
K = 5
Q = 0.95


def main():
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    resnet.fc = torch.nn.Identity()
    resnet.eval().to(dev)
    tf = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    @torch.no_grad()
    def feats(imgs):
        out = []
        for i in range(0, len(imgs), 32):
            out.append(resnet(torch.stack([tf(np.ascontiguousarray(im)) for im in imgs[i:i + 32]]).to(dev))
                       .cpu().numpy().astype(np.float32))
        return np.concatenate(out)

    def knn_mean(Qx, Rx, q_num=None, r_num=None):
        """Mean distance from each row of Qx to its K nearest rows of Rx; if episode numbers
        are given, reference rows with the same number as the query are excluded."""
        Rt = torch.from_numpy(Rx)
        out = np.empty(len(Qx), np.float64)
        for i in range(0, len(Qx), 512):
            D = torch.cdist(torch.from_numpy(Qx[i:i + 512]), Rt)
            if q_num is not None:
                same = torch.from_numpy(q_num[i:i + 512, None] == r_num[None, :])
                D[same] = float("inf")
            out[i:i + 512] = torch.topk(D, K, dim=1, largest=False).values.mean(dim=1).double().numpy()
        return out

    train = {}
    for fam in FAMILIES:
        meta = json.loads((MAIN / "loo_data" / f"{fam}.json").read_text())["samples"]
        with zipfile.ZipFile(MAIN / "loo_data" / f"{fam}.npz") as zc:
            with zc.open("images.npy") as src:
                raw = np.load(io.BytesIO(src.read()), allow_pickle=False)
        train[fam] = {"X": feats(raw), "num": np.array([m["episode"] for m in meta])}
        del raw
        print(f"features: training file {fam}", flush=True)

    res = {"method": __doc__, "k": K, "quantile": Q, "device": dev, "folds": {}}
    for F in FAMILIES:
        RX = np.concatenate([train[f]["X"] for f in FAMILIES if f != F])
        Rn = np.concatenate([train[f]["num"] for f in FAMILIES if f != F])
        thr = float(np.quantile(knn_mean(RX, RX, Rn, Rn), Q))

        with np.load(CAP / f"loo_fold_{F}" / f"eval_frames_{F}.npz") as d:
            cap = {k: d[k] for k in ("images", "budget", "episode", "step", "p_fail", "actual_failure")}
        QX = feats(cap["images"])
        qn = cap["episode"].astype(int)
        scorings = {"primary": knn_mean(QX, RX, qn, Rn), "as_is": knn_mean(QX, RX)}
        cb = np.round(cap["budget"].astype(float), 1)
        fold = {"threshold": thr, "n_reference_frames": int(len(RX))}
        for name, s in scorings.items():
            eps = []
            for b in BUDGETS:
                for e in sorted(set(qn[np.abs(cb - b) < 0.05].tolist())):
                    m = (np.abs(cb - b) < 0.05) & (qn == e)
                    p = float(cap["p_fail"][m].astype(float).mean())
                    eps.append({"budget": b, "episode": int(e), "failed": int(cap["actual_failure"][m][0]),
                                "monitor_mean_pfail": p, "monitor_alarm": p >= 0.5,
                                "distance": float(s[m].mean()), "flagged": bool(s[m].mean() > thr)})
            def share(rows):
                return (sum(r["flagged"] for r in rows), len(rows))
            failed = [r for r in eps if r["failed"]]
            ok = [r for r in eps if not r["failed"]]
            missed = [r for r in failed if not r["monitor_alarm"]]
            fold[name] = {
                "episodes_flagged": share(eps), "failed_flagged": share(failed),
                "succeeded_flagged": share(ok), "missed_failures_flagged": share(missed),
                "by_budget_flagged": {str(b): share([r for r in eps if r["budget"] == b]) for b in BUDGETS},
                "two_by_two": {o: {"alarm_and_flag": sum(r["monitor_alarm"] and r["flagged"] for r in rows),
                                   "alarm_no_flag": sum(r["monitor_alarm"] and not r["flagged"] for r in rows),
                                   "no_alarm_flag": sum((not r["monitor_alarm"]) and r["flagged"] for r in rows),
                                   "no_alarm_no_flag": sum((not r["monitor_alarm"]) and not r["flagged"] for r in rows)}
                               for o, rows in (("failed", failed), ("succeeded", ok))},
                "episodes": eps}
        res["folds"][F] = fold
        p = fold["primary"]
        print(f"fold {F}: threshold {thr:.2f}; flagged {p['episodes_flagged']}, failures {p['failed_flagged']}, "
              f"missed failures {p['missed_failures_flagged']}, successes {p['succeeded_flagged']}", flush=True)
        OUT.write_text(json.dumps(res, indent=1))

    test = {}
    for name in ("primary", "as_is"):
        fp = res["folds"]["fingerprint"][name]["missed_failures_flagged"]
        sr = res["folds"]["rain"][name]["succeeded_flagged"]
        sd = res["folds"]["defocus_blur"][name]["succeeded_flagged"]
        ok_n, ok_d = sr[0] + sd[0], sr[1] + sd[1]
        a = fp[0] / fp[1] if fp[1] else None
        b = ok_n / ok_d if ok_d else None
        test[name] = {"fingerprint_missed_failures_flagged": fp, "share": a,
                      "rain_and_defocus_successes_flagged": [ok_n, ok_d], "share_successes": b,
                      "passes": bool(a is not None and a >= 0.75 and b is not None and b <= 0.25)}
    res["pass_test"] = test
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(test, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
