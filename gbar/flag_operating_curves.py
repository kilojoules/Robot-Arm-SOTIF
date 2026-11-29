#!/usr/bin/env python3
"""Operating curves: the monitor alone, and the monitor combined with each warning flag.

Analysis only, no new episodes. All rules below were fixed before any curve was drawn.

Episodes
  450 capture-pass episodes (loo_analysis_frozen_evalcap): nine held-out families, five
  budgets, ten episodes each, ten stored frames per episode with the fold monitor's P(fail).
  Each episode is scored by the system of its own fold (the monitor, training frames and
  reference shifts that exclude its family).
  20 separate clean episodes (clean_reference_frames.npz, all successful), counted as 20
  successes. A clean episode belongs to no fold, so it is scored by all nine folds' systems
  and each of those nine rows carries weight 1/9.

Three scores per episode
  monitor     mean P(fail) over the episode's frames (stored values; for clean episodes the
              per-fold means in clean_reference.json).
  distance    as gbar/flag_distance_to_training.py: frozen ImageNet ResNet-18 features, mean
              Euclidean distance from a frame to its 5 nearest training frames of the fold
              (the other eight families' loo_data files, 4,800 frames), averaged over the
              episode's frames. Capture episodes: training frames with the same episode
              number (same starting scene) are excluded, that script's "primary" rule. The
              clean episodes do not share starting scenes with the training files, so
              nothing is excluded for them. High distance = warn.
  similarity  s = largest cosine between (mean feature of the episode's frames minus the
              mean clean feature) and the reference shifts of the other eight families.
              Reference shifts are built exactly as gbar/flag_similarity_robotcfg.py builds
              its "robot_config" set (fingerprint with the robot study's settings). The mean
              clean feature is the mean over the 200 clean frames; for a clean episode its
              own ten frames are left out of that mean. Low s = warn.

Systems (an episode is interrupted if the system fires)
  monitor alone             fires if monitor >= t, t swept
  monitor OR distance       fires if monitor >= 0.5 or distance >= t, t swept
  monitor OR similarity     fires if monitor >= 0.5 or s <= t, t swept
  One threshold for all folds in every case.

Axes: x = weighted share of successful episodes interrupted, y = share of failed episodes
caught, pooled over all folds.

Table: for each target (10%, 20%, 30% of successes interrupted) the operating point is the
loosest threshold whose share of successes interrupted does not exceed the target. If the
monitor at 0.5 already exceeds the target, the combined systems cannot reach it and the
entry says so.

Writes results/flag_analyses/flag_operating_curves.json and
paper/aiaa/figures/flag_operating_curves_v1.{pdf,png}. Run from the repo root:
  PYTHONPATH="$PWD:$PWD/camera_occlusion" python gbar/flag_operating_curves.py
"""
# Note (29 Nov 2026). An earlier analysis. The paper's Fig. 6 and Table 2 come from
# gbar/plot_flag_operating_curves_v14.py. This script is kept because
# gbar/fully_frozen_results.py reads the episode distance scores it wrote ("primary" rule).
# The monitor scores here are the simulation pipeline's own, and the similarity score s is
# not used in the paper. The docstring is left as it was because it is stored in the result file.
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torchvision import models, transforms

from adversarial_dust.fingerprint_model import FingerprintSmudgeModel
from gbar.corruption_strength import robot_fingerprint_config
from gbar.score_seed_sensitivity import make_corruption

FAMILIES = ["fingerprint", "glare", "rain", "gaussian_noise", "jpeg",
            "motion_blur", "defocus_blur", "dust_camera", "low_light"]
BUDGETS = [0.1, 0.3, 0.5, 0.7, 0.9]
MAIN = Path("results/loo_rerun_nov26/loo_analysis_frozen")
CAP = Path("results/loo_rerun_nov26/loo_analysis_frozen_evalcap")
OUT = Path("results/flag_analyses/flag_operating_curves.json")
FIG = Path("paper/aiaa/figures/flag_operating_curves_v1")
CACHE = Path("results/flag_analyses/flag_operating_curves_features.npz")
K = 5
ALARM = 0.5
TARGETS = [0.10, 0.20, 0.30]


def build_scores():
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
                       .cpu().numpy().astype(np.float64))
        return np.concatenate(out)

    def cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def knn_mean(Qx, Rx, q_num=None, r_num=None):
        Rt = torch.from_numpy(Rx.astype(np.float32))
        out = np.empty(len(Qx), np.float64)
        for i in range(0, len(Qx), 512):
            D = torch.cdist(torch.from_numpy(Qx[i:i + 512].astype(np.float32)), Rt)
            if q_num is not None:
                D[torch.from_numpy(q_num[i:i + 512, None] == r_num[None, :])] = float("inf")
            out[i:i + 512] = torch.topk(D, K, dim=1, largest=False).values.mean(dim=1).double().numpy()
        return out

    # clean frames
    z = np.load(MAIN / "clean_reference_frames.npz")
    cimgs, cep, cst = z["images"], z["episode"].astype(int), z["step"].astype(int)
    n_ep = int(cep.max()) + 1
    assert bool(z["success"].all()), "a clean episode failed"
    CF = feats(cimgs)
    first_img = [np.ascontiguousarray(cimgs[(cep == k) & (cst == 0)][0]) for k in range(n_ep)]
    ref_clean = np.stack([CF[(cep == k) & (cst == 0)][0] for k in range(n_ep)]).mean(axis=0)
    all_clean_mean = np.stack([CF[cep == k].mean(axis=0) for k in range(n_ep)]).mean(axis=0)
    print("features: clean frames", flush=True)

    # reference shifts, as the "robot_config" set of flag_similarity_robotcfg.py
    rng42 = np.random.default_rng(42)
    refs = {}
    for fam in FAMILIES:
        acc = []
        for b in BUDGETS:
            m = make_corruption(fam, b, first_img[0].shape)
            for _ in range(3):
                params = [m.get_random_params(rng42) for _ in first_img]
                acc.append(feats([m.apply(bs.copy(), p, timestep=0)
                                  for bs, p in zip(first_img, params)]).mean(axis=0))
        refs[fam] = np.mean(acc, axis=0) - ref_clean
    rngfp = np.random.default_rng(42)
    cfg = robot_fingerprint_config()
    acc = []
    for b in BUDGETS:
        m = FingerprintSmudgeModel(cfg, first_img[0].shape, b)
        for _ in range(3):
            params = [m.get_random_params(rngfp) for _ in first_img]
            acc.append(feats([m.apply(bs.copy(), p, timestep=0)
                              for bs, p in zip(first_img, params)]).mean(axis=0))
    refs["fingerprint"] = np.mean(acc, axis=0) - ref_clean
    print("reference shifts built", flush=True)

    train = {}
    for fam in FAMILIES:
        meta = json.loads((MAIN / "loo_data" / f"{fam}.json").read_text())["samples"]
        with zipfile.ZipFile(MAIN / "loo_data" / f"{fam}.npz") as zc:
            with zc.open("images.npy") as src:
                raw = np.load(io.BytesIO(src.read()), allow_pickle=False)
        train[fam] = {"X": feats(raw), "num": np.array([m["episode"] for m in meta])}
        del raw
        print(f"features: training file {fam}", flush=True)

    clean_ref = json.loads((MAIN / "clean_reference.json").read_text())["episodes"]
    rows = []
    for F in FAMILIES:
        RX = np.concatenate([train[f]["X"] for f in FAMILIES if f != F])
        Rn = np.concatenate([train[f]["num"] for f in FAMILIES if f != F])
        with np.load(CAP / f"loo_fold_{F}" / f"eval_frames_{F}.npz") as d:
            cap = {k: d[k] for k in ("images", "budget", "episode", "p_fail", "actual_failure")}
        QX = feats(cap["images"])
        qn = cap["episode"].astype(int)
        dist = knn_mean(QX, RX, qn, Rn)
        cb = np.round(cap["budget"].astype(float), 1)
        for b in BUDGETS:
            for e in sorted(set(qn[np.abs(cb - b) < 0.05].tolist())):
                m = (np.abs(cb - b) < 0.05) & (qn == e)
                delta = QX[m].mean(axis=0) - all_clean_mean
                cd = {f: cos(delta, refs[f]) for f in FAMILIES if f != F}
                near = max(cd, key=cd.get)
                rows.append({"fold": F, "group": F, "budget": b, "episode": int(e), "weight": 1.0,
                             "failed": int(cap["actual_failure"][m][0]), "n_frames": int(m.sum()),
                             "monitor": float(cap["p_fail"][m].astype(float).mean()),
                             "distance": float(dist[m].mean()), "s": cd[near], "nearest": near})
        # the 20 clean episodes under this fold's system
        cdist = knn_mean(CF, RX)
        for k in range(n_ep):
            m = cep == k
            others = CF[~m].reshape(n_ep - 1, -1, CF.shape[1]).mean(axis=1).mean(axis=0) \
                if len(set(np.bincount(cep).tolist())) == 1 else CF[~m].mean(axis=0)
            delta = CF[m].mean(axis=0) - others
            cd = {f: cos(delta, refs[f]) for f in FAMILIES if f != F}
            near = max(cd, key=cd.get)
            rec = clean_ref[k]
            assert rec["episode"] == k and rec["actual_success"]
            rows.append({"fold": F, "group": "clean", "budget": 0.0, "episode": k, "weight": 1.0 / len(FAMILIES),
                         "failed": 0, "n_frames": int(m.sum()), "monitor": float(rec["scores"][F]["mean"]),
                         "distance": float(cdist[m].mean()), "s": cd[near], "nearest": near})
        print(f"scored fold {F}", flush=True)
    return rows, dev


def curve(rows, fire_score, base):
    """Operating points as the threshold on fire_score (higher = fire) is swept from strict
    to loose. base = True adds the monitor-at-0.5 alarm (OR)."""
    w = np.array([r["weight"] for r in rows])
    y = np.array([r["failed"] for r in rows])
    sc = np.array([r[fire_score[0]] * fire_score[1] for r in rows])
    alarm = np.array([r["monitor"] >= ALARM for r in rows]) if base else np.zeros(len(rows), bool)
    pts = []
    for t in [np.inf] + sorted(set(sc.tolist()), reverse=True):
        fire = alarm | (sc >= t)
        pts.append({"threshold": None if np.isinf(t) else float(t * fire_score[1]),
                    "successes_interrupted": float((w * fire * (y == 0)).sum() / (w * (y == 0)).sum()),
                    "failures_caught": float((fire * (y == 1)).sum() / (y == 1).sum()),
                    "_fire": fire})
    return pts


def by_family(rows, fire):
    out = {}
    for g in FAMILIES + ["clean"]:
        idx = [i for i, r in enumerate(rows) if r["group"] == g]
        nf = sum(rows[i]["failed"] for i in idx)
        ws = sum(rows[i]["weight"] for i in idx if not rows[i]["failed"])
        out[g] = {"failures": nf,
                  "failures_caught": int(sum(fire[i] for i in idx if rows[i]["failed"])),
                  "successes": round(ws, 6),
                  "successes_interrupted": round(float(sum(rows[i]["weight"] for i in idx
                                                           if fire[i] and not rows[i]["failed"])), 3)}
    return out


def main():
    if CACHE.exists():
        rows = json.loads(str(np.load(CACHE, allow_pickle=False)["rows"]))
        dev = "cached"
    else:
        rows, dev = build_scores()
        np.savez(CACHE, rows=json.dumps(rows))

    systems = {"monitor_alone": curve(rows, ("monitor", 1.0), False),
               "monitor_or_distance": curve(rows, ("distance", 1.0), True),
               "monitor_or_similarity": curve(rows, ("s", -1.0), True)}
    y = np.array([r["failed"] for r in rows])
    base_fire = np.array([r["monitor"] >= ALARM for r in rows])
    w = np.array([r["weight"] for r in rows])
    base = {"successes_interrupted": float((w * base_fire * (y == 0)).sum() / (w * (y == 0)).sum()),
            "failures_caught": float((base_fire & (y == 1)).sum() / (y == 1).sum()),
            "failures_caught_n": int((base_fire & (y == 1)).sum()), "failures": int((y == 1).sum()),
            "by_family": by_family(rows, base_fire)}

    table = {}
    for name, pts in systems.items():
        table[name] = {}
        for tg in TARGETS:
            ok = [p for p in pts if p["successes_interrupted"] <= tg + 1e-12]
            if not ok or (name != "monitor_alone" and base["successes_interrupted"] > tg + 1e-12):
                table[name][f"{tg:.2f}"] = {"reachable": False,
                                            "reason": "the monitor at 0.5 alone already interrupts more successes than this"}
                continue
            p = ok[-1]
            fire = p["_fire"]
            extra = [rows[i] for i in range(len(rows)) if fire[i] and not base_fire[i] and rows[i]["failed"]]
            lost = [rows[i] for i in range(len(rows)) if base_fire[i] and not fire[i] and rows[i]["failed"]]
            ex = {}
            for r in extra:
                ex[r["group"]] = ex.get(r["group"], 0) + 1
            table[name][f"{tg:.2f}"] = {
                "reachable": True, "threshold": p["threshold"],
                "successes_interrupted": p["successes_interrupted"],
                "failures_caught": p["failures_caught"],
                "failures_caught_n": int((fire & (y == 1)).sum()),
                "extra_catches_vs_monitor_at_0.5": len(extra), "extra_catches_by_family": ex,
                "extra_catches_fingerprint": ex.get("fingerprint", 0),
                "catches_lost_vs_monitor_at_0.5": len(lost),
                "by_family": by_family(rows, fire)}

    def auc(pts):
        x = [p["successes_interrupted"] for p in pts] + [1.0]
        yy = [p["failures_caught"] for p in pts] + [1.0]
        return float(np.trapz(yy, x))

    res = {"method": __doc__, "device": dev, "n_rows": len(rows),
           "n_failed": int(y.sum()), "n_successes_weighted": float((w * (y == 0)).sum()),
           "monitor_at_0.5": base, "table": table,
           "area_under_monitor_alone_curve": auc(systems["monitor_alone"]),
           "curves": {n: [{k: v for k, v in p.items() if k != "_fire"} for p in pts] for n, pts in systems.items()},
           "episodes": rows}
    OUT.write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.6, 3.9), layout="constrained")
    style = {"monitor_alone": ("Monitor alone", "0.25", "-"),
             "monitor_or_distance": ("Monitor at 0.5 or distance flag", "#2a78d6", "-"),
             "monitor_or_similarity": ("Monitor at 0.5 or similarity flag", "#d2504a", "--")}
    for name, pts in systems.items():
        lab, col, ls = style[name]
        ax.step([p["successes_interrupted"] for p in pts], [p["failures_caught"] for p in pts],
                where="post", color=col, ls=ls, lw=1.8, label=lab)
    ax.plot([0, 1], [0, 1], ls=":", c="gray", lw=1)
    ax.scatter([base["successes_interrupted"]], [base["failures_caught"]], s=55, facecolor="white",
               edgecolor="k", linewidth=1.5, zorder=5, label="Monitor at 0.5")
    ax.set_xlabel("Share of successful episodes interrupted")
    ax.set_ylabel("Share of failed episodes caught")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.grid(alpha=.3)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.savefig(FIG.with_suffix(".pdf")); fig.savefig(FIG.with_suffix(".png"), dpi=200)

    print(f"rows {len(rows)}; failed {int(y.sum())}; successes (weighted) {(w * (y == 0)).sum():.0f}")
    print(f"monitor at 0.5: catches {base['failures_caught_n']}/{base['failures']}, "
          f"interrupts {base['successes_interrupted']:.3f} of successes")
    for name in systems:
        for tg, e in table[name].items():
            if not e["reachable"]:
                print(f"{name:24s} target {tg}: not reachable"); continue
            print(f"{name:24s} target {tg}: thr {e['threshold']:.4f}  interrupts {e['successes_interrupted']:.3f}  "
                  f"catches {e['failures_caught_n']}/{int(y.sum())}  extra {e['extra_catches_vs_monitor_at_0.5']} "
                  f"(fingerprint {e['extra_catches_fingerprint']}) {e['extra_catches_by_family']}")
    print(f"wrote {OUT} and {FIG}.pdf/.png")


if __name__ == "__main__":
    main()
