#!/usr/bin/env python3
"""Frozen, fine-tuned and from-scratch failure monitors on the ROBOT frames.

Trains every monitor the paper reports (Fig. 4, Tables 1 and 2, Figs. 5 and 6) on the
camera frames the Nov 2026 rerun saved. No simulator is needed, but the frames are:
results/loo_rerun_nov26/ (about 4.9 GB, too large for the git repository). The result
files this script wrote are in results/backbone_robot/.

Design (the robot study's own recipe unless a variant says otherwise):
  * nine leave-one-family-out folds; train on the other eight families' files
    (loo_analysis_frozen/loo_data/<family>.npz), evaluate on the held-out family's
    capture-pass frames (loo_analysis_frozen_evalcap/loo_fold_<family>/eval_frames_<family>.npz)
  * ResNet-18, head 64 units + dropout 0.3, 50 epochs, batch 32, Adam,
    BCEWithLogitsLoss, ReduceLROnPlateau, episode-level 80/20 train/val split:
    adversarial_dust.safety_predictor.train_safety_predictor
  * head lr 1e-3; backbone lr 1e-4 when the backbone trains (the function's default, lr/10)
  * three seeds: 42, 123, 456

Treatments:
  frozen_evalbn    ImageNet weights, backbone parameters frozen, and the backbone kept in
                   eval() mode during training, so its BatchNorm running statistics stay
                   fixed. This is the paper's "frozen" monitor.
  frozen           the same parameters frozen, but the backbone is left in train() mode
                   during training (as train_safety_predictor does), so its BatchNorm
                   running statistics still update. Not used in the paper. On held-out
                   fingerprints it scores lower (AUROC 0.73 against 0.91 after one epoch).
  finetune         ImageNet weights, all parameters train.
  scratch          random initialisation, all parameters train.

Variants (each run as its own set of jobs):
  pos weight       pw-full: n_success / n_failures over the whole training file, as the
                   paper's code does. pw-train_only: the same ratio over the training
                   split only.
  validation split val-episode (the paper's): a random 20% of episodes. Because episode
                   number = starting scene in every training file, every validation scene
                   is also a training scene.
                   val-scene: two episode NUMBERS are held out across all eight families
                   and all budgets, so the validation scenes are not trained on.

CHECKPOINTS. The simulation pipeline keeps the epoch with the lowest validation loss (early
stopping). The code and the result files call this "the paper's rule" (paper_rule_best_val),
a name from an earlier draft. The paper now uses the checkpoint after one epoch (epoch1) and
reports the early-stopping checkpoint next to it (Table 1). In the rerun's own logs the
lowest validation loss is at epoch 0 in 7 of 9 folds, so under that rule a from-scratch
network is judged after about 120 steps. To separate the treatments from the selection
rule, every job is evaluated at several checkpoints:
  untrained (before any step), best validation loss, the last epoch,
  and fixed epochs 1, 5, 10, 25 and 50 (50 is the last epoch).
The full training history is kept in each result file.

Output: one JSON per treatment, fold, seed and variant in results/backbone_robot/.
Run from the repo root:  python gbar/backbone_robot.py [--families a,b] [--treatments a,b]
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path("results/loo_rerun_nov26")
MAIN = ROOT / "loo_analysis_frozen"
CAP = ROOT / "loo_analysis_frozen_evalcap"
OUT = Path("results/backbone_robot")
FAMILIES = ["fingerprint", "glare", "rain", "gaussian_noise", "jpeg",
            "motion_blur", "defocus_blur", "dust_camera", "low_light"]
BUDGETS = [0.1, 0.3, 0.5, 0.7, 0.9]
SEEDS = [42, 123, 456]
EPOCHS = 50
FIXED_EPOCHS = [1, 5, 10, 25, 50]          # after that many epochs (1-based)
LIMITS = [
    "Ten starting scenes only. The 27 Nov collection runs reset the simulator to the same "
    "ten initial states, one per episode number, in every family and budget. The capture "
    "pass starts from the same ten: with the weakest damage (JPEG, budget 0.1) the capture "
    "episode's first frame matches training episode e to 0.21 grey levels against 1.99 for "
    "a different number. So every evaluation scene was seen in training.",
    "The paper's validation split is a random 20% of episodes, so every validation scene is "
    "also a training scene. Checkpoints are therefore selected on seen scenes.",
    "The evaluation episodes use the same ten damage parameter draws at every budget (the "
    "generator is reset to seed 123 at each budget). The collection episodes use another "
    "generator (seed 42 + condition index), so their draws differ between budgets and from "
    "the evaluation draws. Rain and dust also place their drops and specks at random on "
    "every frame.",
    "Fingerprint is one condition from budget 0.3 up: the budget only scales the mask and it "
    "reaches its floor by 0.5 (results/flag_analyses/corruption_strength.json).",
    "Ten evaluation episodes per budget. Glare, low light, dust camera and Gaussian noise have "
    "zero to three failures in the capture pass, so their AUROC rests on very few episodes.",
    "The paper's checkpoint rule (lowest validation loss) selects epoch 0 in 7 of the rerun's "
    "9 folds. Results under that rule are reported next to fixed-epoch results; see the "
    "'checkpoints' block of each file.",
]


def load_train(fold):
    """The other eight families' training frames, in the rerun's order, and their labels.
    Also the episode number of every frame (0..9), which is the starting scene."""
    xs, ys, es = [], [], []
    for fam in FAMILIES:
        if fam == fold:
            continue
        with np.load(MAIN / "loo_data" / f"{fam}.npz") as d:
            xs.append(d["images"])
            ys.append(d["labels"])
        n = len(ys[-1]) // 10
        es.append(np.repeat(np.arange(n) % 10, 10))
    return (np.concatenate(xs), np.concatenate(ys).astype(np.float32),
            np.concatenate(es))


def load_eval(fold):
    nested = CAP / f"loo_fold_{fold}" / f"eval_frames_{fold}.npz"
    with np.load(nested if nested.exists() else CAP / f"eval_frames_{fold}.npz") as d:
        return {k: d[k] for k in d.files}


def auc(y, p):
    y = np.asarray(y, int)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None


def within_budget_auc(episodes):
    """AUROC of the episode score for failed against succeeded episodes, pooled over the
    budgets that contain both outcomes, counted over every failed-successful pair inside
    a budget (ties count one half)."""
    wins = ties = total = 0
    for b in BUDGETS:
        f = [e["score"] for e in episodes if e["budget"] == b and e["failed"]]
        s = [e["score"] for e in episodes if e["budget"] == b and not e["failed"]]
        for x in f:
            for z in s:
                total += 1
                wins += x > z
                ties += x == z
    return (wins + 0.5 * ties) / total if total else None


def evaluate(cap, model, device):
    """Frame predictions of `model` on the capture-pass frames, with the monitor's own
    preprocessing (SafetyPredictorCNN.preprocess: cv2.resize, /255, ImageNet mean and std)."""
    import cv2
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    def prep(img):
        x = cv2.resize(img, (224, 224)).astype(np.float32) / 255.0
        return torch.from_numpy(((x - mean) / std).transpose(2, 0, 1)).float()

    model.eval()
    out = np.empty(len(cap["images"]), np.float32)
    with torch.no_grad():
        for i in range(0, len(out), 64):
            batch = torch.stack([prep(im) for im in cap["images"][i:i + 64]]).to(device)
            out[i:i + 64] = torch.sigmoid(model(batch)).squeeze(1).float().cpu().numpy()
    return out


def metrics(cap, frame_p):
    cb = np.round(cap["budget"].astype(float), 1)
    ce = cap["episode"].astype(int)
    cs = cap["step"].astype(int)
    cf = cap["actual_failure"].astype(int)
    ep = []
    for b in BUDGETS:
        for e in sorted(set(ce[np.abs(cb - b) < 0.05].tolist())):
            m = (np.abs(cb - b) < 0.05) & (ce == e)
            ep.append({"budget": b, "episode": int(e), "failed": int(cf[m][0]),
                       "score": float(frame_p[m].mean()),
                       "first_frame": float(frame_p[m][cs[m] == 0][0])})
    y = [x["failed"] for x in ep]
    out = {"n_episodes": len(ep), "failures": int(sum(y)),
           "auroc_episode": auc(y, [x["score"] for x in ep]),
           "auroc_first_frame": auc(y, [x["first_frame"] for x in ep]),
           "auroc_within_budget": within_budget_auc(ep)}
    wins = ties = total = 0
    for x in ep:
        if not x["failed"]:
            continue
        for z in ep:
            if z["failed"]:
                continue
            total += 1
            wins += x["budget"] > z["budget"]
            ties += x["budget"] == z["budget"]
    out["auroc_budget_only"] = (wins + 0.5 * ties) / total if total else None
    return out, ep


def split_masks(n_ep, ep_number, seed, mode):
    """Boolean mask, True = validation frame."""
    if mode == "val-episode":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_ep)
        n_val = max(1, int(n_ep * 0.2))
        val_eps = set(perm[:n_val].tolist())
        return np.repeat([i in val_eps for i in range(n_ep)], 10)
    if mode == "val-scene":
        rng = np.random.default_rng(seed)
        held = set(rng.choice(10, size=2, replace=False).tolist())
        return np.isin(ep_number, list(held))
    raise ValueError(mode)


def make_predictor(backbone, freeze, pretrained):
    """The paper's monitor for any ResNet depth. ResNet-18 and ResNet-50 come straight from
    adversarial_dust.safety_predictor. ResNet-34 and ResNet-101, which that module does not
    list, are built the same way: torchvision ResNet with ImageNet-1k V1 weights (as in the
    STL-10 depth sweep), final layer removed, then the same head (Linear(features, 64), ReLU,
    Dropout(0.3), Linear(64, 1)) and the same preprocessing."""
    from adversarial_dust import safety_predictor as sp
    if backbone in ("resnet18", "resnet50"):
        return sp.SafetyPredictorCNN(backbone=backbone, freeze_backbone=freeze,
                                     head_hidden=64, dropout=0.3, pretrained=pretrained)
    from torchvision import models
    nn = torch.nn
    ctor = getattr(models, backbone)
    weights = getattr(models, f"ResNet{backbone[6:]}_Weights").IMAGENET1K_V1 if pretrained else None

    class SafetyNet(nn.Module):
        def __init__(self):
            super().__init__()
            base = ctor(weights=weights)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
            if freeze:
                for p in base.parameters():
                    p.requires_grad = False
            self.backbone = base
            self.head = nn.Sequential(nn.Linear(feat_dim, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

        def forward(self, x):
            return self.head(self.backbone(x))

    pred = sp.SafetyPredictorCNN.__new__(sp.SafetyPredictorCNN)
    pred.image_size, pred.backbone, pred.freeze_backbone = (224, 224), backbone, freeze
    pred.head_hidden, pred.dropout, pred.pretrained, pred.device = 64, 0.3, pretrained, "cpu"
    pred.model = SafetyNet()
    return pred


def train_one(treatment, fold, seed, pw_mode, val_mode, cap, train_data, backbone="resnet18", time_epochs=None):
    """Train one monitor with the paper's loop and evaluate it at several checkpoints.
    train_data = (images, labels, episode numbers) of the fold's training frames.
    time_epochs = k: train k epochs only, return seconds per epoch and per evaluation."""
    from torch.utils.data import DataLoader, TensorDataset, Subset
    images, labels, ep_number = train_data
    n_ep = len(labels) // 10
    is_val = split_masks(n_ep, ep_number, seed, val_mode)
    n_fail, n_succ = int(labels.sum()), int((1 - labels).sum())
    pw_full = n_succ / max(n_fail, 1)
    tr = labels[~is_val]
    pw_train = float((1 - tr).sum()) / max(float(tr.sum()), 1.0)
    pw = pw_full if pw_mode == "full" else pw_train

    # --- the paper's training loop, with the variant switches
    torch.manual_seed(seed)
    np.random.seed(seed)
    freeze = treatment.startswith("frozen")
    pretrained = treatment != "scratch"
    predictor = make_predictor(backbone, freeze, pretrained)
    tensors = torch.stack([predictor.preprocess(img) for img in images])
    label_tensor = torch.from_numpy(labels).float().unsqueeze(1)
    ds = TensorDataset(tensors, label_tensor)
    tr_idx = np.where(~is_val)[0].tolist()
    va_idx = np.where(is_val)[0].tolist()
    train_loader = DataLoader(Subset(ds, tr_idx), batch_size=32, shuffle=True)
    val_loader = DataLoader(Subset(ds, va_idx), batch_size=32)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    predictor.to(device)
    if freeze:
        optimizer = torch.optim.Adam([p for p in predictor.model.parameters() if p.requires_grad], lr=1e-3)
        bb_lr = None
    else:
        bb_lr = 1e-3 / 10.0
        optimizer = torch.optim.Adam([
            {"params": predictor.model.backbone.parameters(), "lr": bb_lr},
            {"params": predictor.model.head.parameters(), "lr": 1e-3}])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    keep_bn_eval = treatment == "frozen_evalbn"
    history, best = [], float("inf")
    n_tr, n_va = len(tr_idx), len(va_idx)

    results = {}                                   # checkpoint name -> (metrics, episodes)
    states = {}                                    # checkpoint name -> state dict

    def record(name):
        p = evaluate(cap, predictor.model, device)
        m, ep = metrics(cap, p)
        results[name] = {"metrics": m, "episodes": ep}

    t_all = time.time()
    t0 = time.time()
    record("untrained")
    t_eval = time.time() - t0
    epoch_times = []
    for epoch in range(EPOCHS if time_epochs is None else time_epochs):
        t_ep = time.time()
        predictor.model.train()
        if keep_bn_eval:
            predictor.model.backbone.eval()
        tl = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            loss = criterion(predictor.model(X), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tl += loss.item() * len(X)
        tl /= n_tr
        predictor.model.eval()
        vl = 0.0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                vl += criterion(predictor.model(X), y).item() * len(X)
        vl /= max(n_va, 1)
        history.append({"epoch": epoch, "train_loss": tl, "val_loss": vl,
                        "lr": optimizer.param_groups[0]["lr"]})
        scheduler.step(vl)
        if vl < best:
            best = vl
            states["best_val"] = {k: v.detach().clone() for k, v in predictor.model.state_dict().items()}
        epoch_times.append(time.time() - t_ep)
        if time_epochs is None and (epoch + 1) in FIXED_EPOCHS:   # the last of these is the last epoch
            record(f"epoch{epoch + 1}")
    if time_epochs is not None:
        return {"seconds_per_epoch": float(np.mean(epoch_times[1:] if len(epoch_times) > 1 else epoch_times)),
                "seconds_per_evaluation": t_eval, "epoch_times": epoch_times}

    info = {"pos_weight": float(pw), "pos_weight_mode": pw_mode, "val_mode": val_mode,
            "pos_weight_full": float(pw_full), "pos_weight_train_only": pw_train,
            "n_train_frames": n_tr, "n_val_frames": n_va,
            "val_episode_numbers": sorted(set(ep_number[is_val].tolist())) if val_mode == "val-scene" else None,
            "val_failures": int(labels[is_val].sum()) // 10,
            "backbone": backbone, "backbone_lr": bb_lr, "epochs": EPOCHS,
            "best_epoch_paper_rule": int(min(history, key=lambda h: h["val_loss"])["epoch"]),
            "best_val_loss": float(best), "final_train_loss": history[-1]["train_loss"],
            "train_seconds": time.time() - t_all, "device": device, "history": history}
    del tensors, label_tensor, ds, train_loader, val_loader
    return predictor.model, states, results, info, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--treatments", default="frozen,finetune,scratch,frozen_evalbn")
    ap.add_argument("--pw", default="full", choices=["full", "train_only"])
    ap.add_argument("--val", default="val-episode", choices=["val-episode", "val-scene"])
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--shard", default="0/1",
                    help="i/n: run only every n-th fold starting at i, so several processes "
                         "can share one GPU. Results go to the same folder.")
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    ap.add_argument("--out", default=str(OUT), help="output folder (default results/backbone_robot)")
    ap.add_argument("--time-epochs", type=int, default=None,
                    help="timing only: train this many epochs of the first job, print seconds, write nothing")
    args = ap.parse_args()
    fams = args.families.split(",")
    treats = args.treatments.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.out)
    if args.time_epochs:
        t = time.time()
        train_data = load_train(fams[0])
        cap = load_eval(fams[0])
        t_load = time.time() - t
        r = train_one(treats[0], fams[0], seeds[0], args.pw, args.val, cap, train_data,
                      backbone=args.backbone, time_epochs=args.time_epochs)
        r.update({"backbone": args.backbone, "treatment": treats[0], "seconds_load": t_load})
        print("TIMING " + json.dumps(r), flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)

    # jobs grouped by held-out family: a worker loads and preprocesses a fold's
    # training frames once and reuses them for every job of that fold
    sh_i, sh_n = (int(x) for x in args.shard.split("/"))
    folds_all = len(fams)
    fams = fams[sh_i::sh_n]
    print(f"{len(fams)} folds in this shard ({args.shard} of {folds_all})", flush=True)
    for fold in fams:
        train_data = load_train(fold)             # prepared once per fold, reused by its jobs
        for tr in treats:
            for seed in seeds:
                name = f"{tr}__{fold}__seed{seed}__pw-{args.pw}__{args.val}.json"
                if (out / name).exists():
                    print(f"exists: {name}", flush=True)
                    continue
                cap = load_eval(fold)
                model, states, results, info, device = train_one(tr, fold, seed, args.pw, args.val, cap, train_data,
                                                                 backbone=args.backbone)
                # the paper's rule: evaluate the stored best-validation state
                model.load_state_dict(states["best_val"])
                p = evaluate(cap, model, device)
                m, ep = metrics(cap, p)
                results["paper_rule_best_val"] = {"metrics": m, "episodes": ep}
                del states
                rec = {"backbone": args.backbone, "treatment": tr, "held_out": fold, "seed": seed, "fold": fold,
                       "pos_weight_mode": args.pw, "val_mode": args.val,
                       "training": info, "checkpoints": results, "known_limits": LIMITS}
                (out / name).write_text(json.dumps(rec, indent=1))
                a = m["auroc_episode"]
                a50 = results["epoch50"]["metrics"]["auroc_episode"]
                print(f"{tr:12s} {fold:15s} seed {seed} {args.pw:10s} {args.val:11s} "
                      f"AUROC paper rule {a if a is None else round(a, 3)} | epoch 50 {a50 if a50 is None else round(a50, 3)} | "
                      f"best epoch {info['best_epoch_paper_rule']:2d} | {info['train_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
