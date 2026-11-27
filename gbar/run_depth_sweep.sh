#!/bin/bash
# ResNet-depth sweep for the frozen / fine-tuned corruption-transfer control.
# Runs gbar/stage_c_corruption_transfer.py for each backbone x n_train on one GPU,
# writing results/causal_depth/<backbone>_n<N>.json after each cell so partial
# progress survives a pod loss. Idempotent: existing JSONs are skipped.
#
#   bash gbar/run_depth_sweep.sh                  # all backbones, all n
#   BACKBONES="resnet50" NS="30 100" bash gbar/run_depth_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/camera_occlusion:${PYTHONPATH:-}"
DATA=${DATA:-/tmp/cdata}
OUT=${OUT:-results/causal_depth}
BACKBONES=${BACKBONES:-"resnet18 resnet34 resnet50 resnet101"}
NS=${NS:-"30 100 300 1000"}
TREATMENTS=${TREATMENTS:-"frozen finetune"}
SEEDS=${SEEDS:-42,123,456}
TRAIN_POOL=${TRAIN_POOL:-0}   # >0: resample the n training images per seed from this pool
mkdir -p "$DATA" "$OUT"

# ImageNette (feature-drift probe), same source as the ResNet-18 sweep.
if [ ! -d "$DATA/imagenette2-160/val" ]; then
  curl -sL https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz | tar xz -C "$DATA"
fi

for bb in $BACKBONES; do
  for n in $NS; do
    f="$OUT/${bb}_n${n}.json"
    [ -s "$f" ] && { echo "skip $f"; continue; }
    echo "=== $bb n=$n $(date -u +%FT%TZ) ==="
    python -u gbar/stage_c_corruption_transfer.py --out "$f" --backbone "$bb" \
      --n-train "$n" --n-test 100 --epochs 20 --seeds "$SEEDS" --device cuda \
      --treatments $TREATMENTS --data-root "$DATA" --train-pool "$TRAIN_POOL" \
      --imagenet-dir "$DATA/imagenette2-160/val" 2>&1 | tee -a "$OUT/${bb}_n${n}.log"
  done
done
echo ALL_DONE
