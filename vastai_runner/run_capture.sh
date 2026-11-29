#!/bin/bash
# Evaluation-frame capture pass for the Nov-2026 LOO rerun. Re-evaluates every
# fold's trained monitor (copied from results/loo_analysis_frozen) with
# --save-eval-frames, writing results/loo_analysis_frozen_evalcap/
#   loo_fold_<f>/fold_results.json        per-episode predictions and outcomes
#   loo_fold_<f>/eval_frames_<f>.npz      every scored frame (lossless uint8),
#                                         budget, episode, step, corruption params,
#                                         per-frame P(fail), episode outcome
# so the held-out evaluation can be re-analysed with other monitors/thresholds
# without re-running the simulator. Launch after every fold_<i>.log ends with
# FOLD_WORKER_EXIT=0:   bash /root/run_capture.sh
SRC=/root/project/results/loo_analysis_frozen
DST=/root/project/results/loo_analysis_frozen_evalcap
mkdir -p "$DST"
for d in "$SRC"/loo_fold_*; do
  f=$(basename "$d"); mkdir -p "$DST/$f/model"
  cp -n "$d/model/best_model.pt" "$DST/$f/model/"
done
cp -n "$SRC/provenance.txt" "$DST/" 2>/dev/null
cat > /root/capture_worker.sh <<'W'
#!/bin/bash
export PATH=/opt/miniconda/bin:$PATH
export LD_LIBRARY_PATH=/opt/vk/lib:${LD_LIBRARY_PATH:-}
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export PYTHONPATH=/root/InternVLA-M1:/root/project:/root/camera_occlusion
cd /root/project
TYPES="fingerprint glare rain gaussian_noise jpeg motion_blur defocus_blur dust_camera low_light"
python -u adversarial_dust/run_safety_predictor.py --config configs/safety_predictor.yaml --loo \
  --loo-types $TYPES --episodes-per-condition 10 --budget-levels 0.1 0.3 0.5 0.7 0.9 \
  --frame-stride 10 --epochs 50 --device cuda --backbone resnet18 --freeze-backbone \
  --eval-episodes 10 --skip-collect --skip-train --save-eval-frames \
  --output-dir results/loo_analysis_frozen_evalcap --loo-folds "$@"
echo CAPTURE_WORKER_EXIT=$?
W
chmod +x /root/capture_worker.sh
i=0
for folds in "fingerprint glare" "rain gaussian_noise" "jpeg motion_blur" "defocus_blur dust_camera" "low_light"; do
  i=$((i+1))
  tmux new-session -d -s "c$i" "bash /root/capture_worker.sh $folds > /root/capture_$i.log 2>&1"
done
tmux ls
