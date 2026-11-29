#!/bin/bash
# Fold stage of the Nov-2026 LOO rerun, split across workers that share one
# loo_data/ (needs the --loo-folds option in run_safety_predictor.py).
# Launch after all nine loo_data/*.npz exist and the main --loo process has
# been stopped:   bash /root/run_folds.sh
# Each worker trains its folds (frozen ResNet-18, 50 epochs) and evaluates
# 10 episodes x 5 budgets on the held-out family. Then run_finish.sh.
# The environment is exported inside the per-worker wrapper because a tmux
# session started from this script did not inherit PYTHONPATH.
cat > /root/fold_worker.sh <<'W'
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
  --eval-episodes 10 --skip-collect --output-dir results/loo_analysis_frozen --loo-folds "$@"
echo FOLD_WORKER_EXIT=$?
W
chmod +x /root/fold_worker.sh
i=0
for folds in "fingerprint glare" "rain gaussian_noise" "jpeg motion_blur" "defocus_blur dust_camera" "low_light"; do
  i=$((i+1))
  tmux new-session -d -s "f$i" "bash /root/fold_worker.sh $folds > /root/fold_$i.log 2>&1"
done
tmux ls
