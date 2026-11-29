#!/bin/bash
# Final stage of the Nov-2026 LOO rerun: clean reference + tarball + sentinel.
# Run after every capture_<i>.log ends with CAPTURE_WORKER_EXIT=0.
exec > /root/run_finish.log 2>&1
set -x
export PATH=/opt/miniconda/bin:$PATH
export LD_LIBRARY_PATH=/opt/vk/lib:${LD_LIBRARY_PATH:-}
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export PYTHONPATH=/root/InternVLA-M1:/root/project:/root/camera_occlusion
cd /root/project
ls results/loo_analysis_frozen/loo_fold_*/fold_results.json | wc -l
ls results/loo_analysis_frozen_evalcap/loo_fold_*/eval_frames_*.npz | wc -l
python -u /root/clean_eval.py --config configs/safety_predictor.yaml \
    --loo-dir results/loo_analysis_frozen --episodes 20 --frame-stride 10 \
    --out results/loo_analysis_frozen/clean_reference.json
rc=$?
# per-fold training_data.npz (2 GB each) is a concatenation of loo_data/*.npz: excluded
tar czf /root/loo_frozen.tar.gz -C /root/project --exclude='training_data.npz' \
    results/loo_analysis_frozen results/loo_analysis_frozen_evalcap
ls -l /root/loo_frozen.tar.gz; tar tzf /root/loo_frozen.tar.gz | wc -l
if [ $rc -ne 0 ]; then echo "CLEAN_FAILED rc=$rc"; touch /root/FAILED; exit 1; fi
touch /root/DONE; echo ALL_DONE
