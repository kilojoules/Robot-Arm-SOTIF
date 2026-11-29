#!/bin/bash
# Nov-2026 rerun of the frozen-ResNet-18 LOO (paper settings) to recover the
# per-episode, per-fold data, plus a clean-condition reference and a
# 50-episode evaluation pass. Stages drop sentinels so results can be pulled
# incrementally:
#   /root/STAGE1_DONE  frozen LOO (paper settings)      -> /root/loo_frozen.tar.gz
#   /root/STAGE2_DONE  clean reference                  -> /root/loo_clean.tar.gz
#   /root/DONE         eval-50 pass                     -> /root/loo_eval50.tar.gz
#   /root/FAILED       any stage failed (earlier tarballs preserved)
exec > /root/run_loo_rerun.log 2>&1
set -x
export PATH=/opt/miniconda/bin:$PATH
# conda-forge Vulkan loader + runtime libs installed by slim_setup.sh; svulkan2
# segfaults at renderer creation without them on the nvidia/vulkan:1.3-470 image
export LD_LIBRARY_PATH=/opt/vk/lib:${LD_LIBRARY_PATH:-}

# 1) environment (slim: no jax/tf/octo) + SimplerEnv render gate
[ -f /root/SLIM_RENDER_OK ] || bash /root/slim_setup.sh
if [ ! -f /root/SLIM_RENDER_OK ]; then echo RENDER_FAILED_AT_SETUP; touch /root/FAILED; exit 1; fi
export VK_ICD_FILENAMES=$(find /usr/share/vulkan /etc/vulkan -name 'nvidia_icd*.json' 2>/dev/null | head -1)
export PYTHONPATH=/root/InternVLA-M1:/root/project:/root/camera_occlusion:$PYTHONPATH
sed -i 's/attn_implementation="flash_attention_2"/attn_implementation="sdpa"/' \
    /root/InternVLA-M1/InternVLA/model/modules/vlm/QWen2_5.py
find /root/InternVLA-M1 -name '*.pyc' -delete 2>/dev/null || true

# project at the commit that launched this run (slim_setup clones main)
cd /root/project && git pull -q || true
mkdir -p /root/project/results/loo_analysis_frozen
( nvidia-smi; pip freeze; git -C /root/project rev-parse HEAD ) > /root/project/results/loo_analysis_frozen/provenance.txt 2>&1

# 2) policy server
cd /root/InternVLA-M1
PYTHONPATH=/root/InternVLA-M1 nohup python deployment/model_server/server_policy_M1.py \
    --ckpt_path /root/internvla_m1_ckpt/checkpoints/steps_50000_pytorch_model.pt \
    --port 10093 --use_bf16 > /root/server.log 2>&1 &
ready=0
for i in $(seq 1 120); do
    if python -c "import socket;socket.create_connection(('localhost',10093),2)" 2>/dev/null; then ready=1; break; fi
    sleep 10
done
if [ "$ready" != 1 ]; then echo SERVER_NOT_READY; tail -60 /root/server.log; touch /root/FAILED; exit 1; fi
echo SERVER_READY

cd /root/project
TYPES="fingerprint glare rain gaussian_noise jpeg motion_blur defocus_blur dust_camera low_light"
COMMON="--config configs/safety_predictor.yaml --loo --loo-types $TYPES --episodes-per-condition 10 --budget-levels 0.1 0.3 0.5 0.7 0.9 --frame-stride 10 --epochs 50 --device cuda --backbone resnet18 --freeze-backbone"

# 3) STAGE 1: frozen LOO, paper settings (10 eval episodes per budget)
python -u adversarial_dust/run_safety_predictor.py $COMMON --eval-episodes 10 \
    --output-dir results/loo_analysis_frozen
rc=$?
tar czf /root/loo_frozen.tar.gz -C /root/project results/loo_analysis_frozen
ls -l /root/loo_frozen.tar.gz
if [ $rc -ne 0 ]; then echo "STAGE1_FAILED rc=$rc"; touch /root/FAILED; exit 1; fi
touch /root/STAGE1_DONE; echo STAGE1_DONE

# 4) STAGE 2: clean-condition reference scored by every fold monitor
python -u /root/clean_eval.py --config configs/safety_predictor.yaml \
    --loo-dir results/loo_analysis_frozen --episodes 20 --frame-stride 10 \
    --out results/loo_analysis_frozen/clean_reference.json
rc=$?
tar czf /root/loo_clean.tar.gz -C /root/project results/loo_analysis_frozen/clean_reference.json 2>/dev/null
if [ $rc -ne 0 ]; then echo "STAGE2_FAILED rc=$rc (stage 1 preserved)"; touch /root/FAILED; exit 1; fi
touch /root/STAGE2_DONE; echo STAGE2_DONE

# 5) STAGE 3: 50 eval episodes per budget, same trained fold models, separate dir
rm -rf results/loo_analysis_frozen_eval50
cp -r results/loo_analysis_frozen results/loo_analysis_frozen_eval50
python -u adversarial_dust/run_safety_predictor.py $COMMON --eval-episodes 50 \
    --skip-collect --skip-train --output-dir results/loo_analysis_frozen_eval50
rc=$?
tar czf /root/loo_eval50.tar.gz -C /root/project --exclude='loo_data' --exclude='training_data.npz' \
    results/loo_analysis_frozen_eval50
ls -l /root/loo_eval50.tar.gz
if [ $rc -ne 0 ]; then echo "STAGE3_FAILED rc=$rc"; touch /root/FAILED; exit 1; fi
touch /root/DONE; echo ALL_DONE
