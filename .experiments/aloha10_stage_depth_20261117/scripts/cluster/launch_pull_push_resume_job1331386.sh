#!/usr/bin/env bash
set -euo pipefail
root=/home/mingfeihangroup/xiaoming/projects/OpenWAM
run="$root/outputs/maniskill_sidecar/pull_push_midtrain_1epoch_job1335509/runs/2026-11-14_01-49-57"
cd "$root/.experiments/sidecar_speed_then_pull_push_20261113"
export MANISKILL_ARCHIVE_MANIFEST="$root/datasets/maniskill_train16k_rgb_only_20261107/manifest.pull_push_train_20261113.json"
export MANISKILL_INIT_CKPT="$root/checkpoints/maniskill_midtrain56892/checkpoint_step_56892.safetensors"
export MANISKILL_ARCHIVE_OUTPUT="$root/outputs/maniskill_sidecar/pull_push_continuation_job1331386/runs"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HDF5_USE_FILE_LOCKING=FALSE
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS
args=(scripts/train_maniskill_archive_patchwam.py --config-name=train_maniskill_pull_push_midtrain_1epoch
 training.finetune_ckpt_path=null "training.resume_ckpt_path=$run" training.num_epochs=1)
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
 exec "$root/.venv/bin/python" "${args[@]}" --cfg job --resolve
fi
exec "$root/.venv/bin/python" -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nproc_per_node=4 "${args[@]}"
