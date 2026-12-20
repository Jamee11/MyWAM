#!/usr/bin/env bash
set -euo pipefail
project_root="${OPENWAM_PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
stage="${1:?Choose foundation_warmup1k or midtrain56892}"
shift
case "$stage" in
  foundation_warmup1k)
    export MANISKILL_INIT_CKPT="$project_root/transfers/1112-maniskill-2epoch-guide/payload/unused_clean_warmup1k/checkpoint_step_1000.safetensors" ;;
  midtrain56892)
    export MANISKILL_INIT_CKPT="$project_root/checkpoints/maniskill_midtrain56892/checkpoint_step_56892.safetensors" ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
export MANISKILL_ARCHIVE_MANIFEST="$project_root/datasets/maniskill_train16k_rgb_only_20261107/manifest.pick_pull_push_train_20261113.json"
export MANISKILL_ARCHIVE_OUTPUT="$project_root/outputs/maniskill_sidecar/three_task_init_ablation_job${SLURM_JOB_ID:-manual}/$stage/runs"
code="$project_root/.experiments/maniskill_three_task_init_ablation_20261113"
cd "$code"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_WARM_POOL=0 HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
export TORCH_EXTENSIONS_DIR="$code/.cache/torch_extensions" TRITON_CACHE_DIR="$code/.cache/triton"
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS
python_bin="$project_root/.venv/bin/python"
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
  exec "$python_bin" scripts/train_maniskill_archive_patchwam.py --config-name=train_maniskill_three_task_init_ablation_2epochs --cfg job --resolve "$@"
fi
exec "$python_bin" -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
  scripts/train_maniskill_archive_patchwam.py --config-name=train_maniskill_three_task_init_ablation_2epochs "$@"
