#!/usr/bin/env bash
#SBATCH --job-name=ms-base-fnd-1ep
#SBATCH --partition=mhan0035
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/home/mingfeihangroup/xiaoming/projects/OpenWAM
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
root="${OPENWAM_PROJECT:-/home/mingfeihangroup/xiaoming/projects/OpenWAM}"
code="$root/.experiments/maniskill_baseline_foundation_1epoch_20261114"
export MANISKILL_FOUNDATION_CKPT="/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors"
export MANISKILL_ARCHIVE_MANIFEST="$root/datasets/maniskill_train16k_rgb_only_20261107/manifest.ready.json"
export MANISKILL_BASELINE_ARCHIVE_OUTPUT="$root/outputs/maniskill_baseline/foundation_colorjitter_1epoch_job${SLURM_JOB_ID:-check}/runs"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_WARM_POOL=0 HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
export TORCH_EXTENSIONS_DIR="$code/.cache/torch_extensions" TRITON_CACHE_DIR="$code/.cache/triton"
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS
cd "$code"
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
  exec "$root/.venv/bin/python" scripts/train_maniskill_archive_baseline_slurm.py --config-name=train_maniskill_archive_baseline_1epoch --cfg job --resolve
fi
exec srun --ntasks=1 --kill-on-bad-exit=1 "$root/.venv/bin/python" -m torch.distributed.run \
  --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
  scripts/train_maniskill_archive_baseline_slurm.py --config-name=train_maniskill_archive_baseline_1epoch
