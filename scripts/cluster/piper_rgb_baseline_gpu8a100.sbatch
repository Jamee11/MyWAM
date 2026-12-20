#!/usr/bin/env bash
#SBATCH --job-name=openwam-piper-baseline2ep
#SBATCH --partition=GPU-8A100
#SBATCH --qos=gpu_8a100
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
project_root="${OPENWAM_PROJECT:-/home/mingfeihangroup/xiaoming/projects/OpenWAM}"
cd "${OPENWAM_CODE:?Use the verified isolated snapshot}"
export PIPER_ARCHIVE_MANIFEST="$project_root/datasets/piper_train_rgb_only_20261110/manifest.ready.json"
export PIPER_FOUNDATION_CKPT=/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors
export PIPER_BASELINE_OUTPUT="$project_root/outputs/piper_baseline/full_train_rgb_job${SLURM_JOB_ID}/runs"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_WARM_POOL=0 HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
export TORCH_EXTENSIONS_DIR="$PWD/.cache/torch_extensions" TRITON_CACHE_DIR="$PWD/.cache/triton"
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS CHECK_ONLY
[[ -f "$project_root/transfers/piper_baseline_rgb_train_20261110/READY.json" ]]
exec srun --ntasks=1 --kill-on-bad-exit=1 "$project_root/.venv/bin/python" -m torch.distributed.run \
 --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
 scripts/cluster/train_piper_baseline_metrics.py --config-name=train_piper_rgb_baseline_gpu8a100_2epochs
