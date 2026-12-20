#!/usr/bin/env bash
#SBATCH --job-name=openwam-ms-clean-guide5ep
#SBATCH --partition=mhan0035
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
project_root="${OPENWAM_PROJECT:-/home/mingfeihangroup/xiaoming/projects/OpenWAM}"
if [[ -n "${OPENWAM_CLUSTER_SETUP:-}" ]]; then source "$OPENWAM_CLUSTER_SETUP"; fi
python_bin="${OPENWAM_VENV:-$project_root/.venv}/bin/python"
cd "${OPENWAM_CODE:?Use the isolated validated ManiSkill snapshot}"
export MANISKILL_ARCHIVE_MANIFEST="$project_root/datasets/maniskill_train16k_rgb_only_20261107/manifest.clean4000_train_20261109.json"
export MANISKILL_INIT_CKPT="/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors"
run_root="$project_root/outputs/maniskill_sidecar/foundation_clean_grounded_warmup1k_joint5ep_job${SLURM_JOB_ID}"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_WARM_POOL=0 HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
export TORCH_EXTENSIONS_DIR="$PWD/.cache/torch_extensions" TRITON_CACHE_DIR="$PWD/.cache/triton"
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS CHECK_ONLY
[[ -f "$MANISKILL_INIT_CKPT" && -f "$MANISKILL_ARCHIVE_MANIFEST" ]]
export MANISKILL_ARCHIVE_OUTPUT="$run_root/warmup/runs"
echo "Stage 1: Foundation + new Sidecar; 1000 optimizer updates, WAM updates delayed; Guide enabled"
srun --ntasks=1 --kill-on-bad-exit=1 "$python_bin" -m torch.distributed.run \
  --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
  scripts/train_maniskill_archive_patchwam.py --config-name=train_maniskill_foundation_clean_grounded_warmup1k
MANISKILL_INIT_CKPT=$("$python_bin" - "$run_root" <<'PY'
import sys
from pathlib import Path
paths = list((Path(sys.argv[1])/'warmup/runs').glob('*/checkpoint_step_1000.safetensors'))
assert len(paths) == 1, paths
assert paths[0].stat().st_size > 20_000_000_000
assert (paths[0].parent/'config.yaml').is_file()
print(paths[0])
PY
)
export MANISKILL_INIT_CKPT
export MANISKILL_ARCHIVE_OUTPUT="$run_root/joint/runs"
echo "Stage 2: weights-only $MANISKILL_INIT_CKPT; fresh optimizer, five full Clean epochs; Guide enabled"
exec srun --ntasks=1 --kill-on-bad-exit=1 "$python_bin" -m torch.distributed.run \
  --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
  scripts/train_maniskill_archive_patchwam.py --config-name=train_maniskill_foundation_clean_grounded_joint5epochs
