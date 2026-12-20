#!/usr/bin/env bash
#SBATCH --job-name=openwam-ms-mid-guide-state2ep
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
export MANISKILL_ARCHIVE_MANIFEST="$project_root/datasets/maniskill_train16k_rgb_only_20261107/manifest.ready.json"
export MANISKILL_INIT_CKPT="$project_root/checkpoints/maniskill_midtrain56892/checkpoint_step_56892.safetensors"
export MANISKILL_ARCHIVE_OUTPUT="$project_root/outputs/maniskill_sidecar/midtrain56892_grounded_fullstate_job${SLURM_JOB_ID}/runs"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_WARM_POOL=0 HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
export TORCH_EXTENSIONS_DIR="$PWD/.cache/torch_extensions" TRITON_CACHE_DIR="$PWD/.cache/triton"
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS CHECK_ONLY
[[ -f "$project_root/transfers/maniskill_midtrain_grounded_fullstate_20261109/READY.json" ]]
resume_args=()
if [[ -n "${MANISKILL_RESUME_RUN:-}" ]]; then
  [[ -f "$MANISKILL_RESUME_RUN/config.yaml" ]]
  resume_args=(training.finetune_ckpt_path=null "training.resume_ckpt_path=$MANISKILL_RESUME_RUN")
fi
echo "Midtrain56892 -> full ManiSkill train16K, Guide/PatchWAM, two epochs; full state each 5000 optimizer updates, keep latest one"
srun --ntasks=1 --kill-on-bad-exit=1 "$python_bin" -m torch.distributed.run \
  --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
  scripts/train_maniskill_archive_patchwam.py --config-name=train_maniskill_midtrain_grounded_fullstate_2epochs "${resume_args[@]}"
# The trainer writes final weights after its last periodic pruning pass.
"$python_bin" - <<'PY'
import os
from pathlib import Path
from openwam.train.utils.checkpointing import manage_checkpoints
if os.environ.get('MANISKILL_RESUME_RUN'):
    run = Path(os.environ['MANISKILL_RESUME_RUN']).resolve()
else:
    runs = list(Path(os.environ['MANISKILL_ARCHIVE_OUTPUT']).glob('*/config.yaml'))
    assert len(runs) == 1, runs
    run = runs[0].parent
manage_checkpoints(str(run), 1)
PY
