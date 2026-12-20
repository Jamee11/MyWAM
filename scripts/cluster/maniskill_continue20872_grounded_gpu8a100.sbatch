#!/usr/bin/env bash
#SBATCH --job-name=openwam-ms-guide1ep
#SBATCH --partition=GPU-8A100
#SBATCH --qos=gpu_8a100
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
project_root="${OPENWAM_PROJECT:-/home/mingfeihangroup/xiaoming/projects/OpenWAM}"
cd "$project_root"
if [[ -n "${OPENWAM_CLUSTER_SETUP:-}" ]]; then source "$OPENWAM_CLUSTER_SETUP"; fi
python_bin="${OPENWAM_VENV:-$project_root/.venv}/bin/python"
export MANISKILL_ARCHIVE_MANIFEST="$project_root/datasets/maniskill_train16k_rgb_only_20261107/manifest.ready.json"
export MANISKILL_INIT_CKPT="$project_root/checkpoints/maniskill_source20872/checkpoint_step_20872.safetensors"
export MANISKILL_ARCHIVE_OUTPUT="$project_root/outputs/maniskill_sidecar/continue20872_grounded_job${SLURM_JOB_ID}/runs"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_WARM_POOL=0 HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS
cd "${OPENWAM_CODE:?Use the isolated validated ManiSkill snapshot}"
export TORCH_EXTENSIONS_DIR="$PWD/.cache/torch_extensions" TRITON_CACHE_DIR="$PWD/.cache/triton"
[[ -f "$project_root/transfers/maniskill_midtrain56892_grounded_20261108/READY.json" ]]
echo "Job=$SLURM_JOB_ID node=$(hostname); source=$MANISKILL_INIT_CKPT; manifest=$MANISKILL_ARCHIVE_MANIFEST; fresh optimizer, Grounding Guide joint1epoch"
nvidia-smi --query-gpu=name,memory.total --format=csv
exec srun --ntasks=1 --kill-on-bad-exit=1 "$python_bin" -m torch.distributed.run \
  --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
  scripts/train_maniskill_archive_patchwam.py --config-name=train_maniskill_continue20872_grounded_1epoch
