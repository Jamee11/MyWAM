#!/usr/bin/env bash
set -euo pipefail
project_root="${OPENWAM_PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
code_root="${OPENWAM_CODE:-$project_root/.experiments/piper_midtrain56892_guide_1epoch_job1331386_20261112}"
python_bin="${OPENWAM_PYTHON:-$project_root/.venv/bin/python}"
cd "$code_root"
export PIPER_ARCHIVE_MANIFEST="$project_root/datasets/piper_train_rgb_only_20261110/manifest.ready.json"
export PIPER_MIDTRAIN_CKPT="$project_root/checkpoints/maniskill_midtrain56892/checkpoint_step_56892.safetensors"
export PIPER_ARCHIVE_OUTPUT="${PIPER_ARCHIVE_OUTPUT:-$project_root/outputs/piper_sidecar/midtrain56892_guide_1epoch_job${SLURM_JOB_ID:-manual}/runs}"
export PIPER_DIRECT_START=1
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export HF_HOME="$project_root/.cache/huggingface" TORCH_EXTENSIONS_DIR="$code_root/.cache/torch_extensions" TRITON_CACHE_DIR="$code_root/.cache/triton"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_WARM_POOL=0 HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
  exec "$python_bin" scripts/train_piper_archive_patchwam.py --config-name=train_piper_midtrain56892_grounded_1epoch --cfg job --resolve "$@"
fi
exec "$python_bin" -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
  scripts/train_piper_archive_patchwam.py --config-name=train_piper_midtrain56892_grounded_1epoch "$@"
