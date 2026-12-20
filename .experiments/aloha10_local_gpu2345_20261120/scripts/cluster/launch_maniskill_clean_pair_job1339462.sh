#!/usr/bin/env bash
set -euo pipefail
root="${OPENWAM_PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
code="$root/.experiments/maniskill_clean_pair_20261114"
export MANISKILL_ARCHIVE_MANIFEST="$root/datasets/maniskill_train16k_rgb_only_20261107/manifest.clean4000_train_20261109.json"
export MANISKILL_INIT_CKPT="$root/checkpoints/maniskill_foundation_clean_warmup1k/checkpoint_step_1000.safetensors"
export MANISKILL_FOUNDATION_CKPT="/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors"
out="$root/outputs/maniskill_clean_pair/job${SLURM_JOB_ID:-1339462}"
export MANISKILL_ARCHIVE_OUTPUT="$out/sidecar_guide/runs"
export MANISKILL_BASELINE_ARCHIVE_OUTPUT="$out/baseline_colorjitter/runs"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_WARM_POOL=0 HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
export TORCH_EXTENSIONS_DIR="$code/.cache/torch_extensions" TRITON_CACHE_DIR="$code/.cache/triton"
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS
cd "$code"
mkdir -p "$out"
python="$root/.venv/bin/python"
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
  exec "$python" scripts/train_maniskill_archive_patchwam.py --config-name=train_maniskill_clean_sidecar_guide_2epochs --cfg job --resolve
fi
echo "Clean: Foundation warmup1K Sidecar Guide PatchWAM2epochs; sidecar_only=${OPENWAM_PAIR_SIDECAR_ONLY:-0}"
echo sidecar_guide > "$out/current_stage.txt"
"$python" -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
  scripts/train_maniskill_archive_patchwam.py --config-name=train_maniskill_clean_sidecar_guide_2epochs \
  > "$out/sidecar_guide.log" 2>&1
"$python" - "$out/sidecar_guide/runs" <<'PY'
import sys
from pathlib import Path
from openwam.train.utils.checkpointing import manage_checkpoints
files=list(Path(sys.argv[1]).glob('*/checkpoint_step_10420.safetensors'))
assert len(files)==1 and files[0].stat().st_size==24862363126,files
manage_checkpoints(str(files[0].parent),1)
PY
if [[ "${OPENWAM_PAIR_SIDECAR_ONLY:-0}" == 1 ]]; then
  echo complete > "$out/current_stage.txt"
  exit 0
fi
# The running shell reads this job-specific continuation after its active trainer exits.
if [[ "${SLURM_JOB_ID:-}" == 1339462 ]]; then
  exec bash "$root/scripts/cluster/pi05_clean_maniskill2ep_job1339462.sh"
fi
echo baseline_colorjitter > "$out/current_stage.txt"
"$python" -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
  scripts/train_maniskill_archive_baseline_slurm.py --config-name=train_maniskill_clean_baseline_2epochs \
  > "$out/baseline_colorjitter.log" 2>&1
"$python" - "$out/baseline_colorjitter/runs" <<'PY'
import sys
from pathlib import Path
from openwam.train.utils.checkpointing import manage_checkpoints
files=list(Path(sys.argv[1]).glob('*/checkpoint_step_5210.safetensors'))
assert len(files)==1 and files[0].stat().st_size==24813767464,files
manage_checkpoints(str(files[0].parent),1)
PY
echo complete > "$out/current_stage.txt"
