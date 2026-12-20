#!/usr/bin/env bash
set -euo pipefail
wam="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
root="$(dirname "$wam")/openpi"
if [[ "${SLURM_JOB_ID:-}" == 1339462 ]]; then
  exec bash "$wam/scripts/cluster/job1339462_benchmark_command.sh"
fi
cd "$root"
source setup_reports/environment.sh
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=.95
unset PYTHONHOME PYTHONPATH JAX_PLATFORMS XLA_PYTHON_CLIENT_MEM_FRACTION PI05_PREDECESSOR_MARKER PI05_MICROBATCH_TUNING_REPORT
out="${PI05_MANISKILL_REPORT:-$wam/outputs/maniskill_clean_pair/job${SLURM_JOB_ID:-1339462}}"
mkdir -p "$out"
echo pi05_clean_maniskill > "$out/current_stage.txt"
"$root/.venv/bin/python" examples/openwam/train_weights_only_accum.py \
  --gradient-accumulation-steps 4 --embodiment maniskill \
  --manifest "$wam/datasets/maniskill_train16k_rgb_only_20261107/manifest.clean4000_train_20261109.json" \
  --checkpoint "$root/checkpoints/pi05_base" \
  --stats-dir "$root/assets/openwam_pi05/maniskill_clean4000_20261116" \
  --exp-name clean_maniskill_2epoch_job${SLURM_JOB_ID}_weights_only \
  --batch-size 256 --fsdp-devices 4 --num-train-steps 5208 --num-workers 8 \
  --save-interval 5000 --peak-lr 2.5e-5 --checkpoint-base-dir "$root/checkpoints/finetune" \
  > "$out/pi05_clean_maniskill.log" 2>&1
"$root/.venv/bin/python" - "$root" "$SLURM_JOB_ID" <<'PY'
import sys
from pathlib import Path
from orbax.checkpoint import utils
p=Path(sys.argv[1])/f'checkpoints/finetune/pi05_openwam_maniskill/clean_maniskill_2epoch_job{sys.argv[2]}_weights_only/5207'
assert utils.is_checkpoint_finalized(p) and (p/'params').is_dir() and (p/'assets').is_dir(),p
assert not (p/'train_state').exists(),p
PY
echo complete > "$out/current_stage.txt"
