#!/usr/bin/env bash
set -euo pipefail
root="${OPENWAM_PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
variant=full
case "$variant" in full|shallow|middle|deep|baseline) ;; *) echo "Unknown variant: $variant" >&2; exit 2;; esac
code="$root/.experiments/aloha10_stage_depth_20261117"
cluster_base="$(dirname "$(dirname "$root")")"
export ALOHA10_VARIANT="$variant"
export ALOHA10_MANIFEST="$cluster_base/datasets/robotwin2_official_clean_ea_rsig_v3_4350_wrist020_schema5_20261015/openwam_sidecar/aloha50/manifest.ready.json"
export ALOHA10_FOUNDATION="$cluster_base/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model"
export ALOHA10_OUTPUT="$root/outputs/aloha10_component_ablation/job${SLURM_JOB_ID}/no_aux/runs"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_WARM_POOL=0
export TORCH_EXTENSIONS_DIR="$code/.cache/torch_extensions" TRITON_CACHE_DIR="$code/.cache/triton"
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS EA_PREDECESSOR_DONE_FILE OPENWAM_PAIR_SIDECAR_ONLY
cd "$code"
python="$root/.venv/bin/python"
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
  exec "$python" scripts/cluster/train_aloha10_stage_metrics.py --config-name="train_aloha10_stage_${variant}_5epochs" model.architecture.relational_sidecar.aux_loss_scale=0.0 --cfg job --resolve
fi
[[ ! -e "$ALOHA10_OUTPUT" ]] || { echo "Inspect existing run before retry: $ALOHA10_OUTPUT" >&2; exit 2; }
exec "$python" -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc_per_node=4 \
 scripts/cluster/train_aloha10_stage_metrics.py --config-name="train_aloha10_stage_${variant}_5epochs" model.architecture.relational_sidecar.aux_loss_scale=0.0
