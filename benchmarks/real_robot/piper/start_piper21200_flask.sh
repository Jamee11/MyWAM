#!/usr/bin/env bash
# Usage: GPU_ID=0 PORT=5901 bash benchmarks/real_robot/piper/start_piper21200_flask.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

CKPT="$PWD/outputs/piper_sidecar/targeted8_grounding_guide_patchwam_gasfix_10epochs_20261108T090129Z/attempts/001/runs/2026-11-08_18-39-06/checkpoint_step_21200.safetensors"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
TOKEN_FILE="${TOKEN_FILE:-$PWD/outputs/real_robot/deploy_20261104/api_token}"
RECORD_DIR="${RECORD_DIR:-$PWD/outputs/real_robot/piper21200_grounding_guide_flask/inference_records}"
SERVER_LOG="${SERVER_LOG:-$PWD/outputs/real_robot/piper21200_grounding_guide_flask/server.log}"

for file in "$CKPT" "$(dirname "$CKPT")/config.yaml" "$(dirname "$CKPT")/normalization_stats.npy" "$(dirname "$CKPT")/relational_sidecar_contract.json" "$TOKEN_FILE"; do
  if [[ ! -r "$file" ]]; then
    echo "Missing or unreadable file: $file" >&2
    exit 1
  fi
done

mkdir -p "$(dirname "$SERVER_LOG")"
exec > >(tee -a "$SERVER_LOG") 2>&1
printf 'Server log: %s\n' "$SERVER_LOG"

export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export PYTHONPATH="$PWD/outputs/real_robot/http_deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

exec "$PYTHON_BIN" -u benchmarks/real_robot/piper/serve_piper_flask.py \
  --checkpoint "$CKPT" \
  --host 0.0.0.0 --port "${PORT:-5901}" \
  --token-file "$TOKEN_FILE" \
  --record-dir "$RECORD_DIR" \
  --min-free-gib 0 "$@"
