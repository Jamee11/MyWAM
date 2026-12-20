#!/usr/bin/env bash
# Policy on physical GPU7, T5 on physical GPU2 by default.
# Usage: MODEL_GPU_ID=7 TEXT_GPU_ID=2 PORT=5901 bash benchmarks/real_robot/piper/start_piper21200_split_flask.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

MODEL_GPU_ID="${MODEL_GPU_ID:-7}"
TEXT_GPU_ID="${TEXT_GPU_ID:-2}"
if [[ "$MODEL_GPU_ID" == "$TEXT_GPU_ID" ]]; then
  echo 'MODEL_GPU_ID and TEXT_GPU_ID must refer to different GPUs' >&2
  exit 1
fi
export GPU_ID="$MODEL_GPU_ID,$TEXT_GPU_ID"
exec bash benchmarks/real_robot/piper/start_piper21200_flask.sh \
  --split-text-encoder --wait-for-capacity "$@"
