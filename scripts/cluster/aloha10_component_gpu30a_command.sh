#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export ALOHA10_COMPONENT_CODE="$root/.experiments/aloha10_backbone_aux_20261119"
exec srun --input=none --overlap -N1 -n1 -c24 --gres=gpu:4 --unbuffered \
  "$root/.venv/bin/python" "$ALOHA10_COMPONENT_CODE/scripts/cluster/aloha10_component_sequence.py" guide_on backbone_aux_only
