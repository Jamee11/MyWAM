#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec srun --input=none --overlap -N1 -n1 -c24 --gres=gpu:4 --unbuffered \
  "$root/.venv/bin/python" "$root/.experiments/aloha10_components_20261118/scripts/cluster/aloha10_component_sequence.py" no_relation_tokens no_plan_tokens
