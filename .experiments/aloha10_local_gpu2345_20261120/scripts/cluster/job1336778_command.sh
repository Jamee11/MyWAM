#!/usr/bin/env bash
# Editable default for the existing pending allocation; do not cancel/resubmit it.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "$root/.venv/bin/python" "$root/scripts/cluster/aloha10_stage_sequence.py"
