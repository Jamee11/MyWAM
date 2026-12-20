#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
report="$root/outputs/a100_wam_speed_job1339462"
mkdir -p "$report"
echo waiting_for_benchmark_deployment > "$root/outputs/maniskill_clean_pair/job1339462/current_stage.txt"
while [[ ! -f "$report/DEPLOYMENT_READY.json" ]]; do sleep 5; done
echo inference_benchmark > "$root/outputs/maniskill_clean_pair/job1339462/current_stage.txt"
exec "$root/.venv/bin/python" "$root/scripts/cluster/benchmark_job1339462.py"
