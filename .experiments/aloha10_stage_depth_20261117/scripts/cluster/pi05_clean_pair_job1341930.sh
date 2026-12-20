#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
report="$root/outputs/pi05_clean_pair/job${SLURM_JOB_ID}"
mkdir -p "$report"
export PI05_PIPER_REPORT="$report/piper5epoch" PI05_MANISKILL_REPORT="$report/maniskill2epoch"
bash "$root/scripts/cluster/pi05_clean_piper5ep.sh"
bash "$root/scripts/cluster/pi05_clean_maniskill2ep_job1339462.sh"
echo complete > "$report/current_stage.txt"
