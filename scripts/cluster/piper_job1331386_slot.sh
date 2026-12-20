#!/usr/bin/env bash
set -euo pipefail
project_root="${OPENWAM_PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
launch="$project_root/scripts/cluster/launch_piper_midtrain56892_guide_1epoch.sh"
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
  exec bash "$launch" "$@"
fi
export OPENWAM_CODE="$project_root/.experiments/piper_midtrain56892_guide_1epoch_job1331386_20261112"
export PIPER_ARCHIVE_OUTPUT="$project_root/outputs/piper_sidecar/midtrain56892_guide_1epoch_job${SLURM_JOB_ID}/runs"
logs="$project_root/outputs/piper_sidecar/midtrain56892_guide_1epoch_job${SLURM_JOB_ID}/launch"
mkdir -p "$logs"
printf 'Piper slot: job=%s node=%s start=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(date --iso-8601=seconds)"
status=0
srun --ntasks=1 --cpus-per-task=24 --gres=gpu:4 --kill-on-bad-exit=1 \
  bash "$launch" "$@" > "$logs/default_train.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$logs/default_exit_code.txt"
echo "Training step ended with status=$status; keeping allocation for manual restart until its original deadline."
exec sleep infinity
