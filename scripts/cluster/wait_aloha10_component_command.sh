#!/usr/bin/env bash
set -uo pipefail
root="/home/mingfeihangroup/xiaoming/projects/OpenWAM"
slot="${1:?slot name}"
report="$root/outputs/aloha10_component_ablation/slots/${SLURM_JOB_ID}"
mkdir -p "$report"
command="$root/scripts/cluster/aloha10_component_${slot}_command.sh"
echo "waiting_for_editable_command $command" > "$report/current_stage.txt"
while [[ ! -f "$command" ]]; do sleep 30; done
echo "running $command" > "$report/current_stage.txt"
bash "$command" </dev/null > "$report/train.log" 2>&1
result=$?
printf '{"returncode":%s}\n' "$result" > "$report/exit.json"
echo "idle_allocation_retained" > "$report/current_stage.txt"
