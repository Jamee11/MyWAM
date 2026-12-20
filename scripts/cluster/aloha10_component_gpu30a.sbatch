#!/usr/bin/env bash
#SBATCH --job-name=aloha-ablate30a
#SBATCH --partition=GPU-8A100
#SBATCH --qos=gpu_8a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=1-06:00:00
#SBATCH --chdir=/home/mingfeihangroup/xiaoming/projects/OpenWAM
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
printf 'Debug allocation: job=%s node=%s started=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(date --iso-8601=seconds)"
printf 'Connect from login node: srun --jobid=%s -N1 -n1 -c24 --gres=gpu:4 --pty bash -l\n' "$SLURM_JOB_ID"
# Keep the allocation independent of interactive shells and training child processes.
bash /home/mingfeihangroup/xiaoming/projects/OpenWAM/scripts/cluster/wait_aloha10_component_command.sh gpu30a &
exec sleep infinity
