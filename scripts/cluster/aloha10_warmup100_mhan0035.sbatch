#!/usr/bin/env bash
#SBATCH --job-name=aloha-warm100
#SBATCH --partition=mhan0035
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=2-12:00:00
#SBATCH --chdir=/home/mingfeihangroup/xiaoming/projects/OpenWAM
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
exec srun --input=none -N1 -n1 -c24 --gres=gpu:4 --unbuffered \
  "$PWD/.venv/bin/python" "$PWD/.experiments/aloha10_warmup100_20261119/scripts/cluster/aloha10_warmup100_sequence.py"
