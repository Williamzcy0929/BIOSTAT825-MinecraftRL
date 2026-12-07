#!/usr/bin/env bash
#SBATCH --job-name=endfight-smoke
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=dcc-h200-gpu-ferc-l-e36-9,dcc-h200-gpu-ferc-l-e36-1
#SBATCH --requeue
set -euo pipefail
ENDFIGHT_JOB=smoke
ENDFIGHT_NEEDS_GPU=1
source "${ENDFIGHT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/slurm/common.sh"
start_display
out="$ENDFIGHT_DATA/smoke/${SLURM_JOB_ID:-$(date +%s)}"
mkdir -p "$out"
"$PYTHON" -m endfight.envs probe --split train --limit 1 --output "$out/probe.jsonl"
args=(--arm R2 --seed 0 --device cuda --steps 32 --rollout 16 --validation-interval 0 --run-dir "$out/ppo")
"$PYTHON" -m endfight.train "${args[@]}" --stop-after-updates 1
"$PYTHON" -m endfight.train "${args[@]}" --resume
"$PYTHON" -m endfight.evaluate --run-dir "$out/ppo" --split validation --device cuda
