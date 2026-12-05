#!/usr/bin/env bash
#SBATCH --job-name=endfight-train
#SBATCH --array=0-23%3
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@180
set -euo pipefail
ENDFIGHT_JOB=train_array
ENDFIGHT_NEEDS_GPU=1
source "${ENDFIGHT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/slurm/common.sh"
matrix_row
start_display
args=(--arm "$arm" --seed "$seed" --run-dir "$run" --device cuda)
if [[ -f "$run/checkpoints/latest.json" ]]; then args+=(--resume); fi
run_with_signals "$PYTHON" -m endfight.train "${args[@]}"
