#!/usr/bin/env bash
#SBATCH --job-name=endfight-train
#SBATCH --array=0-23
#SBATCH --time=47:59:59
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=dcc-h200-gpu-ferc-l-e36-9,dcc-h200-gpu-ferc-l-e36-1
#SBATCH --requeue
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
