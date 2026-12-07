#!/usr/bin/env bash
#SBATCH --job-name=endfight-eval
#SBATCH --array=0-23
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=dcc-h200-gpu-ferc-l-e36-9,dcc-h200-gpu-ferc-l-e36-1
#SBATCH --requeue
set -euo pipefail
ENDFIGHT_JOB=evaluate_array
ENDFIGHT_NEEDS_GPU=1
source "${ENDFIGHT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/slurm/common.sh"
matrix_row
start_display
"$PYTHON" -m endfight.evaluate --run-dir "$run" --split test --device cuda
