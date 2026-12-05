#!/usr/bin/env bash
#SBATCH --job-name=endfight-eval
#SBATCH --array=0-23
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
set -euo pipefail
ENDFIGHT_JOB=evaluate_array
ENDFIGHT_NEEDS_GPU=1
source "${ENDFIGHT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/slurm/common.sh"
matrix_row
start_display
"$PYTHON" -m endfight.evaluate --run-dir "$run" --split test --device cuda
if [[ ${ENDFIGHT_SERIES:-main} == moe ]]; then
    "$PYTHON" -m endfight.evaluate --run-dir "$run" --split test --device cuda --teacher --no-video
fi
