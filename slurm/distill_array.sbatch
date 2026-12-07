#!/usr/bin/env bash
#SBATCH --job-name=endfight-distill
#SBATCH --array=0-2
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@1800
set -euo pipefail
ENDFIGHT_JOB=distill_array
ENDFIGHT_NEEDS_GPU=1
source "${ENDFIGHT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/slurm/common.sh"
case "${ENDFIGHT_SERIES:-}" in uniform|balanced) ;; *) echo "Select a distillation sampler" >&2; exit 2;; esac
matrix_row
args=(--teacher-run "$ENDFIGHT_EXPERIMENT/stage3/moe/$seed" --run-dir "$run" --sampling "$ENDFIGHT_SERIES" --device cuda)
if [[ -f "$run/checkpoints/latest.json" ]]; then args+=(--resume); fi
run_with_signals "$PYTHON" -m endfight.distill "${args[@]}"
