#!/usr/bin/env bash
#SBATCH --job-name=endfight-train
#SBATCH --array=0-23
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@1800
set -euo pipefail
ENDFIGHT_JOB=train_array
ENDFIGHT_NEEDS_GPU=1
source "${ENDFIGHT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/slurm/common.sh"
matrix_row
extra=()
if [[ ${ENDFIGHT_SERIES:-main} == moe ]]; then
    settings=$("$PYTHON" -m endfight.stage3 settings "$ENDFIGHT_EXPERIMENT" "$seed")
    read -r arm steps rollout interval <<< "$settings"
    extra=(--architecture moe --steps "$steps" --rollout "$rollout" --validation-interval "$interval")
fi
start_display
args=(--arm "$arm" --seed "$seed" --run-dir "$run" --device cuda)
if [[ ${#extra[@]} -gt 0 ]]; then args+=("${extra[@]}"); fi
if [[ -f "$run/checkpoints/latest.json" ]]; then args+=(--resume); fi
run_with_signals "$PYTHON" -m endfight.train "${args[@]}"
