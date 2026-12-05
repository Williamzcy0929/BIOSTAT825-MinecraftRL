#!/usr/bin/env bash
#SBATCH --job-name=endfight-report
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
set -euo pipefail
ENDFIGHT_JOB=summarize
source "${ENDFIGHT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/slurm/common.sh"
case "${ENDFIGHT_SERIES:-main}" in
    stage3-select) "$PYTHON" -m endfight.stage3 select "$ENDFIGHT_EXPERIMENT"; exit ;;
    stage3-report) "$PYTHON" -m endfight.stage3 report "$ENDFIGHT_EXPERIMENT"; exit ;;
esac
if [[ ${ENDFIGHT_SERIES:-main} == bed ]]; then
    "$PYTHON" -m endfight.bed_study compare "$ENDFIGHT_EXPERIMENT" "$ENDFIGHT_EXPERIMENT/bed-report"
    exit
fi
"$PYTHON" -m endfight.analysis summarize "$ENDFIGHT_EXPERIMENT" "$ENDFIGHT_EXPERIMENT/report"
if [[ -s "$ENDFIGHT_EXPERIMENT/report/validation_curves.csv" ]]; then
    "$PYTHON" -m endfight.analysis plot "$ENDFIGHT_EXPERIMENT/report"
fi
