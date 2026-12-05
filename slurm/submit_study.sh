#!/usr/bin/env bash
# Submit both research stages from the DCC login node.
set -euo pipefail
: "${DCC_ACCOUNT:?Set DCC_ACCOUNT to your Slurm account}"
: "${ENDFIGHT_DATA:?Set ENDFIGHT_DATA to an absolute persistent directory}"
case "$ENDFIGHT_DATA" in /*) ;; *) echo "Use an absolute ENDFIGHT_DATA path" >&2; exit 2;; esac
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export ENDFIGHT_ROOT="$PWD"
mkdir -p "$ENDFIGHT_DATA/logs"
cpu=${CPU_PARTITION:-common}
gpu=${GPU_PARTITION:-gpu-common}

submit() {
    local series=$1 partition=$2 job=$3 result id
    shift 3
    result=$(ENDFIGHT_SERIES="$series" sbatch --parsable --export=ALL -A "$DCC_ACCOUNT" \
        -p "$partition" -o "$ENDFIGHT_DATA/logs/%x-%j.out" "$@" "slurm/$job.sbatch") || return
    id=${result%%;*}
    if [[ ! "$id" =~ ^[0-9]+$ ]]; then
        echo "Unexpected sbatch response for $job: $result" >&2
        return 1
    fi
    printf '%s %s: %s\n' "$series" "$job" "$id" >&2
    printf '%s\n' "$id"
}

prepare=$(submit main "$cpu" prepare)
smoke=$(submit main "$gpu" smoke --dependency="afterok:$prepare")
train=$(submit main "$gpu" train_array --array=0-23 --dependency="afterok:$smoke")
evaluate=$(submit main "$gpu" evaluate_array --array=0-23 --dependency="aftercorr:$train")
report=$(submit main "$cpu" summarize --dependency="afterok:$evaluate")
strategies=$(submit bed "$gpu" train_array --array=0-5 --dependency="afterok:$report")
paired_eval=$(submit bed "$gpu" evaluate_array --array=0-5 --dependency="aftercorr:$strategies")
submit bed "$cpu" summarize --dependency="afterok:$paired_eval"
