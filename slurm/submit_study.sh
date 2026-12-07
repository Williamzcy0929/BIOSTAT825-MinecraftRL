#!/usr/bin/env bash
# Submit the required study and, when requested, the architecture experiments.
set -euo pipefail
usage='Usage: bash slurm/submit_study.sh [--with-stage3 | --stage3-only]'
case "$#:${1:-}" in
    0:) mode=required ;;
    1:--with-stage3) mode=all ;;
    1:--stage3-only) mode=stage3 ;;
    1:--help) echo "$usage"; exit 0 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
: "${DCC_ACCOUNT:?Set DCC_ACCOUNT to your Slurm account}"
: "${ENDFIGHT_DATA:?Set ENDFIGHT_DATA to an absolute persistent directory}"
case "$ENDFIGHT_DATA" in /*) ;; *) echo "Use an absolute ENDFIGHT_DATA path" >&2; exit 2;; esac
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export ENDFIGHT_ROOT="$PWD"
mkdir -p "$ENDFIGHT_DATA/logs"
cpu_partition=${CPU_PARTITION:-common}
gpu_partition=${GPU_PARTITION:-scavenger-h200}
cpu_account=${CPU_ACCOUNT:-${DCC_ACCOUNT:-biostat}}
gpu_account=${GPU_ACCOUNT:-${DCC_ACCOUNT:-xulab_h200_s}}

submit() {
    local series=$1 kind=$2 job=$3 result id partition account
    shift 3
    case "$kind" in
        cpu) partition=$cpu_partition; account=$cpu_account ;;
        gpu) partition=$gpu_partition; account=$gpu_account ;;
        *)   echo "Unknown job kind: $kind" >&2; return 2 ;;
    esac
    result=$(ENDFIGHT_SERIES="$series" sbatch --parsable --export=ALL -A "$account" \
        -p "$partition" -o "$ENDFIGHT_DATA/logs/%x-%j.out" "$@" "slurm/$job.sbatch") || return
    id=${result%%;*}
    if [[ ! "$id" =~ ^[0-9]+$ ]]; then
        echo "Unexpected sbatch response for $job: $result" >&2
        return 1
    fi
    printf '%s %s: %s\n' "$series" "$job" "$id" >&2
    printf '%s\n' "$id"
}

if [[ $mode == stage3 ]]; then
    experiment=${ENDFIGHT_EXPERIMENT:-$ENDFIGHT_DATA/runs/dragon-v1}
    if [[ ! -s "$experiment/report/test_by_seed.csv" || ! -s "$experiment/bed-report/strategy_paired.csv" ]]; then
        echo "Stage 3 needs both completed reports in $experiment" >&2; exit 2
    fi
    select_job=$(submit stage3-select "$cpu" summarize)
else
    prepare=$(submit main "$cpu" prepare)
    smoke=$(submit main "$gpu" smoke --dependency="afterok:$prepare")
    train=$(submit main "$gpu" train_array --array=0-23 --dependency="afterok:$smoke")
    evaluate=$(submit main "$gpu" evaluate_array --array=0-23 --dependency="aftercorr:$train")
    report=$(submit main "$cpu" summarize --dependency="afterok:$evaluate")
    strategies=$(submit bed "$gpu" train_array --array=0-5 --dependency="afterok:$report")
    paired_eval=$(submit bed "$gpu" evaluate_array --array=0-5 --dependency="aftercorr:$strategies")
    bed_report=$(submit bed "$cpu" summarize --dependency="afterok:$paired_eval")
    if [[ $mode == required ]]; then echo "$bed_report"; exit 0; fi
    select_job=$(submit stage3-select "$cpu" summarize --dependency="afterok:$bed_report")
fi
moe=$(submit moe "$gpu" train_array --array=0-2 --dependency="afterok:$select_job")
evaluation_ids=$(submit moe "$gpu" evaluate_array --array=0-2 --dependency="aftercorr:$moe")
for sampling in uniform balanced; do
    student=$(submit "$sampling" "$gpu" distill_array --array=0-2 --dependency="aftercorr:$moe")
    student_eval=$(submit "$sampling" "$gpu" evaluate_array --array=0-2 --dependency="aftercorr:$student")
    evaluation_ids="$evaluation_ids:$student_eval"
done
submit stage3-report "$cpu" summarize --dependency="afterok:$evaluation_ids"
