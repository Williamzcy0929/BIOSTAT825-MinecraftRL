#!/usr/bin/env bash
# Submit both research stages from the DCC login node.
set -euo pipefail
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

prepare=$(submit main cpu prepare)
smoke=$(submit main gpu smoke --dependency="afterok:$prepare")
train=$(submit main gpu train_array --array=0-23%8 --dependency="afterok:$smoke")
evaluate=$(submit main gpu evaluate_array --array=0-23%8 --dependency="aftercorr:$train")
report=$(submit main cpu summarize --dependency="afterok:$evaluate")
strategies=$(submit bed gpu train_array --array=0-5%6 --dependency="afterok:$report")
paired_eval=$(submit bed gpu evaluate_array --array=0-5%6 --dependency="aftercorr:$strategies")
submit bed cpu summarize --dependency="afterok:$paired_eval"
