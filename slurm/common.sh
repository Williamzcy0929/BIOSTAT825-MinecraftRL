#!/usr/bin/env bash
# Each job sources this file from the repository root.
set -euo pipefail
: "${ENDFIGHT_DATA:?Set ENDFIGHT_DATA to a persistent, writable project directory}"
export ENDFIGHT_ROOT="${ENDFIGHT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$ENDFIGHT_ROOT"
if [[ ! -f manifests/runs.tsv ]]; then
    echo "Submit from the MinecraftRL checkout or set ENDFIGHT_ROOT." >&2
    exit 2
fi
case "$ENDFIGHT_DATA" in /*) ;; *) echo "Use an absolute ENDFIGHT_DATA path" >&2; exit 2;; esac
export ENDFIGHT_TEMPLATES="${ENDFIGHT_TEMPLATES:-$ENDFIGHT_DATA/templates}"
export ENDFIGHT_RUNTIME="${ENDFIGHT_RUNTIME:-$ENDFIGHT_DATA/runtime}"
export ENDFIGHT_EXPERIMENT="${ENDFIGHT_EXPERIMENT:-$ENDFIGHT_DATA/runs/dragon-v1}"
if [[ -z ${ENDFIGHT_SCRATCH:-} ]]; then
    scratch_parent="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
    if [[ -z ${SLURM_TMPDIR:-} && -w /scratch ]]; then scratch_parent=/scratch; fi
    ENDFIGHT_SCRATCH=$(mktemp -d "$scratch_parent/endfight-${SLURM_JOB_ID:-local}-XXXXXX")
    export ENDFIGHT_SCRATCH
fi
mkdir -p "$ENDFIGHT_SCRATCH" "$ENDFIGHT_DATA"
if [[ -n ${ENDFIGHT_IMAGE:-} && -z ${ENDFIGHT_IN_CONTAINER:-} ]]; then
    gpu_flags=()
    if [[ ${ENDFIGHT_NEEDS_GPU:-0} == 1 ]]; then gpu_flags+=(--nv); fi
    export ENDFIGHT_IN_CONTAINER=1
    exec apptainer exec "${gpu_flags[@]}" \
        --bind "$ENDFIGHT_ROOT,$ENDFIGHT_DATA,$ENDFIGHT_SCRATCH" "$ENDFIGHT_IMAGE" \
        bash "$ENDFIGHT_ROOT/slurm/$ENDFIGHT_JOB.sbatch"
fi
export PYTHONPATH="$ENDFIGHT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export GRADLE_USER_HOME="${ENDFIGHT_GRADLE_CACHE:-$ENDFIGHT_DATA/gradle}"
export MPLCONFIGDIR="$ENDFIGHT_SCRATCH/matplotlib"
export ENDFIGHT_GRADLE_OFFLINE="${ENDFIGHT_GRADLE_OFFLINE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export ENDFIGHT_VENV="${ENDFIGHT_VENV:-$ENDFIGHT_DATA/venv}"
PYTHON="$ENDFIGHT_VENV/bin/python"
export PATH="$ENDFIGHT_VENV/bin:$PATH"

start_display() {
    if [[ "$ENDFIGHT_JOB" != prepare ]]; then
        # Gradle and Loom write lock files even when resolving fully cached artifacts.
        local staged_gradle="$GRADLE_USER_HOME"
        export GRADLE_USER_HOME="$ENDFIGHT_SCRATCH/gradle-${SLURM_JOB_ID:-$$}"
        "$PYTHON" - "$staged_gradle" "$GRADLE_USER_HOME" <<'PY'
import shutil
import sys
from pathlib import Path

source, target = map(Path, sys.argv[1:])
if not (source / "caches").is_dir():
    raise SystemExit(f"Prepared Gradle cache is missing at {source}")
shutil.copytree(source, target, ignore=shutil.ignore_patterns(
    "daemon", "workers", "notifications", "*.lock", "*.lck"))
PY
    fi
    if [[ ${ENDFIGHT_RENDERER:-software} == display ]]; then
        : "${DISPLAY:?An existing OpenGL display is required for this renderer}"
        return
    fi
    local display_file="$ENDFIGHT_SCRATCH/display-$$"
    Xvfb -displayfd 3 -screen 0 800x600x24 -nolisten tcp +extension GLX \
        3>"$display_file" >"$ENDFIGHT_SCRATCH/xvfb.log" 2>&1 &
    xvfb_pid=$!
    trap 'kill "$xvfb_pid" 2>/dev/null || true' EXIT
    for ((i=0; i<100; i++)); do
        if [[ -s "$display_file" ]]; then
            export DISPLAY=":$(cat "$display_file")"
            export LIBGL_ALWAYS_SOFTWARE=1
            return
        fi
        kill -0 "$xvfb_pid" || { cat "$ENDFIGHT_SCRATCH/xvfb.log" >&2; return 1; }
        sleep 0.1
    done
    echo "Xvfb did not open a display" >&2
    return 1
}

matrix_row() {
    # Header is line one. The manifest carries the exact seed and reward.
    local row
    row=$(awk -F '\t' -v id="$SLURM_ARRAY_TASK_ID" 'NR>1 && $1==id {print $2,$3}' manifests/runs.tsv)
    read -r arm seed <<< "$row"
    [[ "$arm" =~ ^R[0-7]$ && "$seed" =~ ^[0-2]$ ]]
    run="$ENDFIGHT_EXPERIMENT/$arm/$seed"
}
