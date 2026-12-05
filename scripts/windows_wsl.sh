#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/windows_wsl.sh prepare [--all]
       bash scripts/windows_wsl.sh smoke

Run inside x86-64 WSL 2 Ubuntu. Prepare stages runtime dependencies and one
training start (--all stages the full manifest). Smoke runs offline and checks
real pixels, a cold reset, PPO checkpoint/resume, and a one-start video demo.
Set ENDFIGHT_DATA to choose a dedicated Linux directory, ENDFIGHT_RENDERER=display
for WSLg, or ENDFIGHT_DEVICE=cuda for PPO and evaluation on NVIDIA CUDA.
HELP
}

fail() { printf '%s\n' "$*" >&2; exit 2; }

selection=(--split train --limit 1)
prepare_all=false
case "${1:-}" in
    prepare)
        if [[ $# == 2 && $2 == --all ]]; then
            prepare_all=true
        elif [[ $# != 1 ]]; then
            usage >&2; exit 2
        fi ;;
    smoke) [[ $# == 1 ]] || { usage >&2; exit 2; } ;;
    '--help'|'-h') usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
[[ $(uname -s) == Linux && $(uname -m) == x86_64 && $(uname -r) == *microsoft-standard* ]] ||
    fail 'Run this game profile inside x86-64 WSL 2 Ubuntu. See docs/windows.md for native Windows replay.'

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$(pwd -P)
export ENDFIGHT_ROOT="$root"
ENDFIGHT_DATA=$(realpath -m -- "${ENDFIGHT_DATA:-$HOME/.local/share/minecraftrl/dragon-v1}")
export ENDFIGHT_DATA
for directory in "$root" "$ENDFIGHT_DATA"; do
    existing="$directory"
    while [[ ! -e "$existing" ]]; do existing=$(dirname -- "$existing"); done
    case "$(findmnt -n -o FSTYPE,OPTIONS -T "$existing")" in
        drvfs\ *|9p\ *aname=drvfs*) fail "Use a Linux filesystem for the checkout and profile data: $directory" ;;
    esac
done

export ENDFIGHT_RUNTIME="$ENDFIGHT_DATA/runtime"
export ENDFIGHT_TEMPLATES="$ENDFIGHT_DATA/templates"
export ENDFIGHT_SCRATCH="$ENDFIGHT_DATA/scratch"
export GRADLE_USER_HOME="$ENDFIGHT_DATA/gradle"
export MPLCONFIGDIR="$ENDFIGHT_DATA/matplotlib"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"
venv="$ENDFIGHT_DATA/venv"
python="$venv/bin/python"
export PATH="$venv/bin:$JAVA_HOME/bin:$PATH"

renderer=(env)
case "${ENDFIGHT_RENDERER:-software}" in
    software)
        command -v xvfb-run >/dev/null && command -v xauth >/dev/null ||
            fail 'Install xvfb and xauth in Ubuntu.'
        renderer=(env LIBGL_ALWAYS_SOFTWARE=1 xvfb-run --auto-servernum
                  --server-args='-screen 0 800x600x24 -nolisten tcp +extension GLX') ;;
    display) : "${DISPLAY:?WSLg must provide DISPLAY for the visible renderer}" ;;
    *) fail 'Set ENDFIGHT_RENDERER to software or display.' ;;
esac

device=${ENDFIGHT_DEVICE:-cpu}
case "$device" in cpu|cuda) ;; *) fail 'Set ENDFIGHT_DEVICE to cpu or cuda.' ;; esac

[[ -x "$JAVA_HOME/bin/javac" && $("$JAVA_HOME/bin/javac" -version 2>&1) == 'javac 21.'* ]] ||
    fail 'Set JAVA_HOME to a Linux JDK 21, or install the Ubuntu openjdk-21-jdk package.'

if [[ $1 == prepare ]]; then
    export ENDFIGHT_GRADLE_OFFLINE=0
    mkdir -p "$ENDFIGHT_DATA/provenance"
    if [[ ! -x "$python" ]]; then
        command -v uv >/dev/null || fail 'Install uv inside Ubuntu. See docs/windows.md.'
        export UV_PYTHON_INSTALL_DIR="$ENDFIGHT_DATA/python"
        uv python install 3.11
        managed_python=$(uv python find --managed-python --system 3.11)
        "$managed_python" -m venv "$venv"
    fi
    "$python" -c '
import sys
stable = sys.version_info[:2] == (3, 11) and sys.version_info.releaselevel == "final"
raise SystemExit(not (sys.implementation.name == "cpython" and stable))
' ||
        fail 'Use stable CPython 3.11. Choose a fresh ENDFIGHT_DATA directory to rebuild the venv.'
    "$python" -m pip install --disable-pip-version-check -r requirements/linux-x86_64.txt
    "$python" -m pip install --disable-pip-version-check --no-build-isolation --no-deps -e .
    "$python" -m pip check
    "$python" scripts/stage_runtime.py "$ENDFIGHT_RUNTIME"
    bash scripts/build_runtime.sh
    prepare=("$python" -m endfight.envs prepare)
    if [[ $prepare_all == false ]]; then prepare+=("${selection[@]}"); fi
    "${renderer[@]}" "${prepare[@]}"
    java -version 2>"$ENDFIGHT_DATA/provenance/java.txt"
    "$python" --version >"$ENDFIGHT_DATA/provenance/python.txt"
    "$python" -m pip freeze >"$ENDFIGHT_DATA/provenance/packages.txt"
    git rev-parse HEAD >"$ENDFIGHT_DATA/provenance/revision.txt"
    exit 0
fi

export ENDFIGHT_GRADLE_OFFLINE=1
[[ -x "$python" && -f "$ENDFIGHT_RUNTIME/libnative-lib.so" && -d "$GRADLE_USER_HOME/caches" &&
   -f "$ENDFIGHT_TEMPLATES/train/train-00/east/manifest.json" ]] ||
    fail 'Run the online prepare command before the offline smoke.'
if [[ $device == cuda ]]; then
    "$python" -c 'import torch; print(torch.zeros(1, device="cuda")); print(torch.cuda.get_device_name())'
fi
mkdir -p "$ENDFIGHT_DATA/smoke"
out=$(mktemp -d "$ENDFIGHT_DATA/smoke/run-XXXXXXXX")
printf 'Smoke artifacts: %s\n' "$out"
"${renderer[@]}" "$python" -m endfight.envs smoke "${selection[@]}" --output "$out/smoke.jsonl"
"${renderer[@]}" "$python" -m endfight.envs probe "${selection[@]}" --output "$out/probe.jsonl"
train=(--arm R2 --seed 0 --run-dir "$out/ppo" --device "$device"
       --smoke-start train-00/east --steps 16 --rollout 8)
"${renderer[@]}" "$python" -m endfight.train "${train[@]}" --stop-after-updates 1
"${renderer[@]}" "$python" -m endfight.train "${train[@]}" --resume
"${renderer[@]}" "$python" -m endfight.evaluate --run-dir "$out/ppo" --device "$device" \
    --split train --demo-start train-00/east --demo-output "$out/demo"
printf 'Completed offline smoke: %s\n' "$out"
