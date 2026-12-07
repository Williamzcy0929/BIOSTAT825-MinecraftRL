#!/usr/bin/env bash
#SBATCH --job-name=endfight-prepare
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
ENDFIGHT_JOB=prepare
source "${ENDFIGHT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/slurm/common.sh"
export ENDFIGHT_GRADLE_OFFLINE=0
mkdir -p "$ENDFIGHT_DATA/provenance"
if [[ ! -x "$PYTHON" ]]; then "${ENDFIGHT_PYTHON:-python3.11}" -m venv "$ENDFIGHT_VENV"; fi
"$PYTHON" -m pip install --disable-pip-version-check -r requirements/linux-x86_64.txt
"$PYTHON" -m pip check
# EINVAL fallback for psutil.wait_pid_pidfd_open — some kernels (e.g. inside
# apptainer pid ns) return EINVAL instead of ESRCH for reaped Minecraft pids.
# Idempotent: pattern already updated on second run leaves the file unchanged.
sed -i 's/errno.EMFILE, errno.ENFILE, errno.ENODEV}/errno.EMFILE, errno.ENFILE, errno.ENODEV, errno.EINVAL}/' \
    "$ENDFIGHT_VENV/lib/python3.11/site-packages/psutil/_psposix.py"
"$PYTHON" scripts/stage_runtime.py "$ENDFIGHT_RUNTIME"
java -version 2>"$ENDFIGHT_DATA/provenance/java.txt"
"$PYTHON" -m pip freeze >"$ENDFIGHT_DATA/provenance/packages.txt"
git rev-parse HEAD >"$ENDFIGHT_DATA/provenance/revision.txt"
bash scripts/build_runtime.sh
start_display
"$PYTHON" -m endfight.envs prepare
