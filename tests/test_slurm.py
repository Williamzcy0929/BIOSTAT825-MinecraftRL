"""Exercise the shell launchers locally without a Slurm installation."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]


def job_env(directory):
    return {
        **os.environ,
        "ENDFIGHT_ROOT": str(ROOT),
        "ENDFIGHT_DATA": str(directory / "data"),
        "ENDFIGHT_SCRATCH": str(directory / "scratch"),
        "ENDFIGHT_IMAGE": "",
        "ENDFIGHT_EXPERIMENT": str(directory / "experiment"),
    }


@pytest.mark.parametrize(
    "series,index,suffix",
    [("main", 23, "R7/2"), ("bed", 2, "extensions/BedStrat/2"), ("bed", 3, None)],
)
def test_run_matrix_and_owned_scratch(tmp_path, series, index, suffix):
    env = job_env(tmp_path)
    scratch = Path(env["ENDFIGHT_SCRATCH"])
    scratch.mkdir()
    sentinel = scratch / "other-job"
    sentinel.touch()
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source slurm/common.sh; matrix_row; echo "$run"; echo "$ENDFIGHT_SCRATCH"',
        ],
        cwd=ROOT,
        env={**env, "ENDFIGHT_SERIES": series, "SLURM_ARRAY_TASK_ID": str(index)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert sorted(scratch.iterdir()) == [sentinel]
    if suffix is None:
        assert result.returncode == 2 and "No valid row" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        run, private = result.stdout.splitlines()
        assert Path(run) == tmp_path / "experiment" / suffix
        assert Path(private).parent == scratch and not Path(private).exists()


def test_walltime_signal_reaches_the_learner_and_preserves_exit_status(tmp_path):
    helper = tmp_path / "learner.py"
    helper.write_text(
        "import signal, sys\nfrom pathlib import Path\n"
        "signal.signal(signal.SIGUSR1, lambda *_: sys.exit(75))\n"
        "Path(sys.argv[1]).touch()\nsignal.pause()\n"
    )
    ready = tmp_path / "ready"
    with subprocess.Popen(
        [
            "bash",
            "-c",
            'source slurm/common.sh; run_with_signals "$1" "$2" "$3"',
            "slurm-test",
            sys.executable,
            str(helper),
            str(ready),
        ],
        cwd=ROOT,
        env=job_env(tmp_path),
    ) as job:
        try:
            for _ in range(200):
                if ready.exists() or job.poll() is not None:
                    break
                time.sleep(0.02)
            assert ready.exists()
            job.send_signal(signal.SIGUSR1)
            assert job.wait(timeout=4) == 75
        finally:
            if job.poll() is None:
                job.kill()
    assert not list((tmp_path / "scratch").iterdir())
