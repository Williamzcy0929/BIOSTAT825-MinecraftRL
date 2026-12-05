"""Exercise the shell launchers locally without a Slurm installation."""

import json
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
    [
        ("main", 15, "R5/0"),
        ("main", 23, "R7/2"),
        ("main", 24, None),
        ("bed", 2, "extensions/BedStrat/2"),
        ("bed", 3, "extensions/BurstDPS/0"),
        ("bed", 5, "extensions/BurstDPS/2"),
        ("bed", 6, None),
        ("moe", 0, "stage3/moe/0"),
        ("uniform", 1, "stage3/uniform/1"),
        ("balanced", 2, "stage3/balanced/2"),
        ("moe", 3, None),
    ],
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


@pytest.mark.parametrize("mode", [[], ["--with-stage3"], ["--stage3-only"]])
def test_submission_waits_for_required_stages(tmp_path, mode):
    log = tmp_path / "jobs.jsonl"
    sbatch = tmp_path / "sbatch"
    sbatch.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "p = Path(os.environ['JOB_LOG'])\n"
        "number = len(p.read_text().splitlines()) if p.exists() else 0\n"
        "with p.open('a') as f:\n"
        "    print(json.dumps([os.environ['ENDFIGHT_SERIES'], sys.argv[1:]]), file=f)\n"
        "print(f'{100 + number};dcc')\n"
    )
    sbatch.chmod(0o755)
    if mode == ["--stage3-only"]:
        for path in ("report/test_by_seed.csv", "bed-report/strategy_paired.csv"):
            report = tmp_path / "experiment" / path
            report.parent.mkdir(parents=True)
            report.write_text("completed fixture")
    subprocess.run(
        ["bash", str(ROOT / "slurm/submit_study.sh"), *mode],
        cwd=tmp_path,
        env={
            **job_env(tmp_path),
            "DCC_ACCOUNT": "test",
            "CPU_PARTITION": "cpu-test",
            "GPU_PARTITION": "gpu-test",
            "ENDFIGHT_SERIES": "bed",
            "JOB_LOG": str(log),
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        },
        check=True,
        capture_output=True,
    )
    jobs = [json.loads(line) for line in log.read_text().splitlines()]
    parsed = [
        (
            series,
            args[-1],
            args[args.index("-p") + 1],
            [a for a in args if a.startswith(("--array=", "--dependency="))],
        )
        for series, args in jobs
    ]
    if mode:
        offset = 8 if mode == ["--with-stage3"] else 0
        base = 100 + offset
        dependencies = [f"--dependency=afterok:{base - 1}"] if offset else []
        assert parsed[offset:] == [
            ("stage3-select", "slurm/summarize.sbatch", "cpu-test", dependencies),
            (
                "moe",
                "slurm/train_array.sbatch",
                "gpu-test",
                ["--array=0-2", f"--dependency=afterok:{base}"],
            ),
            (
                "moe",
                "slurm/evaluate_array.sbatch",
                "gpu-test",
                ["--array=0-2", f"--dependency=aftercorr:{base + 1}"],
            ),
            (
                "uniform",
                "slurm/distill_array.sbatch",
                "gpu-test",
                ["--array=0-2", f"--dependency=aftercorr:{base + 1}"],
            ),
            (
                "uniform",
                "slurm/evaluate_array.sbatch",
                "gpu-test",
                ["--array=0-2", f"--dependency=aftercorr:{base + 3}"],
            ),
            (
                "balanced",
                "slurm/distill_array.sbatch",
                "gpu-test",
                ["--array=0-2", f"--dependency=aftercorr:{base + 1}"],
            ),
            (
                "balanced",
                "slurm/evaluate_array.sbatch",
                "gpu-test",
                ["--array=0-2", f"--dependency=aftercorr:{base + 5}"],
            ),
            (
                "stage3-report",
                "slurm/summarize.sbatch",
                "cpu-test",
                [f"--dependency=afterok:{base + 2}:{base + 4}:{base + 6}"],
            ),
        ]
        parsed = parsed[:offset]
    if mode == ["--stage3-only"]:
        assert not parsed
        return
    assert parsed == [
        ("main", "slurm/prepare.sbatch", "cpu-test", []),
        ("main", "slurm/smoke.sbatch", "gpu-test", ["--dependency=afterok:100"]),
        (
            "main",
            "slurm/train_array.sbatch",
            "gpu-test",
            ["--array=0-23", "--dependency=afterok:101"],
        ),
        (
            "main",
            "slurm/evaluate_array.sbatch",
            "gpu-test",
            ["--array=0-23", "--dependency=aftercorr:102"],
        ),
        ("main", "slurm/summarize.sbatch", "cpu-test", ["--dependency=afterok:103"]),
        (
            "bed",
            "slurm/train_array.sbatch",
            "gpu-test",
            ["--array=0-5", "--dependency=afterok:104"],
        ),
        (
            "bed",
            "slurm/evaluate_array.sbatch",
            "gpu-test",
            ["--array=0-5", "--dependency=aftercorr:105"],
        ),
        ("bed", "slurm/summarize.sbatch", "cpu-test", ["--dependency=afterok:106"]),
    ]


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
