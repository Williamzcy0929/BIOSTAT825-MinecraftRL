"""Tianshou integration fixture. These transitions are synthetic software tests."""

import json
from pathlib import Path
import struct
import tempfile
import numpy as np
import pytest
import torch
from gymnasium import spaces

from endfight import checkpoint
from endfight.config import load_starts
from endfight.envs import InvalidEpisode
from endfight.evaluate import evaluate
from endfight.train import train
from endfight.rewards import RewardAccumulator


class TinyEnv:
    """Two discrete decisions per episode; no Minecraft process or assets."""

    length = 2

    def __init__(self, arm, starts, seed, start_index=0):
        self.arm = arm
        self.starts = starts
        self.next_start_index = start_index
        self.observation_space = spaces.Dict(
            {
                "rgb": spaces.Box(0, 255, (12, 48, 48), np.uint8),
                "state": spaces.Box(-1, 1, (5,), np.float32),
            }
        )
        self.action_space = spaces.Discrete(49)

    def obs(self):
        rgb = np.full((12, 48, 48), 20 + self.turn, dtype=np.uint8)
        return {"rgb": rgb, "state": np.zeros(5, dtype=np.float32)}

    def render(self):
        return self.obs()["rgb"][-3:].transpose(1, 2, 0)

    def present(self, tick):
        recorder = getattr(self, "presentation", None)
        if recorder:
            with tempfile.NamedTemporaryFile() as source:
                source.write(struct.pack(">i", tick))
                source.truncate(4 + recorder.width * recorder.height * 3)
                source.flush()
                recorder.append(Path(source.name), tick)

    def reset(self):
        self.start = self.starts[self.next_start_index]
        self.next_start_index = (self.next_start_index + 1) % len(self.starts)
        self.turn = 0
        self.rewarder = RewardAccumulator(self.arm)
        self.present(0)
        return self.obs(), {}

    def step(self, action):
        self.turn += 1
        for tick in range(4 * self.turn - 3, 4 * self.turn + 1):
            self.present(tick)
        done = self.turn == self.length
        outcome = "timeout" if done else "ongoing"
        events = []
        if action % 2:
            before = self.rewarder.dragon_hp
            events = [
                {
                    "type": "dragon_hp",
                    "id": str(self.turn),
                    "tick": 4 * self.turn,
                    "before": before,
                    "after": before - 1,
                    "player": True,
                }
            ]
        scores = self.rewarder.step(events, outcome)
        trace = {
            **scores,
            "world": self.start["world"],
            "start": self.start["start"],
            "outcome": outcome,
            "death_source": "none",
            "ticks": 4,
            "action": action,
            "events": events,
            "eligible": False,
            "attempted": False,
            "danger": False,
            "recovering": False,
        }
        return self.obs(), scores["reward"], done, False, {"trace": trace}

    def close(self):
        pass


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_ppo_resume_and_paired_eval(tmp_path):
    torch.set_num_threads(1)
    options = dict(
        arm="R2", seed=0, steps=8, rollout=4, validation_interval=0, env_factory=TinyEnv
    )
    uninterrupted = tmp_path / "full"
    interrupted = tmp_path / "interrupted"
    train(run_dir=uninterrupted, **options)

    assert train(run_dir=interrupted, stop_after_updates=1, **options) == 4
    partial = checkpoint.load(interrupted)
    assert partial["update"] == 1 and partial["config"]["steps"] == 8
    assert "stop_after_updates" not in partial["config"]
    with pytest.raises(ValueError, match="cannot change steps"):
        train(run_dir=interrupted, resume=True, **{**options, "steps": 12})
    with pytest.raises(ValueError, match="final fixed-budget"):
        evaluate(interrupted, env_factory=TinyEnv, video=False)
    with (interrupted / "train/traces.jsonl").open("a") as out:
        out.write("uncommitted crash tail\n")
    assert train(run_dir=interrupted, resume=True, **options) == 8
    full = checkpoint.load(uninterrupted)
    resumed = checkpoint.load(interrupted)
    assert resumed["update"] == full["update"] == 2
    assert (interrupted / "train/traces.jsonl").read_bytes() == (
        uninterrupted / "train/traces.jsonl"
    ).read_bytes()
    for key, value in full["algorithm"].items():
        if torch.is_tensor(value):
            assert torch.equal(value, resumed["algorithm"][key])
    assert len(lines(interrupted / "train/traces.jsonl")) == 8
    updates = lines(interrupted / "train/updates.jsonl")
    assert all(
        np.isfinite(row["loss"]) and row["gradient_steps"] > 0 for row in updates
    )
    before = torch.get_rng_state()
    output = evaluate(interrupted, env_factory=TinyEnv, video=True)
    import imageio.v2 as imageio

    with imageio.get_reader(output / "episode-0000.mp4") as reader:
        assert reader.count_frames() == 9
        assert reader.get_meta_data()["size"] == (1920, 1080)
        assert reader.get_meta_data()["fps"] == 20
    assert torch.equal(before, torch.get_rng_state())
    rows = lines(output / "episodes.jsonl")
    assert [(r["world"], r["start"]) for r in rows] == [
        (s["world"], s["start"]) for s in load_starts("test")
    ]
    assert len(lines(output / "traces.jsonl")) == 2 * len(rows)

    class RetryDemo(TinyEnv):
        failed = False

        def step(self, action):
            if self.turn == 1 and not RetryDemo.failed:
                RetryDemo.failed = True
                raise InvalidEpisode("synthetic demo retry")
            return super().step(action)

    test_start = load_starts("test")[1]
    demo = evaluate(
        interrupted,
        env_factory=RetryDemo,
        demo_start=f"{test_start['world']}/{test_start['start']}",
        demo_output=tmp_path / "demo",
    )
    assert len(lines(demo / "traces.jsonl")) == 2
    with imageio.get_reader(demo / "episode-0000.mp4") as reader:
        assert reader.count_frames() == 9
        assert reader.get_meta_data()["size"] == (1920, 1080)
        assert reader.get_meta_data()["fps"] == 20
    assert lines(tmp_path / "demo" / "invalid.jsonl")[0]["attempt"] == 1
    demo_rows = lines(demo / "episodes.jsonl")
    assert len(demo_rows) == 1 and demo_rows[0]["demo"]
    assert demo_rows[0]["start"] == test_start["start"] and demo_rows[0]["attempt"] == 2
    assert (demo / "episode-0000.mp4").is_file()
    assert not demo.is_relative_to(interrupted / "eval")


def test_retry_rolls_back_invalid_segment(tmp_path):
    class FailOnce(TinyEnv):
        failed = False

        def step(self, action):
            if self.turn == 1 and not FailOnce.failed:
                FailOnce.failed = True
                raise InvalidEpisode("synthetic injected interruption")
            return super().step(action)

    torch.set_num_threads(1)
    train(
        "R2",
        0,
        tmp_path,
        steps=4,
        rollout=4,
        validation_interval=0,
        env_factory=FailOnce,
    )
    rows = lines(tmp_path / "train/traces.jsonl")
    failures = lines(tmp_path / "train/invalid.jsonl")
    assert len(failures) == 1 and failures[0]["discarded_uncommitted"] == 1
    assert len(rows) == 4 and rows[0]["episode"] == 2
    assert rows[0]["start"] == failures[0]["start"]
    scheduled = load_starts("train")
    assert [(r["world"], r["start"]) for r in rows[::2]] == [
        (r["world"], r["start"]) for r in scheduled[:2]
    ]
    assert checkpoint.load(tmp_path)["next_start"] == 2


@pytest.mark.parametrize(
    "arm,settings", [("BedStrat", "bed_strategy"), ("BurstDPS", "burst_dps")]
)
def test_changed_python_source_rejected_on_resume_and_evaluation(
    tmp_path, monkeypatch, arm, settings
):
    import importlib

    torch.set_num_threads(1)
    options = dict(
        arm=arm,
        seed=0,
        run_dir=tmp_path,
        steps=4,
        rollout=4,
        validation_interval=0,
        env_factory=TinyEnv,
    )
    train(**options)
    meta = json.loads((tmp_path / "run.json").read_text())
    assert meta["scope"] == "strategy" and meta[settings]["reference"] == "R5"
    if arm == "BurstDPS":
        output = evaluate(tmp_path, env_factory=TinyEnv, video=False)
        assert len(lines(output / "episodes.jsonl")) == 16
        traces = lines(tmp_path / "train/traces.jsonl")
        assert any(row["burst_bonus"] > 0 for row in traces)
        assert all(row["reward"] == row["strategy_scores"][arm] for row in traces)
    assert (
        checkpoint.load(tmp_path)["implementation_digest"]
        == meta["implementation_digest"]
    )
    for module in ("endfight.train", "endfight.evaluate"):
        monkeypatch.setattr(
            importlib.import_module(module), "implementation_digest", lambda: "changed"
        )
    with pytest.raises(ValueError, match="implementation fingerprint"):
        train(**options, resume=True)
    with pytest.raises(ValueError, match="implementation fingerprint"):
        evaluate(tmp_path, env_factory=TinyEnv, video=False)


def test_resume_restarts_open_game_without_terminal(tmp_path):
    class LongEpisode(TinyEnv):
        length = 8

    torch.set_num_threads(1)
    opts = dict(
        arm="R2",
        seed=2,
        steps=8,
        rollout=4,
        validation_interval=0,
        run_dir=tmp_path,
        env_factory=LongEpisode,
    )
    assert (
        train(
            **opts,
            stop_requested=lambda: (
                tmp_path / "checkpoints/update-00000001.pt"
            ).exists(),
        )
        == 4
    )
    assert train(**opts, resume=True) == 8
    rows = lines(tmp_path / "train/traces.jsonl")
    assert [r["decision"] for r in rows] == [1, 2, 3, 4, 1, 2, 3, 4]
    assert all(r["outcome"] == "ongoing" for r in rows)
    assert rows[0]["start"] != rows[4]["start"] or rows[0]["world"] != rows[4]["world"]
    marks = lines(tmp_path / "train/episodes.jsonl")
    assert len(marks) == 1 and marks[0]["status"] == "resume_restart"


def test_busy_writer_protects_training_and_evaluation(tmp_path):
    import subprocess
    import sys

    for subdir, attempt in [
        ("train", lambda: train("R2", 0, tmp_path, env_factory=TinyEnv)),
        ("eval/test", lambda: evaluate(tmp_path, env_factory=TinyEnv, video=False)),
    ]:
        directory = tmp_path / subdir
        directory.mkdir(parents=True)
        script = (
            "import fcntl,sys; "
            "f=open(sys.argv[1],'a+b'); "
            "fcntl.flock(f,fcntl.LOCK_EX); "
            "print('locked',flush=True); sys.stdin.read()"
        )
        with subprocess.Popen(
            [sys.executable, "-c", script, str(directory / ".writer.lock")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as writer:
            assert writer.stdout.readline().strip() == "locked"
            try:
                with pytest.raises(RuntimeError, match="Another writer is active"):
                    attempt()
            finally:
                writer.stdin.close()
        with checkpoint.writer_lock(directory):
            assert [p.name for p in directory.iterdir()] == [".writer.lock"]


def test_cpu_restores_portable_rng_and_diagnostic_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "set_rng_state_all", lambda _: pytest.fail("CUDA accessed")
    )
    state = checkpoint.rng_state()
    state["cuda"] = [torch.get_rng_state()]
    checkpoint.restore_rng(state)
    path = tmp_path / "invalid.jsonl"
    path.write_bytes(b'{"attempt":1}\n{"error":"' + b"x" * 10000)
    checkpoint.repair_diagnostic_tail(path)
    checkpoint.write_jsonl(path, {"attempt": 2})
    assert lines(path) == [{"attempt": 1}, {"attempt": 2}]


def test_staged_game_provenance_checked_on_resume_and_demo(tmp_path, monkeypatch):
    import importlib
    from endfight.provenance import game_inputs

    learner = importlib.import_module("endfight.train")
    evaluation = importlib.import_module("endfight.evaluate")
    monkeypatch.setattr(learner, "make_env", TinyEnv)
    monkeypatch.setattr(evaluation, "make_env", TinyEnv)
    monkeypatch.setenv("ENDFIGHT_DATA", str(tmp_path))
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "endfight-build.json").write_text('{"bridge":"fixture"}')
    all_starts = []
    for split in ("train", "validation", "test"):
        for start in load_starts(split):
            all_starts.append(start)
            folder = tmp_path / "templates" / split / start["world"] / start["start"]
            folder.mkdir(parents=True)
            (folder / "manifest.json").write_text('{"snapshot":"fixture"}')
    run_dir = tmp_path / "run"
    options = dict(
        arm="R2",
        seed=0,
        run_dir=run_dir,
        steps=4,
        rollout=4,
        validation_interval=0,
        env_factory=TinyEnv,
    )
    train(**options)
    assert json.loads((run_dir / "run.json").read_text())["game_inputs"] == game_inputs(
        all_starts
    )
    target = load_starts("test")[0]
    (
        tmp_path
        / "templates/test"
        / target["world"]
        / target["start"]
        / "manifest.json"
    ).write_text("{}")
    with pytest.raises(ValueError, match="snapshot differs"):
        train(**options, resume=True)
    with pytest.raises(ValueError, match="snapshot differs"):
        evaluate(
            run_dir,
            env_factory=TinyEnv,
            demo_output=tmp_path / "demo",
            demo_start=f"{target['world']}/{target['start']}",
        )


def test_single_start_staging_and_cli_stops(tmp_path, monkeypatch):
    import importlib
    import os
    import signal
    import sys

    learner = importlib.import_module("endfight.train")
    evaluation = importlib.import_module("endfight.evaluate")
    monkeypatch.setattr(learner, "make_env", TinyEnv)
    monkeypatch.setattr(evaluation, "make_env", TinyEnv)
    monkeypatch.setenv("ENDFIGHT_DATA", str(tmp_path))
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "endfight-build.json").write_text('{"fixture":true}')
    template = tmp_path / "templates/train/train-00/east"
    template.mkdir(parents=True)
    (template / "manifest.json").write_text("{}")

    run = tmp_path / "run"
    actual_train = learner.train

    def train_with_fixture(**kwargs):
        check = kwargs.pop("stop_requested")

        def send_signal_at_update():
            if (run / "checkpoints/update-00000002.pt").exists():
                os.kill(os.getpid(), signal.SIGUSR1)
            return check()

        return actual_train(
            env_factory=TinyEnv, stop_requested=send_signal_at_update, **kwargs
        )

    monkeypatch.setattr(learner, "train", train_with_fixture)
    cli = [
        "endfight.train",
        "--arm",
        "R2",
        "--seed",
        "0",
        "--steps",
        "12",
        "--rollout",
        "4",
        "--run-dir",
        str(run),
    ]
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    try:
        monkeypatch.setattr(
            sys,
            "argv",
            cli + ["--smoke-start", "train-00/east", "--stop-after-updates", "1"],
        )
        assert learner.main() is None
        monkeypatch.setattr(sys, "argv", cli + ["--resume"])
        with pytest.raises(SystemExit) as stopped:
            learner.main()
        assert stopped.value.code == 75
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)

    partial = checkpoint.load(run)
    assert partial["update"] == 2 and partial["scope"] == "smoke"
    assert actual_train("R2", 0, run, resume=True, env_factory=TinyEnv) == 12
    metadata = json.loads((run / "run.json").read_text())
    assert metadata["scope"] == "smoke"
    assert list(metadata["game_inputs"]["templates"]) == ["train/train-00/east"]
    with pytest.raises(ValueError, match="smoke checkpoints"):
        evaluate(run, env_factory=TinyEnv)
    demo = evaluate(
        run,
        split="train",
        video=False,
        env_factory=TinyEnv,
        demo_start="train-00/east",
        demo_output=tmp_path / "demos",
    )
    assert len(lines(demo / "episodes.jsonl")) == 1
