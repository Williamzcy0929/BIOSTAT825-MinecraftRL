"""Evaluate a frozen PPO checkpoint on fixed starts, recording complete trajectories."""

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import uuid

import numpy as np
import torch

from . import checkpoint
from .analysis import EpisodeMetrics
from .config import config_digest, load_starts
from .envs import InvalidEpisode, make_env
from .model import build_ppo, choose_action
from .recording import Recording
from .provenance import implementation_digest, verify_game_inputs, verify_implementation


def evaluate(
    run_dir,
    split="test",
    device="cpu",
    video=True,
    env_factory=make_env,
    demo_start=None,
    demo_output=None,
):
    run_dir = Path(run_dir)
    if split not in {"test", "validation", "train"} or (
        split == "train" and not demo_start
    ):
        raise ValueError("training split is available only for a live demonstration")
    if (demo_start is None) != (demo_output is None):
        raise ValueError("--demo-start and --demo-output must be supplied together")
    parent = Path(demo_output) if demo_start else run_dir / "eval" / split
    if demo_start and parent.resolve().is_relative_to((run_dir / "eval").resolve()):
        raise ValueError("select a demo output outside the formal eval directory")
    with checkpoint.writer_lock(parent):
        checkpoint.repair_diagnostic_tail(parent / "invalid.jsonl")
        return _evaluate_locked(
            run_dir, split, device, video, env_factory, parent, demo_start
        )


def _evaluate_locked(run_dir, split, device, video, env_factory, parent, demo_start):
    state = checkpoint.load(run_dir)
    verify_implementation(run_dir, state, implementation_digest())
    if state["digest"] != config_digest():
        raise ValueError("checkpoint configuration digest differs from current inputs")
    if state.get("scope") == "smoke" and (
        split != "train" or demo_start != state["smoke_start"]
    ):
        raise ValueError(
            "smoke checkpoints permit only a demo of the selected training start"
        )
    config = state["config"]
    if split == "test" and state["steps"] != config["steps"]:
        raise ValueError(
            "held-out test evaluation requires the final fixed-budget checkpoint"
        )
    starts = load_starts(split)
    final = parent / f"update-{state['update']:08d}"
    if demo_start:
        starts = [s for s in starts if f"{s['world']}/{s['start']}" == demo_start]
        if len(starts) != 1:
            raise ValueError(f"unknown {split} demo start: {demo_start}")
        final = parent / f"demo-{state['update']:08d}-{uuid.uuid4().hex}"
    if env_factory is make_env:
        recorded = json.loads((run_dir / "run.json").read_text())["game_inputs"]
        verify_game_inputs(recorded, starts)
    if final.is_dir():
        return final
    rng = checkpoint.rng_state()
    try:
        seed = int(state["seed"]) + (10000 if split == "validation" else 20000)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        algorithm = None
        with tempfile.TemporaryDirectory(dir=parent) as work:
            output = Path(work) / "data"
            output.mkdir()
            for index, start in enumerate(starts):
                for attempt in range(1, 4):
                    env = env_factory(state["arm"], [start], seed)
                    recorder = None
                    attempt_file = Path(work) / "episode.jsonl"
                    attempt_file.write_text("")
                    context = {
                        "arm": state["arm"],
                        "seed": state["seed"],
                        "world": start["world"],
                        "start": start["start"],
                        "update": state["update"],
                        "steps": state["steps"],
                        "split": split,
                        "demo": demo_start is not None,
                        "episode": index,
                        "attempt": attempt,
                    }
                    try:
                        if video and index == 0 and (split == "test" or demo_start):
                            recorder = Recording(output / "episode-0000.mp4")
                            env.presentation = recorder
                        observation, _ = env.reset()
                        if algorithm is None:
                            algorithm = build_ppo(
                                env.observation_space, env.action_space, config, device
                            )
                            algorithm.load_state_dict(state["algorithm"].copy())
                            algorithm.eval()
                        metrics = EpisodeMetrics()
                        decision = 0
                        while True:
                            action = choose_action(algorithm, observation, greedy=True)
                            observation, reward, terminated, truncated, info = env.step(
                                action
                            )
                            trace = info["trace"]
                            decision += 1
                            checkpoint.write_jsonl(
                                attempt_file,
                                {
                                    **trace,
                                    **context,
                                    "decision": decision,
                                    "reward": float(reward),
                                },
                            )
                            metrics.update(trace)
                            if terminated or truncated:
                                break
                        summary = {
                            **metrics.summary(),
                            **context,
                            "outcome": trace["outcome"],
                            "death_source": trace.get("death_source"),
                            "decisions": decision,
                        }
                        if recorder:
                            if recorder.frames != 1 + metrics.ticks:
                                raise InvalidEpisode(
                                    "Presentation duration differs from the evaluated trajectory"
                                )
                            summary["video_frames"] = recorder.frames
                            summary["video_fps"] = recorder.fps
                            summary["video"] = "episode-0000.mp4"
                        checkpoint.write_jsonl(output / "episodes.jsonl", summary)
                        with (
                            attempt_file.open("rb") as source,
                            (output / "traces.jsonl").open("ab") as dest,
                        ):
                            shutil.copyfileobj(source, dest)
                        break
                    except InvalidEpisode as exc:
                        checkpoint.write_jsonl(
                            parent / "invalid.jsonl", {**context, "error": str(exc)}
                        )
                        if attempt == 3:
                            raise
                    finally:
                        if recorder:
                            recorder.close()
                        env.close()
            os.rename(output, final)
        return final
    finally:
        checkpoint.restore_rng(rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--split", choices=["train", "test", "validation"], default="test"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--demo-start",
        metavar="WORLD/START",
        help="Replay one scheduled start in a separate live demonstration.",
    )
    parser.add_argument(
        "--demo-output",
        type=Path,
        help="Directory for independently recorded demo sessions.",
    )
    args = parser.parse_args()
    print(
        evaluate(
            args.run_dir,
            args.split,
            args.device,
            not args.no_video,
            demo_start=args.demo_start,
            demo_output=args.demo_output,
        )
    )


if __name__ == "__main__":
    main()
