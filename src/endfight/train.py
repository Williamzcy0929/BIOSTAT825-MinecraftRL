"""Collect valid Minecraft transitions and apply stock on-policy Tianshou PPO."""

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import signal
import subprocess
import time

import numpy as np
import torch
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.torch_utils import policy_within_training_step

from . import checkpoint
from .analysis import EpisodeMetrics
from .config import (
    BED_ARM,
    BURST_ARM,
    STRATEGY_CONFIGS,
    TRAINABLE_ARMS,
    config_digest,
    load_config,
    load_starts,
)
from .envs import InvalidEpisode, make_env
from .distill_data import stratum, write_shard
from .evaluate import evaluate
from .model import build_ppo, choose_action
from .provenance import (
    game_inputs,
    implementation_digest,
    verify_game_inputs,
    verify_implementation,
)


def train(
    arm,
    seed,
    run_dir,
    device="cpu",
    steps=None,
    rollout=None,
    resume=False,
    validation_interval=None,
    stop_requested=lambda: False,
    env_factory=make_env,
    stop_after_updates=None,
    smoke_start=None,
    architecture=None,
):
    if stop_after_updates is not None and stop_after_updates < 1:
        raise ValueError("stop_after_updates must be positive")
    run_dir = Path(run_dir)
    with checkpoint.writer_lock(run_dir / "train"):
        checkpoint.repair_diagnostic_tail(run_dir / "train" / "invalid.jsonl")
        return _train_locked(
            arm,
            seed,
            run_dir,
            device,
            steps,
            rollout,
            resume,
            validation_interval,
            stop_requested,
            env_factory,
            stop_after_updates,
            smoke_start,
            architecture,
        )


def _train_locked(
    arm,
    seed,
    run_dir,
    device,
    steps,
    rollout,
    resume,
    validation_interval,
    stop_requested,
    env_factory,
    stop_after_updates,
    smoke_start,
    architecture,
):
    folder = run_dir / "train"
    paths = {
        name: folder / (name + ".jsonl") for name in ("traces", "episodes", "updates")
    }
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    config = dict(load_config("ppo"))
    digest = config_digest()
    implementation = implementation_digest()
    latest = run_dir / "checkpoints" / "latest.json"
    if resume and latest.exists():
        state = checkpoint.load(run_dir)
        verify_implementation(run_dir, state, implementation)
        if (state["arm"], state["seed"], state["digest"]) != (arm, seed, digest):
            raise ValueError("resume arm, seed or configuration mismatch")
        config = state["config"].copy()
    else:
        state = None
        if latest.exists() or any(
            path.exists() and path.stat().st_size for path in paths.values()
        ):
            raise FileExistsError(
                "existing run data; use --resume with a complete checkpoint"
            )
    if state:
        saved_architecture = config.get("architecture", "dense")
        if architecture is not None and architecture != saved_architecture:
            raise ValueError("cannot change architecture on resume")
        architecture = saved_architecture
    architecture = architecture or "dense"
    if architecture not in ("dense", "moe"):
        raise ValueError("PPO architecture must be dense or moe")
    stage3 = None
    if architecture == "moe":
        config["architecture"] = architecture
        stage3 = load_config("stage3")
        if state and json.loads((run_dir / "run.json").read_text())["stage3"] != stage3:
            raise ValueError("Stage 3 settings changed on resume")
    if state:
        saved_start = state.get("smoke_start")
        if smoke_start is not None and smoke_start != saved_start:
            raise ValueError("cannot change smoke start on resume")
        smoke_start = saved_start
    if smoke_start is not None:
        if validation_interval not in (None, 0):
            raise ValueError(
                "single-start smoke training requires validation interval zero"
            )
        validation_interval = 0
    scope = (
        "smoke"
        if smoke_start is not None
        else ("strategy" if arm in STRATEGY_CONFIGS else "formal")
    )
    if stage3 and smoke_start is None:
        scope = "architecture"
    for key, value in (
        ("steps", steps),
        ("rollout", rollout),
        ("validation_interval", validation_interval),
    ):
        if value is not None:
            if state and value != config[key]:
                raise ValueError(f"cannot change {key} on resume")
            config[key] = value
    config.setdefault("validation_interval", 16384)
    total, horizon = config["steps"], config["rollout"]
    interval = config["validation_interval"]
    if min(total, horizon, config["batch_size"]) < 2 or total % horizon == 1:
        raise ValueError(
            "PPO needs at least two transitions per update for advantage normalization"
        )
    if interval < 0 or (interval and interval % horizon):
        raise ValueError(
            "validation interval must be zero or a positive multiple of rollout"
        )
    splits = {s: load_starts(s) for s in ("train", "validation", "test")}
    if smoke_start is not None:
        selected = [
            s for s in splits["train"] if f"{s['world']}/{s['start']}" == smoke_start
        ]
        if len(selected) != 1:
            raise ValueError(f"unknown training smoke start: {smoke_start}")
        splits = {"train": selected}
    starts = splits["train"]
    all_starts = [start for manifest in splits.values() for start in manifest]
    staged = None
    if env_factory is make_env:
        if state:
            recorded = json.loads((run_dir / "run.json").read_text())["game_inputs"]
            verify_game_inputs(recorded, all_starts)
        else:
            staged = game_inputs(all_starts)
    committed = state["steps"] if state else 0
    update = state["update"] if state else 0
    episode = state["episode"] if state else 0
    next_start = state["next_start"] if state else 0
    env = env_factory(arm, starts, seed, start_index=next_start)
    try:
        algorithm = build_ppo(env.observation_space, env.action_space, config, device)
        if state:
            algorithm.load_state_dict(state["algorithm"].copy())
            checkpoint.reconcile(paths, state["offsets"])
            checkpoint.restore_rng(state["rng"])
        else:
            provenance = {
                "architecture": architecture,
                "stage3": stage3,
                "n_actions": int(env.action_space.n),
                "implementation_digest": implementation,
                "scope": scope,
                "bed_strategy": load_config("bed_strat") if arm == BED_ARM else None,
                "burst_dps": load_config("burst_dps") if arm == BURST_ARM else None,
                "smoke_start": smoke_start,
                "arm": arm,
                "seed": seed,
                "ppo": config,
                "digest": digest,
                "git": subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    cwd=Path(__file__).parent,
                ).stdout.strip()
                or None,
                "python": platform.python_version(),
                "torch": torch.__version__,
                "tianshou": importlib.metadata.version("tianshou"),
                "cuda": torch.version.cuda,
                "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                "device": device,
                "encounter": load_config("encounter"),
                "rewards": load_config("rewards"),
                "starts": splits,
                "game_inputs": staged,
            }
            checkpoint.atomic_write(
                run_dir / "run.json",
                lambda out: out.write(json.dumps(provenance, indent=2).encode()),
            )

        def commit():
            checkpoint.save(
                run_dir,
                {
                    "arm": arm,
                    "seed": seed,
                    "config": config,
                    "digest": digest,
                    "implementation_digest": implementation,
                    "steps": committed,
                    "update": update,
                    "episode": episode,
                    "next_start": next_start,
                    "scope": scope,
                    "smoke_start": smoke_start,
                    "open_episode": observation is not None,
                    "algorithm": algorithm.state_dict(),
                    "rng": checkpoint.rng_state(),
                    "offsets": checkpoint.offsets(paths),
                },
            )

        observation = None
        if not state:
            commit()
        elif state["open_episode"] and committed < total:
            checkpoint.write_jsonl(
                paths["episodes"],
                {
                    "episode": episode,
                    "status": "resume_restart",
                    "update": update,
                    "steps": committed,
                },
            )
        while True:
            if stop_after_updates is not None and update >= stop_after_updates:
                return committed
            if stop_requested() and committed < total:
                return committed
            if interval and committed and committed % interval == 0:
                env.close()
                if observation is not None:
                    checkpoint.write_jsonl(
                        paths["episodes"],
                        {
                            "episode": episode,
                            "status": "validation_restart",
                            "update": update,
                            "steps": committed,
                        },
                    )
                    observation = None
                evaluate(
                    run_dir, "validation", device, video=False, env_factory=env_factory
                )
                env = env_factory(arm, starts, seed, start_index=next_start)
            if committed >= total:
                return committed
            size = min(horizon, total - committed)
            buffer = ReplayBuffer(size=size, random_seed=seed + update)
            started = time.monotonic()
            failures = 0
            reset_seconds = 0.0
            changed_frames = 0
            nonblank_frames = 0
            hit_decisions = 0
            while len(buffer) < size:
                if observation is None:
                    current = next_start
                    episode += 1
                    metrics = EpisodeMetrics()
                    decision = 0
                context = {
                    "arm": arm,
                    "seed": seed,
                    "episode": episode,
                    "update": update + 1,
                    "world": starts[current]["world"],
                    "start": starts[current]["start"],
                }
                segment = []
                rows = []
                segment_changed = segment_nonblank = segment_hits = 0
                try:
                    if observation is None:
                        reset_began = time.monotonic()
                        observation, _ = env.reset()
                        reset_seconds += time.monotonic() - reset_began
                        next_start = env.next_start_index % len(starts)
                    while len(buffer) + len(segment) < size:
                        sample_info = (
                            {"stratum": stratum(env.packet), "start_index": current}
                            if stage3
                            else {}
                        )
                        action = choose_action(algorithm, observation)
                        following, reward, terminated, truncated, info = env.step(
                            action
                        )
                        trace = info["trace"]
                        if not math.isfinite(reward):
                            raise ValueError("non-finite environment reward")
                        rgb = following["rgb"][-3:]
                        segment_changed += int(
                            not np.array_equal(rgb, observation["rgb"][-3:])
                        )
                        segment_nonblank += int(np.max(rgb) != np.min(rgb))
                        segment_hits += int(trace["gross_damage"] > 0)
                        decision += 1
                        segment.append(
                            Batch(
                                obs=observation,
                                act=action,
                                rew=reward,
                                terminated=terminated,
                                truncated=truncated,
                                obs_next=following,
                                info=sample_info,
                            )
                        )
                        rows.append(
                            {
                                **trace,
                                **context,
                                "decision": decision,
                                "reward": float(reward),
                            }
                        )
                        metrics.update(trace)
                        observation = following
                        if terminated or truncated:
                            observation = None
                            break
                except InvalidEpisode as exc:
                    failures += 1
                    checkpoint.write_jsonl(
                        folder / "invalid.jsonl",
                        {
                            **context,
                            "error": str(exc),
                            "discarded_uncommitted": len(segment),
                        },
                    )
                    env.close()
                    env = env_factory(arm, starts, seed, start_index=current)
                    next_start = current
                    observation = None
                    if failures >= 3:
                        raise
                    continue
                changed_frames += segment_changed
                nonblank_frames += segment_nonblank
                hit_decisions += segment_hits
                for transition, row in zip(segment, rows, strict=True):
                    buffer.add(transition)
                    checkpoint.write_jsonl(paths["traces"], row)
                failures = 0
                if observation is None:
                    checkpoint.write_jsonl(
                        paths["episodes"],
                        {
                            **metrics.summary(),
                            **context,
                            "outcome": trace["outcome"],
                            "decisions": decision,
                        },
                    )
            del segment, rows
            lr = config["lr"] * min(1.0, 2.0 * (1.0 - committed / total))
            for group in algorithm.optim._optim.param_groups:
                group["lr"] = lr
            with policy_within_training_step(algorithm.policy):
                stats = algorithm.update(
                    buffer, batch_size=config["batch_size"], repeat=config["repeat"]
                )
            losses = {
                key: float(getattr(stats, key).mean)
                for key in ("loss", "actor_loss", "vf_loss", "ent_loss")
            }
            if not all(math.isfinite(value) for value in losses.values()):
                raise FloatingPointError(f"non-finite PPO losses: {losses}")
            if stage3:
                write_shard(
                    run_dir,
                    buffer,
                    committed,
                    total,
                    stage3["pool_size"],
                    seed,
                    update + 1,
                )
            del buffer
            committed += size
            update += 1
            elapsed = time.monotonic() - started
            max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_bytes = max_rss if platform.system() == "Darwin" else max_rss * 1024
            cuda_peak = (
                torch.cuda.max_memory_allocated(device)
                if torch.device(device).type == "cuda"
                else None
            )
            checkpoint.write_jsonl(
                paths["updates"],
                {
                    "update": update,
                    "steps": committed,
                    "lr": lr,
                    "seconds": elapsed,
                    "valid_decisions_per_second": size / elapsed,
                    "learner_peak_rss_bytes": rss_bytes,
                    "torch_cuda_peak_allocated_bytes": cuda_peak,
                    "reset_seconds": reset_seconds,
                    "decisions": size,
                    "changed_frames": changed_frames,
                    "nonblank_frames": nonblank_frames,
                    "effective_hit_decisions": hit_decisions,
                    "gradient_steps": stats.gradient_steps,
                    **losses,
                },
            )
            commit()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=TRAINABLE_ARMS)
    parser.add_argument("--seed", required=True, type=int, choices=[0, 1, 2])
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--architecture", choices=["dense", "moe"])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--rollout", type=int)
    parser.add_argument("--validation-interval", type=int)
    parser.add_argument(
        "--stop-after-updates",
        type=int,
        help="Exit successfully after this many total committed PPO updates.",
    )
    parser.add_argument(
        "--smoke-start",
        metavar="WORLD/START",
        help="Train on one staged training start with validation disabled.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, request_stop)
    committed = train(**vars(args), stop_requested=lambda: stopping)
    if stopping:
        budget = json.loads((args.run_dir / "run.json").read_text())["ppo"]["steps"]
        if committed < budget:
            raise SystemExit(75)


if __name__ == "__main__":
    main()
