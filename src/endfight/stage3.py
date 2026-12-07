"""Select a validation reward and report paired dense, mixture and distilled policies."""

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from . import checkpoint
from .analysis import _by_start, measures, write_csv
from .bed_study import _paired_outcomes
from .config import config_digest, load_config
from .distill_data import file_hash
from .model import frozen_actor
from .provenance import implementation_digest, verify_game_inputs
from .stage3_selection import (
    SEEDS,
    latest_update,
    read_meta,
    select_reward,
    selected_teacher,
)


def selection(experiment):
    frozen = json.loads((experiment / "stage3/selection.json").read_text())
    if (
        frozen["implementation_digest"] != implementation_digest()
        or frozen["digest"] != config_digest()
        or frozen["stage3"] != load_config("stage3")
    ):
        raise ValueError(
            "Stage 3 code or configuration differs from the frozen selection"
        )
    return frozen


def training_settings(experiment, seed):
    frozen = selection(experiment)
    run = experiment / frozen["arm"] / str(seed)
    meta = read_meta(run)
    if (
        file_hash(checkpoint.checkpoint_path(run))
        != frozen["dense_checkpoints"][str(seed)]
    ):
        raise ValueError("Dense control checkpoint changed after reward selection")
    verify_game_inputs(
        meta["game_inputs"], [s for split in meta["starts"].values() for s in split]
    )
    ppo = frozen["ppo"]
    overrides = ("steps", "rollout", "validation_interval")
    if {**load_config("ppo"), **{k: ppo[k] for k in overrides}} != ppo:
        raise ValueError("The MoE must share its dense control's PPO settings")
    return frozen["arm"], *(ppo[k] for k in overrides)


@torch.inference_mode()
def actor_cost(state, obs, actions):
    actor = frozen_actor(
        state, obs["rgb"].shape[1], obs["state"].shape[1], actions, "cpu"
    )
    for _ in range(5):
        actor(obs)
    elapsed = []
    for _ in range(20):
        start = time.perf_counter_ns()
        actor(obs)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return sum(p.numel() for p in actor.parameters()), statistics.median(elapsed)


def summarize(experiment):
    frozen = selection(experiment)
    arm = frozen["arm"]
    folder = experiment / "stage3"
    results, paired = [], []
    for seed in SEEDS:
        dense = experiment / arm / str(seed)
        moe = folder / "moe" / str(seed)
        base, trained = read_meta(dense), read_meta(moe)
        if (
            file_hash(checkpoint.checkpoint_path(dense))
            != frozen["dense_checkpoints"][str(seed)]
        ):
            raise ValueError("Dense checkpoint changed since selection")
        if (
            trained["scope"] != "architecture"
            or trained["architecture"] != "moe"
            or trained["ppo"] != {**frozen["ppo"], "architecture": "moe"}
            or trained["stage3"] != frozen["stage3"]
        ):
            raise ValueError(
                "MoE PPO and dense control use incompatible training settings"
            )
        best, final = selected_teacher(moe), latest_update(moe)
        source_hash = file_hash(checkpoint.checkpoint_path(moe, best))
        first_shard = next(iter(sorted((moe / "pool").glob("update-*.npz"))))
        with np.load(first_shard, allow_pickle=False) as shard:
            obs = {k: shard[k][:1] for k in ("rgb", "state")}
        methods = [
            ("DensePPO", dense, latest_update(dense), "test"),
            ("MoEPPO", moe, final, "test"),
            ("MoETeacher", moe, best, "test" if final == best else "teacher-test"),
            ("KDUniform", folder / "uniform" / str(seed), None, "test"),
            ("KDBalanced", folder / "balanced" / str(seed), None, "test"),
        ]
        samples = {}
        costs = {}
        student_protocol = None
        for method, run, update, split_dir in methods:
            meta = read_meta(run)
            update = latest_update(run) if update is None else update
            state = checkpoint.load(run, update)
            if (
                any(
                    meta[k] != base[k]
                    for k in (
                        "arm",
                        "seed",
                        "digest",
                        "game_inputs",
                        "starts",
                        "encounter",
                        "rewards",
                    )
                )
                or (
                    state["arm"],
                    state["seed"],
                    state["update"],
                    state["digest"],
                    state["implementation_digest"],
                )
                != (arm, seed, update, frozen["digest"], meta["implementation_digest"])
                or (
                    method != "DensePPO"
                    and meta["implementation_digest"] != frozen["implementation_digest"]
                )
            ):
                raise ValueError(f"Mismatched policy or game protocol at {run}")
            if method.startswith("KD"):
                if (
                    meta["scope"] != "distillation"
                    or meta["pool_split"] != "train"
                    or meta["sampling"] != run.parent.name
                    or state["sampling"] != meta["sampling"]
                    or meta["teacher"]["checkpoint_sha256"] != source_hash
                    or meta["teacher"]["update"] != best
                    or state["teacher"] != meta["teacher"]
                    or state["config"] != meta["config"]
                    or state["config"]["architecture"] != "small"
                ):
                    raise ValueError(f"Wrong student or frozen teacher at {run}")
                signature = (meta["teacher"], meta["config"])
                if student_protocol is not None and signature != student_protocol:
                    raise ValueError(
                        "Students need the same data pool, teacher and gradient budget"
                    )
                student_protocol = signature
            if method != "MoETeacher" and state["steps"] != state["config"]["steps"]:
                raise ValueError(f"Incomplete final checkpoint at {run}")
            path = run / "eval" / split_dir / f"update-{update:08d}" / "episodes.jsonl"
            episodes = _by_start(path, arm, seed, "test")
            if any(
                e["update"] != update or e["steps"] != state["steps"] or e.get("demo")
                for e in episodes.values()
            ):
                raise ValueError(f"Evaluation does not match the checkpoint in {run}")
            samples[method] = episodes
            sample = list(episodes.values())
            if (run, update) not in costs:
                costs[run, update] = actor_cost(state, obs, trained["n_actions"])
            n_params, ms = costs[run, update]
            results.append(
                {
                    "method": method,
                    "reward": arm,
                    "seed": seed,
                    "update": update,
                    "ppo_decisions": 0 if method.startswith("KD") else state["steps"],
                    "offline_updates": state["steps"] if method.startswith("KD") else 0,
                    "actor_parameters": n_params,
                    "cpu_median_ms": ms,
                    "cpu_threads": torch.get_num_threads(),
                    **measures(sample),
                    "bed_hit_episode_rate": statistics.mean(
                        e["bed_damage"] > 0 for e in sample
                    ),
                    "mean_peak_effective_dps": statistics.mean(
                        e["peak_effective_dps"] for e in sample
                    ),
                }
            )
        for control, treatment in (
            ("DensePPO", "MoEPPO"),
            ("MoETeacher", "KDUniform"),
            ("MoETeacher", "KDBalanced"),
            ("KDUniform", "KDBalanced"),
        ):
            paired.append(
                {
                    "control": control,
                    "treatment": treatment,
                    "seed": seed,
                    **_paired_outcomes(samples[control], samples[treatment]),
                }
            )
    output = folder / "report"
    output.mkdir(exist_ok=True)
    write_csv(output / "by_seed.csv", results)
    write_csv(output / "paired.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "settings", "report"):
        cmd = commands.add_parser(name)
        cmd.add_argument("experiment", type=Path)
        if name == "settings":
            cmd.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.command == "select":
        print(json.dumps(select_reward(args.experiment), indent=2))
    elif args.command == "settings":
        print(*training_settings(args.experiment, args.seed))
    else:
        torch.set_num_threads(1)
        summarize(args.experiment)


if __name__ == "__main__":
    main()
