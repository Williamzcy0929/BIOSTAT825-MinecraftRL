"""Freeze the architecture comparison using validation worlds and paired training seeds."""

import csv
import json
import statistics

from . import checkpoint
from .analysis import _by_start, protocol_signature
from .config import ARMS, config_digest, load_config, load_starts
from .distill_data import file_hash
from .provenance import implementation_digest


# Completed dense runs from the release immediately before the architecture extension.
PRE_STAGE3_DENSE = "8c3bdd14a6f76daea2e140dc2a26b578e43f4c0b48a81af9a2ff5a4843f814a8"
SEEDS = (0, 1, 2)


def read_meta(run):
    return json.loads((run / "run.json").read_text())


def latest_update(run):
    return int(checkpoint.checkpoint_path(run).stem.removeprefix("update-"))


def validation_sample(run, meta, update):
    path = run / "eval/validation" / f"update-{update:08d}" / "episodes.jsonl"
    sample = list(_by_start(path, meta["arm"], meta["seed"], "validation").values())
    steps = min(meta["ppo"]["steps"], update * meta["ppo"]["rollout"])
    if any(
        e["update"] != update or e["steps"] != steps or e.get("demo") for e in sample
    ):
        raise ValueError(f"Wrong validation checkpoint in {path}")
    return sample


def rank(sample):
    wins = [e["ticks"] for e in sample if e["win"]]
    return (
        len(wins),
        -statistics.mean(wins) if wins else 0,
        -statistics.mean(e["min_hp"] for e in sample),
    )


def select_reward(experiment):
    # Prior reports establish completion. Only identifiers are read from these tables.
    with (experiment / "report/test_by_seed.csv").open() as f:
        main = [(r["arm"], int(r["seed"])) for r in csv.DictReader(f)]
    with (experiment / "bed-report/strategy_paired.csv").open() as f:
        bed = [
            (r["control"], r["treatment"], int(r["seed"])) for r in csv.DictReader(f)
        ]
    if sorted(main) != sorted((arm, seed) for arm in ARMS for seed in SEEDS) or sorted(
        bed
    ) != sorted(
        (a, b, s)
        for a, b in (("R5", "BedStrat"), ("R5", "BurstDPS"), ("BedStrat", "BurstDPS"))
        for s in SEEDS
    ):
        raise ValueError("Stage 3 requires complete Stage 1 and Stage 2 reports")
    current = implementation_digest()
    starts = {s: load_starts(s) for s in ("train", "validation", "test")}
    scores = {}
    protocol = None
    for arm in ("R5", *(a for a in ARMS if a != "R5")):
        sample = []
        for seed in SEEDS:
            run = experiment / arm / str(seed)
            meta = read_meta(run)
            if (
                (meta["arm"], meta["seed"], meta["scope"]) != (arm, seed, "formal")
                or meta["implementation_digest"] not in {current, PRE_STAGE3_DENSE}
                or meta["digest"] != config_digest()
                or not meta["game_inputs"]
                or meta["starts"] != starts
                or meta.get("architecture", "dense") != "dense"
            ):
                raise ValueError(f"Incompatible dense control at {run}")
            signature = protocol_signature(meta)
            if protocol is not None and signature != protocol:
                raise ValueError(
                    f"Dense controls differ in training or game inputs at {run}"
                )
            protocol = signature
            update = latest_update(run)
            ppo = meta["ppo"]
            if update != (ppo["steps"] + ppo["rollout"] - 1) // ppo["rollout"]:
                raise ValueError(
                    f"Dense control has not reached its final update at {run}"
                )
            sample.extend(validation_sample(run, meta, update))
        scores[arm] = list(rank(sample))
    arm = max(scores, key=scores.get)
    run = experiment / arm / "0"
    selection = {
        "arm": arm,
        "seeds": list(SEEDS),
        "validation_ranks": scores,
        "ppo": read_meta(run)["ppo"],
        "digest": config_digest(),
        "stage3": load_config("stage3"),
        "implementation_digest": current,
        "dense_checkpoints": {
            str(s): file_hash(checkpoint.checkpoint_path(experiment / arm / str(s)))
            for s in SEEDS
        },
    }
    folder = experiment / "stage3"
    path = folder / "selection.json"
    with checkpoint.writer_lock(folder):
        if path.exists() and json.loads(path.read_text()) != selection:
            raise ValueError(
                "A different validation selection already exists in this Stage 3 directory"
            )
        checkpoint.atomic_write(
            path, lambda f: f.write(json.dumps(selection, indent=2).encode())
        )
    return selection


def selected_teacher(run):
    """Use one frozen MoE per seed. A smoke teacher can only produce a smoke student."""
    meta = read_meta(run)
    if meta.get("architecture") != "moe" or meta["scope"] not in {
        "architecture",
        "smoke",
    }:
        raise ValueError("Distillation needs a MoE training run")
    ppo = meta["ppo"]
    final = latest_update(run)
    if final != (ppo["steps"] + ppo["rollout"] - 1) // ppo["rollout"]:
        raise ValueError("The teacher has not finished its PPO budget")
    if meta["scope"] == "smoke":
        return final
    interval = ppo["validation_interval"]
    if interval <= 0 or ppo["steps"] % interval or interval % ppo["rollout"]:
        raise ValueError(
            "Stage 3 needs scheduled validation through the final PPO budget"
        )
    updates = range(interval // ppo["rollout"], final + 1, interval // ppo["rollout"])
    return max(updates, key=lambda u: (*rank(validation_sample(run, meta, u)), u))
