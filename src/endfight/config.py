"""Load the versioned experiment inputs from a repository checkout."""

import csv
import hashlib
import os
from pathlib import Path
import sys

import yaml


_checkout = Path(__file__).resolve().parents[2]
_defaults = (
    _checkout
    if (_checkout / "manifests/runs.tsv").is_file()
    else Path(sys.prefix) / "share/minecraftrl"
)
ROOT = Path(os.environ.get("ENDFIGHT_ROOT", _defaults))
ARMS = tuple(f"R{i}" for i in range(8))
BED_ARM = "BedStrat"
BURST_ARM = "BurstDPS"
STRATEGY_CONFIGS = {BED_ARM: "bed_strat", BURST_ARM: "burst_dps"}
TRAINABLE_ARMS = (*ARMS, *STRATEGY_CONFIGS)


def load_config(name: str) -> dict:
    if name not in {
        "encounter",
        "ppo",
        "rewards",
        "stage3",
        *STRATEGY_CONFIGS.values(),
    }:
        raise ValueError(f"Unknown configuration {name!r}")
    with (ROOT / "configs" / f"{name}.yaml").open() as stream:
        return yaml.safe_load(stream)


def rows(name: str) -> list[dict]:
    with (ROOT / "manifests" / f"{name}.tsv").open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def load_starts(split: str) -> list[dict]:
    starts = rows("starts")
    worlds = {}
    seen = set()
    result = []
    for row in starts:
        row["seed"] = int(row["seed"])
        row["x"], row["z"] = int(row["x"]), int(row["z"])
        row["yaw"] = float(row["yaw"])
        key = (row["seed"], row["start"])
        if key in seen or worlds.setdefault(row["seed"], row["split"]) != row["split"]:
            raise ValueError(f"Duplicate start or world seed across splits: {row}")
        seen.add(key)
        if row["split"] == split:
            result.append(row)
    if not result:
        raise ValueError(f"No starts for split {split!r}")
    return result


def run_row(index: int) -> tuple[str, int]:
    matrix = rows("runs")
    if not 0 <= index < len(matrix) or int(matrix[index]["task"]) != index:
        raise ValueError(f"No matrix entry for task {index}")
    row = matrix[index]
    return row["arm"], int(row["seed"])


def config_digest() -> str:
    digest = hashlib.sha256()
    for directory, pattern in [("configs", "*.yaml"), ("manifests", "*.tsv")]:
        for path in sorted((ROOT / directory).glob(pattern)):
            if path.name == "stage3.yaml":
                continue  # Separate budget, recorded in each exploratory run.
            digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()
