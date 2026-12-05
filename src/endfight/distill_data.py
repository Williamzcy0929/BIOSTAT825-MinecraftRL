"""Sample valid MoE training observations for a common offline distillation pool."""

import hashlib

import numpy as np

from . import checkpoint


STRATA = ("danger_recovery", "tnt", "bed", "crystals", "perch", "flight")


def stratum(packet):
    """Classify a pre-action server packet. Labels only affect offline sampling."""
    player = packet["player"]
    if packet["danger"] or packet["recovering"] or packet["player_hp"] <= 8:
        return 0
    target = packet.get("target_block") or ""
    if player["selected_slot"] == 8 or target == "minecraft:tnt":
        return 1
    perched = packet["phase"].lower().startswith(("sitting", "landing"))
    near_fountain = player["x"] ** 2 + player["z"] ** 2 <= 12**2
    has_bed = any(
        s["item"].endswith("_bed") and s["count"] > 0 for s in player["stacks"]
    )
    if target.endswith("_bed") or (
        has_bed and (player["selected_slot"] == 7 or (perched and near_fountain))
    ):
        return 2
    if packet["intact_slots"]:
        return 3
    return 4 if perched else 5


def pool_quota(committed, size, total, capacity):
    limit = min(total, capacity)
    return ((committed + size) * limit // total) - (committed * limit // total)


def write_shard(run, buffer, committed, total, capacity, seed, update):
    count = pool_quota(committed, len(buffer), total, capacity)
    if not count:
        return
    rng = np.random.default_rng([seed, update])
    indices = np.sort(rng.choice(len(buffer), count, replace=False))
    sample = buffer[indices]
    path = run / "pool" / f"update-{update:08d}.npz"
    checkpoint.atomic_write(
        path,
        lambda f: np.savez_compressed(
            f,
            rgb=sample.obs.rgb,
            state=sample.obs.state,
            stratum=sample.info.stratum,
            start_index=sample.info.start_index,
            decision=committed + indices + 1,
        ),
    )


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_pool(run, meta):
    """Read only the shards implied by the completed PPO budget."""
    total, rollout = meta["ppo"]["steps"], meta["ppo"]["rollout"]
    capacity = meta["stage3"]["pool_size"]
    limit = min(total, capacity)
    arrays = {}
    digest = hashlib.sha256()
    offset = 0
    for update, begin in enumerate(range(0, total, rollout), 1):
        size = min(rollout, total - begin)
        count = pool_quota(begin, size, total, capacity)
        if not count:
            continue
        path = run / "pool" / f"update-{update:08d}.npz"
        digest.update(bytes.fromhex(file_hash(path)))
        with np.load(path, allow_pickle=False) as shard:
            indices = shard["start_index"]
            decision = shard["decision"]
            if not (
                indices.shape == decision.shape == (count,)
                and np.all((indices >= 0) & (indices < len(meta["starts"]["train"])))
                and np.all((decision > begin) & (decision <= begin + size))
                and np.all(np.diff(decision) > 0)
            ):
                raise ValueError(f"Invalid training starts or decisions in {path}")
            for key in ("rgb", "state", "stratum"):
                values = shard[key]
                if key not in arrays:
                    arrays[key] = np.empty(
                        (limit, *values.shape[1:]), dtype=values.dtype
                    )
                if (
                    values.shape != (count, *arrays[key].shape[1:])
                    or values.dtype != arrays[key].dtype
                ):
                    raise ValueError(f"Inconsistent {key} observations in {path}")
                arrays[key][offset : offset + count] = values
        offset += count
    if (
        offset != limit
        or not limit
        or arrays["rgb"].dtype != np.uint8
        or not np.all((arrays["stratum"] >= 0) & (arrays["stratum"] < len(STRATA)))
    ):
        raise ValueError("Invalid or incomplete training observation pool")
    return arrays, digest.hexdigest()
