"""Materialize complete snapshots and exercise the pinned client on an allocated node."""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from endfight.config import ROOT, load_config
from .game import EndFight, ready
from .storage import hashes, paths, runtime_copy, template_path
from .transport import Client, InvalidEpisode


def read_starts(path, split, limit):
    with path.open() as stream:
        rows = (
            json.load(stream)
            if path.suffix == ".json"
            else list(csv.DictReader(stream, delimiter="\t"))
        )
    rows = [
        dict(
            r,
            seed=int(r["seed"]),
            x=float(r["x"]),
            z=float(r["z"]),
            yaw=float(r["yaw"]),
        )
        for r in rows
        if split is None or r["split"] == split
    ]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No starts matched the requested selection")
    return rows


def validate_saved(packet, start):
    config = load_config("encounter")
    fingerprint = packet["fingerprint"]
    player = packet["player"]
    items = {
        s["slot"]: (s["item"].removeprefix("minecraft:"), s["count"])
        for s in player["stacks"]
    }
    expected = config["inventory"]
    hotbar = [items.get(i, ("", 0))[0] for i in range(9)]
    if hotbar != expected["hotbar"] or items.get(40) != (expected["offhand"], 1):
        raise InvalidEpisode(f"Incorrect initial hotbar or offhand: {items}")
    for item in (
        "arrow",
        "cobblestone",
        "cooked_beef",
        "golden_apple",
        "tnt",
        "white_bed",
    ):
        target = config["beds"] if item == "white_bed" else expected[item]
        if sum(count for name, count in items.values() if name == item) != target:
            raise InvalidEpisode(f"Incorrect initial budget for {item}")
    armor = [items.get(i, ("", 0))[0] for i in range(36, 40)]
    if armor != [
        "diamond_boots",
        "diamond_leggings",
        "diamond_chestplate",
        "diamond_helmet",
    ]:
        raise InvalidEpisode(f"Incorrect initial armor: {armor}")
    for stack in player["stacks"]:
        slot = stack["slot"]
        requested = (
            {"infinity": expected["infinity"], "unbreaking": expected["unbreaking"]}
            if slot == 1
            else {}
        )
        if 36 <= slot <= 39:
            requested = {"protection": expected["protection"]}
        actual = {
            key.removeprefix("minecraft:"): value
            for key, value in stack.get("enchantments", {}).items()
        }
        if actual != requested:
            raise InvalidEpisode(
                f"Unexpected enchantments in inventory slot {slot}: {actual}"
            )
    if any(s["damage"] != 0 for s in player["stacks"]):
        raise InvalidEpisode("Initial equipment is damaged")
    if (
        packet["dragon_hp"] != config["dragon_max_hp"]
        or player["health"] != config["player_max_hp"]
        or player["food"] != 20
        or player["saturation"] != 5
        or player["selected_slot"] != 0
        or len(set(packet["intact_slots"])) != config["initial_crystals"]
        or packet["endermen"]
        or fingerprint["seed"] != start["seed"]
        or fingerprint["dimension"] != config["dimension"]
    ):
        raise InvalidEpisode("Invalid encounter state during preparation")


def prepare(start, runtime, templates, scratch):
    dest = template_path(templates, start)
    if dest.exists():
        meta = json.loads((dest / "manifest.json").read_text())
        if meta["start"] != start or hashes(dest / "world") != meta["files"]:
            raise InvalidEpisode(f"Existing template is inconsistent: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Only publish a complete world that passes the same cold reset as training.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".preparing-") as staging:
        root = Path(staging)
        source = template_path(root, start)
        source.mkdir(parents=True)
        job = runtime_copy(runtime, scratch)
        client = None
        try:
            client = Client(
                job / "runtime", start, "prepare", job, snapshot=source / "world"
            )
            packet, _ = ready(client, "saved")
            validate_saved(packet, start)
        except Exception:
            print(
                f"Preparation failed. Runtime and game log retained at {job}",
                flush=True,
            )
            raise
        finally:
            if client is not None:
                client.close()
        files = hashes(source / "world")
        meta = {
            "start": start,
            "display_name": packet["display_name"],
            "fingerprint": packet["fingerprint"],
            "files": files,
        }
        (source / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        shutil.rmtree(job)
        env = EndFight(
            "R0", [start], seed=0, runtime=runtime, templates=root, scratch=scratch
        )
        try:
            env.reset()
        finally:
            env.close()
        source.rename(dest)
        print(f"Verified template {dest}", flush=True)


def run_checks(args, starts, runtime, templates, scratch):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        for start in starts:
            env = EndFight(
                "R2",
                [start],
                seed=0,
                runtime=runtime,
                templates=templates,
                scratch=scratch,
            )
            try:
                obs, info = env.reset()
                if not env.observation_space.contains(obs) or np.ptp(env.render()) == 0:
                    raise InvalidEpisode("Invalid or blank initial policy observation")
                initial = env.render()
                changed = False
                for action in (0, 13, 22, 22, 35, 1):
                    obs, _, done, _, info = env.step(action)
                    changed |= not np.array_equal(initial, env.render())
                    write_trace(output, "policy_action_smoke", info)
                    if done:
                        raise InvalidEpisode(
                            "Encounter ended during initial smoke actions"
                        )
                if not changed:
                    raise InvalidEpisode(
                        "RGB never changed during camera or movement actions"
                    )
                if args.command == "probe":
                    probe(env, output)
            except Exception:
                env._retain_log()
                raise
            finally:
                env.close()


def write_trace(output, stage, info):
    output.write(json.dumps({"stage": stage, **info["trace"]}) + "\n")
    output.flush()


def probe(env, output):
    """Privileged event-path checks, segregated from policy action traces."""
    dragon = "@e[type=minecraft:ender_dragon,limit=1]"
    crystal = "@e[type=minecraft:end_crystal,sort=nearest,limit=1]"
    # Place a sword-wielding player within vanilla reach for the reference
    # action. A synthetic damage command cannot satisfy this attack check.
    _, _, _, _, result = env._decision(35, [f"data merge entity {dragon} {{NoAI:1b}}"])
    write_trace(output, "privileged_reference_setup", result)
    confirmed_sword = False
    for _ in range(8):
        x, y, z = env.packet.get("client_dragon_head", env.packet["dragon_head"])
        floor = math.floor(y - 1.62) - 1
        platform = f"setblock {math.floor(x)} {floor} {math.floor(z - 1.65)} minecraft:obsidian"
        # Explicit yaw 0 looks along +Z from the eye. The command's default
        # facing anchor is at the feet and points above a nearby target.
        position = f"tp @p {x} {y - 1.60} {z - 1.65} 0 0"
        _, _, _, _, result = env._decision(0, [platform, position])
        result["trace"]["reference_geometry"] = {
            key: env.packet.get(key)
            for key in (
                "dragon_head",
                "crosshair",
                "target_entity",
                "target_block",
                "client_dragon_head",
                "client_eye",
                "client_yaw",
                "client_pitch",
            )
        }
        result["trace"]["reference_player"] = {
            k: env.player[k] for k in ("x", "y", "z", "yaw", "pitch")
        }
        write_trace(output, "privileged_reference_position", result)
        _, _, done, _, result = env.step(13)
        write_trace(output, "reference_sword_action", result)
        if result["trace"]["gross_damage"] > 0:
            confirmed_sword = True
            break
        if done:
            raise InvalidEpisode(
                "Reference encounter ended before an effective sword hit"
            )
    # Start a healing opportunity near a surviving pillar. The observed HP
    # increase must be from the server event path; Python never synthesizes it.
    commands = [
        f"data merge entity {dragon} {{NoAI:0b}}",
        f"tp @p {env.start['x'] + 0.5} {env.spawn_y} {env.start['z'] + 0.5}",
        f"execute at {crystal} run tp {dragon} ~ ~4 ~",
        f"damage {dragon} 30 minecraft:explosion by @p",
    ]
    rows = []
    for step in range(101):
        _, _, done, _, info = env._decision(0, commands if step == 0 else ())
        write_trace(output, "privileged_dragon_damage_heal", info)
        rows.extend(info["trace"]["events"])
        if done:
            raise InvalidEpisode("Probe ended before its crystal and death checks")
        hit = any(
            e["type"] == "dragon_hp" and e["before"] > e["after"] and e["player"]
            for e in rows
        )
        heal = any(e["type"] == "dragon_hp" and e["before"] < e["after"] for e in rows)
        if hit and heal:
            break
    else:
        raise InvalidEpisode(
            "No confirmed attributed dragon hit and subsequent healing"
        )
    _, _, done, _, info = env._decision(
        0, [f"damage {crystal} 10 minecraft:player_attack by @p"]
    )
    write_trace(output, "privileged_crystal_damage", info)
    if done or not any(
        e["type"] == "crystal" and e["player"] for e in info["trace"]["events"]
    ):
        raise InvalidEpisode("No confirmed attributable original crystal break")
    _, _, done, _, info = env._decision(
        0, [f"damage @p 1000 minecraft:mob_attack by {dragon}"]
    )
    write_trace(output, "privileged_lethal_damage", info)
    if not done or (info["trace"]["outcome"], info["trace"]["death_source"]) != (
        "death",
        "dragon",
    ):
        raise InvalidEpisode("Missing dragon-attributed death")
    env.reset()
    if not confirmed_sword:
        raise InvalidEpisode("No accepted damage from the raw reference sword action")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "smoke", "probe"))
    parser.add_argument("--starts", type=Path, default=ROOT / "manifests/starts.tsv")
    parser.add_argument("--split")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--runtime")
    parser.add_argument("--templates")
    parser.add_argument("--scratch")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    starts = read_starts(args.starts, args.split, args.limit)
    runtime, templates, scratch = paths(args.runtime, args.templates, args.scratch)
    if args.command == "prepare":
        for start in starts:
            prepare(start, runtime, templates, scratch)
    elif args.output is None:
        parser.error("--output is required for smoke and probe")
    else:
        run_checks(args, starts, runtime, templates, scratch)


if __name__ == "__main__":
    main()
