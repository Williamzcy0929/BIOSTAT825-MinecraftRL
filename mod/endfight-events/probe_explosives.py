"""Validate attribution using raw player use on a placed TNT block and bed in a disposable world."""

import argparse
import json
import math
from pathlib import Path

from endfight.config import ROOT
from endfight.envs.__main__ import read_starts
from endfight.envs.game import EndFight
from endfight.envs.storage import paths

DRAGON = "@e[type=minecraft:ender_dragon,limit=1]"


def run(args):
    runtime, templates, scratch = paths(args.runtime, args.templates, args.scratch)
    start = read_starts(args.starts, args.split, 1)[0]
    game = EndFight("R2", [start], seed=0, runtime=runtime, templates=templates, scratch=scratch)
    with args.output.open("x") as out:
        def step(stage, action=0, commands=()):
            _, _, done, _, info = game._decision(action, commands)
            packet = game.packet
            record = {"stage": stage, "commands": list(commands), "tick": game.ticks,
                      "target_block": packet.get("target_block"), "crosshair": packet.get("crosshair"),
                      "server_head": packet["dragon_head"], "client_eye": packet.get("client_eye"),
                      "player": {k: game.player[k] for k in ("x", "y", "z", "yaw", "pitch")},
                      "flint_damage": next((s["damage"] for s in game.player["stacks"] if s["slot"] == 40), None),
                      **info["trace"]}
            out.write(json.dumps(record) + "\n")
            out.flush()
            if done:
                raise RuntimeError(f"Probe ended early at {stage}: {record['outcome']}")
            return record

        try:
            game.reset()
            step("privileged_freeze_and_protect", 35, [
                f"data merge entity {DRAGON} {{NoAI:1b}}",
                "effect give @p minecraft:resistance 120 4 true",
            ])
            for kind in ("tnt", "bed"):
                hx, hy, hz = game.packet["dragon_head"]
                x, y, z = math.floor(hx), math.floor(hy), math.floor(hz) + 2
                target = "minecraft:tnt" if kind == "tnt" else "minecraft:white_bed"
                commands = [f"fill {x-1} {y-1} {z-1} {x+1} {y-1} {z+4} minecraft:obsidian"]
                if kind == "bed":
                    commands.extend([
                        f"setblock {x} {y} {z-1} minecraft:white_bed[facing=south,part=foot]",
                        f"setblock {x} {y} {z} minecraft:white_bed[facing=south,part=head]",
                    ])
                else:
                    commands.append(f"setblock {x} {y} {z} minecraft:tnt")
                eye_z = z + 3.5
                pitch = math.degrees(math.atan2(1.62 - (0.30 if kind == "bed" else .65), 3))
                commands.append(f"tp @p {x+.5} {y} {eye_z} 180 {pitch}")
                step(f"{kind}_setup", 0, commands)
                for _ in range(6):
                    if game.packet.get("target_block") == target:
                        break
                    step(f"{kind}_acquire_target")
                if game.packet.get("target_block") != target:
                    raise RuntimeError(f"Client crosshair did not acquire {target}")
                before_flint = next(s["damage"] for s in game.player["stacks"] if s["slot"] == 40)
                records = [step(f"{kind}_raw_use", 46)]
                for _ in range(23 if kind == "tnt" else 3):
                    if any(e["type"] == "dragon_hp" and e["player"] and e["before"] > e["after"]
                           and e.get("cause_id", "").startswith(kind + ":")
                           for row in records for e in row["events"]):
                        break
                    records.append(step(f"{kind}_wait"))
                hits = [e for row in records for e in row["events"] if e["type"] == "dragon_hp"
                        and e["player"] and e["before"] > e["after"]
                        and e.get("cause_id", "").startswith(kind + ":")]
                if not hits:
                    raise RuntimeError(f"No accepted dragon HP loss from the raw {kind} interaction")
                if kind == "tnt" and records[-1]["flint_damage"] != before_flint + 1:
                    raise RuntimeError("Expected one ignition use of the offhand flint and steel")
                print(f"{kind}: verified {sum(e['before'] - e['after'] for e in hits):.3f} dragon HP", flush=True)
                for _ in range(4):
                    step(f"{kind}_cooldown")
        finally:
            game.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=Path, default=ROOT / "manifests/starts.tsv")
    parser.add_argument("--split", default="train")
    parser.add_argument("--runtime")
    parser.add_argument("--templates")
    parser.add_argument("--scratch")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
