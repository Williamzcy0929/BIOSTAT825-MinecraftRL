"""Validate attribution using raw player use on a placed TNT block and bed in a disposable world."""

import argparse
import json
import math
from pathlib import Path

from endfight.config import BED_ARM, BURST_ARM, ROOT
from endfight.envs.__main__ import read_starts
from endfight.envs.game import EndFight
from endfight.envs.storage import paths

DRAGON = "@e[type=minecraft:ender_dragon,limit=1]"


def run(args):
    runtime, templates, scratch = paths(args.runtime, args.templates, args.scratch)
    start = read_starts(args.starts, args.split, 1)[0]
    game = EndFight(args.arm, [start], seed=0, runtime=runtime, templates=templates, scratch=scratch)
    with args.output.open("x") as out:
        def step(stage, action=0, commands=(), allow_win=False):
            _, _, done, _, info = game._decision(action, commands)
            packet = game.packet
            stacks = game.player["stacks"]
            record = {"stage": stage, "arm": args.arm, "commands": list(commands), "tick": game.ticks,
                      "target_block": packet.get("target_block"), "target_pos": packet.get("target_pos"),
                      "crosshair": packet.get("crosshair"), "selected_slot": game.player["selected_slot"],
                      "server_head": packet["dragon_head"], "client_eye": packet.get("client_eye"),
                      "player": {k: game.player[k] for k in ("x", "y", "z", "yaw", "pitch")},
                      "flint_damage": next((s["damage"] for s in stacks if s["slot"] == 40), None),
                      "inventory_beds": sum(s["count"] for s in stacks if s["item"] == "minecraft:white_bed"),
                      **info["trace"]}
            out.write(json.dumps(record) + "\n")
            out.flush()
            if done and not (allow_win and record["outcome"] == "win"):
                raise RuntimeError(f"Probe ended early at {stage}: {record['outcome']}")
            return record

        try:
            game.reset()
            step("privileged_freeze_and_protect", 35, [
                f"data merge entity {DRAGON} {{NoAI:1b}}",
                "effect give @p minecraft:resistance 120 4 true",
            ])
            # Guarantee a fresh HP record for the inventory-bed check even after a small blast.
            for kind in (("bed", "tnt") if args.place_bed else ("tnt", "bed")):
                hx, hy, hz = game.packet["dragon_head"]
                place_from_inventory = kind == "bed" and args.place_bed
                distance = 22 if place_from_inventory else (4 if kind == "tnt" and args.tnt_chain else 2)
                x, y, z = math.floor(hx), math.floor(hy), math.floor(hz) + distance
                target = "minecraft:tnt" if kind == "tnt" else "minecraft:white_bed"
                commands = [f"fill {x-1} {y-1} {z-3} {x+1} {y-1} {z+4} minecraft:obsidian"]
                if place_from_inventory:
                    commands.append(f"fill {x} {y} {z-1} {x} {y} {z} minecraft:air")
                elif kind == "bed":
                    commands.extend([
                        f"setblock {x} {y} {z-1} minecraft:white_bed[facing=south,part=foot]",
                        f"setblock {x} {y} {z} minecraft:white_bed[facing=south,part=head]",
                    ])
                else:
                    commands.append(f"setblock {x} {y} {z} minecraft:tnt")
                    if args.tnt_chain:
                        commands.append(f"setblock {x} {y} {z-2} minecraft:tnt")
                eye_z = z + 3.5
                aim_height = 0 if place_from_inventory else (.30 if kind == "bed" else .65)
                pitch = math.degrees(math.atan2(1.62 - aim_height, 3))
                commands.append(f"tp @p {x+.5} {y} {eye_z} 180 {pitch}")
                # An empty use on the sword allows the offhand flint to ignite TNT.
                step(f"{kind}_setup", 35 if kind == "tnt" else 0, commands)
                if place_from_inventory:
                    selection = step("bed_select_inventory_slot", 45)
                    for _ in range(12):
                        if game.player["selected_slot"] == 7 and game.packet.get("target_block") == "minecraft:obsidian":
                            break
                        step("bed_acquire_support", 45)
                    if game.player["selected_slot"] != 7 or game.packet.get("target_block") != "minecraft:obsidian":
                        raise RuntimeError("Could not select the eighth slot and aim at the support")
                    placement = step("bed_place_from_inventory", 46)
                    if placement["bed_bonus"] != 0:
                        raise RuntimeError("Bed placement earned a bonus")
                    release = step("bed_release_use")
                    if release["inventory_beds"] != selection["inventory_beds"] - 1 or release["bed_bonus"] != 0:
                        raise RuntimeError("Expected a single consumed bed with zero placement bonus")
                    # Stage the approach after placement, outside the dragon's collision volume.
                    step("bed_stage_dragon_approach", commands=[
                        f"execute as {DRAGON} at @s run tp @s ~ ~ ~{distance - 3}"])
                for _ in range(12):
                    if game.packet.get("target_block") == target and (kind != "tnt" or game.player["selected_slot"] == 0):
                        break
                    step(f"{kind}_acquire_target", 35 if kind == "tnt" else 0)
                if game.packet.get("target_block") != target:
                    raise RuntimeError(f"Client crosshair did not acquire {target}")
                if kind == "tnt" and game.player["selected_slot"] != 0:
                    raise RuntimeError("The TNT control needs the sword selected and flint in the offhand")
                before_flint = next(s["damage"] for s in game.player["stacks"] if s["slot"] == 40)
                records = [step(f"{kind}_raw_use", 46)]
                expected_sources = 2 if kind == "tnt" and args.tnt_chain else 1
                for _ in range(32 if kind == "tnt" else 3):
                    sources = {e["cause_id"] for row in records for e in row["events"]
                               if e["type"] == "dragon_hp" and e["player"] and e["before"] > e["after"]
                               and e.get("cause_id", "").startswith(kind + ":")}
                    if len(sources) == expected_sources:
                        break
                    records.append(step(f"{kind}_wait"))
                hits = [e for row in records for e in row["events"] if e["type"] == "dragon_hp"
                        and e["player"] and e["before"] > e["after"]
                        and e.get("cause_id", "").startswith(kind + ":")]
                if len({e["cause_id"] for e in hits}) != expected_sources:
                    raise RuntimeError(f"No accepted dragon HP loss from the raw {kind} interaction")
                if kind == "tnt" and records[-1]["flint_damage"] != before_flint + 1:
                    raise RuntimeError("Expected one ignition use of the offhand flint and steel")
                print(f"{kind}: verified {sum(e['before'] - e['after'] for e in hits):.3f} dragon HP", flush=True)
                for _ in range(4):
                    step(f"{kind}_cooldown")
                if place_from_inventory:
                    step("bed_restore_dragon_position", commands=[
                        f"execute as {DRAGON} at @s run tp @s ~ ~ ~{3 - distance}"])
            if args.death_flight:
                # A lethal command diagnoses the vanilla airborne transition independently of policy skill.
                commands = [f"data merge entity {DRAGON} {{NoAI:0b}}",
                            f"damage {DRAGON} 10000 minecraft:explosion by @p"]
                records = [step("flight_privileged_lethal_hit", commands=commands, allow_win=True)]
                for _ in range(600):
                    if records[-1]["outcome"] == "win":
                        break
                    records.append(step("flight_wait", allow_win=True))
                changes = [e for row in records for e in row["events"] if e["type"] == "dragon_hp"]
                initial = next((e for e in changes if e["before"] > 1 and e["after"] == 1 and e["player"]), None)
                final = next((e for e in changes if e["before"] == 1 and e["after"] == 0 and e["player"]), None)
                if initial is None or final is None or records[-1]["outcome"] != "win":
                    raise RuntimeError("Missing player-attributed airborne lethal hit, final HP or surviving win")
                print(f"death flight: accepted lethal hit at tick {initial['tick']}, win at {final['tick']}", flush=True)
        finally:
            game.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=Path, default=ROOT / "manifests/starts.tsv")
    parser.add_argument("--split", default="train")
    parser.add_argument("--arm", choices=("R2", BED_ARM, BURST_ARM), default="R2")
    parser.add_argument("--place-bed", action="store_true", help="Place a bed from the fixed inventory using raw actions")
    parser.add_argument("--tnt-chain", action="store_true")
    parser.add_argument("--death-flight", action="store_true")
    parser.add_argument("--runtime")
    parser.add_argument("--templates")
    parser.add_argument("--scratch")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
