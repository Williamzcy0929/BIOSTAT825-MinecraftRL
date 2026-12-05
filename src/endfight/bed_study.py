"""Validate the bed-strategy bonus and compare the optional arm with matched R5."""

import argparse
import json
import math
from pathlib import Path
import statistics

from .analysis import _by_start, measures, protocol_signature, read_jsonl, write_csv
from .config import BED_ARM, config_digest, load_config, rows
from .rewards import RewardAccumulator


def check_trace(path):
    """Cross-check a single diagnostic episode against the original server HP events."""
    baseline, strategy = RewardAccumulator("R5"), RewardAccumulator(BED_ARM)
    weight = load_config("bed_strat")["bed_progress_weight"]
    bed_hp = first_hp = total_bonus = 0.0
    bed_blasts = tnt_hits = empty_steps = healed_steps = decisions = 0
    minimum = strategy.dragon_max
    seen, confirmed_beds = set(), set()
    for row in read_jsonl(path):
        decisions += 1
        inputs = (row["events"], row["outcome"], row["death_source"])
        base, shaped = baseline.step(*inputs), strategy.step(*inputs)
        delta = shaped["reward"] - base["reward"]
        expected_hp = 0.0
        for event in row["events"]:
            if event["type"] != "dragon_hp" or event["id"] in seen:
                continue
            seen.add(event["id"])
            cause = event.get("cause_id", "")
            before, after = event["before"], event["after"]
            if event["player"] and before > after:
                if (
                    str(cause).startswith("bed:")
                    and event.get("damage_source") == "badRespawnPoint"
                ):
                    confirmed_beds.add(cause)
                    expected_hp += max(0, minimum - after)
                elif (
                    cause in confirmed_beds
                    and before == 1
                    and after == 0
                    and "damage_source" not in event
                ):
                    expected_hp += max(0, minimum - after)
            minimum = min(after, minimum)
        expected = weight * expected_hp / strategy.dragon_max
        if (
            not math.isclose(delta, expected, abs_tol=1e-8)
            or base["scores"] != shaped["scores"]
        ):
            raise ValueError(f"Unexpected reward difference at decision {decisions}")
        if row.get("arm") == BED_ARM and not math.isclose(
            shaped["reward"], row["reward"], abs_tol=1e-8
        ):
            raise ValueError(
                f"Stored live strategy reward differs at decision {decisions}"
            )
        if not row["events"]:
            empty_steps += 1
        healed_steps += int(shaped["healing"] > 0)
        tnt_hits += sum(
            e["type"] == "dragon_hp"
            and e["before"] > e["after"]
            and str(e.get("cause_id", "")).startswith("tnt:")
            for e in row["events"]
        )
        bed_blasts += shaped["damaging_bed_blasts"]
        bed_hp += shaped["bed_damage"]
        first_hp += shaped["bed_new_progress"]
        total_bonus += delta
    if not (tnt_hits and bed_blasts and empty_steps and healed_steps):
        raise ValueError(
            "A reference check needs bed damage, TNT damage, healing and an empty step"
        )
    if not 0 < total_bonus <= weight + 1e-8:
        raise ValueError("Reference trace failed to exercise the bounded bed bonus")
    return {
        "decisions": decisions,
        "damaging_bed_blasts": bed_blasts,
        "bed_damage_hp": bed_hp,
        "bed_new_low_hp": first_hp,
        "extra_return_vs_R5": total_bonus,
        "tnt_damage_events": tnt_hits,
        "healing_decisions": healed_steps,
        "decisions_without_events": empty_steps,
    }


def compare(experiment, output):
    by_seed, paired = [], []
    common = None
    for entry in rows("bed_runs"):
        seed = int(entry["seed"])
        samples = {}
        for arm, scope, run in (
            ("R5", "formal", experiment / "R5" / str(seed)),
            (BED_ARM, "strategy", experiment / "extensions" / BED_ARM / str(seed)),
        ):
            meta = json.loads((run / "run.json").read_text())
            if (meta["arm"], meta["seed"], meta["scope"], meta["digest"]) != (
                arm,
                seed,
                scope,
                config_digest(),
            ) or not meta["game_inputs"]:
                raise ValueError(
                    f"Run identity or staged inputs disagree with study in {run}"
                )
            if arm == BED_ARM and meta.get("bed_strategy") != load_config("bed_strat"):
                raise ValueError(f"Bed study coefficients disagree in {run}")
            signature = protocol_signature(meta)
            if common is not None and signature != common:
                raise ValueError(
                    f"Budgets, game inputs or implementation differ in {run}"
                )
            common = signature
            latest = json.loads((run / "checkpoints/latest.json").read_text())["file"]
            starts = _by_start(
                run / "eval/test" / Path(latest).stem / "episodes.jsonl",
                arm,
                seed,
                "test",
            )
            if any(e["steps"] != meta["ppo"]["steps"] for e in starts.values()):
                raise ValueError(f"Expected final fixed-budget checkpoint in {run}")
            sample = list(starts.values())
            samples[arm] = starts
            exposure = 0
            count = 0
            for trace in read_jsonl(run / "train/traces.jsonl"):
                count += 1
                exposure += int(trace["bed_bonus"] > 0)
            if count != meta["ppo"]["steps"]:
                raise ValueError(
                    f"Training trace length differs from the fixed budget in {run}"
                )
            hits = sum(e["bed_damage"] > 0 for e in sample)
            by_seed.append(
                {
                    "arm": arm,
                    "seed": seed,
                    **measures(sample),
                    "training_decisions": count,
                    "training_decisions_with_bed_bonus": exposure,
                    "episodes_with_bed_damage": hits,
                    "bed_hit_episode_rate": hits / len(sample),
                    "bed_target_use_decisions": sum(
                        e["bed_target_use_decisions"] for e in sample
                    ),
                    "damaging_bed_blasts": sum(
                        e["damaging_bed_blasts"] for e in sample
                    ),
                    "mean_bed_damage_hp": statistics.mean(
                        e["bed_damage"] for e in sample
                    ),
                    "mean_new_bed_progress_hp": statistics.mean(
                        e["bed_new_progress"] for e in sample
                    ),
                    "mean_bed_self_damage_hp": statistics.mean(
                        e["bed_self_damage"] for e in sample
                    ),
                }
            )
        base, shaped = samples["R5"], samples[BED_ARM]
        paired.append(
            {
                "seed": seed,
                "paired_starts": len(base),
                "difference_in_win_rate": statistics.mean(
                    shaped[k]["win"] - base[k]["win"] for k in base
                ),
                "difference_in_bed_hit_episode_rate": statistics.mean(
                    int(shaped[k]["bed_damage"] > 0) - int(base[k]["bed_damage"] > 0)
                    for k in base
                ),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "bed_by_seed.csv", by_seed)
    write_csv(output / "bed_vs_R5_paired.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("trace", type=Path)
    report = commands.add_parser("compare")
    report.add_argument("experiment", type=Path)
    report.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        print(json.dumps(check_trace(args.trace), indent=2))
    else:
        compare(args.experiment, args.output)


if __name__ == "__main__":
    main()
