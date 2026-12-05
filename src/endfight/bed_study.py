"""Check both strategy rewards and compare their policies with the matched R5 control."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
import statistics

from .analysis import _by_start, measures, protocol_signature, read_jsonl, write_csv
from .config import BED_ARM, BURST_ARM, config_digest, load_config, load_starts, rows
from .rewards import RewardAccumulator


def check_trace(path):
    """Cross-check a single diagnostic episode against the original server HP events."""
    baseline, strategy = RewardAccumulator("R5"), RewardAccumulator(BED_ARM)
    burst = RewardAccumulator(BURST_ARM)
    weight = load_config("bed_strat")["bed_progress_weight"]
    settings = load_config("burst_dps")
    window = settings["window_ticks"]
    tick_history = []
    peak_hp = burst_total = 0.0
    bed_hp = first_hp = total_bonus = 0.0
    bed_blasts = tnt_hits = empty_steps = healed_steps = decisions = 0
    minimum = strategy.dragon_max
    seen, confirmed_beds = set(), set()
    for row in read_jsonl(path):
        decisions += 1
        inputs = (row["events"], row["outcome"], row["death_source"])
        base, shaped = baseline.step(*inputs), strategy.step(*inputs)
        burst_step = burst.step(*inputs)
        delta = shaped["reward"] - base["reward"]
        expected_hp = 0.0
        progress = [0.0] * row["ticks"]
        for event in row["events"]:
            if event["type"] != "dragon_hp" or event["id"] in seen:
                continue
            seen.add(event["id"])
            cause = event.get("cause_id", "")
            before, after = event["before"], event["after"]
            if event["player"] and before > after:
                offset = event["tick"] - len(tick_history) - 1
                if not 0 <= offset < len(progress):
                    raise ValueError(f"HP event falls outside decision {decisions}")
                progress[offset] += max(0, minimum - after)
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
        previous_peak = peak_hp
        for hp in progress:
            tick_history.append(hp)
            peak_hp = max(peak_hp, math.fsum(tick_history[-window:]))
        expected_burst = (
            settings["peak_progress_weight"]
            * (peak_hp - previous_peak)
            / burst.dragon_max
        )
        burst_delta = burst_step["reward"] - base["reward"]
        if not math.isclose(
            burst_delta, expected_burst, abs_tol=1e-8
        ) or not math.isclose(
            burst_step["peak_effective_dps"], peak_hp * 20 / window, abs_tol=1e-8
        ):
            raise ValueError(f"Unexpected BurstDPS at decision {decisions}")
        burst_total += burst_delta
        live = {BED_ARM: shaped, BURST_ARM: burst_step}.get(row.get("arm"))
        if live is not None and not math.isclose(
            live["reward"], row["reward"], abs_tol=1e-8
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
        "burst_extra_return_vs_R5": burst_total,
        "peak_effective_dps": peak_hp * 20 / window,
        "tnt_damage_events": tnt_hits,
        "healing_decisions": healed_steps,
        "decisions_without_events": empty_steps,
    }


def _paired_outcomes(control, treatment):
    matches = [(base, treatment[key]) for key, base in control.items()]
    both_win = [(a, b) for a, b in matches if a["win"] and b["win"]]
    return {
        "paired_starts": len(matches),
        "difference_in_win_rate": statistics.mean(
            b["win"] - a["win"] for a, b in matches
        ),
        "difference_in_bed_hit_episode_rate": statistics.mean(
            (b["bed_damage"] > 0) - (a["bed_damage"] > 0) for a, b in matches
        ),
        "difference_in_timeout_rate": statistics.mean(
            (b["outcome"] == "timeout") - (a["outcome"] == "timeout")
            for a, b in matches
        ),
        "difference_in_peak_effective_dps": statistics.mean(
            b["peak_effective_dps"] - a["peak_effective_dps"] for a, b in matches
        ),
        "both_win_starts": len(both_win),
        "difference_in_ticks_among_paired_wins": (
            statistics.mean(b["ticks"] - a["ticks"] for a, b in both_win)
            if both_win
            else None
        ),
    }


def compare(experiment, output):
    by_seed, paired, bed_vs_r5 = [], [], []
    common = None
    seeds = [int(row["seed"]) for row in rows("runs") if row["arm"] == "R5"]
    strategies = [(row["arm"], int(row["seed"])) for row in rows("bed_runs")]
    if sorted(strategies) != sorted(
        (arm, seed) for arm in (BED_ARM, BURST_ARM) for seed in seeds
    ):
        raise ValueError("Exploratory training seeds differ from the R5 matrix")
    starts_manifest = {
        split: load_starts(split) for split in ("train", "validation", "test")
    }
    digest = config_digest()
    for seed in seeds:
        samples = {}
        for arm, scope, run in (
            ("R5", "formal", experiment / "R5" / str(seed)),
            (BED_ARM, "strategy", experiment / "extensions" / BED_ARM / str(seed)),
            (BURST_ARM, "strategy", experiment / "extensions" / BURST_ARM / str(seed)),
        ):
            meta = json.loads((run / "run.json").read_text())
            if (meta["arm"], meta["seed"], meta["scope"], meta["digest"]) != (
                arm,
                seed,
                scope,
                digest,
            ) or not meta["game_inputs"]:
                raise ValueError(
                    f"Run identity or staged inputs disagree with study in {run}"
                )
            if arm == BED_ARM and meta.get("bed_strategy") != load_config("bed_strat"):
                raise ValueError(f"Bed study coefficients disagree in {run}")
            if arm == BURST_ARM and meta.get("burst_dps") != load_config("burst_dps"):
                raise ValueError(f"BurstDPS settings disagree in {run}")
            if meta["starts"] != starts_manifest:
                raise ValueError(f"Run starts differ from the frozen schedule in {run}")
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
            bed_exposure = burst_exposure = count = 0
            for trace in read_jsonl(run / "train/traces.jsonl"):
                count += 1
                bed_exposure += int(trace["bed_bonus"] > 0)
                burst_exposure += int(trace["burst_bonus"] > 0)
            if count != meta["ppo"]["steps"]:
                raise ValueError(
                    f"Training trace length differs from the fixed budget in {run}"
                )
            hits = sum(e["bed_damage"] > 0 for e in sample)
            win_ticks = [e["ticks"] for e in sample if e["win"]]
            first_hits = [
                e["first_hit_decision"]
                for e in sample
                if e["first_hit_decision"] is not None
            ]
            by_seed.append(
                {
                    "arm": arm,
                    "seed": seed,
                    **measures(sample),
                    "training_decisions": count,
                    "training_decisions_with_bed_bonus": bed_exposure,
                    "training_decisions_with_burst_bonus": burst_exposure,
                    "mean_peak_effective_dps": statistics.mean(
                        e["peak_effective_dps"] for e in sample
                    ),
                    "timeout_rate": sum(e["outcome"] == "timeout" for e in sample)
                    / len(sample),
                    "mean_ticks_to_surviving_kill": statistics.mean(win_ticks)
                    if win_ticks
                    else None,
                    "mean_first_hit_decision_among_hits": statistics.mean(first_hits)
                    if first_hits
                    else None,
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
        for control, treatment in combinations(samples, 2):
            differences = _paired_outcomes(samples[control], samples[treatment])
            paired.append(
                {
                    "seed": seed,
                    "control": control,
                    "treatment": treatment,
                    **differences,
                }
            )
            if (control, treatment) == ("R5", BED_ARM):
                bed_vs_r5.append({"seed": seed, **differences})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "bed_by_seed.csv", by_seed)
    write_csv(output / "bed_vs_R5_paired.csv", bed_vs_r5)
    write_csv(output / "strategy_paired.csv", paired)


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
