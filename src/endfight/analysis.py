"""Measure game outcomes, compare paired starts, and replay recorded events."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .config import ARMS, config_digest, load_starts, rows
from .rewards import RewardAccumulator


class EpisodeMetrics:
    """Accumulate physical outcomes independently of the selected reward."""

    def __init__(self):
        self.ticks = self.decisions = self.windows = self.skipped = self.missed = 0
        self.attacks = self.hits = self.repeat_ticks = 0
        self.gross = self.record = self.healing = self.crystals = 0.0
        self.maximum = self.minimum = self.hp = 200.0
        self.outcome, self.cause = "ongoing", "none"
        self.first_hit = self.first_crystal = None
        self.in_window = self.window_attempt = self.window_hit = False
        self.below20 = False
        self.redzone_decisions = self.redzone_attempts = 0

    def _end_window(self):
        if self.in_window:
            self.skipped += int(not self.window_attempt and not self.window_hit)
            self.missed += int(self.window_attempt and not self.window_hit)
        self.in_window = self.window_attempt = self.window_hit = False

    def update(self, trace):
        ticks = int(trace["ticks"])
        gross, new = trace["gross_damage"], trace["new_progress"]
        eligible = bool(trace.get("eligible")) and not (trace.get("danger") or trace.get("recovering"))
        attempted = bool(trace.get("attempted"))
        self.redzone_decisions += int(self.below20)
        self.redzone_attempts += int(self.below20 and attempted)
        if eligible:
            if not self.in_window:
                self.windows += 1
                self.in_window = True
            self.window_attempt |= attempted
            self.window_hit |= gross > 0
        else:
            self._end_window()
        self.decisions += 1
        self.ticks += ticks
        self.attacks += int(attempted)
        self.hits += int(gross > 0)
        if gross > 0 and self.first_hit is None:
            self.first_hit = self.decisions
        broken = trace.get("crystals", 0)
        if broken > 0 and self.first_crystal is None:
            self.first_crystal = self.decisions
        self.crystals += broken
        self.gross += gross
        self.record += new
        self.healing += trace.get("healing", 0)
        self.repeat_ticks += ticks if gross > new + 1e-6 else 0
        self.maximum = trace.get("dragon_max_hp", self.maximum)
        self.hp = float(trace["dragon_hp"])
        self.minimum = min(self.minimum, self.hp, trace.get("min_hp", self.hp))
        self.below20 = self.minimum < self.maximum * 0.20
        self.outcome, self.cause = trace["outcome"], trace.get("death_source", "none")
        if self.outcome != "ongoing":
            self._end_window()

    def summary(self):
        return {
            "outcome": self.outcome, "death_source": self.cause, "win": int(self.outcome == "win"),
            "decisions": self.decisions, "ticks": self.ticks, "attack_decisions": self.attacks,
            "hit_decisions": self.hits, "opportunities": self.windows,
            "skipped_windows": self.skipped, "attempted_no_hit_windows": self.missed,
            "gross_damage": self.gross, "new_progress": self.record, "healing": self.healing,
            "repeated_damage_fraction": (self.gross - self.record) / self.maximum,
            "ticks_in_decisions_with_repeated_damage": self.repeat_ticks,
            "first_hit_decision": self.first_hit, "first_crystal_decision": self.first_crystal,
            "crystals_destroyed": self.crystals, "min_hp": self.minimum, "final_hp": self.hp,
            "reached_50pct": int(self.minimum <= self.maximum * 0.5),
            "reached_below_20pct": int(self.below20),
            "post_threshold_decisions": self.redzone_decisions,
            "post_threshold_attack_decisions": self.redzone_attempts,
            "eligible_low_hp_death": int(self.outcome == "death" and self.cause == "dragon"
                                         and 0 < self.hp < self.maximum * 0.20),
        }


def read_jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def rescore(path, output):
    if Path(output).resolve() == Path(path).resolve():
        raise ValueError("Choose a separate output for rescored transitions")
    acc = None
    previous = None
    with Path(output).open("x") as stream:
        for row in read_jsonl(path):
            key = (row.get("arm"), row.get("seed"), row["episode"])
            if key != previous:
                if row["decision"] != 1:
                    raise ValueError(f"Episode {key} starts mid-trajectory")
                acc, previous = RewardAccumulator(row.get("arm", "R0")), key
            scores = acc.step(row["events"], row["outcome"], row["death_source"])["scores"]
            if row.get("scores") and any(not math.isclose(scores[a], row["scores"][a], abs_tol=1e-6)
                                         for a in ARMS):
                raise ValueError(f"Recorded and replayed scores differ at {key}, step {row['decision']}")
            stream.write(json.dumps({"arm": key[0], "seed": key[1], "episode": key[2],
                                     "decision": row["decision"], "scores": scores}) + "\n")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def measures(episodes):
    wins = sum(e["win"] for e in episodes)
    windows = sum(e["opportunities"] for e in episodes)
    low = [e for e in episodes if e["reached_below_20pct"]]
    return {
        "episodes": len(episodes), "wins": wins, "win_rate": ratio(wins, len(episodes)),
        "deaths": sum(e["outcome"] in ("death", "mutual") for e in episodes),
        "timeouts": sum(e["outcome"] == "timeout" for e in episodes),
        "episodes_hit": sum(e["first_hit_decision"] is not None for e in episodes),
        "episodes_crystal": sum(e["first_crystal_decision"] is not None for e in episodes),
        "reached_half": sum(e["reached_50pct"] for e in episodes), "reached_low": len(low),
        "wins_after_low": sum(e["win"] for e in low),
        "win_rate_after_low": ratio(sum(e["win"] for e in low), len(low)),
        "deaths_at_low_to_dragon": sum(e["eligible_low_hp_death"] for e in episodes),
        "opportunities": windows, "skipped_windows": sum(e["skipped_windows"] for e in episodes),
        "skipped_fraction": ratio(sum(e["skipped_windows"] for e in episodes), windows),
        "mean_repeated_damage": statistics.mean(e["repeated_damage_fraction"] for e in episodes),
        "mean_min_hp": statistics.mean(e["min_hp"] for e in episodes),
        "mean_final_hp": statistics.mean(e["final_hp"] for e in episodes),
    }


def write_csv(path, data):
    if not data:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def _by_start(path, arm, seed, split):
    expected = {(s["world"], s["start"]) for s in load_starts(split)}
    episodes = {}
    for row in read_jsonl(path):
        key = (row["world"], row["start"])
        if (row["arm"], row["seed"], row["split"]) != (arm, seed, split) or key in episodes:
            raise ValueError(f"Duplicate or mislabeled episode in {path}")
        if row["outcome"] not in {"win", "death", "mutual", "timeout", "abandon"}:
            raise ValueError(f"Incomplete outcome in {path}")
        episodes[key] = row
    if set(episodes) != expected:
        raise ValueError(f"Evaluation starts differ from frozen manifest in {path}")
    return episodes


def summarize(experiment: Path, output: Path, allow_partial=False):
    groups, by_seed, contrasts, validation, exposures = {}, [], [], [], []
    budgets = set()
    for row in rows("runs"):
        arm, seed = row["arm"], int(row["seed"])
        run = experiment / arm / str(seed)
        latest = run / "checkpoints/latest.json"
        if not latest.is_file():
            if allow_partial:
                continue
            raise FileNotFoundError(latest)
        meta = json.loads((run / "run.json").read_text())
        if meta["digest"] != config_digest():
            raise ValueError(f"Configuration differs from the active experiment in {run}")
        name = Path(json.loads(latest.read_text())["file"]).stem
        path = run / "eval" / "test" / name / "episodes.jsonl"
        if not path.is_file() and allow_partial:
            continue
        episodes = _by_start(path, arm, seed, "test")
        budget = meta["ppo"]["steps"]
        if any(e["steps"] != budget for e in episodes.values()):
            raise ValueError(f"Test checkpoint misses training budget in {run}")
        budgets.add(budget)
        groups[arm, seed] = episodes
        by_seed.append({"arm": arm, "seed": seed, **measures(list(episodes.values()))})
        training = run / "train/episodes.jsonl"
        completed = eligible = 0
        if training.is_file():
            for e in read_jsonl(training):
                if "eligible_low_hp_death" in e:
                    completed += 1
                    eligible += e["eligible_low_hp_death"]
        exposures.append({"arm": arm, "seed": seed, "complete_training_episodes": completed,
                          "eligible_low_hp_deaths": eligible})
        for p in sorted((run / "eval/validation").glob("update-*/episodes.jsonl")):
            sample = list(_by_start(p, arm, seed, "validation").values())
            validation.append({"arm": arm, "seed": seed, "steps": sample[0]["steps"], **measures(sample)})
    if not by_seed or len(budgets) != 1:
        raise ValueError("A comparison needs completed evaluations at a common budget")
    for before, after in [("R0","R1"),("R1","R2"),("R2","R3"),("R2","R4"),
                          ("R4","R5"),("R5","R6"),("R6","R7")]:
        for seed in sorted({key[1] for key in groups}):
            a, b = groups.get((before, seed)), groups.get((after, seed))
            if a is None or b is None:
                continue
            diff = [b[k]["win"] - a[k]["win"] for k in sorted(a)]
            contrasts.append({"from": before, "to": after, "seed": seed, "paired_starts": len(diff),
                              "gained_wins": diff.count(1), "lost_wins": diff.count(-1),
                              "paired_win_rate_difference": statistics.mean(diff)})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "test_by_seed.csv", by_seed)
    write_csv(output / "paired_differences.csv", contrasts)
    write_csv(output / "validation_curves.csv", validation)
    write_csv(output / "training_exposures.csv", exposures)
    by_arm = defaultdict(list)
    for row in by_seed:
        by_arm[row["arm"]].append(row["win_rate"])
    write_csv(output / "test_by_arm.csv", [
        {"arm": arm, "training_seeds": len(values), "mean_seed_win_rate": statistics.mean(values),
         "sd_across_training_seeds": statistics.stdev(values) if len(values) > 1 else None}
        for arm, values in by_arm.items()
    ])
    return by_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("summarize")
    report.add_argument("experiment", type=Path)
    report.add_argument("output", type=Path)
    report.add_argument("--allow-partial", action="store_true")
    replay = commands.add_parser("rescore")
    replay.add_argument("trace", type=Path)
    replay.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "rescore":
        rescore(args.trace, args.output)
    else:
        summarize(args.experiment, args.output, args.allow_partial)


if __name__ == "__main__":
    main()
