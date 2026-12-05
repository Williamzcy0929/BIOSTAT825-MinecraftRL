"""Measure game outcomes, compare paired starts, and replay recorded events."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

from .config import ARMS, BED_ARM, BURST_ARM, config_digest, load_starts, rows
from .rewards import RewardAccumulator


class EpisodeMetrics:
    """Accumulate physical outcomes independently of the selected reward."""

    def __init__(self):
        self.ticks = self.decisions = self.windows = self.skipped = self.missed = 0
        self.passive_hits = 0
        self.attacks = self.hits = self.repeat_ticks = 0
        self.gross = self.record = self.healing = self.crystals = 0.0
        self.bed_damage = self.bed_progress = self.bed_self_damage = self.bed_bonus = (
            0.0
        )
        self.bed_blasts = 0
        self.bed_use_decisions = 0
        self.peak_effective_dps = None
        self.maximum = self.minimum = self.hp = 200.0
        self.outcome, self.cause = "ongoing", "none"
        self.first_hit = self.first_crystal = None
        self.in_window = self.window_attempt = self.window_hit = False
        self.below20 = False
        self.redzone_decisions = self.redzone_attempts = 0

    def _end_window(self):
        if self.in_window:
            self.skipped += int(not self.window_attempt)
            self.passive_hits += int(not self.window_attempt and self.window_hit)
            self.missed += int(self.window_attempt and not self.window_hit)
        self.in_window = self.window_attempt = self.window_hit = False

    def _observe_window(self, tick):
        eligible = bool(tick.get("eligible")) and not (
            tick.get("danger") or tick.get("recovering")
        )
        if eligible:
            if not self.in_window:
                self.windows += 1
                self.in_window = True
            self.window_attempt |= bool(tick.get("attempted"))
            self.window_hit |= bool(tick.get("hit"))
        else:
            self._end_window()

    def update(self, trace):
        ticks = int(trace["ticks"])
        gross, new = trace["gross_damage"], trace["new_progress"]
        attempted = bool(trace.get("attempted"))
        self.redzone_decisions += int(self.below20)
        self.redzone_attempts += int(self.below20 and attempted)
        if "tick_behavior" in trace:
            if len(trace["tick_behavior"]) != ticks:
                raise ValueError(
                    "Behavior packet count differs from elapsed game ticks"
                )
            for tick in trace["tick_behavior"]:
                self._observe_window(tick)
            self.bed_use_decisions += int(
                any(t.get("bed_target_use") for t in trace["tick_behavior"])
            )
        else:
            self._observe_window({**trace, "hit": gross > 0})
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
        self.bed_damage += trace.get("bed_damage", 0)
        self.bed_progress += trace.get("bed_new_progress", 0)
        self.bed_self_damage += trace.get("bed_self_damage", 0)
        self.bed_blasts += trace.get("damaging_bed_blasts", 0)
        self.bed_bonus += trace.get("bed_bonus", 0)
        self.peak_effective_dps = trace.get("peak_effective_dps")
        self.gross += gross
        self.record += new
        self.healing += trace.get("healing", 0)
        self.repeat_ticks += trace.get("repeated_damage_ticks", 0)
        self.maximum = trace.get("dragon_max_hp", self.maximum)
        self.hp = float(trace["dragon_hp"])
        self.minimum = min(self.minimum, self.hp, trace.get("min_hp", self.hp))
        self.below20 = self.minimum < self.maximum * 0.20
        self.outcome, self.cause = trace["outcome"], trace.get("death_source", "none")
        if self.outcome != "ongoing":
            self._end_window()

    def summary(self):
        return {
            "outcome": self.outcome,
            "death_source": self.cause,
            "win": int(self.outcome == "win"),
            "decisions": self.decisions,
            "ticks": self.ticks,
            "attack_decisions": self.attacks,
            "hit_decisions": self.hits,
            "opportunities": self.windows,
            "skipped_windows": self.skipped,
            "attempted_no_hit_windows": self.missed,
            "hit_without_attempt_windows": self.passive_hits,
            "gross_damage": self.gross,
            "new_progress": self.record,
            "healing": self.healing,
            "repeated_damage_fraction": (self.gross - self.record) / self.maximum,
            "repeated_damage_ticks": self.repeat_ticks,
            "first_hit_decision": self.first_hit,
            "first_crystal_decision": self.first_crystal,
            "crystals_destroyed": self.crystals,
            "bed_damage": self.bed_damage,
            "bed_new_progress": self.bed_progress,
            "bed_self_damage": self.bed_self_damage,
            "damaging_bed_blasts": self.bed_blasts,
            "bed_target_use_decisions": self.bed_use_decisions,
            "bed_bonus": self.bed_bonus,
            "peak_effective_dps": self.peak_effective_dps,
            "min_hp": self.minimum,
            "final_hp": self.hp,
            "reached_50pct": int(self.minimum <= self.maximum * 0.5),
            "reached_below_20pct": int(self.below20),
            "post_threshold_decisions": self.redzone_decisions,
            "post_threshold_attack_decisions": self.redzone_attempts,
            "eligible_low_hp_death": int(
                self.outcome == "death"
                and self.cause == "dragon"
                and 0 < self.hp < self.maximum * 0.20
            ),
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
    decision = 0
    with Path(output).open("x") as stream:
        for row in read_jsonl(path):
            key = (row.get("arm"), row.get("seed"), row["episode"])
            if key != previous:
                acc, previous = RewardAccumulator(row.get("arm", "R0")), key
                decision = 0
            decision += 1
            if row["decision"] != decision:
                raise ValueError(
                    f"Nonconsecutive decisions at {key}: expected {decision}"
                )
            result = acc.step(row["events"], row["outcome"], row["death_source"])
            scores = result["scores"]
            expected = result["strategy_scores"]
            if (
                "burst_bonus" not in row
                and row.get("arm") != BURST_ARM
                and row.get("strategy_scores", {}).keys() == {BED_ARM}
            ):
                expected = {BED_ARM: expected[BED_ARM]}
            if ("strategy_scores" in row and row["strategy_scores"] != expected) or (
                "reward" in row
                and not math.isclose(row["reward"], result["reward"], abs_tol=1e-6)
            ):
                raise ValueError(
                    f"Recorded strategy or selected reward differs at {key}, step {decision}"
                )
            if row.get("scores") and any(
                not math.isclose(scores[a], row["scores"][a], abs_tol=1e-6)
                for a in ARMS
            ):
                raise ValueError(
                    f"Recorded and replayed scores differ at {key}, step {row['decision']}"
                )
            stream.write(
                json.dumps(
                    {
                        "arm": key[0],
                        "seed": key[1],
                        "episode": key[2],
                        "decision": row["decision"],
                        "scores": scores,
                        "strategy_scores": result["strategy_scores"],
                    }
                )
                + "\n"
            )


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def measures(episodes):
    wins = sum(e["win"] for e in episodes)
    windows = sum(e["opportunities"] for e in episodes)
    low = [e for e in episodes if e["reached_below_20pct"]]
    low_decisions = sum(e["post_threshold_decisions"] for e in low)
    low_attacks = sum(e["post_threshold_attack_decisions"] for e in low)
    return {
        "episodes": len(episodes),
        "wins": wins,
        "win_rate": ratio(wins, len(episodes)),
        "deaths": sum(e["outcome"] in ("death", "mutual") for e in episodes),
        "timeouts": sum(e["outcome"] == "timeout" for e in episodes),
        "episodes_hit": sum(e["first_hit_decision"] is not None for e in episodes),
        "episodes_crystal": sum(
            e["first_crystal_decision"] is not None for e in episodes
        ),
        "reached_half": sum(e["reached_50pct"] for e in episodes),
        "reached_low": len(low),
        "wins_after_low": sum(e["win"] for e in low),
        "win_rate_after_low": ratio(sum(e["win"] for e in low), len(low)),
        "deaths_after_low": sum(e["outcome"] in ("death", "mutual") for e in low),
        "post_threshold_attack_decisions": low_attacks,
        "post_threshold_decisions": low_decisions,
        "post_threshold_attack_fraction": ratio(low_attacks, low_decisions),
        "deaths_at_low_to_dragon": sum(e["eligible_low_hp_death"] for e in episodes),
        "opportunities": windows,
        "skipped_windows": sum(e["skipped_windows"] for e in episodes),
        "skipped_fraction": ratio(sum(e["skipped_windows"] for e in episodes), windows),
        "attempted_no_hit_windows": sum(
            e["attempted_no_hit_windows"] for e in episodes
        ),
        "hit_without_attempt_windows": sum(
            e["hit_without_attempt_windows"] for e in episodes
        ),
        "repeated_damage_ticks": sum(e["repeated_damage_ticks"] for e in episodes),
        "mean_repeated_damage": statistics.mean(
            e["repeated_damage_fraction"] for e in episodes
        ),
        "mean_min_hp": statistics.mean(e["min_hp"] for e in episodes),
        "mean_final_hp": statistics.mean(e["final_hp"] for e in episodes),
    }


def write_csv(path, data):
    if not data:
        path.unlink(missing_ok=True)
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
        if (row["arm"], row["seed"], row["split"]) != (
            arm,
            seed,
            split,
        ) or key in episodes:
            raise ValueError(f"Duplicate or mislabeled episode in {path}")
        if row["outcome"] not in {"win", "death", "mutual", "timeout", "abandon"}:
            raise ValueError(f"Incomplete outcome in {path}")
        episodes[key] = row
    if set(episodes) != expected:
        raise ValueError(f"Evaluation starts differ from frozen manifest in {path}")
    return episodes


def protocol_signature(meta):
    return tuple(
        meta[k]
        for k in (
            "implementation_digest",
            "ppo",
            "game_inputs",
            "encounter",
            "starts",
            "rewards",
        )
    )


def summarize(experiment: Path, output: Path, allow_partial=False):
    groups, by_seed, contrasts, validation, exposures = {}, [], [], [], []
    protocol = None
    for row in rows("runs"):
        arm, seed = row["arm"], int(row["seed"])
        run = experiment / arm / str(seed)
        latest = run / "checkpoints/latest.json"
        if not latest.is_file():
            if allow_partial:
                continue
            raise FileNotFoundError(latest)
        meta = json.loads((run / "run.json").read_text())
        if (meta["arm"], meta["seed"], meta.get("scope")) != (arm, seed, "formal"):
            raise ValueError(f"Expected the formal {arm} seed {seed} run in {run}")
        if meta["digest"] != config_digest() or not meta.get("game_inputs"):
            raise ValueError(
                f"Configuration differs from the active experiment in {run}"
            )
        resolved = protocol_signature(meta)
        if protocol is not None and resolved != protocol:
            raise ValueError(
                f"Resolved PPO settings, implementation or game inputs differ in {run}"
            )
        protocol = resolved
        name = Path(json.loads(latest.read_text())["file"]).stem
        path = run / "eval" / "test" / name / "episodes.jsonl"
        if not path.is_file() and allow_partial:
            continue
        episodes = _by_start(path, arm, seed, "test")
        budget = meta["ppo"]["steps"]
        if any(e["steps"] != budget for e in episodes.values()):
            raise ValueError(f"Test checkpoint misses training budget in {run}")
        groups[arm, seed] = episodes
        by_seed.append({"arm": arm, "seed": seed, **measures(list(episodes.values()))})
        training = run / "train/episodes.jsonl"
        completed = eligible = 0
        if training.is_file():
            for e in read_jsonl(training):
                if "eligible_low_hp_death" in e:
                    completed += 1
                    eligible += e["eligible_low_hp_death"]
        exposures.append(
            {
                "arm": arm,
                "seed": seed,
                "complete_training_episodes": completed,
                "eligible_low_hp_deaths": eligible,
            }
        )
        for p in sorted((run / "eval/validation").glob("update-*/episodes.jsonl")):
            sample = list(_by_start(p, arm, seed, "validation").values())
            validation.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "steps": sample[0]["steps"],
                    **measures(sample),
                }
            )
    if not by_seed:
        raise ValueError("A comparison needs completed evaluations")
    for before, after in [
        ("R0", "R1"),
        ("R1", "R2"),
        ("R2", "R3"),
        ("R2", "R4"),
        ("R4", "R5"),
        ("R5", "R6"),
        ("R6", "R7"),
    ]:
        for seed in sorted({key[1] for key in groups}):
            a, b = groups.get((before, seed)), groups.get((after, seed))
            if a is None or b is None:
                continue
            diff = [b[k]["win"] - a[k]["win"] for k in sorted(a)]
            contrasts.append(
                {
                    "from": before,
                    "to": after,
                    "seed": seed,
                    "paired_starts": len(diff),
                    "gained_wins": diff.count(1),
                    "lost_wins": diff.count(-1),
                    "paired_win_rate_difference": statistics.mean(diff),
                }
            )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "test_by_seed.csv", by_seed)
    write_csv(output / "paired_differences.csv", contrasts)
    write_csv(output / "validation_curves.csv", validation)
    write_csv(output / "training_exposures.csv", exposures)
    by_arm = defaultdict(list)
    for row in by_seed:
        by_arm[row["arm"]].append(row["win_rate"])
    write_csv(
        output / "test_by_arm.csv",
        [
            {
                "arm": arm,
                "training_seeds": len(values),
                "mean_seed_win_rate": statistics.mean(values),
                "sd_across_training_seeds": statistics.stdev(values)
                if len(values) > 1
                else None,
            }
            for arm, values in by_arm.items()
        ],
    )
    return by_seed


def plot_curves(report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (report / "validation_curves.csv").open(newline="") as stream:
        series = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for arm in ARMS:
        points = defaultdict(list)
        for row in series:
            if row["arm"] == arm:
                points[int(row["steps"])].append(row)
        if not points:
            continue
        steps = sorted(points)
        wins = [statistics.mean(float(r["win_rate"]) for r in points[n]) for n in steps]
        hits = [
            statistics.mean(
                int(r["episodes_hit"]) / int(r["episodes"]) for r in points[n]
            )
            for n in steps
        ]
        for ax, values in zip(axes, (wins, hits), strict=True):
            ax.plot(steps, values, marker=".", label=arm)
    for ax, label in zip(
        axes, ("Surviving kill rate", "Episodes with an effective hit"), strict=True
    ):
        ax.set(xlabel="Valid training decisions", ylabel=label, ylim=(-0.025, 1.025))
    axes[1].legend(ncols=2, fontsize=8)
    fig.savefig(report / "validation_curves.png", dpi=160)
    plt.close(fig)


def blind_review(experiment, output):
    """Make a masked set of the preselected first-start evaluation videos."""
    clips = output / "clips"
    clips.mkdir(parents=True, exist_ok=False)
    key, queue = [], []
    for run in rows("runs"):
        root = experiment / run["arm"] / str(run["seed"])
        latest = root / "checkpoints/latest.json"
        if not latest.is_file():
            continue
        name = Path(json.loads(latest.read_text())["file"]).stem
        folder = root / "eval/test" / name
        if not (folder / "episodes.jsonl").is_file():
            continue
        for episode in read_jsonl(folder / "episodes.jsonl"):
            if not episode.get("video"):
                continue
            src = folder / episode["video"]
            identity = "/".join(
                str(episode[k]) for k in ("arm", "seed", "world", "start", "update")
            )
            token = hashlib.sha256(identity.encode()).hexdigest()[:12]
            target = clips / (token + ".mp4")
            try:
                os.link(src, target)
            except OSError:
                shutil.copy2(src, target)
            key.append(
                {
                    "clip": token,
                    "arm": episode["arm"],
                    "seed": episode["seed"],
                    "world": episode["world"],
                    "start": episode["start"],
                    "events": str((folder / "traces.jsonl").relative_to(experiment)),
                    "episode": episode["episode"],
                }
            )
            queue.append(
                {
                    "clip": token,
                    "first_decision": "",
                    "last_decision": "",
                    "visible_opportunity": "",
                    "action_or_reason_for_waiting": "",
                }
            )
    if not queue:
        raise ValueError("No held-out evaluation videos found")
    write_csv(output / "review.csv", sorted(queue, key=lambda r: r["clip"]))
    write_csv(output / "researcher_key.csv", key)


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
    plot = commands.add_parser("plot")
    plot.add_argument("report", type=Path)
    blind = commands.add_parser("blind-review")
    blind.add_argument("experiment", type=Path)
    blind.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "rescore":
        rescore(args.trace, args.output)
    elif args.command == "summarize":
        summarize(args.experiment, args.output, args.allow_partial)
    elif args.command == "plot":
        plot_curves(args.report)
    else:
        blind_review(args.experiment, args.output)


if __name__ == "__main__":
    main()
