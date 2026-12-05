import csv
import json

import pytest

from endfight.analysis import EpisodeMetrics, measures, rescore, summarize
from endfight.config import config_digest, load_config, load_starts
from endfight.rewards import RewardAccumulator


def test_only_the_eligible_tick_counts_as_an_opportunity():
    score = RewardAccumulator("R0").step([], "timeout")
    behavior = [
        {"eligible": False, "attempted": True},
        {"eligible": True, "attempted": False, "hit": True},
        {"eligible": True, "attempted": False},
        {"danger": True, "eligible": True, "attempted": True},
    ]
    metrics = EpisodeMetrics()
    metrics.update(
        {**score, "outcome": "timeout", "ticks": 4, "tick_behavior": behavior}
    )
    row = metrics.summary()
    assert (
        row["opportunities"]
        == row["skipped_windows"]
        == row["hit_without_attempt_windows"]
        == 1
    )


def test_death_after_healing_is_distinct_from_eligible_low_hp_death():
    m = EpisodeMetrics()
    m.update(
        {
            "gross_damage": 190,
            "new_progress": 190,
            "dragon_hp": 10,
            "ticks": 4,
            "outcome": "ongoing",
        }
    )
    m.update(
        {
            "gross_damage": 0,
            "new_progress": 0,
            "dragon_hp": 180,
            "healing": 170,
            "ticks": 1,
            "outcome": "death",
            "death_source": "dragon",
        }
    )
    stats = measures([m.summary()])
    assert stats["reached_low"] == stats["deaths_after_low"] == 1
    assert stats["deaths_at_low_to_dragon"] == 0
    assert stats["skipped_fraction"] is None


def test_rescore_verifies_order_and_unique_repeat_ticks(tmp_path):
    def hit(i, tick, a, b, player):
        return dict(type="dragon_hp", id=i, tick=tick, before=a, after=b, player=player)

    events = [
        hit(1, 1, 200, 160, True),
        hit(2, 2, 160, 200, False),
        hit(3, 4, 200, 185, True),
        hit(4, 4, 185, 160, True),
    ]
    score = RewardAccumulator("R2").step(events, "timeout")
    assert score["repeated_damage_ticks"] == 1
    trace = dict(
        events=events,
        episode=0,
        decision=1,
        arm="R2",
        seed=0,
        outcome="timeout",
        death_source="none",
        scores=score["scores"],
        strategy_scores={"BedStrat": score["strategy_scores"]["BedStrat"]},
    )
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(trace) + "\n")
    rescore(path, tmp_path / "scores.jsonl")
    assert json.loads((tmp_path / "scores.jsonl").read_text())["scores"][
        "R4"
    ] == pytest.approx(0.2)
    assert json.loads((tmp_path / "scores.jsonl").read_text())["strategy_scores"][
        "BurstDPS"
    ] == pytest.approx(0.3)
    path.write_text(json.dumps({**trace, "burst_bonus": 0.1}))
    with pytest.raises(ValueError, match="strategy"):
        rescore(path, tmp_path / "missing-burst-score.jsonl")
    path.write_text(json.dumps({**trace, "decision": 2}))
    with pytest.raises(ValueError, match="Nonconsecutive"):
        rescore(path, tmp_path / "bad.jsonl")


def test_report_compares_only_matched_inputs_and_starts(tmp_path):
    split = load_starts("test")
    for arm in ("R0", "R1"):
        run = tmp_path / arm / "0"
        (run / "checkpoints").mkdir(parents=True)
        (run / "checkpoints/latest.json").write_text('{"file":"update-00000064.pt"}')
        metadata = dict(
            arm=arm,
            seed=0,
            scope="formal",
            implementation_digest="source-sha",
            ppo=load_config("ppo"),
            git="test",
            encounter={},
            rewards={},
            starts={"test": split},
            digest=config_digest(),
            game_inputs={"templates": {"a": "sha"}},
        )
        (run / "run.json").write_text(json.dumps(metadata))
        out = run / "eval/test/update-00000064"
        out.mkdir(parents=True)
        with (out / "episodes.jsonl").open("w") as stream:
            for start in split:
                m = EpisodeMetrics()
                m.update(
                    {
                        "ticks": 1,
                        "gross_damage": 0,
                        "new_progress": 0,
                        "dragon_hp": 200,
                        "outcome": "timeout",
                    }
                )
                row = {**m.summary(), **start, "seed": 0, "arm": arm, "steps": 65536}
                stream.write(json.dumps(row) + "\n")
    output = tmp_path / "report"
    report = summarize(tmp_path, output, allow_partial=True)
    assert len(report) == 2 and report[0]["episodes"] == 16
    with (output / "paired_differences.csv").open() as stream:
        contrast = next(csv.DictReader(stream))
    assert int(contrast["paired_starts"]) == 16
    assert float(contrast["paired_win_rate_difference"]) == 0
    for key, value in [
        ("game_inputs", {"templates": {"a": "changed"}}),
        ("ppo", {**metadata["ppo"], "rollout": 512}),
        ("scope", "smoke"),
    ]:
        (run / "run.json").write_text(json.dumps({**metadata, key: value}))
        with pytest.raises(ValueError):
            summarize(tmp_path, output, allow_partial=True)
