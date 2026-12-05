import csv
import json
from pathlib import Path

import pytest

from endfight.analysis import EpisodeMetrics
from endfight.bed_study import check_trace, compare
from endfight.config import ARMS, BED_ARM, config_digest, load_config, load_starts, rows
from endfight.rewards import RewardAccumulator


def event(i, before, after, cause="bed:1", player=True):
    return {
        "id": i,
        "type": "dragon_hp",
        "before": before,
        "after": after,
        "cause_id": cause,
        "damage_source": "badRespawnPoint"
        if cause.startswith("bed:")
        else "explosion.player",
        "player": player,
    }


def test_extension_matches_control_except_for_new_bed_progress():
    a = RewardAccumulator(BED_ARM)
    first = event(0, 200, 160)
    step = a.step([first, first])
    assert set(step["scores"]) == set(ARMS)
    assert step["scores"]["R5"] == pytest.approx(0.2)
    assert step["components"]["bed_progress"] == pytest.approx(0.1)
    assert step["reward"] == pytest.approx(0.3)
    assert step["damaging_bed_blasts"] == 1
    step = a.step([event(1, 160, 200, player=False), event(2, 200, 160, "bed:2")])
    assert (
        step["bed_damage"] == 40
        and step["bed_new_progress"] == 0
        and step["bed_bonus"] == 0
    )
    step = a.step([event(3, 160, 100, "tnt:a"), event(4, 100, 50, "bed:npc", False)])
    assert step["bed_bonus"] == 0
    step = a.step([], "timeout")
    assert step["reward"] == step["scores"]["R5"] == 0


def test_self_damage_and_unknown_explosions_do_not_earn_strategy_credit():
    a = RewardAccumulator(BED_ARM)
    self_hit = {**event(0, 20, 0), "type": "player_hp"}
    wrong_source = {**event(1, 200, 180), "damage_source": "explosion.player"}
    step = a.step([wrong_source, self_hit], "death", "self")
    assert step["bed_self_damage"] == 20
    assert step["bed_bonus"] == 0 and step["reward"] == step["scores"]["R5"]


def test_confirmed_delayed_last_hp_and_total_bonus_bound():
    a = RewardAccumulator(BED_ARM)
    first = a.step([event(0, 200, 1)])
    delayed = event(1, 1, 0)
    del delayed["damage_source"]
    final = a.step([delayed], "win")
    assert first["bed_bonus"] + final["bed_bonus"] == pytest.approx(0.5)
    assert first["damaging_bed_blasts"] + final["damaging_bed_blasts"] == 1
    assert final["components"]["terminal"] == 1


def test_replay_of_a_real_bed_and_tnt_interaction():
    fixture = Path(__file__).parent / "fixtures/real_bed_tnt.jsonl"
    checked = check_trace(fixture)
    assert checked["bed_damage_hp"] == pytest.approx(41.83733)
    assert checked["bed_new_low_hp"] == pytest.approx(38.83733)
    assert checked["extra_return_vs_R5"] == pytest.approx(0.097093325)
    assert checked["damaging_bed_blasts"] == 1 and checked["tnt_damage_events"] == 2


def test_real_inventory_bed_placement_and_detonation():
    fixture = Path(__file__).parent / "fixtures/real_inventory_bed.jsonl"
    checked = check_trace(fixture)
    stages = {r["stage"]: r for r in map(json.loads, fixture.read_text().splitlines())}
    selected = stages["bed_select_inventory_slot"]
    placed = stages["bed_place_from_inventory"]
    used = stages["bed_raw_use"]
    assert selected["action"] == 45 and selected["inventory_beds"] == 4
    assert placed["action"] == used["action"] == 46
    assert placed["inventory_beds"] == used["inventory_beds"] == 3
    assert selected["reward"] == placed["reward"] == 0
    assert checked["damaging_bed_blasts"] == 1 and used["reward"] > 0
    assert checked["bed_damage_hp"] == pytest.approx(4.17961)
    assert checked["bed_new_low_hp"] == pytest.approx(4.17961)
    assert checked["extra_return_vs_R5"] == pytest.approx(0.010449025)


def test_separate_optional_matrix_and_matched_bed_report(tmp_path):
    assert len(rows("runs")) == 24 and all(row["arm"] in ARMS for row in rows("runs"))
    assert [(row["arm"], row["seed"]) for row in rows("bed_runs")] == [
        (BED_ARM, str(i)) for i in range(3)
    ]
    starts = load_starts("test")
    budget = 4
    for seed in range(3):
        for arm, scope, parent in [
            ("R5", "formal", tmp_path),
            (BED_ARM, "strategy", tmp_path / "extensions"),
        ]:
            run = parent / arm / str(seed)
            (run / "checkpoints").mkdir(parents=True)
            (run / "checkpoints/latest.json").write_text(
                '{"file":"update-00000064.pt"}'
            )
            meta = dict(
                arm=arm,
                scope=scope,
                seed=seed,
                digest=config_digest(),
                game_inputs={"bridge": "test"},
                bed_strategy=load_config("bed_strat"),
                implementation_digest="source",
                git="test",
                starts={"test": starts},
                encounter={},
                rewards={},
                ppo={"steps": budget},
            )
            (run / "run.json").write_text(json.dumps(meta))
            (run / "train").mkdir()
            traces = [
                {"bed_bonus": 0.1 if arm == BED_ARM and i == 0 else 0}
                for i in range(budget)
            ]
            (run / "train/traces.jsonl").write_text(
                "".join(json.dumps(t) + "\n" for t in traces)
            )
            out = run / "eval/test/update-00000064"
            out.mkdir(parents=True)
            with (out / "episodes.jsonl").open("w") as f:
                for start in starts:
                    m = EpisodeMetrics()
                    m.update(
                        {
                            **RewardAccumulator(arm).step([], "timeout"),
                            "ticks": 1,
                            "outcome": "timeout",
                        }
                    )
                    f.write(
                        json.dumps(
                            {
                                **m.summary(),
                                **start,
                                "seed": seed,
                                "arm": arm,
                                "steps": budget,
                            }
                        )
                        + "\n"
                    )
    compare(tmp_path, tmp_path / "bed-report")
    assert (
        len((tmp_path / "bed-report/bed_vs_R5_paired.csv").read_text().splitlines())
        == 4
    )
    with (tmp_path / "bed-report/bed_by_seed.csv").open() as f:
        assert [
            int(r["training_decisions_with_bed_bonus"]) for r in csv.DictReader(f)
        ] == [0, 1] * 3
    (run / "run.json").write_text(
        json.dumps({**meta, "implementation_digest": "different"})
    )
    with pytest.raises(ValueError, match="differ"):
        compare(tmp_path, tmp_path / "invalid-report")
