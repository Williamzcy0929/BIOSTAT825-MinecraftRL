import pytest

from endfight.analysis import EpisodeMetrics
from endfight.config import ARMS, load_starts, run_row
from endfight.rewards import InvalidTrace, RewardAccumulator


def hp(identifier, before, after, player=True):
    return {
        "id": identifier,
        "type": "dragon_hp",
        "before": before,
        "after": after,
        "player": player,
    }


def test_healed_hp_vs_new_progress():
    a = RewardAccumulator("R2")
    attack = hp(0, 200, 160)
    events = [attack, hp(1, 160, 200, False), hp(2, 200, 160), attack]
    trace = a.step(events)
    assert trace["scores"]["R2"] == pytest.approx(0.4)
    assert trace["scores"]["R4"] == pytest.approx(0.2)
    assert (trace["gross_damage"], trace["new_progress"], trace["healing"]) == (
        80,
        40,
        40,
    )
    b = RewardAccumulator("R4").step([hp(0, 200, 160), hp(1, 160, 120)])
    assert b["scores"]["R2"] == b["scores"]["R4"] == pytest.approx(0.4)


def test_hp_trade_and_world_damage_attribution():
    a = RewardAccumulator("R3")
    d = a.step(
        [hp(0, 200, 170), {"id": 1, "type": "player_hp", "before": 20, "after": 16}]
    )
    assert d["reward"] == pytest.approx(-0.05)
    d = a.step([hp(2, 170, 100, False), hp(3, 100, 130, False), hp(4, 130, 90)])
    assert (d["gross_damage"], d["new_progress"], d["min_hp"]) == (40, 10, 90)


def test_initial_crystals_only_once_even_when_duplicates_have_new_ids():
    a = RewardAccumulator("R5")
    event = {"type": "crystal", "id": 2, "slot": "tower-2", "player": True}
    assert a.step([event, event])["reward"] == pytest.approx(0.02)
    assert a.step([{**event, "id": 3}])["reward"] == 0
    assert sum(a.step([])["reward"] for _ in range(100)) == 0
    assert (
        a.step([{**event, "id": 4, "slot": "tower-3", "player": False}])[
            "crystals_remaining"
        ]
        == 8
    )


@pytest.mark.parametrize(
    "health,expected", [(200, -1), (100, -0.375), (40, 0), (20, 0.125)]
)
def test_paired_eligible_death(health, expected):
    a = RewardAccumulator("R7")
    a.step([hp(0, 200, health)])
    scores = a.step([], "death", "dragon")["scores"]
    assert scores["R6"] == pytest.approx(min(0, expected))
    assert scores["R7"] == pytest.approx(expected)


def test_healing_before_death_and_other_endings():
    a = RewardAccumulator("R7")
    a.step([hp(0, 200, 20), hp(1, 20, 200, False)])
    assert a.step([], "death", "dragon")["reward"] == -1
    for outcome, source, terminal in [
        ("death", "self", -1),
        ("mutual", "dragon", -1),
        ("timeout", "none", 0),
        ("abandon", "none", -1),
    ]:
        a = RewardAccumulator("R7")
        a.step([hp(0, 200, 20)])
        assert a.step([], outcome, source)["components"]["terminal"] == terminal
    winning = RewardAccumulator("R7").step([hp(1, 200, 0)], "win")
    assert winning["scores"]["R0"] == winning["scores"]["R1"] == 1
    assert winning["reward"] == 2


def test_reject_lost_event_conflicting_id_and_invalid_termination():
    with pytest.raises(InvalidTrace):
        RewardAccumulator("R0").step([hp(0, 180, 150)])
    with pytest.raises(InvalidTrace):
        RewardAccumulator("R0").step([hp(0, 200, 5), hp(0, 5, 0)])
    a = RewardAccumulator("R1")
    with pytest.raises(InvalidTrace):
        a.step([], "disconnect")
    a.step([], "timeout")
    with pytest.raises(InvalidTrace):
        a.step([])


def test_behavior_windows_distinguish_missed_aim_and_avoidance():
    metrics = EpisodeMetrics()
    a = RewardAccumulator("R1")
    for i, (eligible, attempt, danger, outcome) in enumerate(
        [
            (True, False, False, "ongoing"),
            (True, True, False, "ongoing"),
            (True, False, True, "ongoing"),
            (True, False, False, "timeout"),
        ]
    ):
        metrics.update(
            {
                **a.step([], outcome),
                "ticks": 4,
                "outcome": outcome,
                "eligible": eligible,
                "attempted": attempt,
                "danger": danger,
            }
        )
    m = metrics.summary()
    assert (
        m["opportunities"],
        m["skipped_windows"],
        m["attempted_no_hit_windows"],
    ) == (2, 1, 1)
    assert m["first_hit_decision"] is None


def test_complete_paired_matrix_and_disjoint_world_seeds():
    assert {run_row(i) for i in range(24)} == {(a, s) for a in ARMS for s in (0, 1, 2)}
    sets = [
        {r["seed"] for r in load_starts(split)}
        for split in ("train", "validation", "test")
    ]
    assert len(set.union(*sets)) == sum(map(len, sets))
    assert len(load_starts("test")) == 16
