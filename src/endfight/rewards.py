"""Score one ordered server event stream under all eight rewards."""

import math
from collections.abc import Iterable, Mapping

from .config import ARMS, BED_ARM, TRAINABLE_ARMS, load_config


def _direct_bed_damage(event):
    cause = event.get("cause_id", "")
    return (
        isinstance(cause, str)
        and cause.startswith("bed:")
        and event.get("damage_source") == "badRespawnPoint"
    )


OUTCOMES = {"ongoing", "win", "death", "mutual", "timeout", "abandon"}


class InvalidTrace(ValueError):
    """Telemetry cannot establish which changes belong to this episode."""


class RewardAccumulator:
    def __init__(self, arm: str, config: dict | None = None):
        self.config = load_config("rewards") if config is None else config
        if arm not in TRAINABLE_ARMS or set(self.config["arms"]) != set(ARMS):
            raise ValueError(f"Invalid experiment arms or selected reward {arm!r}")
        self.arm = arm
        self.bed_weight = load_config("bed_strat")["bed_progress_weight"]
        self.damaging_beds = set()
        self.dragon_max = float(self.config["dragon_max_hp"])
        self.player_max = float(self.config["player_max_hp"])
        self.dragon_hp = self.minimum = self.dragon_max
        self.player_hp = self.player_max
        self.slots = set()
        self.seen = {}
        self.finished = False

    def _health_change(self, event: Mapping, *, dragon: bool):
        maximum = self.dragon_max if dragon else self.player_max
        current = self.dragon_hp if dragon else self.player_hp
        before, after = float(event["before"]), float(event["after"])
        if not (0 <= before <= maximum and 0 <= after <= maximum):
            raise InvalidTrace(f"Out-of-range HP event: {event}")
        if not math.isclose(before, current, abs_tol=1e-3):
            raise InvalidTrace(
                f"HP stream discontinuity: expected {current}, received {event}"
            )
        return before, after

    def step(
        self, events: Iterable[Mapping], outcome="ongoing", death_source="none"
    ) -> dict:
        if self.finished or outcome not in OUTCOMES:
            raise InvalidTrace(
                f"Invalid transition after terminal or invalid outcome {outcome!r}"
            )
        gross = record = healing = player_damage = 0.0
        bed_damage = bed_record = bed_self_damage = 0.0
        new_blasts = 0
        crystals = 0
        repeated_ticks = set()
        for event in events:
            event_id = event["id"]
            if event_id in self.seen:
                if self.seen[event_id] != event:
                    raise InvalidTrace(
                        f"Event ID reused for different data: {event_id}"
                    )
                continue
            self.seen[event_id] = dict(event)
            kind = event["type"]
            if kind == "dragon_hp":
                before, self.dragon_hp = self._health_change(event, dragon=True)
                if event["player"]:
                    removed = max(0.0, before - self.dragon_hp)
                    first = max(0.0, self.minimum - self.dragon_hp)
                    gross += removed
                    record += first
                    final_bed_hp = (
                        event.get("cause_id") in self.damaging_beds
                        and "damage_source" not in event
                        and before == 1
                        and self.dragon_hp == 0
                    )
                    if removed > 0 and (_direct_bed_damage(event) or final_bed_hp):
                        bed_damage += removed
                        bed_record += first
                        if event["cause_id"] not in self.damaging_beds:
                            self.damaging_beds.add(event["cause_id"])
                            new_blasts += 1
                    if removed > first + 1e-6 and "tick" in event:
                        repeated_ticks.add(event["tick"])
                healing += max(0.0, self.dragon_hp - before)
                self.minimum = min(self.minimum, self.dragon_hp)
            elif kind == "player_hp":
                before, self.player_hp = self._health_change(event, dragon=False)
                removed = max(0.0, before - self.player_hp)
                player_damage += removed
                if _direct_bed_damage(event):
                    bed_self_damage += removed
            elif kind == "crystal":
                slot = event["slot"]
                if slot not in self.slots:
                    self.slots.add(slot)
                    if len(self.slots) > self.config["initial_crystals"]:
                        raise InvalidTrace("Too many distinct initial crystal slots")
                    crystals += int(event["player"])
            else:
                raise InvalidTrace(f"Unexpected scoring event type {kind!r}")

        self.finished = outcome != "ongoing"
        win = float(outcome == "win")
        result = win - float(outcome in {"death", "mutual", "abandon"})
        terminal = {"win": win, "outcome": result, "capped": result, "graded": result}
        if outcome == "death" and death_source == "dragon" and self.dragon_hp > 0:
            cap = self.config["near_win_max"]
            loss = cap - (1.0 + cap) * (self.dragon_hp / self.dragon_max)
            terminal.update(capped=min(0.0, loss), graded=loss)

        damage = {
            "none": 0.0,
            "gross": gross / self.dragon_max,
            "record": record / self.dragon_max,
        }
        crystal_credit = (
            crystals * self.config["crystal_budget"] / self.config["initial_crystals"]
        )
        all_components = {}
        for name, spec in self.config["arms"].items():
            all_components[name] = {
                "terminal": terminal[spec["terminal"]],
                "damage": damage[spec["damage"]],
                "crystals": crystal_credit if spec.get("crystals") else 0.0,
                "player_cost": -player_damage / self.player_max
                if spec.get("player_cost")
                else 0.0,
            }
        scores = {name: sum(values.values()) for name, values in all_components.items()}
        bed_bonus = self.bed_weight * bed_record / self.dragon_max
        strategy_score = scores["R5"] + bed_bonus
        components = (
            dict(all_components["R5"], bed_progress=bed_bonus)
            if self.arm == BED_ARM
            else all_components[self.arm]
        )
        return {
            "reward": strategy_score if self.arm == BED_ARM else scores[self.arm],
            "components": components,
            "scores": scores,
            "strategy_scores": {BED_ARM: strategy_score},
            "bed_damage": bed_damage,
            "bed_new_progress": bed_record,
            "bed_self_damage": bed_self_damage,
            "damaging_bed_blasts": new_blasts,
            "bed_bonus": bed_bonus,
            "gross_damage": gross,
            "new_progress": record,
            "player_damage": player_damage,
            "healing": healing,
            "repeated_damage_ticks": len(repeated_ticks),
            "crystals": crystals,
            "crystals_remaining": self.config["initial_crystals"] - len(self.slots),
            "dragon_hp": self.dragon_hp,
            "dragon_max_hp": self.dragon_max,
            "min_hp": self.minimum,
            "player_hp": self.player_hp,
        }
