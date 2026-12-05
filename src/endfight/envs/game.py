"""Synchronous CraftGround/Fabric encounter protocol."""

from collections import deque
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid

import gymnasium as gym
import numpy as np

from endfight.config import load_config

from .actions import buttons
from .observation import HORIZON, STATE_SIZE, selected, state
from .storage import load_template, paths, runtime_copy
from .transport import Client, InvalidEpisode


def ready(client, kind):
    frame = client.frame(float(os.getenv("ENDFIGHT_BOOT_TIMEOUT", "300")))
    until = time.monotonic() + float(os.getenv("ENDFIGHT_READY_TIMEOUT", "180"))
    while time.monotonic() < until:
        packet = client.read()
        if packet is not None:
            if packet["kind"] != kind:
                raise InvalidEpisode(f"Expected {kind}, received {packet['kind']}")
            return packet, frame
        frame = client.step(buttons(0, 0))
    raise InvalidEpisode(f"Timed out waiting for {kind}. See {client.log}")


def check_fingerprint(actual, expected):
    if actual != expected:
        differences = {
            key: (expected.get(key), actual.get(key))
            for key in set(expected) | set(actual)
            if expected.get(key) != actual.get(key)
        }
        raise InvalidEpisode(f"Restored encounter fingerprint changed: {differences}")


def rgb(frame):
    if frame.shape != (192, 192, 3) or frame.dtype != np.uint8:
        raise InvalidEpisode(
            f"Invalid RGB shape or dtype: {frame.shape}, {frame.dtype}"
        )
    return np.ascontiguousarray(frame)


class EndFight(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}
    render_mode = "rgb_array"

    def __init__(
        self,
        arm,
        starts,
        seed,
        start_index=0,
        runtime=None,
        templates=None,
        scratch=None,
    ):
        if not starts:
            raise ValueError("At least one scheduled start is required")
        config = load_config("encounter")
        contract = {
            "image_size": 192,
            "frame_stack": 4,
            "action_repeat": 4,
            "horizon_ticks": HORIZON,
            "action_count": 49,
            "initial_crystals": 10,
            "dragon_max_hp": 200,
            "player_max_hp": 20,
            "beds": 4,
        }
        if any(config[k] != v for k, v in contract.items()):
            raise ValueError(
                "encounter.yaml differs from the implemented EndFight contract"
            )
        self.arm = arm
        self.starts = starts
        self.next_start_index = start_index
        self._seed = seed
        self.runtime, self.templates, self.scratch = paths(runtime, templates, scratch)
        self.job = None
        self.client = None
        self.active = False
        self.presentation = None
        self.frames = deque(maxlen=4)
        self.failure_log = None
        self.observation_space = gym.spaces.Dict(
            {
                "rgb": gym.spaces.Box(0, 255, (12, 192, 192), np.uint8),
                "state": gym.spaces.Box(0.0, 1.0, (STATE_SIZE,), np.float32),
            }
        )
        self.action_space = gym.spaces.Discrete(49)
        self.action_space.seed(seed)

    def _observation(self):
        return {
            "rgb": np.concatenate([f.transpose(2, 0, 1) for f in self.frames]),
            "state": state(
                self.player, self.ticks, self.held, self.since_flint, self.last_action
            ),
        }

    def render(self):
        return self.frames[-1].copy()

    def _retain_log(self):
        if self.client and self.client.log.exists():
            target = self.scratch / f"endfight-error-{self.episode}.log"
            shutil.copyfile(self.client.log, target)
            self.failure_log = target
            print(
                f"EndFight startup or transport failure. Log retained at {target}",
                flush=True,
            )

    def _stop(self):
        self.active = False
        if self.client is not None:
            self.client.close()
            self.client = None

    def reset(self, *, seed=None, options=None):
        from endfight.rewards import RewardAccumulator

        super().reset(seed=seed if seed is not None else self._seed)
        # A terminating integrated server may still flush paths held by its JVM.
        # Give every replay a new game directory, including consecutive resets
        # in one worker, so a late writer can only reach the prior episode.
        self.close()
        self.start = self.starts[self.next_start_index % len(self.starts)]
        self.job = runtime_copy(self.runtime, self.scratch)
        project = self.job / "runtime"
        meta = load_template(self.templates, self.start, project / "run/saves")
        self.episode = uuid.uuid4().hex
        directory = Path(tempfile.mkdtemp(dir=self.job, prefix="episode-"))
        self.client = Client(
            project,
            self.start,
            "play",
            directory,
            meta["display_name"],
            presentation=self.presentation is not None,
        )
        try:
            packet, _ = ready(self.client, "ready")
            check_fingerprint(packet["fingerprint"], meta["fingerprint"])
            temporary = directory / "activate.tmp"
            temporary.write_text(json.dumps({"episode": self.episode, "mode": "play"}))
            temporary.replace(self.client.control)
            frame = self.client.step(buttons(0, 0))
            packet = self._packet("reset", 0)
            check_fingerprint(packet["fingerprint"], meta["fingerprint"])
            if (
                packet["dragon_hp"] != 200
                or packet["player_hp"] != 20
                or len(set(packet["intact_slots"])) != 10
                or packet["endermen"] != 0
            ):
                raise InvalidEpisode("Reset encountered an inconsistent initial state")
            frame = rgb(frame)
            self.initial_slots = set(packet["intact_slots"])
            self.destroyed_slots = set()
            self.frames.clear()
            self.frames.extend([frame] * 4)
            self.ticks, self.held, self.since_flint, self.last_action = (
                0,
                0,
                HORIZON,
                -1,
            )
            self.attack_held = False
            self.packet = packet
            self.player = packet["player"]
            self.spawn_y = self.player["y"]
            self.previous_hand = selected(self.player)
            self.rewarder = RewardAccumulator(self.arm)
            observation = self._observation()
        except (KeyError, TypeError, ValueError, OSError) as exc:
            self._retain_log()
            self._stop()
            raise InvalidEpisode(f"Invalid reset telemetry: {exc}") from exc
        except BaseException:
            self._retain_log()
            self._stop()
            raise
        self.next_start_index += 1
        self.active = True
        return observation, {"world": self.start["world"], "start": self.start["start"]}

    def _packet(self, kind, tick):
        row = self.client.read()
        deadline = time.monotonic() + 3
        while row is None and time.monotonic() < deadline:
            # A rendered response may be delivered just before the integrated
            # server flushes its matching record. Never send a second action.
            time.sleep(0.003)
            row = self.client.read()
        if (
            not row
            or row.get("kind") != kind
            or row.get("episode") != self.episode
            or row.get("tick") != tick
        ):
            raise InvalidEpisode(
                f"Lost synchronized {kind} packet at tick {tick}: {row}"
            )
        if self.presentation is not None:
            self.presentation.append(self.client.dir / "presentation.rgb", tick)
        return row

    def step(self, action):
        if not self.active:
            raise RuntimeError("Call reset before taking another action")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid EndFight action: {action}")
        try:
            return self._decision(int(action))
        except (InvalidEpisode, KeyError, TypeError, ValueError, OSError) as exc:
            self._retain_log()
            self._stop()
            if isinstance(exc, InvalidEpisode):
                raise
            raise InvalidEpisode(f"Inconsistent tick data: {exc}") from exc

    def _decision(self, action, diagnostic_commands=()):
        events = []
        tick_behavior = []
        eligible = attempted = danger = recovering = False
        outcome = "ongoing"
        death_source = "none"
        for phase in range(4):
            keys = buttons(action, phase)
            before = self.packet
            hand = selected(self.player)
            bow_release = (
                self.previous_hand == hand == "bow"
                and self.held > 0
                and not keys["use"]
            )
            self.previous_hand = hand
            # Attacking, releasing a drawn bow or a targeted explosive interaction
            # are distinct from simply holding an explosive or using food.
            attempt = bool((keys["attack"] and not self.attack_held) or bow_release)
            self.attack_held = keys["attack"]
            bed_target_use = False
            if keys["use"]:
                target = before.get("target_block")
                attempt |= target == "minecraft:tnt" and hand in (
                    "diamond_sword",
                    "diamond_pickaxe",
                )
                bed_target_use = bool(
                    target and target.endswith("_bed") and not keys["sneak"]
                )
                attempt |= bed_target_use
            attempted |= attempt
            self.held = self.held + 1 if keys["use"] else 0
            flint = hand in ("diamond_sword", "diamond_pickaxe") and keys["use"]
            self.since_flint = 0 if flint else min(HORIZON, self.since_flint + 1)
            frame = self.client.step(
                (keys, diagnostic_commands)
                if phase == 0 and diagnostic_commands
                else keys
            )
            self.ticks += 1
            row = self._packet("tick", self.ticks)
            events.extend(dict(event, tick=self.ticks) for event in row["events"])
            for event in row["events"]:
                if event["type"] == "crystal":
                    if event["slot"] not in self.initial_slots:
                        raise InvalidEpisode(
                            "Crystal event refers to an unknown initial slot"
                        )
                    self.destroyed_slots.add(event["slot"])
            if set(row["intact_slots"]) != self.initial_slots - self.destroyed_slots:
                raise InvalidEpisode(
                    "Crystal state disagrees with ordered destruction events"
                )
            self.packet = row
            self.player = row["player"]
            eligible |= before["eligible"]
            danger |= before["danger"]
            recovering |= before["recovering"]
            hit = any(
                e["type"] == "dragon_hp" and e["player"] and e["after"] < e["before"]
                for e in row["events"]
            )
            tick_behavior.append(
                {
                    "bed_target_use": bed_target_use,
                    "eligible": before["eligible"],
                    "danger": before["danger"],
                    "recovering": before["recovering"],
                    "attempted": attempt,
                    "hit": hit,
                }
            )
            if row["player_dead"]:
                outcome = "mutual" if row["dragon_dead"] else "death"
                death_source = row["death_source"]
                if death_source == "dragon" and not row["death_dragon_alive"]:
                    death_source = "other"
            elif row["dragon_dead"]:
                outcome = "win"
            elif row["abandon"]:
                outcome = "abandon"
            elif self.ticks >= HORIZON:
                outcome = "timeout"
            if outcome != "ongoing":
                break
        self.frames.append(rgb(frame))
        self.last_action = action
        rewards = self.rewarder.step(events, outcome=outcome, death_source=death_source)
        if not np.isclose(
            rewards["dragon_hp"], row["dragon_hp"], atol=1e-3
        ) or not np.isclose(rewards["player_hp"], row["player_hp"], atol=1e-3):
            raise InvalidEpisode("Server endpoint HP disagrees with ordered events")
        trace = dict(
            rewards,
            events=events,
            tick_behavior=tick_behavior,
            outcome=outcome,
            death_source=death_source,
            ticks=phase + 1,
            action=action,
            eligible=eligible,
            attempted=attempted,
            danger=danger,
            recovering=recovering,
            world=self.start["world"],
            start=self.start["start"],
        )
        self.active = outcome == "ongoing"
        return (
            self._observation(),
            rewards["reward"],
            not self.active,
            False,
            {"trace": trace},
        )

    def close(self):
        self._stop()
        if self.job is not None:
            shutil.rmtree(self.job)
            self.job = None


def make_env(arm, starts, seed, start_index=0, **kwargs):
    return EndFight(arm, starts, seed, start_index, **kwargs)
