"""Protocol tests use scripted packets, with no Minecraft process or synthetic training."""

import json

import numpy as np
import pytest

from endfight.envs import InvalidEpisode, make_env
from endfight.envs.actions import buttons
from endfight.envs.observation import HORIZON
from endfight.envs.storage import hashes, load_template, template_path


START = dict(seed=23, start="A", split="train", world="w1", x=12, z=-12, yaw=45)
PLAYER = dict(
    y=65,
    health=20,
    food=20,
    selected_slot=0,
    stacks=[
        dict(slot=0, item="minecraft:diamond_sword", count=1, damage=0, max_damage=1561)
    ],
)


def test_action_sequences():
    signatures = {
        tuple(tuple(buttons(i, phase).items()) for phase in range(4)) for i in range(49)
    }
    assert len(signatures) == 49
    for i in range(19, 35):
        keys = [buttons(i, j) for j in range(4)]
        assert sum(bool(k["camera_yaw"] or k["camera_pitch"]) for k in keys) == 1
        assert all(k["use"] == (i >= 27) for k in keys)
    for i in (46, 47):
        assert [buttons(i, j)["use"] for j in range(4)] == [True, False, False, False]
    assert buttons(45, 0)["hotbar.8"] and buttons(48, 0)["hotbar.9"]


def test_clone_isolation_and_integrity(tmp_path):
    templates = tmp_path / "templates"
    template = template_path(templates, START)
    world = template / "world"
    (world / "DIM1/region").mkdir(parents=True)
    (world / "level.dat").write_bytes(b"level")
    (world / "DIM1/region/r.0.0.mca").write_bytes(b"region")
    (template / "manifest.json").write_text(
        json.dumps({"start": START, "files": hashes(world)})
    )
    saves = tmp_path / "run/saves"
    load_template(templates, START, saves)
    (saves / "EndFight/level.dat").write_bytes(b"modified live world")
    assert (world / "level.dat").read_bytes() == b"level"
    load_template(templates, START, saves)
    assert (saves / "EndFight/level.dat").read_bytes() == b"level"
    (world / "level.dat").write_bytes(b"corrupted template")
    with pytest.raises(InvalidEpisode, match="checksum"):
        load_template(templates, START, saves)


def scripted_env(monkeypatch, tmp_path):
    import endfight.envs.game as game

    slots = [str(i) for i in range(10)]

    class Client:
        def __init__(
            self, project, start, mode, directory, display, presentation=False
        ):
            self.control = directory / "activate"
            self.log = directory / "log"
            self.packet = {"kind": "ready", "fingerprint": {}}
            self.tick = -1
            self.keys = []

        def frame(self, timeout):
            return np.zeros((192, 192, 3), dtype=np.uint8)

        def step(self, keys, timeout=60):
            self.tick += 1
            self.keys.append(keys)
            self.packet = dict(
                kind="tick" if self.tick else "reset",
                tick=self.tick,
                episode=json.loads(self.control.read_text())["episode"],
                player=PLAYER,
                events=[],
                dragon_hp=200,
                player_hp=20,
                fingerprint={},
                intact_slots=slots,
                endermen=0,
                eligible=False,
                recovering=False,
                danger=False,
                player_dead=False,
                dragon_dead=False,
                abandon=False,
            )
            return self.frame(timeout) + (self.tick % 250)

        def read(self):
            packet, self.packet = self.packet, None
            return packet

        def close(self):
            pass

    monkeypatch.setattr(game, "Client", Client)
    job = tmp_path / "job"
    job.mkdir()
    monkeypatch.setattr(game, "runtime_copy", lambda *args: job)
    monkeypatch.setattr(
        game, "load_template", lambda *args: {"fingerprint": {}, "display_name": "test"}
    )
    env = make_env("R2", [START], 19, start_index=5)
    return env


def test_gym_contract_and_finite_horizon(monkeypatch, tmp_path):
    env = scripted_env(monkeypatch, tmp_path)
    obs, _ = env.reset()
    assert env.observation_space.contains(obs) and env.next_start_index == 6
    obs, reward, terminated, truncated, info = env.step(46)
    assert [k["use"] for k in env.client.keys[-4:]] == [True, False, False, False]
    assert (
        info["trace"]["ticks"] == 4 and not terminated and not truncated and reward == 0
    )
    assert len(info["trace"]["tick_behavior"]) == 4
    assert all(not tick["attempted"] for tick in info["trace"]["tick_behavior"])
    assert env.observation_space.contains(obs) and np.all(env.render() == 4)
    env.ticks = env.client.tick = HORIZON - 2
    obs, _, terminated, truncated, info = env.step(0)
    assert terminated and not truncated and info["trace"]["outcome"] == "timeout"
    assert info["trace"]["ticks"] == 2
    env.close()


def test_missing_tick_is_invalid(monkeypatch, tmp_path):
    env = scripted_env(monkeypatch, tmp_path)
    env.reset()
    env.client.tick += 1
    with pytest.raises(InvalidEpisode, match="synchronized"):
        env.step(0)
    assert not env.active
    env.close()


def test_held_attack_counts_only_the_press(monkeypatch, tmp_path):
    env = scripted_env(monkeypatch, tmp_path)
    env.reset()
    first = env.step(13)[-1]["trace"]["tick_behavior"]
    held = env.step(13)[-1]["trace"]["tick_behavior"]
    assert [tick["attempted"] for tick in first] == [True, False, False, False]
    assert not any(tick["attempted"] for tick in held)
    env.close()


def test_native_video_requires_complete_matching_server_tick(tmp_path):
    import struct
    from endfight.recording import Recording

    recorder = Recording(tmp_path / "unpublished.mp4")
    path = tmp_path / "presentation.rgb"
    try:
        with pytest.raises(InvalidEpisode, match="not produced"):
            recorder.append(path, 0)
        path.write_bytes(struct.pack(">i", 0) + bytes(192 * 192 * 3))
        with pytest.raises(InvalidEpisode, match="misaligned"):
            recorder.append(path, 0)
        with path.open("wb") as out:
            out.write(struct.pack(">i", 8))
            out.truncate(4 + 1920 * 1080 * 3)
        with pytest.raises(InvalidEpisode, match="misaligned"):
            recorder.append(path, 0)
        with pytest.raises(InvalidEpisode, match="skipped"):
            recorder.append(path, 4)
        assert recorder.frames == 0
    finally:
        recorder.close()
