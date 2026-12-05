import json

import numpy as np
import pytest
import torch

from endfight import checkpoint
from endfight.config import ARMS, config_digest, load_config, load_starts
from endfight.distill import distill, sample_indices
from endfight.distill_data import read_pool, stratum
from endfight.evaluate import evaluate
from endfight.model import build_actor, build_ppo, frozen_actor
from endfight.provenance import implementation_digest
from endfight.stage3_selection import select_reward, selected_teacher
from endfight.train import train
from test_training import TinyEnv, lines


class StageEnv(TinyEnv):
    @property
    def packet(self):
        return {
            "danger": False,
            "recovering": False,
            "player_hp": 20,
            "player": {
                "selected_slot": 8 if self.turn else 0,
                "stacks": [],
                "x": 0,
                "z": 0,
            },
            "intact_slots": ["tower-1"],
            "phase": "HoldingPattern (#0)",
        }


def test_probability_mixture_and_frozen_policy():
    torch.manual_seed(2)
    env = StageEnv("R5", load_starts("train"), 0)
    obs, _ = env.reset()
    batch = {k: v[None] for k, v in obs.items()}
    algo = build_ppo(
        env.observation_space,
        env.action_space,
        {**load_config("ppo"), "architecture": "moe"},
        "cpu",
    )
    actor = algo.policy.actor
    torch.manual_seed(2)
    reference = build_ppo(
        env.observation_space, env.action_space, load_config("ppo"), "cpu"
    )
    assert all(
        torch.equal(v, reference.critic.state_dict()[k])
        for k, v in algo.critic.state_dict().items()
    )
    with torch.no_grad():
        actor.experts[0].bias[0].add_(2.0)
    encoded = actor.encoder(batch)
    weights = actor.router(encoded).softmax(-1)
    expert_logits = torch.stack([expert(encoded) for expert in actor.experts], 1)
    logits, _ = actor(batch)
    expected = (weights.unsqueeze(-1) * expert_logits.softmax(-1)).sum(1)
    assert torch.allclose(algo.policy.dist_fn(logits).probs, expected)
    assert not torch.allclose(
        expected, (weights.unsqueeze(-1) * expert_logits).sum(1).softmax(-1)
    )
    (-logits[0, 0]).backward()
    assert actor.router[-1].weight.grad.abs().sum() > 0
    assert all(expert.weight.grad.abs().sum() > 0 for expert in actor.experts)
    old = frozen_actor(
        {"algorithm": algo.state_dict(), "config": {"architecture": "moe"}},
        12,
        5,
        49,
        "cpu",
    )
    assert torch.equal(old(batch)[0], logits)
    assert all(not p.requires_grad for p in old.parameters())
    assert sum(p.numel() for p in build_actor(12, 5, 49, "small").parameters()) < sum(
        p.numel() for p in actor.parameters()
    )


def test_strata_and_balanced_sampling():
    env = StageEnv("R5", load_starts("train"), 0)
    env.reset()
    packet = env.packet
    assert stratum(packet) == 3
    assert stratum({**packet, "intact_slots": []}) == 5
    assert stratum({**packet, "intact_slots": [], "phase": "SittingScanning (#6)"}) == 4
    assert stratum({**packet, "target_block": "minecraft:white_bed"}) == 2
    assert stratum({**packet, "target_block": "minecraft:tnt"}) == 1
    assert stratum({**packet, "target_block": "minecraft:tnt", "player_hp": 8}) == 0
    groups = [np.arange(99), np.array([99])]

    def draw(method):
        return sample_indices(np.random.default_rng(7), 100, groups, 20_000, method)

    assert (draw("uniform") == 99).mean() == pytest.approx(0.01, abs=0.005)
    assert (draw("balanced") == 99).mean() == pytest.approx(0.255, abs=0.015)


def test_moe_and_kd_checkpoint_resume_and_evaluation(tmp_path):
    torch.set_num_threads(1)
    teacher = tmp_path / "moe"
    opts = dict(
        arm="R5",
        seed=1,
        run_dir=teacher,
        device="cpu",
        steps=8,
        rollout=4,
        validation_interval=4,
        architecture="moe",
        env_factory=StageEnv,
    )
    assert train(**opts, stop_after_updates=1) == 4
    assert train(**opts, resume=True) == 8
    meta = json.loads((teacher / "run.json").read_text())
    data, digest = read_pool(teacher, meta)
    assert (data["rgb"].shape, set(data["stratum"])) == ((8, 12, 48, 48), {1, 3})
    assert meta["scope"] == "architecture" and len(digest) == 64
    # Set the earlier synthetic validation checkpoint ahead of the final checkpoint.
    path = teacher / "eval/validation/update-00000001/episodes.jsonl"
    better = [dict(r, outcome="win", win=1) for r in lines(path)]
    path.write_text("".join(json.dumps(r) + "\n" for r in better))
    assert selected_teacher(teacher) == 1
    final = evaluate(teacher, env_factory=StageEnv, video=False)
    chosen = evaluate(teacher, env_factory=StageEnv, video=False, teacher=True)
    assert (chosen.parent.name, final.parent.name) == ("teacher-test", "test")
    assert len(lines(chosen / "episodes.jsonl")) == 16
    assert all(
        sum(r["mean_gate_weights"]) == pytest.approx(1)
        for r in lines(chosen / "episodes.jsonl")
    )
    opts = dict(teacher_run=teacher, sampling="uniform", updates=12, batch_size=4)
    student = tmp_path / "student"
    assert distill(**opts, run_dir=student, stop_after_updates=5) == 5
    with pytest.raises(ValueError, match="final fixed-budget"):
        evaluate(student, video=False, env_factory=StageEnv)
    assert distill(teacher, student, "uniform", resume=True) == 12
    full = tmp_path / "uninterrupted"
    distill(**opts, run_dir=full)
    assert (student / "train/updates.jsonl").read_bytes() == (
        full / "train/updates.jsonl"
    ).read_bytes()
    for key, value in checkpoint.load(full)["actor"].items():
        assert torch.equal(value, checkpoint.load(student)["actor"][key])
    other = tmp_path / "balanced"
    distill(teacher, other, "balanced", updates=12, batch_size=4)
    a, b = [json.loads((r / "run.json").read_text()) for r in (student, other)]
    assert a["teacher"] == b["teacher"] and a["teacher"]["update"] == 1
    assert a["teacher"]["pool_sha256"] == digest and a["pool_split"] == "train"
    assert a["stratum_counts"]["crystals"] == 4
    assert all(
        np.isfinite(r["kl_teacher_student"])
        for r in lines(other / "train/updates.jsonl")
    )
    for run in (student, other):
        out = evaluate(run, video=(run == student), env_factory=StageEnv)
        assert [(r["world"], r["start"]) for r in lines(out / "episodes.jsonl")] == [
            (s["world"], s["start"]) for s in load_starts("test")
        ]
        if run == student:
            import imageio.v2 as imageio

            assert [f.name for f in out.glob("*.mp4")] == ["episode-0000.mp4"]
            with imageio.get_reader(out / "episode-0000.mp4") as reader:
                assert reader.get_meta_data()["size"] == (1920, 1080)
                assert reader.get_meta_data()["fps"] == 20 and reader.count_frames() == 9
    with pytest.raises(ValueError, match="resume changes"):
        distill(teacher, student, "balanced", resume=True)


def test_reward_selection_uses_paired_final_validation(tmp_path):
    starts = {s: load_starts(s) for s in ("train", "validation", "test")}
    (tmp_path / "report").mkdir()
    (tmp_path / "report/test_by_seed.csv").write_text(
        "arm,seed,win_rate\n"
        + "".join(f"{a},{s},{int(a == 'R0')}\n" for a in ARMS for s in range(3))
    )
    (tmp_path / "bed-report").mkdir()
    (tmp_path / "bed-report/strategy_paired.csv").write_text(
        "control,treatment,seed\n"
        + "".join(
            f"{a},{b},{s}\n"
            for a, b in (
                ("R5", "BedStrat"),
                ("R5", "BurstDPS"),
                ("BedStrat", "BurstDPS"),
            )
            for s in range(3)
        )
    )
    for arm in ARMS:
        for seed in range(3):
            run = tmp_path / arm / str(seed)
            (run / "checkpoints").mkdir(parents=True)
            (run / "checkpoints/latest.json").write_text(
                '{"file":"update-00000001.pt"}'
            )
            (run / "checkpoints/update-00000001.pt").write_bytes(b"fixture")
            meta = {
                "arm": arm,
                "seed": seed,
                "scope": "formal",
                "digest": config_digest(),
                "implementation_digest": implementation_digest(),
                "ppo": {"steps": 4, "rollout": 4},
                "game_inputs": {"templates": "test"},
                "encounter": {},
                "starts": starts,
                "rewards": {},
            }
            (run / "run.json").write_text(json.dumps(meta))
            val = run / "eval/validation/update-00000001"
            val.mkdir(parents=True)
            val.joinpath("episodes.jsonl").write_text(
                "".join(
                    json.dumps(
                        {
                            **s,
                            "arm": arm,
                            "seed": seed,
                            "update": 1,
                            "steps": 4,
                            "outcome": "win" if arm == "R3" else "timeout",
                            "win": int(arm == "R3"),
                            "ticks": 4,
                            "min_hp": 10,
                        }
                    )
                    + "\n"
                    for s in starts["validation"]
                )
            )
    frozen = select_reward(tmp_path)
    assert frozen["arm"] == "R3" and len(frozen["dense_checkpoints"]) == 3
    assert select_reward(tmp_path) == frozen
