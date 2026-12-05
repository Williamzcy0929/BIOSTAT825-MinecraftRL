"""Train a compact categorical actor offline against a frozen MoE action distribution."""

import argparse
import json
import os
from pathlib import Path
import signal

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoint
from .config import config_digest, load_config
from .distill_data import STRATA, file_hash, read_pool
from .model import build_actor, frozen_actor
from .provenance import implementation_digest, verify_implementation
from .stage3_selection import read_meta, selected_teacher


METHODS = ("uniform", "balanced")


def sample_indices(rng, count, groups, size, method):
    if method == "uniform":
        return rng.integers(count, size=size)
    ordinary = rng.integers(count, size=(size + 1) // 2)
    labels = rng.integers(len(groups), size=size // 2)
    balanced = np.empty(len(labels), dtype=np.int64)
    for i, group in enumerate(groups):
        mask = labels == i
        balanced[mask] = rng.choice(group, size=mask.sum())
    return np.concatenate([ordinary, balanced])


@torch.inference_mode()
def teacher_targets(actor, pool, n_actions, batch_size):
    count = len(pool["rgb"])
    targets = np.empty((count, n_actions), np.float32)
    gates = np.empty((count, 4), np.float32)
    for begin in range(0, count, batch_size):
        batch = slice(begin, begin + batch_size)
        obs = {k: pool[k][batch] for k in ("rgb", "state")}
        log_policy, weights = actor.distribution(obs)
        targets[batch] = log_policy.exp().cpu().numpy()
        gates[batch] = weights.cpu().numpy()
    if not np.isfinite(targets).all() or not np.allclose(targets.sum(1), 1.0):
        raise ValueError("Teacher produced invalid action distributions")
    return targets, gates


def distill(
    teacher_run,
    run_dir,
    sampling,
    device="cpu",
    updates=None,
    batch_size=None,
    resume=False,
    stop_after_updates=None,
    stop_requested=lambda: False,
):
    teacher_run, run = Path(teacher_run), Path(run_dir)
    if sampling not in METHODS:
        raise ValueError("Choose uniform or balanced distillation")
    meta = read_meta(teacher_run)
    chosen = selected_teacher(teacher_run)
    latest = checkpoint.load(teacher_run)
    current = implementation_digest()
    settings = load_config("stage3")
    verify_implementation(teacher_run, latest, current)
    if (
        latest["steps"] != meta["ppo"]["steps"]
        or meta["digest"] != config_digest()
        or meta["stage3"] != settings
    ):
        raise ValueError(
            "Teacher budget or configuration differs from the completed run"
        )
    teacher = checkpoint.load(teacher_run, chosen)
    verify_implementation(teacher_run, teacher, current)
    if (
        teacher["arm"],
        teacher["seed"],
        teacher["update"],
        teacher["digest"],
        teacher["config"],
    ) != (meta["arm"], meta["seed"], chosen, meta["digest"], meta["ppo"]):
        raise ValueError("Selected teacher identity differs from the MoE training run")
    folder = run / "train"
    with checkpoint.writer_lock(folder):
        paths = {"updates": folder / "updates.jsonl"}
        saved = None
        if (run / "checkpoints/latest.json").exists():
            if not resume:
                raise FileExistsError("Student checkpoint exists. Use --resume.")
            saved = checkpoint.load(run)
            verify_implementation(run, saved, current)
        elif any(p.exists() and p.stat().st_size for p in paths.values()):
            raise ValueError("Student logs exist without a committed checkpoint")
        previous = saved["config"] if saved else {}
        config = {
            "architecture": "small",
            "unit": "offline_updates",
            "steps": updates
            if updates is not None
            else previous.get("steps", settings["distillation_updates"]),
            "batch_size": batch_size
            if batch_size is not None
            else previous.get("batch_size", settings["batch_size"]),
            "lr": settings["learning_rate"],
            "checkpoint_interval": settings["checkpoint_interval"],
        }
        if (
            min(config["steps"], config["batch_size"], config["checkpoint_interval"])
            < 1
        ):
            raise ValueError(
                "Offline budget, batch size and checkpoint interval must be positive"
            )
        pool, pool_digest = read_pool(teacher_run, meta)
        source = {
            "arm": meta["arm"],
            "seed": meta["seed"],
            "update": chosen,
            "teacher_steps": teacher["steps"],
            "pool_steps": latest["steps"],
            "checkpoint_sha256": file_hash(
                checkpoint.checkpoint_path(teacher_run, chosen)
            ),
            "pool_sha256": pool_digest,
        }
        if saved and (
            saved["config"] != config
            or saved["sampling"] != sampling
            or saved["teacher"] != source
            or saved["digest"] != meta["digest"]
        ):
            raise ValueError(
                "Student resume changes the teacher, observation pool, sampling or offline budget"
            )
        seed = meta["seed"]
        dims = pool["rgb"].shape[1], pool["state"].shape[1], meta["n_actions"]
        teacher_actor = frozen_actor(teacher, *dims, device)
        targets, gates = teacher_targets(
            teacher_actor, pool, dims[-1], config["batch_size"]
        )
        counts = np.bincount(pool["stratum"], minlength=len(STRATA))
        groups = [np.flatnonzero(pool["stratum"] == i) for i in np.flatnonzero(counts)]
        torch.manual_seed(seed)
        student = build_actor(*dims, "small").to(device)
        optimizer = torch.optim.Adam(student.parameters(), lr=config["lr"])
        rng = np.random.default_rng(seed)
        scope = "smoke" if meta["scope"] == "smoke" else "distillation"
        identity = {
            "config": config,
            "sampling": sampling,
            "teacher": source,
            "arm": meta["arm"],
            "seed": seed,
            "digest": meta["digest"],
            "implementation_digest": current,
            "scope": scope,
            "smoke_start": meta.get("smoke_start"),
        }
        update = 0

        def commit():
            checkpoint.save(
                run,
                {
                    **identity,
                    "steps": update,
                    "update": update,
                    "actor": student.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": checkpoint.rng_state(),
                    "sampler_rng": rng.bit_generator.state,
                    "offsets": checkpoint.offsets(paths),
                },
            )

        if saved:
            update = saved["update"]
            student.load_state_dict(saved["actor"])
            optimizer.load_state_dict(saved["optimizer"])
            rng.bit_generator.state = saved["sampler_rng"]
            checkpoint.restore_rng(saved["rng"])
            checkpoint.reconcile(paths, saved["offsets"])
        else:
            provenance = {
                **meta,
                **identity,
                "architecture": "small",
                "device": device,
                "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                "teacher_ppo": meta["ppo"],
                "pool_observations": len(targets),
                "pool_split": "train",
                "stratum_counts": dict(zip(STRATA, counts.tolist())),
                "teacher_mean_gates": {
                    STRATA[i]: gates[group].mean(0).tolist()
                    for i, group in zip(np.flatnonzero(counts), groups)
                },
            }
            del provenance["ppo"]
            checkpoint.atomic_write(
                run / "run.json",
                lambda f: f.write(json.dumps(provenance, indent=2).encode()),
            )
            commit()
        while update < config["steps"]:
            if stop_requested() or (
                stop_after_updates is not None and update >= stop_after_updates
            ):
                break
            ids = sample_indices(
                rng, len(targets), groups, config["batch_size"], sampling
            )
            logits, _ = student({k: pool[k][ids] for k in ("rgb", "state")})
            target = torch.as_tensor(targets[ids], device=device)
            loss = F.kl_div(logits.log_softmax(-1), target, reduction="batchmean")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite policy distillation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update += 1
            agreement = (logits.detach().argmax(-1) == target.argmax(-1)).float().mean()
            checkpoint.write_jsonl(
                paths["updates"],
                {
                    "update": update,
                    "kl_teacher_student": loss.item(),
                    "top1_agreement": agreement.item(),
                },
            )
            if update % config["checkpoint_interval"] == 0 or update == config["steps"]:
                commit()
        if update < config["steps"] and update % config["checkpoint_interval"]:
            commit()
        return update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sampling", choices=METHODS, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, stop)
    finished = distill(**vars(args), stop_requested=lambda: stopping)
    if stopping and finished < read_meta(args.run_dir)["config"]["steps"]:
        raise SystemExit(75)


if __name__ == "__main__":
    main()
