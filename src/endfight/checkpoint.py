"""Atomic update checkpoints and matching append-only data boundaries."""

from contextlib import contextmanager
import fcntl
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def writer_lock(directory):
    """Serialize writers through a persistent inode. Exit releases the OS lock."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".writer.lock"
    with path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another writer is active in {directory}") from exc
        yield


def repair_diagnostic_tail(path):
    """Keep complete attempt records if a writer died while appending the last line."""
    if not path.exists():
        return
    with path.open("r+b") as stream:
        size = stream.seek(0, os.SEEK_END)
        while size:
            start = max(0, size - 8192)
            stream.seek(start)
            chunk = stream.read(size - start)
            newline = chunk.rfind(b"\n")
            if newline != -1:
                stream.truncate(start + newline + 1)
                return
            size = start
        stream.truncate(0)


def write_jsonl(path, row):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as out:
        writer(out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(run_dir, payload):
    folder = run_dir / "checkpoints"
    name = f"update-{payload['update']:08d}.pt"
    atomic_write(folder / name, lambda out: torch.save(payload, out))
    atomic_write(
        folder / "latest.json",
        lambda out: out.write(json.dumps({"file": name}).encode()),
    )


def checkpoint_path(run_dir, update=None):
    folder = Path(run_dir) / "checkpoints"
    if update is None:
        return folder / json.loads((folder / "latest.json").read_text())["file"]
    return folder / f"update-{update:08d}.pt"


def load(run_dir, update=None):
    return torch.load(
        checkpoint_path(run_dir, update), map_location="cpu", weights_only=False
    )


def offsets(paths):
    result = {}
    for name, path in paths.items():
        with path.open("ab") as out:
            os.fsync(out.fileno())
            result[name] = out.tell()
    return result


def reconcile(paths, committed):
    for name, path in paths.items():
        with path.open("a+b") as out:
            if out.tell() < committed[name]:
                raise RuntimeError(f"missing committed log data in {path}")
            out.truncate(committed[name])
