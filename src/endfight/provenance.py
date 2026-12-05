"""Identify staged gameplay inputs independently of machine paths."""

import hashlib
import json
import os
from pathlib import Path

from .config import ROOT


def implementation_digest():
    """Identify the executable Python sources across editable and wheel installs."""
    source = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def verify_implementation(run_dir, state, current):
    metadata = json.loads((Path(run_dir) / "run.json").read_text())
    if (
        state.get("implementation_digest") != current
        or metadata.get("implementation_digest") != current
    ):
        raise ValueError(
            "Python implementation fingerprint differs or is absent. Use the original code checkout for this run."
        )


def game_inputs(starts):
    data = Path(os.environ.get("ENDFIGHT_DATA", "data"))
    runtime = Path(os.environ.get("ENDFIGHT_RUNTIME", data / "runtime"))
    templates = Path(os.environ.get("ENDFIGHT_TEMPLATES", data / "templates"))
    build = json.loads((runtime / "endfight-build.json").read_text())
    worlds = {}
    for start in starts:
        key = "/".join(str(start[k]) for k in ("split", "world", "start"))
        manifest = (templates / key / "manifest.json").read_bytes()
        worlds[key] = hashlib.sha256(manifest).hexdigest()
    locks = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "requirements").glob("*.txt"))
    }
    return {"bridge": build, "templates": worlds, "requirements": locks}


def verify_game_inputs(recorded, starts):
    current = game_inputs(starts)
    if (
        current["bridge"] != recorded["bridge"]
        or current["requirements"] != recorded["requirements"]
        or any(
            recorded["templates"].get(k) != v for k, v in current["templates"].items()
        )
    ):
        raise ValueError(
            "Staged game build, requirements or snapshot differs from the training run"
        )
