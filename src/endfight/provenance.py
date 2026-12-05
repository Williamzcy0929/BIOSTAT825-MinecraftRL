"""Identify staged gameplay inputs independently of machine paths."""

import hashlib
import json
import os
from pathlib import Path

from .config import ROOT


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
