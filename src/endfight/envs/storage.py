"""Content-verified, private per-episode copies of complete End saves."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from .transport import InvalidEpisode


def template_path(root, start):
    parts = [str(start[key]) for key in ("split", "world", "start")]
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", part) for part in parts):
        raise ValueError(f"Unsafe template identifier {parts}")
    return Path(root).joinpath(*parts)


def hashes(world):
    result = {}
    for path in sorted(Path(world).rglob("*")):
        if path.is_symlink():
            raise InvalidEpisode(f"Snapshot contains a symlink: {path}")
        if path.is_file():
            with path.open("rb") as source:
                result[str(path.relative_to(world))] = hashlib.file_digest(
                    source, "sha256"
                ).hexdigest()
    if "level.dat" not in result or not any(
        p.startswith("DIM1/region/") for p in result
    ):
        raise InvalidEpisode("Snapshot lacks level.dat or End region files")
    return result


def runtime_copy(runtime, scratch):
    if not (runtime / "gradlew").is_file():
        raise FileNotFoundError(
            f"Set ENDFIGHT_RUNTIME to the staged Fabric runtime: {runtime}"
        )
    scratch.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="endfight-", dir=scratch))

    def ignore(path, names):
        if Path(path) == runtime:
            # CMake caches contain the absolute build directory. A staged native
            # library can be used directly; a fresh build needs a clean cache.
            return set(names) & {
                ".git",
                "CMakeCache.txt",
                "CMakeFiles",
                "Makefile",
                "_deps",
                "cmake_install.cmake",
                "compile_commands.json",
                "endfight-native-build",
            }
        if Path(path) == runtime / "run":
            return {"saves", "logs", "crash-reports"}
        return {".git"} & set(names)

    try:
        shutil.copytree(runtime, job / "runtime", ignore=ignore)
        project = job / "runtime"
        wrapper = project / "gradlew"
        wrapper.chmod(0o755)
        options = []
        native = project / (
            "libnative-lib.dylib" if sys.platform == "darwin" else "libnative-lib.so"
        )
        if native.is_file():
            options.extend(["-x", "configureCppProject", "-x", "compileCpp"])
        if os.environ.get("ENDFIGHT_GRADLE_OFFLINE") == "1":
            options.append("--offline")
        if options:
            wrapper.rename(project / "gradlew-upstream")
            wrapper.write_text(
                '#!/bin/sh\nexec "$(dirname "$0")/gradlew-upstream" "$@" '
                + " ".join(options)
                + "\n"
            )
            wrapper.chmod(0o755)
    except BaseException:
        shutil.rmtree(job)
        raise
    return job


def load_template(root, start, saves):
    source = template_path(root, start)
    meta = json.loads((source / "manifest.json").read_text())
    if meta["start"] != start:
        raise InvalidEpisode(f"Template/start mismatch at {source}")
    # 'saves' is exclusively inside the worker's own copied runtime.
    if saves.exists():
        shutil.rmtree(saves)
    destination = saves / "EndFight"
    shutil.copytree(source / "world", destination)
    copied = hashes(destination)
    if copied != meta["files"]:
        changed = sorted(
            p
            for p in set(copied) | set(meta["files"])
            if copied.get(p) != meta["files"].get(p)
        )
        raise InvalidEpisode(f"Template checksum mismatch at {source}: {changed}")
    return meta


def paths(runtime=None, templates=None, scratch=None):
    base = Path(os.environ.get("ENDFIGHT_DATA", "data"))
    return tuple(
        Path(value).expanduser().resolve()
        for value in (
            runtime or os.environ.get("ENDFIGHT_RUNTIME", base / "runtime"),
            templates or os.environ.get("ENDFIGHT_TEMPLATES", base / "templates"),
            scratch or os.environ.get("ENDFIGHT_SCRATCH", tempfile.gettempdir()),
        )
    )
