"""Stage the installed mc121 Fabric project and apply the experiment bridge."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def stage(destination):
    root = Path(__file__).resolve().parents[1]
    bridge = root / "mod/endfight-events"
    version = importlib.metadata.version("craftground-runtime-mc121")
    if version != "0.1.0":
        raise RuntimeError(f"Expected mc121 runtime 0.1.0, found {version}")
    package = importlib.util.find_spec("craftground_runtime_mc121")
    source = Path(package.origin).parent
    digest = hashlib.sha256()
    inputs = [
        bridge / "install.py",
        bridge / "endfight.mixins.json",
        *sorted(bridge.rglob("*.java")),
    ]
    for path in inputs:
        digest.update(
            str(path.relative_to(bridge)).encode() + b"\0" + path.read_bytes()
        )
    stamp = {"runtime_package": version, "bridge_sha256": digest.hexdigest()}
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / (destination.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            if json.loads((destination / "endfight-build.json").read_text()) != stamp:
                raise ValueError(
                    "Bridge changed. Select a new runtime directory for this revision."
                )
            return
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            private = Path(tmp) / "runtime"
            shutil.copytree(
                source, private, ignore=shutil.ignore_patterns("__pycache__")
            )
            subprocess.run(
                [sys.executable, str(bridge / "install.py"), str(private)], check=True
            )
            (private / "gradlew").chmod(0o755)
            (private / "endfight-build.json").write_text(
                json.dumps(stamp, indent=2) + "\n"
            )
            os.rename(private, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    stage(parser.parse_args().destination)
