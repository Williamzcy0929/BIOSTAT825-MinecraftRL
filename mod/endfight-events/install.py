"""Overlay project-owned bridge sources onto a private copy of the pinned wheel."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOOK = "                tickSynchronizer.notifyClientSendObservation()"
PATCH = "                endfight.Bridge.endTick(server, !skipSync)\n" + HOOK


MOUSE = "            MouseInfo.moveMouseBy(dx.toInt(), dy.toInt())"
EXACT_LOOK = '''            if (System.getenv("ENDFIGHT_MODE") != null) {
                player.changeLookDirection(dx, dy)
            } else {
                MouseInfo.moveMouseBy(dx.toInt(), dy.toInt())
            }'''


SYNC_FLAG = "    private var skipSync = false"
FIELDS = """    private val endfightEnabled = System.getenv("ENDFIGHT_MODE") != null
    private var endfightWaited = false
    @Volatile private var skipSync = false"""
CLIENT_WAKE = "                tickSynchronizer.notifyServerTickStart()"
SERVER_START = "                // wait until client tick ends"
SERVER_WAIT = "                    tickSynchronizer.waitForClientAction()"
SYNCHRONIZED_END = """                if (!endfightEnabled || endfightWaited) {
                    endfight.Bridge.endTick(server, endfightWaited)
                    tickSynchronizer.notifyClientSendObservation()
                }"""
CLIENT_BARRIER = """                if (endfightEnabled) endfight.ClientTarget.capture(MinecraftClient.getInstance())
                if (!endfightEnabled || !skipSync) tickSynchronizer.notifyServerTickStart()"""
PREVIOUS_CLIENT_WAKE = "                if (!endfightEnabled || !skipSync) tickSynchronizer.notifyServerTickStart()"
EDITS = (
    (HOOK, SYNCHRONIZED_END),
    ("            val observationSpaceMessage =", "            endfight.Presentation.capture(client)\n            val observationSpaceMessage ="),
    (MOUSE, EXACT_LOOK),
    (SYNC_FLAG, FIELDS),
    (CLIENT_WAKE, CLIENT_BARRIER),
    (SERVER_START, SERVER_START + "\n                endfightWaited = false"),
    (SERVER_WAIT, SERVER_WAIT + "\n                    endfightWaited = true"),
)


def install(runtime):
    java = runtime / "src/main/java"
    kotlin = java / "com/kyhsgeekcode/minecraftenv/MinecraftEnv.kt"
    entry = runtime / "src/main/resources/fabric.mod.json"
    original = kotlin.read_text().replace(PATCH, HOOK)
    for upstream, replacement in EDITS:
        original = original.replace(replacement, upstream)
    original = original.replace(PREVIOUS_CLIENT_WAKE, CLIENT_WAKE)
    if hashlib.sha256(original.encode()).hexdigest() != "e96a2853f87196f7c38a74a1d4823764e66d178dfe143cd8291a16503961ac48":
        raise ValueError("Expected pristine craftground-runtime-mc121 0.1.0 tick loop")
    manifest = json.loads(entry.read_text())
    configuration = "endfight.mixins.json"
    if configuration not in manifest["mixins"]:
        manifest["mixins"].append(configuration)
    shutil.copytree(ROOT / "java/endfight", java / "endfight", dirs_exist_ok=True)
    shutil.copyfile(ROOT / configuration, entry.parent / configuration)
    patched = original
    for upstream, replacement in EDITS:
        if patched.count(upstream) != 1:
            raise ValueError(f"Expected exactly one runtime hook for {upstream!r}")
        patched = patched.replace(upstream, replacement)
    kotlin.write_text(patched)
    entry.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    install(parser.parse_args().runtime.resolve())
