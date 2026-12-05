"""Run the pinned CraftGround client in an isolated child with bounded IPC waits."""

import json
import multiprocessing
import os
from pathlib import Path
import secrets
import signal
import time
import traceback


class InvalidEpisode(RuntimeError):
    """An interrupted or inconsistent game, never a task outcome."""


def _serve(pipe, runtime, settings, seed, display, pidfile, logfile):
    game = None
    try:
        os.environ.pop("ENDFIGHT_PRESENTATION", None)
        os.environ.update(settings)
        with open(logfile, "a", buffering=1) as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
        import craftground
        from craftground.environment.socket_ipc import SocketIPC

        # The upstream constructor sweeps *all users' games* for stale sockets.
        # Each worker owns only the JVM it launched and a private socket number.
        SocketIPC.remove_orphan_java_processes = lambda self: None
        conf = craftground.InitialEnvironmentConfig(
            image_width=192,
            image_height=192,
            seed=str(seed),
            level_display_name_to_play=display,
            no_fov_effect=True,
            # The pinned runtime treats the empty path as the working directory.
            # Nonexistent private paths disable its optional asset/map imports.
            resource_zip_path=str(Path(pidfile).parent / "no-resource-pack.zip"),
            map_dir_path=str(Path(pidfile).parent / "no-import-map"),
            render_distance=10,
            simulation_distance=10,
        )
        game = craftground.make(
            conf,
            env_path=str(runtime),
            port=secrets.randbelow(900000000) + 10000,
            action_space_version=craftground.ActionSpaceVersion.V2_MINERL_HUMAN,
            cleanup_world=False,
            verbose_gradle=True,
        )
        monitor = game.monitor_process

        def record_process(process, event):
            Path(pidfile).write_text(str(process.pid))
            monitor(process, event)

        game.monitor_process = record_process
        frame = game.reset(seed=seed, options={"fast_reset": False})[0]["rgb"]
        while True:
            pipe.send(("frame", frame))
            action = pipe.recv()
            if action is None:
                break
            if isinstance(action, tuple):
                action, commands = action
                game.add_commands(commands)
            frame = game.step(action)[0]["rgb"]
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        if game is not None:
            game.close()
        pipe.close()


class Client:
    def __init__(
        self,
        runtime,
        start,
        mode,
        episode_dir,
        display="",
        snapshot=None,
        presentation=False,
    ):
        self.dir = Path(episode_dir)
        self.events = self.dir / "events.jsonl"
        self.control = self.dir / "control.json"
        self.pidfile = self.dir / "game.pid"
        self.log = self.dir / "game.log"
        self.offset = 0
        settings = {
            "ENDFIGHT_MODE": mode,
            "ENDFIGHT_START": json.dumps(start),
            "ENDFIGHT_EVENTS": str(self.events),
            "ENDFIGHT_CONTROL": str(self.control),
        }
        if presentation:
            settings["ENDFIGHT_PRESENTATION"] = str(self.dir / "presentation.rgb")
        if snapshot is not None:
            settings["ENDFIGHT_SNAPSHOT"] = str(snapshot)
        context = multiprocessing.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(
            target=_serve,
            args=(
                child,
                runtime,
                settings,
                int(start["seed"]),
                display,
                self.pidfile,
                self.log,
            ),
        )
        self.process.start()
        child.close()

    def frame(self, timeout):
        if not self.pipe.poll(timeout):
            raise InvalidEpisode(
                f"Game observation timed out after {timeout}s. See {self.log}"
            )
        try:
            kind, data = self.pipe.recv()
        except (OSError, EOFError) as exc:
            raise InvalidEpisode(f"Game disconnected. See {self.log}") from exc
        if kind != "frame":
            raise InvalidEpisode(f"CraftGround failed. See {self.log}\n{data}")
        return data

    def step(self, keys, timeout=60):
        try:
            self.pipe.send(keys)
        except (OSError, EOFError) as exc:
            raise InvalidEpisode(f"Game disconnected. See {self.log}") from exc
        return self.frame(timeout)

    def read(self):
        if not self.events.exists():
            return None
        with self.events.open("rb") as handle:
            handle.seek(self.offset)
            line = handle.readline()
        if not line.endswith(b"\n"):
            return None
        self.offset += len(line)
        try:
            row = json.loads(line)
            if row["kind"] in ("invalid", "error"):
                raise InvalidEpisode(f"Bridge rejected game state: {row}")
            return row
        except (KeyError, ValueError) as exc:
            raise InvalidEpisode(f"Invalid bridge record: {line[:256]!r}") from exc

    def close(self):
        import psutil

        descendants = []
        if self.process.is_alive():
            try:
                descendants = psutil.Process(self.process.pid).children(recursive=True)
            except psutil.Error:
                pass
            try:
                self.pipe.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        self.process.join(3)
        if self.pidfile.exists():
            pid = int(self.pidfile.read_text())
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(pid, sig)
                except ProcessLookupError:
                    break
                time.sleep(0.2)
        self.process.join(2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        # Gradle can put its single-use daemon and game in separate groups.
        # Only reap processes observed below this worker, checking PID identity.
        _, survivors = psutil.wait_procs(descendants, timeout=2)
        for child in survivors:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        _, survivors = psutil.wait_procs(survivors, timeout=4)
        if survivors:
            raise InvalidEpisode(f"Private client descendants still alive: {survivors}")
        self.pipe.close()
