"""Encode Minecraft's second, tick-synchronized native framebuffer."""

import struct

import imageio.v2 as imageio
import numpy as np

from .envs import InvalidEpisode


class Recording:
    width, height, fps = 1920, 1080, 20

    def __init__(self, path):
        self.frames = 0
        self.writer = imageio.get_writer(
            path,
            fps=self.fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            output_params=[
                "-crf",
                "17",
                "-preset",
                "veryfast",
                "-vf",
                "setsar=1",
                "-movflags",
                "+faststart",
            ],
        )

    def append(self, path, tick):
        if tick != self.frames:
            raise InvalidEpisode(
                f"Presentation skipped a tick: {tick} after {self.frames} frames"
            )
        try:
            data = path.read_bytes()
        except FileNotFoundError as exc:
            raise InvalidEpisode(
                "Native presentation framebuffer was not produced"
            ) from exc
        if (
            len(data) != 4 + self.width * self.height * 3
            or struct.unpack_from(">i", data)[0] != tick
        ):
            raise InvalidEpisode(
                f"Missing or misaligned presentation frame for tick {tick}"
            )
        bottom_up = np.frombuffer(data, np.uint8, offset=4).reshape(
            self.height, self.width, 3
        )
        self.writer.append_data(bottom_up[::-1])
        self.frames += 1

    def close(self):
        self.writer.close()
