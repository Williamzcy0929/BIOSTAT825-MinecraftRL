"""A frame at reset and one frame per accepted decision, sampled at 5 Hz."""

import imageio.v2 as imageio


class Recording:
    def __init__(self, path):
        self.writer = imageio.get_writer(
            path, fps=5, codec="libx264", macro_block_size=1
        )

    def append(self, env):
        self.writer.append_data(env.render())

    def close(self):
        self.writer.close()
