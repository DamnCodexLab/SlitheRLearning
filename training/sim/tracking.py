"""What the video recognition reports: servo axis positions and the head's facing,
late, noisy and sometimes stale."""
from collections import deque

import numpy as np

from .config import CAMERA_DELAY, RECOGNITION


class Tracker:
    def __init__(self, sim, control_dt):
        self.sim = sim
        self.control_dt = control_dt
        self.frames = deque(maxlen=round(RECOGNITION['delay'][1] / control_dt) + 1)

    def reset(self, rng=None):
        """Without rng, report exactly: no delay, noise or dropped frames."""
        self.rng = rng
        self.lag = 0 if rng is None else round(rng.uniform(*RECOGNITION['delay']) / self.control_dt) * CAMERA_DELAY
        self.frames.clear()
        self.last = None
        self.record()

    def record(self):
        """Call after every control step."""
        self.frames.append((self.sim.get_positions(), self.sim.get_head_yaw()))

    def observe(self):
        """Servo axis XY positions head first, in metres, and the head's facing as a unit vector."""
        if self.rng is None:
            points, yaw = self.frames[-1]
        # A dropped frame repeats the last report.
        elif self.last is not None and self.rng.random() < RECOGNITION['drop']:
            return self.last
        else:
            points, yaw = self.frames[max(-1 - self.lag, -len(self.frames))]
            points = points + self.rng.normal(0., RECOGNITION['noise'], points.shape)
            yaw += self.rng.normal(0., RECOGNITION['heading_noise'])
        self.last = points, np.array([np.cos(yaw), np.sin(yaw)])
        return self.last
