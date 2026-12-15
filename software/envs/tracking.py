"""What the video recognition reports: servo axis positions and the head's facing,
late, noisy and sometimes stale."""
from collections import deque

import numpy as np

# Assumed, not measured. Replace with the real recognition's numbers.
SETTINGS = dict(noise=0.005, heading_noise=np.deg2rad(3.), delay=(0., 0.15), drop=0.05)


class Tracker:
    def __init__(self, sim, control_dt):
        self.sim = sim
        self.control_dt = control_dt
        self.frames = deque(maxlen=round(SETTINGS['delay'][1] / control_dt) + 1)

    def reset(self, rng=None):
        """Without rng, report exactly: no delay, noise or dropped frames."""
        self.rng = rng
        self.lag = 0 if rng is None else round(rng.uniform(*SETTINGS['delay']) / self.control_dt)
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
        elif self.last is not None and self.rng.random() < SETTINGS['drop']:
            return self.last
        else:
            points, yaw = self.frames[max(-1 - self.lag, -len(self.frames))]
            points = points + self.rng.normal(0., SETTINGS['noise'], points.shape)
            yaw += self.rng.normal(0., SETTINGS['heading_noise'])
        self.last = points, np.array([np.cos(yaw), np.sin(yaw)])
        return self.last
