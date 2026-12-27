"""What the video recognition reports: servo axis positions and the head's facing,
late, noisy, at an uneven beat and not from every picture."""
from collections import deque

import numpy as np

from .config import CAMERA_DELAY, RECOGNITION


class Tracker:
    def __init__(self, sim, control_dt):
        self.sim = sim
        self.control_dt = control_dt
        self.frames = deque(maxlen=round(RECOGNITION['delay'][1] / control_dt) + 1)

    def reset(self, rng=None):
        """Without rng, report exactly and evenly: no delay, noise, jitter or missed pictures."""
        self.rng = rng
        self.gap = 1 / (np.mean(RECOGNITION['fps']) if rng is None else rng.uniform(*RECOGNITION['fps']))
        self.next = self.sim.time  # when the next picture is recognized; the first one at once
        self.first = True
        self.until = self.sim.time  # the delay drifts towards `late` until then
        self.late = 0. if rng is None else rng.uniform(*RECOGNITION['delay'])
        self.frames.clear()
        self.record()

    def record(self):
        """Call after every control step."""
        self.frames.append((self.sim.get_positions(), self.sim.get_head_yaw()))

    def delay(self):
        """How old a picture is now, in s: it drifts from one drawn value to the next."""
        while self.sim.time >= self.until:
            self.before, self.late = self.late, self.rng.uniform(*RECOGNITION['delay'])
            self.until += RECOGNITION['drift']
        return self.late + (self.before - self.late) * (self.until - self.sim.time) / RECOGNITION['drift']

    def observe(self):
        """Servo axis XY positions head first, in metres, and the head's facing as a unit vector.

        None when no new picture was recognized since the last call."""
        if self.sim.time < self.next - 1e-9:
            return None
        first, self.first = self.first, False
        if self.rng is None:
            self.next += self.gap
            points, yaw = self.frames[-1]
        else:
            self.next += self.gap * (1 + self.rng.uniform(-1, 1) * RECOGNITION['jitter'])
            if not first and self.rng.random() < RECOGNITION['drop']:
                return None
            lag = round(self.delay() / self.control_dt) * CAMERA_DELAY
            points, yaw = self.frames[max(-1 - lag, -len(self.frames))]
            points = points + self.rng.normal(0., RECOGNITION['noise'], points.shape)
            yaw += self.rng.normal(0., RECOGNITION['heading_noise'])
        return points, np.array([np.cos(yaw), np.sin(yaw)])
