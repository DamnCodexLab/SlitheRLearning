import numpy as np

from .common import Gait


class Sinusoidal(Gait):
    def reset(self):
        super().reset()
        self.head_phase = 0.

    @property
    def r(self):
        return self.amp

    @property
    def offset(self):
        return self.bias

    def get_phases(self):
        return self.head_phase - self.indices * np.deg2rad(self.phase)

    def get_velocities(self):
        return self.amp * np.cos(self.get_phases()) * 2 * np.pi * self.freq

    def _advance(self, elapsed):
        self.head_phase += 2 * np.pi * self.freq * elapsed
