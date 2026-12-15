import numpy as np


class Gait:
    def __init__(self, robot, freq=0.5, amp=30., phase=45., bias=0., control_dt=0.02):
        self.robot = robot
        self.control_dt = control_dt
        self.indices = np.arange(robot.n_joints)
        self.defaults = dict(freq=freq, amp=amp, phase=phase, bias=bias)
        self.reset()

    def reset(self):
        self.set_params(**self.defaults)

    def set_params(self, *, freq=None, amp=None, phase=None, bias=None):
        for key, value in dict(freq=freq, amp=amp, phase=phase, bias=bias).items():
            if value is not None:
                setattr(self, key, float(value))

    def get_params(self):
        return {key: getattr(self, key) for key in self.defaults}

    def get_angles(self):
        lo, hi = self.robot.joint_limits.T
        return np.clip(self.r * np.sin(self.get_phases()) + self.offset, lo, hi)

    def step(self):
        angles = self.get_angles()
        self.robot.set_joints(angles)
        elapsed = self.robot.step(self.control_dt)
        self._advance(elapsed)
        return angles

    def run(self, duration):
        steps = round(duration / self.control_dt)
        if duration < 0 or not np.isclose(steps * self.control_dt, duration):
            raise ValueError("duration must be a multiple of control_dt")
        for _ in range(steps):
            self.step()
