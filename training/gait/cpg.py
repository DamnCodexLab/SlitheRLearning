"""Yaw chain, Jiang et al. arXiv:2312.03223v1, equations 9–11."""
import numpy as np

from .common import Gait


class CPG(Gait):
    def __init__(self, robot, freq=0.5, amp=30., phase=45., bias=0.,
                 control_dt=0.02, dt=0.001, mu=10., a=10.):
        self.dt, self.mu, self.a = dt, mu, a
        self.n_steps = round(control_dt / dt)
        if self.n_steps < 1 or not np.isclose(self.n_steps * dt, control_dt):
            raise ValueError("control_dt must be a positive multiple of dt")
        self.B = -np.diff(np.eye(robot.n_joints), axis=1)
        self.A = -mu * (self.B @ self.B.T)
        super().__init__(robot, freq, amp, phase, bias, control_dt)

    def reset(self):
        super().reset()
        self.phi = -self.indices * np.deg2rad(self.phase)
        self.r = np.zeros(self.robot.n_joints)
        self.r_dot = np.zeros_like(self.r)
        # Steering follows bias as r follows amp, so a new bias never jerks the joints.
        self.offset = self.offset_dot = 0.

    def set_params(self, **params):
        super().set_params(**params)
        # B has no mu in Eq. 11. Scale theta to make phase the steady lag.
        theta = np.full(self.robot.n_joints - 1, self.mu * np.deg2rad(self.phase))
        self.drive = 2 * np.pi * self.freq + self.B @ theta

    def get_phases(self):
        return self.phi.copy()

    def get_velocities(self):
        """Unclipped command derivative in deg/s."""
        rate = self.drive + self.A @ self.phi
        return self.r_dot * np.sin(self.phi) + self.r * np.cos(self.phi) * rate + self.offset_dot

    def _advance(self, elapsed):
        for _ in range(round(elapsed / self.dt)):
            self.phi += self.dt * (self.drive + self.A @ self.phi)
            acc = self.a * (self.a / 4 * (self.amp - self.r) - self.r_dot)
            self.r += self.dt * self.r_dot
            self.r_dot += self.dt * acc
            acc = self.a * (self.a / 4 * (self.bias - self.offset) - self.offset_dot)
            self.offset += self.dt * self.offset_dot
            self.offset_dot += self.dt * acc
