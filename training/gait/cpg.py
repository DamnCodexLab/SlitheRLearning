"""Yaw chain, Jiang et al. arXiv:2312.03223v1, equations 9–11."""
import numpy as np

CONTROL_DT = 0.02  # s between joint commands
DT = 0.001         # s, integration step
MU = 10.           # 1/s, how fast neighbours settle to the phase lag
A = 10.            # 1/s, how fast amplitude and steering settle


class CPG:
    """Frequency in Hz and angles in degrees. Joint 1 is closest to the head."""

    def __init__(self, robot, freq=0.5, amp=30., phase=45., bias=0.):
        self.robot = robot
        self.defaults = dict(freq=freq, amp=amp, phase=phase, bias=bias)
        self.B = -np.diff(np.eye(robot.n_joints), axis=1)
        self.A = -MU * (self.B @ self.B.T)
        self.reset()

    def reset(self):
        self.set_params(**self.defaults)
        self.phi = -np.arange(self.robot.n_joints) * np.deg2rad(self.phase)
        self.r = np.zeros(self.robot.n_joints)
        self.r_dot = np.zeros_like(self.r)
        # Steering follows bias as r follows amp, so a new bias never jerks the joints.
        self.offset = self.offset_dot = 0.

    def set_params(self, **params):
        """Change any of freq, amp, phase and bias."""
        for name, value in params.items():
            setattr(self, name, float(value))
        # B has no mu in Eq. 11. Scale theta to make phase the steady lag.
        theta = np.full(self.robot.n_joints - 1, MU * np.deg2rad(self.phase))
        self.drive = 2 * np.pi * self.freq + self.B @ theta

    def get_angles(self):
        return np.clip(self.r * np.sin(self.phi) + self.offset, *self.robot.joint_limits.T)

    def step(self):
        """Command the joints, let the robot move for CONTROL_DT and advance the wave."""
        self.robot.set_joints(self.get_angles())
        elapsed = self.robot.step(CONTROL_DT)
        self.advance(elapsed)

    def advance(self, elapsed):
        """Integrate one wave or a batch with joints on the last axis."""
        for _ in range(round(elapsed / DT)):
            self.phi += DT * (self.drive + self.phi @ self.A.T)
            acc = A * (A / 4 * (self.amp - self.r) - self.r_dot)
            self.r += DT * self.r_dot
            self.r_dot += DT * acc
            acc = A * (A / 4 * (self.bias - self.offset) - self.offset_dot)
            self.offset += DT * self.offset_dot
            self.offset_dot += DT * acc

    def run(self, duration):
        for _ in range(round(duration / CONTROL_DT)):
            self.step()


def wave_transforms(cpg, duration):
    """Tabulate the linear Euler recurrence at physics ticks for batched actions.

    Inputs are phases, common amplitude and rate, steering and rate, then the
    four constant action parameters. Apply to basis vectors once at startup.
    """
    from copy import copy
    wave = copy(cpg)
    n = wave.robot.n_joints
    basis = np.eye(n + 8)
    wave.phi = basis[:, :n].copy()
    wave.r, wave.r_dot, wave.offset, wave.offset_dot = basis[:, n:n+4].T.copy()
    freq, wave.amp, phase, wave.bias = basis[:, n+4:].T
    wave.drive = 2 * np.pi * freq[:, None] + MU * np.deg2rad(phase[:, None]) * wave.B.sum(1)
    result = []
    for _ in range(round(duration / wave.robot.dt) + 1):
        result.append(np.column_stack((wave.phi, wave.r, wave.r_dot, wave.offset, wave.offset_dot)))
        wave.advance(wave.robot.dt)
    return np.stack(result)
