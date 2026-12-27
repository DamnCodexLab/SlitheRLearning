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
        self._steps_cache = {}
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

    def _step_matrices(self, steps):
        cached = self._steps_cache.get(steps)
        if cached is not None:
            return cached
        n = self.A.shape[0]
        eye = np.eye(n)
        m1 = eye + DT * self.A.T
        m_phi = eye.copy()
        b_phi = np.zeros((n, n))
        s1 = np.array([[1., -DT * A * A / 4], [DT, 1. - DT * A]])
        s_osc = np.eye(2)
        for _ in range(steps):
            b_phi = b_phi @ m1 + DT * eye
            m_phi = m_phi @ m1
            s_osc = s_osc @ s1
        cached = (m_phi, b_phi, float(s_osc[0, 0]), float(s_osc[1, 0]),
                  float(s_osc[0, 1]), float(s_osc[1, 1]))
        self._steps_cache[steps] = cached
        return cached

    def advance(self, elapsed):
        """Integrate one wave or a batch with joints on the last axis."""
        steps = round(elapsed / DT)
        if steps <= 0:
            return
        m_phi, b_phi, c00, c10, c01, c11 = self._step_matrices(steps)
        self.phi = self.phi @ m_phi + self.drive @ b_phi
        dr = self.r - self.amp
        self.r, self.r_dot = self.amp + c00 * dr + c10 * self.r_dot, c01 * dr + c11 * self.r_dot
        do = self.offset - self.bias
        self.offset, self.offset_dot = (self.bias + c00 * do + c10 * self.offset_dot,
                                        c01 * do + c11 * self.offset_dot)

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
