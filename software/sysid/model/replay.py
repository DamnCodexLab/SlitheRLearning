"""Replay servo commands in MuJoCo and observe the result like the camera does.

Servo target = g * cmd(t - motor_delay) + offset, held between commands (zero-order hold).
Randomization is never used. Recorded runs are loaded by sysid.runs.
"""
import mujoco
import numpy as np

from ..common import N_JOINTS, model_path, zoh
from .params import ModelParams, command_transform

# Visible (green rib) extent along each module's x axis, metres, from the rib collision box in
# make_description.py: the tail tip is the back of m01's rib, the head tip the front of m08's rib.
DEFAULT_TIPS = {'tail_x': -0.005, 'head_x': 0.0225}


def resample(path, n):
    """Centres of n equal parts of a polyline (first part at path[0]); SnakeTracker._resample."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.], np.cumsum(seg)])
    q = (np.arange(n) + .5) / n * s[-1]
    return np.column_stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])])


class Replayer:
    def __init__(self, model='snake_8', tips=None):
        self.m = mujoco.MjModel.from_xml_path(str(model_path(model)))
        self.d = mujoco.MjData(self.m)
        self.k = mujoco.MjData(self.m)          # scratch data for kinematics of stored states
        m = self.m
        self.mp = ModelParams(m)
        self.act = self.mp.act
        names = [f'j{i:02d}_V' for i in range(1, m.nu + 1)]
        self.qadr = m.jnt_qposadr[[m.joint(n).id for n in names]]
        self.limits = m.actuator_ctrlrange[self.act].copy()
        # Tail to head: m01 .. m08 (m08 carries the head rib).
        self.bodies = np.array([m.body(f'm{i:02d}').id for i in range(1, m.nu + 1)])
        self.tips = dict(DEFAULT_TIPS, **(tips or {}))
        self.root_qpos = m.jnt_qposadr[m.joint('root').id]
        self.params = {}

    def set_params(self, params):
        self.mp.apply(self.m, params)
        self.params = dict(params)

    # ------------------------------------------------------------ observation
    def polyline(self, d=None):
        """Body centre line head tip -> tail tip, (n+2, 2) metres."""
        d = d or self.d
        pos = d.xpos[self.bodies, :2]
        x_axis = d.xmat[self.bodies].reshape(-1, 3, 3)[:, :2, 0]
        tail = pos[0] + self.tips['tail_x'] * x_axis[0]
        head = pos[-1] + self.tips['head_x'] * x_axis[-1]
        return np.vstack([head, pos[::-1], tail])

    def tracker_points(self, d=None):
        return resample(self.polyline(d), N_JOINTS)

    def joint_angles(self, d=None):
        d = d or self.d
        return d.qpos[self.qadr].copy()

    # ------------------------------------------------------------ pose
    def place(self, xy, yaw, q):
        mujoco.mj_resetData(self.m, self.d)
        root = self.d.qpos[self.root_qpos:self.root_qpos + 7]
        root[:2] = xy
        root[3:] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        self.d.qpos[self.qadr] = q
        mujoco.mj_forward(self.m, self.d)

    def fit_pose(self, points, q):
        """Root xy and yaw that best overlay the model's tracker points on measured ones
        for the given joint angles (2-D Procrustes, no scaling)."""
        self.place((0., 0.), 0., q)
        a = self.tracker_points()
        b = np.asarray(points, float)
        good = np.all(np.isfinite(b), axis=1)
        a0, b0 = a[good].mean(0), b[good].mean(0)
        H = (a[good] - a0).T @ (b[good] - b0)
        yaw = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        xy = b0 - R @ a0          # the root sits at the model origin when placed at (0, 0)
        self.place(xy, yaw, q)
        rms = float(np.sqrt(np.mean(np.sum((self.tracker_points()[good] - b[good]) ** 2, 1))))
        return xy, yaw, rms

    # ------------------------------------------------------------ rollout
    def targets(self, t_cmd, cmd_deg, t):
        """Servo targets (rad) at physics times t after delay, gain, offset and limits."""
        delay, gain, offset = command_transform(self.params, N_JOINTS)
        u = zoh(np.asarray(t_cmd) + delay, cmd_deg, t)
        target = np.deg2rad(gain * u + offset)
        return np.clip(target, self.limits[:, 0], self.limits[:, 1])

    def rollout(self, t_cmd, cmd_deg, t_eval, init, settle=0.3):
        """Simulate from init = {'t0', 'xy', 'yaw'[, 'q' rad]} and observe at t_eval.
        Without 'q' the joints start at their servo targets at t0.

        Returns points (T, 8, 2), joint angles q (T, 8) and the polyline at each time."""
        m, d, dt = self.m, self.d, self.m.opt.timestep
        t_eval = np.asarray(t_eval, float)
        t0 = float(init['t0'])
        n = int(np.ceil((t_eval.max() - t0) / dt)) + 1 if len(t_eval) else 0
        t_phys = t0 + dt * np.arange(n + 1)
        ctrl = self.targets(t_cmd, cmd_deg, t_phys)
        q0 = init['q'] if init.get('q') is not None else ctrl[0]
        self.place(init['xy'], init['yaw'], q0)
        d.ctrl[self.act] = ctrl[0]
        for _ in range(int(round(settle / dt))):   # let the wheels settle onto the floor
            mujoco.mj_step(m, d)
        d.qvel[:] = 0.
        # State at step k is the state at time t0 + k dt; take the nearest step for each frame.
        k_eval = np.clip(np.rint((t_eval - t0) / dt).astype(int), 0, n)
        order = np.argsort(k_eval, kind='stable')
        qpos = np.empty((len(t_eval), m.nq))
        j = 0
        for k in range(n + 1):
            while j < len(order) and k_eval[order[j]] == k:
                qpos[order[j]] = d.qpos
                j += 1
            if j == len(order):
                break
            d.ctrl[self.act] = ctrl[k]
            mujoco.mj_step(m, d)
            if not np.all(np.isfinite(d.qpos)):
                raise FloatingPointError('simulation diverged')
        points = np.empty((len(t_eval), N_JOINTS, 2))
        q = np.empty((len(t_eval), N_JOINTS))
        poly = np.empty((len(t_eval), N_JOINTS + 2, 2))
        frames = np.empty((len(t_eval), N_JOINTS, 3, 3))
        for i, state in enumerate(qpos):
            self.k.qpos[:] = state
            mujoco.mj_kinematics(m, self.k)
            poly[i] = self.polyline(self.k)
            points[i] = resample(poly[i], N_JOINTS)
            q[i] = self.k.qpos[self.qadr]
            frames[i] = self.k.xmat[self.bodies].reshape(-1, 3, 3)
        return {'t': t_eval, 'points': points, 'q': np.rad2deg(q), 'polyline': poly,
                'module_axes': frames[..., :2, 0]}
