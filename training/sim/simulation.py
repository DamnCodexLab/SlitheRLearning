import math
import time
from pathlib import Path

import mujoco
import numpy as np

from .config import TETHER_SPEED
from .randomization import Randomization

DESCRIPTION = Path(__file__).resolve().parents[2] / 'hardware' / 'description'


def model_path(model):
    """A name means hardware/description/<name>.xml; a path ending in .xml is that file."""
    return Path(model) if str(model).endswith('.xml') else DESCRIPTION / f'{model}.xml'


class Simulation:
    def __init__(self, model='snake_8', randomize=False, show=False):
        self.m = m = mujoco.MjModel.from_xml_path(str(model_path(model)))
        self.d = mujoco.MjData(m)
        self.dt = m.opt.timestep
        self.n_joints = m.nu
        names = [f'j{i:02d}_V' for i in range(1, m.nu + 1)]
        self.act = [m.actuator(name).id for name in names]
        self.joints = [m.joint(name).id for name in names]
        self.joint_limits = np.rad2deg(m.actuator_ctrlrange[self.act])
        self._lim_lo = self.joint_limits[:, 0]
        self._lim_hi = self.joint_limits[:, 1]
        self.head = m.jnt_bodyid[self.joints[0]]
        self.tail = m.body('base').id  # the cable leaves from here
        act_slice = self._as_slice(self.act)
        joint_slice = self._as_slice(self.joints)
        self._ctrl = self.d.ctrl[act_slice] if act_slice is not None else None
        self._xy = self.d.xanchor[joint_slice, :2] if joint_slice is not None else None
        self._tail_xfrc = self.d.xfrc_applied[self.tail]
        self._tail_xmat = self.d.xmat[self.tail]
        self._head_xmat = self.d.xmat[self.head]
        self.randomizer = Randomization(m) if randomize else None
        self.velocity = np.zeros(6)  # of the tail: turning, then moving, in the world frame
        self.on_physics = None  # called after every physics step; returning True stops step()
        self.show = show        # open a window and run in real time
        self.map = None         # an Arena to draw in the window
        self.viewer = None
        self.reset()

    @property
    def time(self):
        return self.d.time

    def reset(self, rng=None, *, randomize=True):
        self.random = self.randomizer if randomize else None
        if self.randomizer and not randomize:
            self.randomizer.restore(self.m)
        if self.random:
            self.random.reset(self.m, rng if rng is not None else np.random.default_rng())
        self.target = np.zeros(self.n_joints)
        self.steering_offset = 0.
        mujoco.mj_resetData(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        self.start = None

    def set_pose(self, xy, yaw, angles):
        """Place the root in metres and set yaw and joint angles in radians."""
        root = self.d.joint('root').qpos
        root[:2] = xy
        root[3:] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        self.d.qpos[self.m.jnt_qposadr[self.joints]] = angles
        mujoco.mj_forward(self.m, self.d)

    def set_joints(self, angles):
        """Servo targets in degrees, head first."""
        self.target[:] = angles
        if self.random and self.steering_offset:
            self.target += (self.random.steering_response - 1.) * self.steering_offset
            np.clip(self.target, self._lim_lo, self._lim_hi, out=self.target)

    @staticmethod
    def _as_slice(ids):
        if len(ids) > 1:
            step = ids[1] - ids[0]
            if step and all(b - a == step for a, b in zip(ids, ids[1:])):
                stop = ids[-1] + step
                return slice(ids[0], stop if stop >= 0 else None, step)
        return None

    def _apply_tether(self, limit):
        """Project velocity and drag onto the same axis so the cable can only resist motion."""
        ax, ay = self._tail_xmat[0], self._tail_xmat[3]
        c, s = self.random.tether_axis
        ax, ay = c * ax - s * ay, s * ax + c * ay
        speed = self.velocity[3] * ax + self.velocity[4] * ay
        pull = -limit * min(max(speed / TETHER_SPEED, 0.), 1.)
        self._tail_xfrc[0] = pull * ax
        self._tail_xfrc[1] = pull * ay

    def step(self, dt):
        """Run for dt seconds, or until on_physics stops it. Returns the time passed."""
        random = self.random
        cmd = random.command(self.target) if random else self.target
        cmd = np.deg2rad(np.clip(cmd, self._lim_lo, self._lim_hi))
        m, d = self.m, self.d
        mj_step = mujoco.mj_step
        mj_kinematics = mujoco.mj_kinematics
        on_physics = self.on_physics
        ctrl = self._ctrl
        act = self.act
        n_ticks = round(dt / self.dt)
        if random is None:
            if ctrl is not None:
                ctrl[:] = cmd
            else:
                d.ctrl[act] = cmd
            for i in range(n_ticks):
                mj_step(m, d)
                if on_physics is not None:
                    mj_kinematics(m, d)
                    if on_physics():
                        break
        else:
            delayed = random.delayed
            apply_tether = self._apply_tether
            limit = random.tether
            random.drift(d.time)
            velocity = self.velocity
            body, tail = mujoco.mjtObj.mjOBJ_BODY, self.tail
            for i in range(n_ticks):
                if ctrl is not None:
                    ctrl[:] = delayed(cmd)
                else:
                    d.ctrl[act] = delayed(cmd)
                mujoco.mj_objectVelocity(m, d, body, tail, velocity, 0)
                apply_tether(limit)
                mj_step(m, d)
                if on_physics is not None:
                    mj_kinematics(m, d)
                    if on_physics():
                        break
        if self.show or random is not None:
            mujoco.mj_forward(m, d)  # the cable reads the tail's velocity when the next step begins
        elif on_physics is None:
            mj_kinematics(m, d)
        if self.show:
            self.update_window()
        return (i + 1) * self.dt

    def positions(self):
        """Read-only view of servo axis XY in metres, head first."""
        return self._xy if self._xy is not None else self.d.xanchor[self.joints, :2]

    def get_positions(self):
        """Servo axis XY in metres, head first."""
        return self.positions().copy()

    def get_head_yaw(self):
        """Direction the head module faces, in radians."""
        return math.atan2(float(self._head_xmat[3]), float(self._head_xmat[0]))

    def update_window(self):
        if self.viewer is None:
            from mujoco.viewer import launch_passive
            self.viewer = launch_passive(self.m, self.d)
            self.viewer.cam.distance = 4.
            center = (self.map.low + self.map.high) / 2 if self.map else (0.7, 0.)
            self.viewer.cam.lookat[:] = (*center, 0.)
        if self.map:
            with self.viewer.lock():
                self.viewer.user_scn.ngeom = 0
                self.draw_map(self.viewer.user_scn)
        self.viewer.sync()
        if self.start is None:
            self.start = time.monotonic() - self.time
        time.sleep(max(0., self.start + self.time - time.monotonic()))

    def draw_map(self, scene):
        def add(kind, size, pos, color):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, kind, np.array(size, float), np.array(pos, float),
                                np.eye(3).ravel(), np.array(color, np.float32))
            scene.ngeom += 1
            return geom

        arena, shape = self.map, mujoco.mjtGeom
        add(shape.mjGEOM_CYLINDER, [arena.radius, 0.001, 0], [*arena.goal, 0.001], [0, 1, 0, 0.7])
        center = (arena.low + arena.high) / 2
        half = (arena.high - arena.low) / 2
        gray = [0.3, 0.3, 0.3, 1]
        for x, y in (arena.low, arena.high):
            add(shape.mjGEOM_BOX, [0.003, half[1], 0.001], [x, center[1], 0.001], gray)
            add(shape.mjGEOM_BOX, [half[0], 0.003, 0.001], [center[0], y, 0.001], gray)
        for a, b in arena.lines:
            geom = add(shape.mjGEOM_CAPSULE, [1, 1, 1], [0, 0, 0], [0, 0, 0, 1])
            mujoco.mjv_connector(geom, shape.mjGEOM_CAPSULE, arena.width / 2, np.r_[a, 0.], np.r_[b, 0.])

    def close(self):
        if self.viewer:
            self.viewer.close()
            self.viewer = None
