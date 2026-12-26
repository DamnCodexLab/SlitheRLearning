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
        self.head = m.jnt_bodyid[self.joints[0]]
        self.tail = m.body('base').id  # the cable leaves from here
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

    def step(self, dt):
        """Run for dt seconds, or until on_physics stops it. Returns the time passed."""
        cmd = self.random.command(self.target) if self.random else self.target
        cmd = np.deg2rad(np.clip(cmd, *self.joint_limits.T))
        for i in range(round(dt / self.dt)):
            self.d.ctrl[self.act] = self.random.delayed(cmd) if self.random else cmd
            if self.random:
                # The cable trails behind and only resists: it pulls straight back along the tail
                # module while the tail moves forward and goes slack when the tail stands or backs
                # up, so it never drags the snake backward. The tail's x axis points at the head;
                # elements 0 and 3 of xmat are that axis in XY.
                axis = self.d.xmat[self.tail, [0, 3]]
                mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.tail, self.velocity, 0)
                forward = np.clip(self.velocity[3:5] @ axis / TETHER_SPEED, 0., 1.)
                self.d.xfrc_applied[self.tail, :2] = -self.random.tether * forward * axis
            mujoco.mj_step(self.m, self.d)
            if self.on_physics:
                mujoco.mj_kinematics(self.m, self.d)
                if self.on_physics():
                    break
        mujoco.mj_forward(self.m, self.d)
        if self.show:
            self.update_window()
        return (i + 1) * self.dt

    def get_positions(self):
        """Servo axis XY in metres, head first."""
        return self.d.xanchor[self.joints, :2].copy()

    def get_head_yaw(self):
        """Direction the head module faces, in radians."""
        x_axis = self.d.xmat[self.head].reshape(3, 3)[:, 0]
        return float(np.arctan2(x_axis[1], x_axis[0]))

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
