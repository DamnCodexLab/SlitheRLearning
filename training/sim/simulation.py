import time
from pathlib import Path

import mujoco
import numpy as np

from .randomization import Randomization

DESCRIPTION = Path(__file__).resolve().parents[2] / 'hardware' / 'description'


def model_path(model):
    """A name means hardware/description/<name>.xml; a path ending in .xml is that file."""
    return Path(model) if str(model).endswith('.xml') else DESCRIPTION / f'{model}.xml'


class Simulation:
    def __init__(self, model='snake_8', render_mode=None, randomize=False):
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
        self.randomizer = Randomization(m, randomize) if randomize is not False else None
        self.render_mode = render_mode
        self.camera_center = (0.7, 0, 0)
        self.viewer = self.renderer = None
        self.on_physics = None  # called after every physics step; returning True stops step()
        self.draw = None        # called with the scene before it is shown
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
        if self.random:
            self.d.xfrc_applied[self.tail, :2] = self.random.tether
        mujoco.mj_forward(self.m, self.d)
        self.start = None

    def set_pose(self, xy, yaw, angles):
        """Place the root in metres and set yaw and joint angles in radians."""
        root = self.d.joint('root').qpos
        root[:2] = xy
        root[3:] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        self.d.qpos[self.m.jnt_qposadr[self.joints]] = angles
        mujoco.mj_forward(self.m, self.d)

    def set_joint(self, joint, angle):
        if not 1 <= joint <= self.n_joints:
            raise IndexError(joint)
        self.target[joint - 1] = angle

    def set_joints(self, angles):
        if np.shape(angles) != self.target.shape:
            raise ValueError(f'Expected {self.n_joints} angles')
        self.target[:] = angles

    def step(self, dt):
        n = round(dt / self.dt)
        if n < 1 or not np.isclose(n * self.dt, dt):
            raise ValueError('dt must be a positive multiple of the physics timestep')
        cmd = self.random.command(self.target) if self.random else self.target
        cmd = np.deg2rad(np.clip(cmd, *self.joint_limits.T))
        for i in range(n):
            self.d.ctrl[self.act] = self.random.delayed(cmd) if self.random else cmd
            mujoco.mj_step(self.m, self.d)
            if self.on_physics:
                mujoco.mj_kinematics(self.m, self.d)
                if self.on_physics():
                    break
        mujoco.mj_forward(self.m, self.d)
        if self.render_mode == 'human':
            self.render()
        return (i + 1) * self.dt

    def get_positions(self):
        return self.d.xanchor[self.joints, :2].copy()

    def get_position(self):
        return self.d.subtree_com[1].copy()

    def get_head_yaw(self):
        """Direction the head module faces, in radians."""
        x_axis = self.d.xmat[self.head].reshape(3, 3)[:, 0]
        return float(np.arctan2(x_axis[1], x_axis[0]))

    def get_heading(self):
        xy = self.get_positions()
        dx, dy = xy[0] - xy[-1]
        return np.arctan2(dy, dx)

    def get_joint_angles(self):
        return np.rad2deg(self.d.qpos[self.m.jnt_qposadr[self.joints]])

    def get_joint_velocities(self):
        return np.rad2deg(self.d.qvel[self.m.jnt_dofadr[self.joints]])

    def get_camera(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:] = self.camera_center
        cam.elevation, cam.azimuth, cam.distance = -90., 90., 5.
        self.renderer.update_scene(self.d, camera=cam)
        if self.draw:
            self.draw(self.renderer.scene)
        return self.renderer.render()

    def render(self):
        if self.render_mode == 'rgb_array':
            return self.get_camera()
        if self.render_mode == 'human':
            if self.viewer is None:
                from mujoco.viewer import launch_passive
                self.viewer = launch_passive(self.m, self.d)
                self.viewer.cam.distance = 4.
                self.viewer.cam.lookat[:] = self.camera_center
            if self.draw:
                with self.viewer.lock():
                    self.viewer.user_scn.ngeom = 0
                    self.draw(self.viewer.user_scn)
            self.viewer.sync()
            if self.start is None:
                self.start = time.monotonic() - self.time
            time.sleep(max(0., self.start + self.time - time.monotonic()))

    def close(self):
        for resource in (self.viewer, self.renderer):
            if resource is not None:
                resource.close()
        self.viewer = self.renderer = None
