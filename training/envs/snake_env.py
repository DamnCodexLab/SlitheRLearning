from collections import deque

import gymnasium as gym
import numpy as np

from gait import CPG
from sim import Simulation
from .arena import Arena
from .observation import HISTORY, N_ACTIONS, get_observation, observation_space
from .tracking import Tracker

# S1 through S4, converted from centimetres to world metres.
EPISODE_SECONDS = 60
DEFAULT_LINES = (
    ((0.300, 1.200), (1.750, 1.200)),
    ((1.400, 0.300), (1.400, 1.200)),
    ((0.300, 0.300), (0.300, 1.200)),
    ((0.300, 0.300), (1.400, 0.300)),
)


TAIL_BOX = ((0., 0.), (0.25, 0.25))
GOAL_BOX = ((1.55, 1.00), (1.75, 1.20))


class SnakeEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 50}

    def __init__(self, model='snake_8', render_mode=None, randomize=False,
                 obstacle_lines=DEFAULT_LINES, action_dt=0.5):
        self.render_mode = render_mode
        self.sim = Simulation(model, render_mode, randomize)
        self.cpg = CPG(self.sim)
        self.tracker = Tracker(self.sim, self.cpg.control_dt)
        self.arena = Arena(obstacle_lines)
        self.sim.camera_center = (*((self.arena.low + self.arena.high) / 2), 0.)
        self.sim.on_physics = self._check_end
        self.sim.draw = self.arena.draw
        self.n_controls = round(action_dt / self.cpg.control_dt)
        if self.n_controls < 1 or not np.isclose(self.n_controls * self.cpg.control_dt, action_dt):
            raise ValueError('action_dt must be a positive multiple of control_dt')
        self.action_space = gym.spaces.Box(-1., 1., (N_ACTIONS,), np.float32)
        self.observation_space = observation_space(self.sim.n_joints, len(self.arena.lines))

    def _get_obs(self):
        arena = self.arena
        return get_observation(self.positions, self.head, self.cpg.phi, self.cpg.r, self.cpg.r_dot,
                               self.action, arena.goal, arena.lines, arena.low, arena.high)

    def _action_to_params(self, action):
        f, a, p, b = np.clip(action, -1, 1)
        return dict(freq=1.75 + 1.25*f, amp=27.5 + 17.5*a, phase=52.5 + 22.5*p, bias=15*b)

    def _check_end(self):
        xy = self.sim.get_positions()
        self.distance = float(np.linalg.norm(xy[0] - self.arena.goal))
        self.reason = self.arena.failure(xy)
        if not self.reason and self.distance <= self.arena.radius:
            self.reason = 'success'
        return self.reason is not None

    def _info(self):
        return dict(distance=self.distance, route_distance=self.remaining, time=self.sim.time,
                    is_success=self.reason == 'success', reason=self.reason)

    def _reset_sim(self):
        self.sim.reset(self.np_random)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_sim()
        self.cpg.reset()
        xy = self._sample_scene((options or {}).get('goal'))
        # Track with the physics randomizer's generator, so scene sampling is the same either way.
        self.tracker.reset(self.sim.random.rng if self.sim.random else None)
        points, self.head = self.tracker.observe()
        self.positions = deque([points] * (HISTORY + 1), maxlen=HISTORY + 1)
        self.action = np.zeros(N_ACTIONS)
        self.remaining = self.arena.route_distance(xy[0])
        return self._get_obs(), self._info()

    def _sample_scene(self, goal, tail_box=TAIL_BOX, goal_box=GOAL_BOX, *, straight_yaw=None):
        rng = self.np_random
        arena = self.arena
        if goal is not None:
            goal = np.asarray(goal, float)
            if goal.shape != (2,) or not arena.valid_goal(goal):
                raise ValueError('Goal must fit inside the arena and clear all lines')
        limits = np.deg2rad(self.sim.joint_limits)
        for _ in range(1000):
            tail = rng.uniform(*tail_box)
            if straight_yaw is None:
                self.sim.set_pose(tail, rng.uniform(-np.pi, np.pi), rng.uniform(*limits.T))
            else:
                self.sim.set_pose(tail, straight_yaw, np.zeros(self.sim.n_joints))
            xy = self.sim.get_positions()
            # Leave room for the first lateral swing in a straight start.
            margin = 0.04 if straight_yaw is not None else 0.
            if arena.failure(xy, margin):
                continue
            # Adjacent joint disks intentionally overlap.
            i, j = np.triu_indices(len(xy), k=2)
            if np.any(np.linalg.norm(xy[i] - xy[j], axis=1) < 2 * arena.body_radius):
                continue
            arena.goal = goal if goal is not None else rng.uniform(*goal_box)
            if not arena.valid_goal(arena.goal) or self._check_end():
                continue
            if arena.connected(xy[0], arena.goal):
                return xy
        raise ValueError('Could not sample a connected start and goal')

    def step(self, action):
        start = self.sim.time
        self.action = np.clip(action, -1., 1.)
        self.cpg.set_params(**self._action_to_params(action))
        for _ in range(self.n_controls):
            self.cpg.step()
            self.tracker.record()
            if self.reason or self.sim.time >= EPISODE_SECONDS - 1e-9:
                break
        # The policy sees tracked points; progress and failure use the true body.
        points, self.head = self.tracker.observe()
        self.positions.append(points)
        previous, self.remaining = self.remaining, self.arena.route_distance(self.sim.get_positions()[0])
        terminated = self.reason is not None
        truncated = not terminated and self.sim.time >= EPISODE_SECONDS - 1e-9
        if truncated:
            self.reason = 'timeout'
        reward = self.arena.reward(self.remaining, self.sim.time - start, self.reason,
                                   previous - self.remaining)
        return self._get_obs(), reward, terminated, truncated, self._info()

    def render(self):
        return self.sim.render()

    def close(self):
        self.sim.close()
