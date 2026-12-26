from collections import deque

import gymnasium as gym
import numpy as np

from gait import CONTROL_DT, CPG
from sim import Simulation, Tracker
from .arena import Arena
from .config import (ACTION_RANGES, ACTION_SECONDS, CENTRE_ONLY, EPISODE_SECONDS, REVIEW_RATE, STAGES,
                     START_MARGIN, WAYPOINT_RADIUS, WAYPOINTS)
from .policy_io import HISTORY, action_to_params, get_observation
from .reward import step_reward


class SnakeEnv(gym.Env):
    """One curriculum stage. With review, some episodes repeat an earlier stage."""
    metadata = {'render_modes': ['human'], 'render_fps': 50}

    def __init__(self, stage=1, review=False, randomize=True, render_mode=None):
        self.render_mode = render_mode
        self.review = review
        self.set_stage(stage)
        self.arena = Arena()
        self.sim = Simulation(randomize=randomize, show=render_mode == 'human')
        self.sim.map = self.arena
        self.sim.on_physics = self._after_physics
        self.on_running = None  # called after each physics step of a running episode
        self.cpg = CPG(self.sim)
        self.tracker = Tracker(self.sim, CONTROL_DT)

        # What the policy knows besides the CPG and the map.
        self.points = np.zeros((HISTORY + 1, self.sim.n_joints, 2))
        self.head = np.zeros(2)
        self.action = np.zeros(len(ACTION_RANGES))
        self.action_space = gym.spaces.Box(-1., 1., self.action.shape, np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self._get_obs().shape, np.float32)

    def set_stage(self, stage):
        """Apply changes at the next reset, never halfway through a rollout."""
        if stage not in STAGES:
            raise ValueError(f'Expected stage 1 through {len(STAGES)}')
        self.stage = stage

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.episode_stage = self.stage
        if self.review and self.stage > 1 and rng.random() < REVIEW_RATE:
            self.episode_stage = int(rng.integers(1, self.stage))
        # A generator of its own keeps scene sampling apart from the physics drawn for the episode.
        physics_rng = np.random.default_rng(rng.integers(2**32))
        self.sim.reset(physics_rng)
        self.cpg.reset()
        self._place_snake_and_goal()
        self.tracker.reset(physics_rng if self.sim.random else None)
        points, self.head = self.tracker.observe()
        self.points = deque([points] * (HISTORY + 1), maxlen=HISTORY + 1)
        self.action = np.zeros(len(ACTION_RANGES))
        self.remaining = self._remaining()
        return self._get_obs(), self._info()

    def _place_snake_and_goal(self):
        """Start straight inside the stage's box, clear of the tape, with the first waypoint reachable."""
        stage, arena = STAGES[self.episode_stage], self.arena
        for _ in range(1000):
            tail = self.np_random.uniform(*stage.tail_box)
            self.sim.set_pose(tail, stage.yaw, np.zeros(self.sim.n_joints))
            xy = self.sim.get_positions()
            if arena.failure(xy, START_MARGIN):
                continue
            self.route = [np.array(point) for point in WAYPOINTS[stage.waypoint:]]  # still ahead
            arena.goal = self.route[0]
            if arena.valid_goal(arena.goal) and not self._check_end() and arena.connected(xy[0], arena.goal):
                return
        raise ValueError(f'No valid start and goal for stage {self.episode_stage}; check envs/config.py')

    def step(self, action):
        start = self.sim.time
        self.action = np.clip(action, -1., 1.)
        self.cpg.set_params(**action_to_params(action))
        for _ in range(round(ACTION_SECONDS / CONTROL_DT)):
            self.cpg.step()
            self.tracker.record()
            if self.reason or self.sim.time >= EPISODE_SECONDS - 1e-9:
                break
        # The policy sees tracked points; reward and failure use the true body. The reward
        # looks at its centre, which does not swing with the gait as the head does.
        points, self.head = self.tracker.observe()
        self.points.append(points)
        previous, self.remaining = self.remaining, self._remaining()
        terminated = self.reason is not None
        truncated = not terminated and self.sim.time >= EPISODE_SECONDS - 1e-9
        if truncated:
            self.reason = 'timeout'
        reward = step_reward(previous - self.remaining, self.sim.time - start, self.reason)
        return self._get_obs(), reward, terminated, truncated, self._info()

    def _remaining(self):
        """Metres left: around the tape from the snake's centre to the waypoint ahead, then along the rest."""
        legs = np.linalg.norm(np.diff(self.route, axis=0), axis=1).sum()
        return self.arena.route_distance(self.sim.get_positions().mean(axis=0)) + float(legs)

    def _after_physics(self):
        ended = self._check_end()
        if not ended and self.on_running:
            self.on_running()
        return ended

    def _check_end(self):
        xy = self.sim.get_positions()
        self.distance = float(np.linalg.norm(xy[0] - self.arena.goal))
        if len(self.route) > 1 and self.distance <= WAYPOINT_RADIUS:
            self.route.pop(0)  # reached: the next waypoint is the goal now
            self.arena.goal = self.route[0]
            self.distance = float(np.linalg.norm(xy[0] - self.arena.goal))
        if CENTRE_ONLY:
            self.reason = self.arena.failure(xy.mean(axis=0, keepdims=True), -self.arena.body_radius)
        else:
            self.reason = self.arena.failure(xy)
        if not self.reason and len(self.route) == 1 and self.distance <= self.arena.radius:
            self.reason = 'success'
        return self.reason is not None

    def _get_obs(self):
        return get_observation(self.points, self.head, self.cpg, self.action, self.arena)

    def _info(self):
        return dict(distance=self.distance, route_distance=self.remaining, time=self.sim.time,
                    is_success=self.reason == 'success', reason=self.reason, stage=self.episode_stage)

    def close(self):
        self.sim.close()
