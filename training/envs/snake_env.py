from collections import deque
import math

import gymnasium as gym
import numpy as np

from gait import CONTROL_DT, CPG
from sim import Simulation, Tracker
from .arena import Arena
from .config import (ACTION_RANGES, ACTION_SECONDS, ARENA_SIZE, COURSE_SECONDS, GOAL_SLIDE, MAPS, NODES, OPEN_FLOOR,
                     REAL_MAP, REAL_RATE, RECOVERY_RATE, RECOVERY_SIDE, RECOVERY_YAW, REVIEW_RATE,
                     STAGES, START_MARGIN, START_SIDE, START_TAIL, START_YAW, WALK, WAYPOINT_RADIUS, WAYS)
from .policy_io import (ACTIONS, OBS_DIM, RAY_OBS_DIM, SAMPLE_SECONDS, SAMPLES, WINDOW, action_to_params, body_direction,
                        get_observation, heading, turned)
from .reward import step_reward


class SnakeEnv(gym.Env):
    """Training enables review of earlier stages and practice recovering from off-route starts."""
    metadata = {'render_modes': ['human'], 'render_fps': 50}

    def __init__(self, stage=1, review=False, randomize=True, render_mode=None, obs_dim=OBS_DIM):
        if obs_dim not in (OBS_DIM, RAY_OBS_DIM):
            raise ValueError(f'Expected {OBS_DIM} or {RAY_OBS_DIM} inputs, got {obs_dim}')
        self.rays = obs_dim == RAY_OBS_DIM
        self.render_mode = render_mode
        self.review = review
        self.set_stage(stage)
        self.arenas = {}
        self.arena = self._arena(None)
        self.sim = Simulation(randomize=randomize, show=render_mode == 'human')
        self.sim.on_physics = self._after_physics
        self.on_running = None  # called after each physics step of a running episode
        self.cpg = CPG(self.sim)
        self.tracker = Tracker(self.sim, CONTROL_DT)
        xy = self.sim.get_positions()
        self.length = float(np.linalg.norm(xy[0] - xy[-1]))  # tail axis to head axis, straight

        # What the policy knows, see policy_io.observation_parts.
        self.pictures = np.zeros((1, 8))
        self.actions = np.zeros((ACTIONS, len(ACTION_RANGES)))
        self.centre = np.zeros(2)
        self.route = [np.zeros(2)]
        self.touched = 0.  # seconds of this episode with a part of the body on tape or over the border
        self.action_space = gym.spaces.Box(-1., 1., self.actions[0].shape, np.float32)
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
        self.limit = STAGES[self.episode_stage].seconds
        # A generator of its own keeps scene sampling apart from the physics drawn for the episode.
        physics_rng = np.random.default_rng(rng.integers(2**32))
        self.sim.reset(physics_rng)
        if self.sim.random:
            self.sim.random.sample_steering()
        self.cpg.reset()
        self._place_snake_and_goal()
        self.sim.map = self.arena
        self.tracker.reset(physics_rng if self.sim.random else None)
        self.actions = deque(np.zeros((ACTIONS, len(ACTION_RANGES))), maxlen=ACTIONS)
        self.fit = deque()
        self.pictures = deque()
        self._sample()
        self.remaining = self._remaining()
        self.touched = 0.
        if self.limit is None:  # the full course
            self.limit = COURSE_SECONDS * self.remaining
        return self._get_obs(), self._info()

    def _arena(self, name, flip_x=False, flip_y=False):
        """The tape of a map, mirrored if asked; no name is the open floor. Kept, as each builds its routes once."""
        key = name, flip_x, flip_y
        if key not in self.arenas:
            self.arenas[key] = Arena(self._flip(MAPS[name][0], flip_x, flip_y) if name else ())
        return self.arenas[key]

    @staticmethod
    def _flip(points, flip_x, flip_y):
        points = np.array(points, float)
        if flip_x:
            points[..., 0] = ARENA_SIZE[0] - points[..., 0]
        if flip_y:
            points[..., 1] = ARENA_SIZE[1] - points[..., 1]
        return points

    def _open_floor(self, rng):
        """Tail, yaw and route on the floor without tape."""
        self.scene = 'open floor'
        self.arena = self._arena(None)
        low, high = self.arena.low, self.arena.high
        yaw = rng.uniform(-np.pi, np.pi)
        ahead = np.array([np.cos(yaw), np.sin(yaw)])
        centre = rng.uniform(low + OPEN_FLOOR['border'], high - OPEN_FLOOR['border'])
        towards = yaw + np.deg2rad(rng.uniform(-1., 1.) * OPEN_FLOOR['goal_angle'])
        metres = rng.uniform(*OPEN_FLOOR['goal'])
        goal = centre + self.length / 2 * ahead + metres * np.array([np.cos(towards), np.sin(towards)])
        self.limit = OPEN_FLOOR['seconds'][0] + OPEN_FLOOR['seconds'][1] * metres
        if np.any(goal < low + OPEN_FLOOR['goal_border']) or np.any(goal > high - OPEN_FLOOR['goal_border']):
            return None
        return centre - self.length / 2 * ahead, yaw, [goal]

    @staticmethod
    def _walk(rng, metres):
        """A way through the real maze: from a point on one of its ways along others, never
        back the way it came, to a goal so many metres on or at a dead end before that."""
        names = WAYS[rng.integers(len(WAYS))][::rng.choice((-1, 1))]
        points = [np.array(NODES[names[1]]) + rng.uniform(0., 1.) * np.subtract(NODES[names[0]], NODES[names[1]])]
        while True:
            leg = NODES[names[1]] - points[-1]
            if np.linalg.norm(leg) >= metres:
                return np.array(points + [points[-1] + metres * leg / np.linalg.norm(leg)])
            metres -= np.linalg.norm(leg)
            points.append(np.array(NODES[names[1]]))
            ahead = [b if a == names[1] else a for a, b in WAYS if names[1] in (a, b) and names[0] not in (a, b)]
            # A way that ends blind is taken only when the goal lies on it, as the robot's route does.
            ahead = [name for name in ahead if sum(name in way for way in WAYS) > 1
                     or np.linalg.norm(np.subtract(NODES[name], NODES[names[1]])) >= metres]
            if not ahead:
                return np.array(points)
            names = names[1], ahead[rng.integers(len(ahead))]

    def _on_route(self, rng, metres, recovery):
        """Tail, yaw and route on a map: the head lies `metres` before the goal, or without it at the start."""
        if rng.random() < REAL_RATE:
            name, flip_x, flip_y, backward, slide = REAL_MAP, False, False, False, 0.
        else:
            name = str(rng.choice(list(MAPS)))
            flip_x, flip_y, backward = (bool(flag) for flag in rng.random(3) < 0.5)
            slide = rng.uniform(0., GOAL_SLIDE)
        self.scene = name + ' flipped' * (flip_x or flip_y) + ' backward' * backward
        self.arena = self._arena(name, flip_x, flip_y)
        routes = MAPS[name][1]
        points = routes[rng.integers(len(routes))] if routes else self._walk(rng, rng.uniform(*WALK))
        points = self._flip(points, flip_x, flip_y)[::-1 if backward else 1].copy()
        if routes:  # a walk ends anywhere already, and its last leg may be shorter than the slide
            last = points[-1] - points[-2]
            points[-1] -= slide * last / np.linalg.norm(last)
        legs = np.linalg.norm(np.diff(points, axis=0), axis=1)
        along = np.append(0., np.cumsum(legs))  # metres from the route's start to each of its points
        if metres is None:
            head = rng.uniform(0., START_TAIL) + self.length
        else:
            head = along[-1] - rng.uniform(*metres)
            if head < 0.:
                return None  # this route is shorter
        leg = min(int(np.searchsorted(along, head, side='right')) - 1, len(legs) - 1)
        ahead = (points[leg + 1] - points[leg]) / legs[leg]
        if recovery == 'yaw':
            error = np.deg2rad(rng.choice((-1, 1)) * rng.uniform(*RECOVERY_YAW))
            # Keep the midpoint on the route so both ends can fit in a narrow corridor.
            side = self.length / 2 * np.sin(error)
        elif recovery == 'side':
            error = 0.
            side = rng.choice((-1, 1)) * rng.uniform(*RECOVERY_SIDE)
        else:
            error = np.deg2rad(rng.uniform(-START_YAW, START_YAW))
            side = rng.uniform(-START_SIDE, START_SIDE)
        yaw = math.atan2(ahead[1], ahead[0]) + error
        at = points[leg] + (head - along[leg]) * ahead + side * np.array([-ahead[1], ahead[0]])
        return at - self.length * np.array([np.cos(yaw), np.sin(yaw)]), yaw, list(points[leg + 1:])

    def _place_snake_and_goal(self):
        """Start straight, clear of the tape, with the first waypoint reachable."""
        stage, rng = STAGES[self.episode_stage], self.np_random
        # Choose once so rejected poses cannot reduce the share of recovery episodes.
        recovery = None
        if self.review and self.episode_stage > 1 and rng.random() < RECOVERY_RATE:
            recovery = rng.choice(('side', 'yaw'))
        for _ in range(1000):
            start = self._open_floor(rng) if self.episode_stage == 1 else self._on_route(rng, stage.metres, recovery)
            if start is None:
                continue
            tail, yaw, self.route = start
            arena = self.arena
            self.sim.set_pose(tail, yaw, np.zeros(self.sim.n_joints))
            xy = self.sim.get_positions()
            arena.goal = self.route[0]
            if (not arena.failure(xy, START_MARGIN) and arena.valid_goal(self.route[-1])
                    and not self._check_end() and arena.connected(xy[0], arena.goal)):
                return
        raise ValueError(f'No valid start and goal for stage {self.episode_stage}; check envs/config.py')

    def step(self, action):
        start, touched = self.sim.time, self.touched
        previous_bias = self.cpg.bias
        self.actions.append(np.clip(action, -1., 1.))
        self.cpg.set_params(**action_to_params(action))
        # Compare commanded degrees before the CPG smooths them. The first command has no predecessor.
        change = self.cpg.bias - previous_bias if start > 0. else 0.
        for _ in range(round(ACTION_SECONDS / CONTROL_DT)):
            # The simulated motors see the response change. The pose estimator sees the nominal CPG.
            self.sim.steering_offset = self.cpg.offset
            self.cpg.step()
            self.tracker.record()
            self._sample()
            if self.reason or self.sim.time >= self.limit - 1e-9:
                break
        # The policy sees tracked points; reward and failure use the true body. The reward
        # looks at its centre, which does not swing with the gait as the head does.
        previous, self.remaining = self.remaining, self._remaining()
        terminated = self.reason is not None
        truncated = not terminated and self.sim.time >= self.limit - 1e-9
        if truncated:
            self.reason = 'timeout'
        reward = step_reward(previous - self.remaining, self.sim.time - start, self.reason, change,
                             self.touched - touched)
        return self._get_obs(), reward, terminated, truncated, self._info()

    def _sample(self):
        """If a picture was recognized: what it and the CPG say, added to what the policy sees."""
        seen = self.tracker.observe()
        if seen is None:
            return
        points, now = seen[0], self.sim.time
        direction = body_direction(points, self.cpg.get_angles())
        if self.fit:  # on from the last picture, not jumping by a whole turn
            direction += 2 * np.pi * round((self.fit[-1][1] - direction) / (2 * np.pi))
        self.fit.append((now, direction, self.cpg.phi[0]))
        while self.fit[0][0] < now - WINDOW - 1e-9:
            self.fit.popleft()
        self.centre = points.mean(axis=0)
        ahead = heading(self.fit)
        metres, towards = self.arena.nearest(self.centre)
        self.pictures.append((now, ahead, metres, *turned(towards, ahead), *self.centre, self.cpg.phi[0]))
        # One picture stays that is older than the furthest look back.
        while len(self.pictures) > 1 and self.pictures[1][0] <= now - SAMPLES * SAMPLE_SECONDS:
            self.pictures.popleft()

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
        xy = self.sim.positions()
        self.distance = math.hypot(*(xy[0] - self.arena.goal))
        if len(self.route) > 1 and self.distance <= WAYPOINT_RADIUS:
            self.route.pop(0)  # reached: the next waypoint is the goal now
            self.arena.goal = self.route[0]
            self.distance = math.hypot(*(xy[0] - self.arena.goal))
        self.reason = self.arena.failure(xy.mean(axis=0, keepdims=True), -self.arena.body_radius)
        if not self.reason and self.arena.failure(xy):
            self.touched += self.sim.dt
        if not self.reason and len(self.route) == 1 and self.distance <= self.arena.radius:
            self.reason = 'success'
        return self.reason is not None

    def _get_obs(self):
        return get_observation(self.pictures, self.sim.time, self.actions, self.centre,
                               (self.route[0], self.route[min(1, len(self.route) - 1)]),
                               self.arena.lines if self.rays else None)

    def _info(self):
        return dict(distance=self.distance, route_distance=self.remaining, time=self.sim.time,
                    is_success=self.reason == 'success', reason=self.reason, stage=self.episode_stage,
                    touched=self.touched)

    def close(self):
        self.sim.close()
