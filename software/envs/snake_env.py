import gymnasium as gym
import numpy as np

from gait import CPG
from sim import Simulation
from .arena import Arena
from .observation import get_observation, observation_space

DEFAULT_LINES = (((0.85, -0.35), (0.85, 0.35)),)


class SnakeEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 50}

    def __init__(self, model='snake_10', render_mode=None, randomize=False,
                 obstacle_lines=DEFAULT_LINES, action_dt=0.5):
        self.render_mode = render_mode
        self.sim = Simulation(model, render_mode, randomize)
        self.cpg = CPG(self.sim)
        self.arena = Arena(obstacle_lines)
        self.sim.on_physics = self._check_end
        self.sim.draw = self.arena.draw
        self.n_controls = round(action_dt / self.cpg.control_dt)
        if self.n_controls < 1 or not np.isclose(self.n_controls * self.cpg.control_dt, action_dt):
            raise ValueError('action_dt must be a positive multiple of control_dt')
        self.action_space = gym.spaces.Box(-1., 1., (4,), np.float32)
        self.observation_space = observation_space(self.sim.n_joints, len(self.arena.lines))

    def _get_obs(self):
        return get_observation(self.sim.get_positions(), self.arena.lines, self.arena.goal)

    def _action_to_params(self, action):
        f, a, p, b = np.clip(action, -1, 1)
        return dict(freq=0.65 + 0.35*f, amp=27.5 + 17.5*a, phase=52.5 + 22.5*p, bias=15*b)

    def _check_end(self):
        xy = self.sim.get_positions()
        self.distance = float(np.linalg.norm(xy[0] - self.arena.goal))
        self.reason = self.arena.failure(xy)
        if not self.reason and self.distance <= self.arena.radius:
            self.reason = 'success'
        return self.reason is not None

    def _get_reward(self):
        progress = self.prev_distance - self.distance
        bonus = {'success': 10., 'collision': -10., 'out_of_bounds': -10.}
        return 10 * progress + bonus.get(self.reason, 0.)

    def _info(self):
        return dict(distance=self.distance, time=self.sim.time,
                    is_success=self.reason == 'success', reason=self.reason)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(self.np_random)
        self.cpg.reset()
        goal = (options or {}).get('goal')
        self.arena.goal = self.arena.sample_goal(self.np_random) if goal is None else np.asarray(goal, float)
        if self._check_end():
            raise ValueError(f'Invalid initial scene: {self.reason}')
        self.prev_distance = self.distance
        return self._get_obs(), self._info()

    def step(self, action):
        self.cpg.set_params(**self._action_to_params(action))
        for _ in range(self.n_controls):
            self.cpg.step()
            if self.reason or self.sim.time >= 30 - 1e-9:
                break
        reward = self._get_reward()
        self.prev_distance = self.distance
        terminated = self.reason is not None
        truncated = not terminated and self.sim.time >= 30 - 1e-9
        return self._get_obs(), reward, terminated, truncated, self._info()

    def render(self):
        return self.sim.render()

    def close(self):
        self.sim.close()
