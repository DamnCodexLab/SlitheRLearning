import numpy as np

from .arena import Arena
from .snake_env import SnakeEnv

STAGES = {1: 'Straight', 2: 'Small turns', 3: 'Wide turns', 4: 'Detour', 5: 'Full map'}


def direction(angle):
    return np.array([np.cos(angle), np.sin(angle)])


class CurriculumEnv(SnakeEnv):
    def __init__(self, stage=1, review=False, **kwargs):
        super().__init__(**kwargs)
        empty = Arena(())
        self.arenas = {1: empty, 2: empty, 3: empty,
                       4: Arena([((1.02, 0.60), (1.02, 0.90))]), 5: self.arena}
        self.review = review
        self.set_stage(stage)

    def set_stage(self, stage):
        """Apply changes at the next reset, never halfway through a rollout."""
        if stage not in STAGES:
            raise ValueError('Expected stage 1 through 5')
        self.stage = stage

    def _sample_scene(self, goal):
        rng = self.np_random
        stage = self.stage
        if self.review and stage > 1 and rng.random() < 0.1:
            stage = int(rng.integers(1, stage))
        self.episode_stage = stage
        self.arena = self.arenas[stage]
        self.sim.draw = self.arena.draw
        if stage == 5:
            return super()._sample_scene(goal)
        if goal is not None:
            raise ValueError('Only stage 5 accepts a custom goal')

        if stage == 4:
            head = np.array([0.62, rng.uniform(0.67, 0.83)])
            yaw = 0.
            self.arena.goal = np.array([1.42, rng.uniform(0.67, 0.83)])
        else:
            head = rng.uniform([0.70, 0.61], [1.05, 0.89])
            yaw = rng.uniform(-np.pi, np.pi)
            limit = np.deg2rad((0, 30, 90)[stage - 1])
            self.arena.goal = head + 0.5 * direction(yaw + rng.uniform(-limit, limit))

        # Simulation.reset puts the straight tail at the origin.
        length = self.sim.get_positions()[0, 0]
        self.sim.set_pose(head - length * direction(yaw), yaw, np.zeros(self.sim.n_joints))
        xy = self.sim.get_positions()
        if (self._check_end() or not self.arena.valid_goal(self.arena.goal)
                or not self.arena.connected(xy[0], self.arena.goal)):
            raise ValueError(f'Invalid stage {stage} scene')
        return xy

    def _get_obs(self):
        obs = super()._get_obs()
        return np.pad(obs, (0, self.observation_space.shape[0] - obs.size))

    def _info(self):
        return dict(super()._info(), stage=self.episode_stage)
