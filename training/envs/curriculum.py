import numpy as np

from .config import GOAL_BOX, REVIEW_RATE, STAGES
from .snake_env import SnakeEnv


class CurriculumEnv(SnakeEnv):
    def __init__(self, stage=1, review=False, randomize=True, **kwargs):
        super().__init__(randomize=randomize, **kwargs)
        self.review = review
        self.set_stage(stage)

    def set_stage(self, stage):
        """Apply changes at the next reset, never halfway through a rollout."""
        if stage not in STAGES:
            raise ValueError(f'Expected stage 1 through {len(STAGES)}')
        self.stage = stage

    def _reset_sim(self):
        rng = self.np_random
        stage = self.stage
        if self.review and stage > 1 and rng.random() < REVIEW_RATE:
            stage = int(rng.integers(1, stage))
        self.episode_stage = stage
        # Keep scene sampling identical for stages 1 and 2 with the same seed.
        physics_rng = np.random.default_rng(rng.integers(2**32))
        self.sim.reset(physics_rng, randomize=stage >= 2)

    def _sample_scene(self, goal):
        stage = STAGES[self.episode_stage]
        return super()._sample_scene(goal, stage.tail_box, GOAL_BOX, straight_yaw=stage.yaw)

    def _info(self):
        return dict(super()._info(), stage=self.episode_stage)
