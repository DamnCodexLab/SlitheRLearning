from math import pi

import numpy as np

from .snake_env import GOAL_BOX, TAIL_BOX, SnakeEnv

STAGES = {1: 'Straight', 2: 'Straight with domain randomization',
          3: 'Bottom-right turn', 4: 'Across the bottom',
          5: 'Two turns', 6: 'Full course'}

START_YAW = {1: pi / 2, 2: pi / 2, 3: 0., 4: 0., 5: -pi / 2, 6: pi}

STRAIGHT_BOX = ((1.55, 0.05), (1.75, 0.25))
TAIL_BOXES = {
    1: STRAIGHT_BOX,
    2: STRAIGHT_BOX,
    3: ((0.90, 0.05), (1.10, 0.25)),
    4: TAIL_BOX,
    5: ((0.05, 1.10), (0.15, 1.40)),
    6: ((1.55, 1.25), (1.75, 1.50)),
}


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
        if self.review and stage > 1 and rng.random() < 0.1:
            stage = int(rng.integers(1, stage))
        self.episode_stage = stage
        # Keep scene sampling identical for stages 1 and 2 with the same seed.
        physics_rng = np.random.default_rng(rng.integers(2**32))
        self.sim.reset(physics_rng, randomize=stage >= 2)

    def _sample_scene(self, goal):
        stage = self.episode_stage
        return super()._sample_scene(goal, TAIL_BOXES[stage], GOAL_BOX,
                                     straight_yaw=START_YAW[stage])

    def _info(self):
        return dict(super()._info(), stage=self.episode_stage)
