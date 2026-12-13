from math import pi

from .snake_env import GOAL_BOX, TAIL_BOX, SnakeEnv

STAGES = {1: 'Up the right corridor', 2: 'Bottom-right turn',
          3: 'Across the bottom', 4: 'Two turns', 5: 'Full course'}

START_YAW = {1: pi / 2, 2: 0., 3: 0., 4: -pi / 2, 5: pi}

# Tail sampling boxes (lower left, upper right) in metres. All goals are below S1.
TAIL_BOXES = {
    1: ((1.55, 0.05), (1.75, 0.25)),
    2: ((0.90, 0.05), (1.10, 0.25)),
    3: TAIL_BOX,
    4: ((0.05, 1.10), (0.15, 1.40)),
    5: ((1.55, 1.25), (1.75, 1.50)),
}


class CurriculumEnv(SnakeEnv):
    def __init__(self, stage=1, review=False, **kwargs):
        super().__init__(**kwargs)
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
        return super()._sample_scene(goal, TAIL_BOXES[stage], GOAL_BOX, straight_yaw=START_YAW[stage])

    def _info(self):
        return dict(super()._info(), stage=self.episode_stage)
