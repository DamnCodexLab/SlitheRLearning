"""Stage 0: does one fixed gait still crawl on the nominal robot?"""
import numpy as np

from envs import SnakeEnv
from envs.config import CHECK_DISTANCE, CHECK_TAIL_BOX


class StraightCheckEnv(SnakeEnv):
    def _sample_scene(self, goal):
        tail = self.np_random.uniform(*CHECK_TAIL_BOX)
        self.sim.set_pose(tail, np.pi / 2, np.zeros(self.sim.n_joints))
        xy = self.sim.get_positions()
        self.arena.goal = xy[0] + [0., CHECK_DISTANCE]
        if self._check_end() or not self.arena.valid_goal(self.arena.goal):
            raise ValueError('Invalid straight check scene')
        return xy


def check_straight():
    """Report the gait without learning or motor noise."""
    # 2 Hz, 45° amplitude, 45° phase lag: the gait that moves the real robot.
    action = np.array([0.2, 1., -1 / 3, 0.])
    successes = 0
    with StraightCheckEnv() as env:
        for seed in range(5):
            env.reset(seed=seed)
            while True:
                _, _, done, timeout, info = env.step(action)
                if done or timeout:
                    break
            successes += info['is_success']
    print(f'Stage 0: fixed CPG reached the target in {successes}/5 trials', flush=True)
