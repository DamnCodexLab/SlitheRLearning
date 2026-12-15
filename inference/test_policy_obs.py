"""The robot must see and do exactly what the policy was trained with.

Run from the repository root in the training environment:
    python -m unittest inference.test_policy_obs
"""
import sys
import unittest
from pathlib import Path

import numpy as np

from inference.webcam import policy_obs as robot

sys.path.append(str(Path(__file__).resolve().parents[1] / 'training'))
from envs import SnakeEnv                                            # noqa: E402
from envs.config import ACTION_SECONDS, ARENA_SIZE, LINES            # noqa: E402
from envs.policy_io import action_to_params, observation_parts       # noqa: E402


class PolicyMatchesTraining(unittest.TestCase):
    def test_map(self):
        np.testing.assert_array_equal(robot.SIM_HIGH, ARENA_SIZE)
        np.testing.assert_array_equal(robot.DEFAULT_LINES, LINES)
        self.assertEqual(robot.ACTION_DT, ACTION_SECONDS)

    def test_rollout(self):
        rng = np.random.default_rng(0)
        with SnakeEnv() as env:
            env.arena.failure = lambda *_: None  # keep going through walls
            env.reset(seed=0)
            builder = robot.ObsBuilder(env.arena.goal)
            for step in range(40):
                builder.add_frame(0., env.sim.get_positions() * 100, np.degrees(env.sim.get_head_yaw()))
                seen = builder.observation()
                parts = observation_parts(env.points, env.head, env.cpg, env.action, env.arena)
                self.assertEqual(len(seen), sum(np.size(part) for part in parts.values()), 'observation size')
                start = 0
                for name, part in parts.items():
                    np.testing.assert_allclose(seen[start:start + np.size(part)], np.ravel(part), atol=1e-6,
                                               err_msg=f'observation part "{name}" at step {step}')
                    start += np.size(part)
                np.testing.assert_allclose(builder.cpg.angles(), env.cpg.get_angles(), atol=1e-6,
                                           err_msg=f'servo angles at step {step}')
                action = rng.uniform(-1, 1, len(env.action))
                self.assertEqual(robot.action_to_params(action), action_to_params(action))
                if env.step(action)[2]:
                    break
                builder.apply(action)
            self.assertGreater(step, 20)


if __name__ == '__main__':
    unittest.main()
