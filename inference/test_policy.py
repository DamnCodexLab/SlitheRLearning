"""The robot must see and do exactly what the policy was trained with.

Run from the repository root in the training environment:
    python -m unittest inference.test_policy
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from inference import policy as robot

sys.path.append(str(Path(__file__).resolve().parents[1] / 'training'))
from envs import SnakeEnv                                       # noqa: E402
from envs import config                                         # noqa: E402
from envs.policy_io import action_to_params, observation_parts  # noqa: E402


class PolicyMatchesTraining(unittest.TestCase):
    def test_task(self):
        for name in ('ARENA_SIZE', 'LINES', 'GOAL_RADIUS', 'ACTION_SECONDS', 'ACTION_RANGES'):
            np.testing.assert_equal(getattr(robot, name), np.array(getattr(config, name))
                                    if isinstance(getattr(robot, name), np.ndarray) else getattr(config, name), name)

    def test_rollout(self):
        rng = np.random.default_rng(0)
        with SnakeEnv() as env, mock.patch.object(robot, 'SacActor'), mock.patch.object(robot, 'check_map'):
            env.arena.failure = lambda *_: None  # keep going through walls
            env.reset(seed=0)
            policy, cpg = robot.Policy('any.zip'), robot.CPG()
            for step in range(40):
                yaw = env.sim.get_head_yaw()
                snake = mock.Mock(points=env.sim.get_positions(), head=np.array([np.cos(yaw), np.sin(yaw)]))
                seen = policy.observe(snake, cpg, env.arena.goal)
                parts = observation_parts(env.points, env.head, env.cpg, env.action, env.arena)
                self.assertEqual(len(seen), sum(np.size(part) for part in parts.values()), 'observation size')
                start = 0
                for name, part in parts.items():
                    np.testing.assert_allclose(seen[start:start + np.size(part)], np.ravel(part), atol=1e-6,
                                               err_msg=f'observation part "{name}" at step {step}')
                    start += np.size(part)
                np.testing.assert_allclose(cpg.angles(), env.cpg.get_angles(), atol=1e-6,
                                           err_msg=f'servo angles at step {step}')
                policy.model.return_value = rng.uniform(-1, 1, len(env.action))
                params = policy.decide(seen)
                self.assertEqual(params, action_to_params(policy.model.return_value))
                if env.step(policy.model.return_value)[2]:
                    break
                cpg.set_params(**params)
                cpg.advance(config.ACTION_SECONDS)
            self.assertGreater(step, 20)


if __name__ == '__main__':
    unittest.main()
