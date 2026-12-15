"""The robot must see and do exactly what the policy was trained with.

Run from the repository root in the training environment:
    python -m unittest inference.test_policy
"""
import ctypes
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from inference import policy as robot

sys.path.append(str(Path(__file__).resolve().parents[1] / 'training'))
from envs import SnakeEnv                                       # noqa: E402
from envs import config                                         # noqa: E402
from envs.policy_io import action_to_params, observation_parts  # noqa: E402


class BoardCPG:
    """arduino/cpg/cpg.h, compiled for this computer."""

    def __init__(self):
        header = Path(__file__).parent / 'arduino/cpg/cpg.h'
        source = f'''#include "{header}"
            static CPG cpg;
            extern "C" void reset() {{ cpg.reset(); }}
            extern "C" void set(float f, float a, float p, float b) {{ cpg.set(f, a, p, b); }}
            extern "C" void step(int n) {{ while (n--) cpg.step(0.002f); }}
            extern "C" void read(float* out) {{
              for (int i = 0; i < 8; i++) {{ out[i] = cpg.phi[i]; out[10 + i] = cpg.angle(i); }}
              out[8] = cpg.r; out[9] = cpg.r_dot; }}'''
        library = Path(tempfile.mkdtemp()) / 'cpg.so'
        subprocess.run(['c++', '-shared', '-fPIC', '-O1', '-x', 'c++', '-', '-o', library],
                       input=source.encode(), check=True)
        self.code = ctypes.CDLL(str(library))
        self.code.set.argtypes = [ctypes.c_float] * 4
        self.code.reset()

    def walk(self, freq, amp, phase, bias):
        self.code.set(freq, amp, phase, bias)
        self.code.step(round(config.ACTION_SECONDS / 0.002))

    def read(self):
        """State as the board reports it, and the servo angles."""
        out = (ctypes.c_float * 18)()
        self.code.read(out)
        out = np.array(out)
        return robot.CPGState(out[:8], np.full(8, out[8]), np.full(8, out[9])), np.clip(out[10:], -55, 55)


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
            policy, board = robot.Policy('any.zip'), BoardCPG()
            for step in range(40):
                yaw = env.sim.get_head_yaw()
                snake = mock.Mock(points=env.sim.get_positions(), head=np.array([np.cos(yaw), np.sin(yaw)]))
                state, angles = board.read()
                seen = policy.observe(snake, state, env.arena.goal)
                parts = observation_parts(env.points, env.head, env.cpg, env.action, env.arena)
                self.assertEqual(len(seen), sum(np.size(part) for part in parts.values()), 'observation size')
                start = 0
                for name, part in parts.items():
                    np.testing.assert_allclose(seen[start:start + np.size(part)], np.ravel(part), atol=2e-3,
                                               err_msg=f'observation part "{name}" at step {step}')
                    start += np.size(part)
                np.testing.assert_allclose(angles, env.cpg.get_angles(), atol=0.1,  # degrees
                                           err_msg=f'servo angles at step {step}')
                policy.model.return_value = rng.uniform(-1, 1, len(env.action))
                params = policy.decide(seen)
                self.assertEqual(params, action_to_params(policy.model.return_value))
                if env.step(policy.model.return_value)[2]:
                    break
                board.walk(**params)
            self.assertGreater(step, 20)


if __name__ == '__main__':
    unittest.main()
