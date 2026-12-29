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
from envs import SnakeEnv, config, policy_io, snake_env  # noqa: E402
from envs.policy_io import action_to_params              # noqa: E402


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
              out[8] = cpg.r; out[9] = cpg.offset; }}'''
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
        return robot.CPGState(out[:8], out[8], out[9]), np.clip(out[10:], -55, 55)


def full_course(obs_dim=robot.OBS_DIM):
    """An environment that keeps going through walls, long enough for 40 actions."""
    env = SnakeEnv(stage=len(config.STAGES), obs_dim=obs_dim)
    env.arena.failure = env._arena(config.REAL_MAP).failure = lambda *_: None
    return env


class PolicyMatchesTraining(unittest.TestCase):
    def test_task(self):
        lines, _ = config.MAPS[config.REAL_MAP]
        self.assertEqual(list(robot.NODES), list(config.NODES))
        for mine, theirs in (
                (robot.ARENA_SIZE, config.ARENA_SIZE), (robot.LINES, lines), (robot.WAYS, config.WAYS),
                *zip(robot.NODES.values(), config.NODES.values()),
                (robot.LINE_WIDTH, config.LINE_WIDTH), (robot.WAYPOINT_RADIUS, config.WAYPOINT_RADIUS),
                (robot.GOAL_RADIUS, config.GOAL_RADIUS), (robot.ACTION_SECONDS, config.ACTION_SECONDS),
                (robot.ACTION_RANGES, config.ACTION_RANGES),
                *((getattr(robot, name), getattr(policy_io, name))
                  for name in ('SAMPLES', 'SAMPLE_SECONDS', 'MOTION_SECONDS', 'ACTIONS',
                               'WINDOW', 'SMOOTH', 'GAIN', 'LINE_SCALE', 'RAY_ANGLES', 'RAY_RANGE',
                               'OBS_DIM', 'RAY_OBS_DIM'))):
            np.testing.assert_equal(mine, np.array(theirs) if isinstance(mine, np.ndarray) else theirs)

    def test_route(self):
        """From where training lays the snake to its goal, the robot finds a way no longer than
        training's walk. A waypoint's radius is allowed: past a node the head has reached, two
        ways of the same length differ by where the head lies."""
        with SnakeEnv(stage=len(config.STAGES)) as env, mock.patch.object(snake_env, 'REAL_RATE', 1.):
            for seed in range(100):
                env.reset(seed=seed)
                xy = env.sim.get_positions()
                ahead = (xy[0] - xy[-1]) / np.linalg.norm(xy[0] - xy[-1])
                route = robot.route_from(xy[0], ahead, env.route[-1])
                np.testing.assert_allclose(route[-1], env.route[-1])
                if len(route) > 1 and np.linalg.norm(xy[0] - route[0]) <= robot.WAYPOINT_RADIUS:
                    route = route[1:]  # reached already, as training and run.py take it
                metres = [np.linalg.norm(np.diff([xy[0], *way], axis=0), axis=1).sum() for way in (route, env.route)]
                self.assertLess(metres[0], metres[1] + robot.WAYPOINT_RADIUS, f'seed {seed}: {route.tolist()} against {env.route}')

    def test_observation(self):
        """The same pictures and CPG states give the same observation, with uneven, late and missed pictures."""
        for size in (robot.OBS_DIM, robot.RAY_OBS_DIM):
            with self.subTest(inputs=size):
                self.compare_observation(size)

    def compare_observation(self, size):
        rng = np.random.default_rng(0)
        with mock.patch.object(robot, 'SacActor') as actor:
            actor.return_value.obs_dim = size
            policy = robot.Policy('any.zip')
        # The real course as it lies on the floor is the one map policy.py knows.
        with full_course(obs_dim=size) as env, mock.patch.object(snake_env, 'REAL_RATE', 1.):
            np.testing.assert_allclose(env.sim.joint_limits, [[-robot.JOINT_LIMIT, robot.JOINT_LIMIT]] * 8, atol=1e-4)
            look = env.tracker.observe

            def observe():  # every picture training gets goes to the robot's code as well
                seen = look()
                if seen is not None:
                    policy.see(seen[0], robot.CPGState(env.cpg.phi, env.cpg.r[0], env.cpg.offset),
                               env.sim.time, env.sim.time)
                return seen
            env.tracker.observe = observe
            expected, _ = env.reset(seed=0)
            env.limit = np.inf  # A short route can time out before the 40 actions under test.
            for step in range(40):
                seen = policy.observe(env.sim.time, env.route)
                np.testing.assert_allclose(seen, expected, atol=1e-5, err_msg=f'observation at step {step}')
                policy.model.return_value = rng.uniform(-1, 1, 4)
                self.assertEqual(policy.decide(seen), action_to_params(policy.model.return_value))
                expected, _, ended, timed_out, _ = env.step(policy.model.return_value)
                self.assertFalse(ended or timed_out)

    def test_board(self):
        """The board commands the servo angles of training and reports enough to tell them."""
        rng = np.random.default_rng(0)
        with full_course() as env:
            env.reset(seed=0)
            env.limit = np.inf  # The board and simulation must advance by the same full action.
            board = BoardCPG()
            for step in range(40):
                state, servos = board.read()
                np.testing.assert_allclose(servos, env.cpg.get_angles(), atol=0.1,  # degrees
                                           err_msg=f'servo angles at step {step}')
                np.testing.assert_allclose(robot.angles(state), servos, atol=1e-4,
                                           err_msg=f'reported state at step {step}')
                self.assertLess(abs(np.angle(np.exp(1j * (state.phi[0] - env.cpg.phi[0])))), 2e-3,
                                f'phase at step {step}')
                action = rng.uniform(-1, 1, 4)
                self.assertFalse(any(env.step(action)[2:4]))
                board.walk(**action_to_params(action))


if __name__ == '__main__':
    unittest.main()
