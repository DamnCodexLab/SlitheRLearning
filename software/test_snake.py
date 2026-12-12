import unittest

import numpy as np
from stable_baselines3.common.env_checker import check_env

from envs import SnakeEnv
from envs.observation import get_observation
from gait import CPG, Sinusoidal
from sim import Simulation


class SnakeTests(unittest.TestCase):
    def test_input_order(self):
        obs = get_observation([(1, 2), (3, 4)], [((5, 6), (7, 8))], (9, 10))
        np.testing.assert_array_equal(obs, np.arange(1, 11))
        self.assertEqual(obs.dtype, np.float32)

    def test_joint_order_and_gaits(self):
        sim = Simulation()
        self.assertTrue(np.all(np.diff(sim.get_positions()[:, 0]) < 0))
        with self.assertRaises(IndexError):
            sim.set_joint(0, 10)
        sim.set_joint(1, 15)
        sim.step(0.02)
        self.assertAlmostEqual(sim.d.actuator('j01_V').ctrl[0], np.deg2rad(15))
        for gait in (CPG(sim), Sinusoidal(sim)):
            sim.reset()
            gait.run(0.1)
            self.assertAlmostEqual(sim.time, 0.1)
            np.testing.assert_allclose(np.diff(gait.get_phases()), -np.pi / 4)

    def test_randomization(self):
        with SnakeEnv(randomize=True) as env:
            check_env(env)
            def rollout(seed):
                env.reset(seed=seed, options={'goal': (1.6, 0)})
                return env.step(np.zeros(4))[0][:20]
            np.testing.assert_allclose(rollout(42), rollout(42))
            self.assertFalse(np.allclose(rollout(42), rollout(43)))

    def test_line_and_goal(self):
        for lines, reason in [([], 'success'), ([((0.52, -1), (0.52, 1))], 'collision')]:
            with SnakeEnv(obstacle_lines=lines, action_dt=2.) as env:
                obs, _ = env.reset(options={'goal': (0.65, 0)})
                self.assertEqual(obs.shape, (22 + 4 * len(lines),))
                initial = env.cpg.phi.mean()
                _, _, done, timeout, info = env.step(np.zeros(4))
                self.assertTrue(done and not timeout)
                self.assertEqual(info['reason'], reason)
                self.assertLess(info['time'], 2.)
                self.assertAlmostEqual(env.cpg.phi.mean() - initial, 2 * np.pi * 0.65*info['time'], places=5)

    def test_tail_contact(self):
        with SnakeEnv(obstacle_lines=[((0., -1.), (0., 1.))]) as env:
            self.assertEqual(env.arena.failure(env.sim.get_positions()), 'collision')
