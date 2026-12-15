import unittest

import numpy as np
from stable_baselines3.common.env_checker import check_env

from envs import SnakeEnv
from envs.config import ARENA_SIZE, BOTTOM_LEFT, GOAL_BOX, GOAL_RADIUS, LINES, STAGES
from envs.policy_io import AMPLITUDE, AMPLITUDE_RATE, scale_position
from envs.reward import step_reward
from gait import CPG, Sinusoidal
from sim import Simulation


class SnakeTests(unittest.TestCase):
    def test_input_order(self):
        with SnakeEnv(action_dt=0.02, obstacle_lines=()) as env:
            def scale(xy):
                return scale_position(xy, env.arena.low, env.arena.high)
            obs, _ = env.reset(seed=1)
            self.assertEqual(obs.dtype, np.float32)
            self.assertEqual(obs.shape, (208,))
            history = [env.sim.get_positions()] * 11
            action = np.array([0.1, -0.2, 0.3, -0.4])
            for _ in range(12):
                obs, _, done, _, _ = env.step(action)
                self.assertFalse(done)
                history = history[1:] + [env.sim.get_positions()]
                np.testing.assert_allclose(obs[:176].reshape(11, 8, 2), scale(history), rtol=1e-5)
                yaw = env.sim.get_head_yaw()
                np.testing.assert_allclose(obs[176:178], [np.cos(yaw), np.sin(yaw)], rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(obs[178:202].reshape(8, 3).T, [
                    (np.mod(env.cpg.phi + np.pi, 2 * np.pi) - np.pi) / np.pi,
                    env.cpg.r / AMPLITUDE, env.cpg.r_dot / AMPLITUDE_RATE], rtol=1e-5, atol=1e-7)
                np.testing.assert_allclose(obs[202:206], action, rtol=1e-6)
                np.testing.assert_allclose(obs[206:208], scale(env.arena.goal), rtol=1e-5)
            obs, _ = env.reset()
            np.testing.assert_allclose(obs[:176], np.tile(scale(env.sim.get_positions()).ravel(), 11), rtol=1e-5)
            np.testing.assert_array_equal(obs[202:206], 0)

    def test_head_yaw(self):
        sim = Simulation('snake_8')
        angles = np.zeros(8)
        angles[0] = 0.4  # j01 turns only the head module
        sim.set_pose((0.5, 0.5), 0.3, angles)
        self.assertAlmostEqual(sim.get_head_yaw(), 0.7)

    def test_map(self):
        with SnakeEnv() as env:
            arena = env.arena
            np.testing.assert_allclose(arena.low, [0, 0])
            np.testing.assert_allclose(arena.high, ARENA_SIZE)
            for seed in range(20):
                env.reset(seed=seed)
                self.assertEqual(arena.radius, GOAL_RADIUS)
                tail = env.sim.get_positions()[-1]
                self.assertTrue(np.all((BOTTOM_LEFT[0] <= tail) & (tail <= BOTTOM_LEFT[1])))
                self.assertTrue(np.all(arena.goal >= GOAL_BOX[0]))
                self.assertTrue(np.all(arena.goal <= GOAL_BOX[1]))
                self.assertTrue(arena.valid_goal(arena.goal))
                self.assertIsNone(arena.failure(env.sim.get_positions()))
                self.assertGreater(env.distance, arena.radius)
            with self.assertRaises(ValueError):
                env.reset(options={'goal': (0., 0.)})

    def test_default_lines(self):
        with SnakeEnv() as env:
            obs, _ = env.reset(seed=42)
            self.assertEqual(obs.shape, (224,))
            expected = scale_position(np.reshape(LINES, (-1, 2)), env.arena.low, env.arena.high)
            np.testing.assert_allclose(obs[208:], expected.ravel(), rtol=1e-5, atol=1e-7)
            self.assertTrue(env.arena.touches_line(np.array([[2.11, 1.215]]), 0.))
            self.assertFalse(env.arena.connected((0.1, 0.75), (0.9, 0.75)))
            self.assertTrue(env.arena.connected((0.5, 0.75), (0.9, 0.75)))

    def test_connectivity(self):
        for height, connected in [(1.5, False), (1.45, False), (1., True)]:
            lines = [((0.85, 0.), (0.85, height))]
            with SnakeEnv(obstacle_lines=lines) as env:
                self.assertEqual(env.arena.connected((0.3, 0.5), (1.3, 0.5)), connected)
                if not connected:
                    continue
                obs, _ = env.reset(seed=42, options={'goal': (1.3, 0.5)})
                self.assertEqual(obs.shape, (212,))
                expected = scale_position(np.reshape(lines, (-1, 2)), env.arena.low, env.arena.high)
                np.testing.assert_allclose(obs[208:], expected.ravel(), rtol=1e-5, atol=1e-7)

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

    def test_smooth_steering(self):
        cpg = CPG(Simulation())
        cpg.set_params(amp=0., bias=-15.)
        cpg.run(2.)
        np.testing.assert_allclose(cpg.get_angles(), -15., atol=0.1)
        cpg.set_params(bias=15.)
        angles = [cpg.get_angles()]
        for _ in range(50):
            cpg.step()
            angles.append(cpg.get_angles())
        steps = np.diff(angles, axis=0)
        self.assertTrue(np.all((steps >= 0) & (steps < 1.5)))
        np.testing.assert_allclose(angles[-1], 15., atol=1.5)

    def test_randomization(self):
        with SnakeEnv(randomize=True) as env:
            check_env(env)
            def rollout(seed):
                env.reset(seed=seed)
                return env.step(np.zeros(4))[0][160:176]
            np.testing.assert_allclose(rollout(42), rollout(42))
            self.assertFalse(np.allclose(rollout(42), rollout(43)))

    def test_line_and_goal(self):
        for lines, reason in [([], 'success'), ([((0.62, 0.), (0.62, 1.5))], 'collision')]:
            with SnakeEnv(obstacle_lines=lines, action_dt=2.) as env:
                obs, _ = env.reset(seed=1, options={"goal": (0.5, 0.5)})
                env.sim.set_pose((0.2, 0.75), 0., np.zeros(8))
                env.arena.goal = np.array([0.35 if lines else 0.65, 0.75])
                self.assertFalse(env._check_end())
                env.remaining = env.arena.route_distance(env.sim.get_positions()[0])
                self.assertEqual(obs.shape, (208 + 4 * len(lines),))
                initial = env.cpg.phi.mean()
                _, _, done, timeout, info = env.step(np.zeros(4))
                self.assertTrue(done and not timeout)
                self.assertEqual(info['reason'], reason)
                self.assertLess(info['time'], 2.)
                self.assertAlmostEqual(env.cpg.phi.mean() - initial, 2 * np.pi * 1.75*info['time'], places=5)

    def test_route_distance(self):
        with SnakeEnv() as env:
            arena = env.arena
            arena.goal = np.mean(GOAL_BOX, axis=0)
            # Moving down the left corridor leads to the passage below S4.
            high, low = np.array([0.1, 0.9]), np.array([0.1, 0.7])
            self.assertTrue(arena.connected(high, arena.goal))
            self.assertLess(np.linalg.norm(high - arena.goal), np.linalg.norm(low - arena.goal))
            a, b = arena.route_distance(high), arena.route_distance(low)
            self.assertGreater(a, b)

    def test_distance_reward(self):
        self.assertEqual(step_reward(0.05, 0.5, None, 0.), -0.25)
        self.assertAlmostEqual(step_reward(2.05, 0.5, None, 0.), 0.15 * (np.exp(-1) - 1) - 0.25)
        values = [step_reward(d, 0.5, None, 0.) for d in (0.1, 0.5, 1., 2.)]
        self.assertTrue(np.all(np.diff(values) < 0))
        self.assertGreater(values[-1], -0.15 - 0.25)
        self.assertAlmostEqual(step_reward(1., 0.25, None, 0.), values[2] / 2)
        self.assertAlmostEqual(step_reward(1., 0.5, None, 0.1), values[2] + 1)
        self.assertAlmostEqual(step_reward(1., 0.5, None, -0.1), values[2] - 1)
        for reason in ('collision', 'out_of_bounds'):
            self.assertAlmostEqual(step_reward(1., 0.5, reason, 0.), values[2] - 50)
        self.assertEqual(step_reward(0.04, 0.5, 'success', 0.), 100 - 0.25)

    def test_timeout_reward(self):
        with SnakeEnv() as env:
            start = env.reset(seed=123)[1]['route_distance']
            env.sim.d.time = 59.98
            _, reward, done, timeout, info = env.step(np.zeros(4))
            self.assertTrue(timeout and not done)
            self.assertEqual(info['reason'], 'timeout')
            ordinary = step_reward(info["route_distance"], 0.02, None, start - info['route_distance'])
            self.assertAlmostEqual(reward, ordinary)

    def test_tail_contact(self):
        with SnakeEnv(obstacle_lines=[((0.2, 0.), (0.2, 1.5))]) as env:
            env.sim.set_pose((0.2, 0.75), 0., np.zeros(8))
            self.assertEqual(env.arena.failure(env.sim.get_positions()), 'collision')


class CurriculumTests(unittest.TestCase):
    def test_scenes(self):
        from envs.curriculum import CurriculumEnv
        with CurriculumEnv(randomize=True) as env:
            for stage in range(1, 7):
                env.set_stage(stage)
                direction = [(0, 1), (0, 1), (1, 0), (1, 0), (0, -1), (-1, 0)][stage - 1]
                for seed in [123, *range(20)]:
                    obs, info = env.reset(seed=seed)
                    self.assertEqual(info['stage'], stage)
                    self.assertEqual(env.sim.random is not None, stage >= 2)
                    self.assertEqual(obs.shape, (224,))
                    self.assertEqual(env.action_space.shape, (4,))
                    xy = env.sim.get_positions()
                    segments = xy[:-1] - xy[1:]
                    np.testing.assert_allclose(segments @ direction, np.linalg.norm(segments, axis=1))
                    np.testing.assert_allclose(env.sim.get_joint_angles(), 0, atol=1e-8)
                    self.assertIsNone(env.arena.failure(xy, margin=0.04))
                    self.assertTrue(env.arena.connected(xy[0], env.arena.goal))
                    expected = scale_position(np.reshape(LINES, (-1, 2)), env.arena.low, env.arena.high)
                    np.testing.assert_allclose(obs[208:], expected.ravel(), rtol=1e-5, atol=1e-7)
                    self.assertTrue(env.arena.valid_goal(env.arena.goal))
                    for point, (low, high) in zip((xy[-1], env.arena.goal), (STAGES[stage].tail_box, GOAL_BOX)):
                        self.assertTrue(np.all((low <= point) & (point <= high)))

    def test_straight_randomization(self):
        from envs.curriculum import CurriculumEnv
        with CurriculumEnv() as env:
            obs, _ = env.reset(seed=123)
            xy = env.sim.get_positions()
            self.assertIsNone(env.sim.random)
            m = env.sim.m
            params = (m.geom_friction, m.actuator_gainprm, m.actuator_biasprm, m.actuator_forcerange,
                      m.dof_frictionloss)
            nominal = [p.copy() for p in params]
            baseline = env.step(np.zeros(4))[0]
            env.set_stage(2)
            noisy = env.reset(seed=123)[0]
            np.testing.assert_array_equal(xy, env.sim.get_positions())
            self.assertFalse(np.array_equal(obs[:178], noisy[:178]))
            np.testing.assert_array_equal(obs[178:], noisy[178:])
            self.assertIsNotNone(env.sim.random)
            self.assertFalse(np.array_equal(m.geom_friction, nominal[0]))
            self.assertFalse(np.array_equal(m.dof_frictionloss, nominal[4]))
            tail = env.sim.d.xfrc_applied[env.sim.tail]
            self.assertTrue(0 < np.linalg.norm(tail[:2]) <= 0.1)
            np.testing.assert_array_equal(tail[2:], 0)
            self.assertFalse(np.array_equal(baseline, env.step(np.zeros(4))[0]))
            env.set_stage(1)
            env.reset(seed=123)
            self.assertIsNone(env.sim.random)
            np.testing.assert_array_equal(env.sim.d.xfrc_applied, 0)
            for actual, expected in zip(params, nominal):
                np.testing.assert_array_equal(actual, expected)
            np.testing.assert_allclose(baseline, env.step(np.zeros(4))[0])

    def test_full_course(self):
        from envs.curriculum import CurriculumEnv
        with CurriculumEnv(stage=6, randomize=True) as env:
            for seed in range(30):
                _, info = env.reset(seed=seed)
                xy = env.sim.get_positions()
                top, right = LINES[0], LINES[1]
                self.assertTrue(np.all(xy[:, 1] > top[1][1]))
                self.assertGreater(xy[-1, 0], right[1][0])
                self.assertLess(env.arena.goal[1], top[0][1])
                self.assertGreater(env.arena.goal[0], right[1][0])
                self.assertGreater(info['route_distance'], 5.0)
                start = info['route_distance']
                _, reward, _, _, info = env.step(np.zeros(4))
                self.assertAlmostEqual(reward, step_reward(
                    info['route_distance'], info['time'], info['reason'], start - info['route_distance']))

    def test_promotion(self):
        from rl.callbacks import EpochReport
        from envs.curriculum import CurriculumEnv
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv
        from types import SimpleNamespace
        from contextlib import redirect_stdout
        from io import StringIO
        with CurriculumEnv(review=True) as train, CurriculumEnv() as evaluation, redirect_stdout(StringIO()):
            callback = EpochReport(Monitor(evaluation))
            vector = DummyVecEnv([lambda: Monitor(train)])
            callback.model = SimpleNamespace(get_env=lambda: vector)
            train.reset(seed=0)
            for rate in (0.8, 0.7, 0.9):
                callback._advance(rate)
            self.assertEqual(callback.stage, 1)
            callback._advance(0.8)
            self.assertEqual(train.episode_stage, 1)
            self.assertEqual(train.stage, 2)
            self.assertEqual(evaluation.reset()[1]['stage'], 2)
            for _ in range(10):
                callback._advance(1.)
            self.assertEqual(callback.stage, 6)
            self.assertEqual(evaluation.reset()[1]['stage'], 6)
            self.assertEqual({train.reset(seed=i)[1]['stage'] for i in range(200)}, set(range(1, 7)))
