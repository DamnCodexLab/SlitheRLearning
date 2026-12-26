import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import numpy as np
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from envs import SnakeEnv
from envs.arena import Arena
from envs.config import ACTION_RANGES, LINES, STAGES, START_MARGIN, WAYPOINTS
from envs.policy_io import action_to_params, get_observation, observation_parts
from envs.reward import step_reward
from gait import CPG
from rl.callbacks import EpochReport
from sim import Simulation


class RobotTests(unittest.TestCase):
    def test_joint_order(self):
        sim = Simulation()
        self.assertTrue(np.all(np.diff(sim.get_positions()[:, 0]) < 0))
        sim.set_joints([15, 0, 0, 0, 0, 0, 0, 0])
        sim.step(0.02)
        self.assertAlmostEqual(sim.d.actuator('j01_V').ctrl[0], np.deg2rad(15))

    def test_head_yaw(self):
        sim = Simulation()
        # j01 turns only the head module.
        sim.set_pose((0.5, 0.5), 0.3, [0.4, 0, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(sim.get_head_yaw(), 0.7)

    def test_phase_lag(self):
        cpg = CPG(Simulation(), phase=45.)
        cpg.run(0.1)
        self.assertAlmostEqual(cpg.robot.time, 0.1)
        np.testing.assert_allclose(np.diff(cpg.phi), -np.pi / 4)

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


class TaskTests(unittest.TestCase):
    def test_arena(self):
        arena = Arena([((0.85, 0.), (0.85, 1.))])
        arena.goal = np.array([1.3, 0.5])
        self.assertTrue(arena.connected((0.3, 0.5), arena.goal))
        self.assertGreater(arena.route_distance(np.array([0.3, 0.5])), 1.4)  # over the line, not through it
        self.assertEqual(arena.failure(np.array([[0.5, 0.5], [0.84, 0.5]])), 'collision')
        self.assertEqual(arena.failure(np.array([[0.5, 0.5], [0.5, 0.01]])), 'out_of_bounds')
        self.assertIsNone(arena.failure(np.array([[0.5, 0.5]])))
        self.assertFalse(arena.valid_goal(np.array([0.88, 0.5])))
        self.assertFalse(Arena([((0.85, 0.), (0.85, 1.5))]).connected((0.3, 0.5), arena.goal))

    def test_route(self):
        # Moving down the left corridor brings the goal closer by road, though not in a straight line.
        arena = Arena()
        arena.goal = np.array(WAYPOINTS[-1])
        high, low = np.array([0.1, 0.9]), np.array([0.1, 0.7])
        self.assertLess(np.linalg.norm(high - arena.goal), np.linalg.norm(low - arena.goal))
        self.assertGreater(arena.route_distance(high), arena.route_distance(low))

    def test_reward(self):
        self.assertEqual(step_reward(0., 0.5, None), -0.25)
        self.assertAlmostEqual(step_reward(0.1, 0.5, None), 0.75)
        self.assertAlmostEqual(step_reward(-0.1, 0.5, None), -1.25)
        self.assertAlmostEqual(step_reward(0.1, 0.25, None), 0.875)
        self.assertAlmostEqual(step_reward(0.1, 0.5, 'timeout'), 0.75)
        for reason in ('collision', 'out_of_bounds'):
            self.assertAlmostEqual(step_reward(0.1, 0.5, reason), 0.75 - 50)
        self.assertAlmostEqual(step_reward(0.1, 0.5, 'success'), 0.75 + 100)
        # Standing still for a whole episode costs less than a crash.
        self.assertGreater(120 * step_reward(0., 0.5, None), -50)

    def test_actions(self):
        for action, side in ((-1., 0), (1., 1)):
            params = action_to_params(np.full(len(ACTION_RANGES), action))
            self.assertEqual(params, {name: limits[side] for name, limits in ACTION_RANGES.items()})

    def test_observation(self):
        with SnakeEnv(randomize=False) as env:
            obs, _ = env.reset(seed=1)
            parts = observation_parts(env.points, env.head, env.cpg, env.action, env.arena)
            self.assertEqual(obs.shape, (224,))
            self.assertEqual({name: np.shape(part) for name, part in parts.items()}, dict(
                points=(11, 8, 2), head=(2,), cpg=(8, 3), action=(4,), goal=(2,), lines=(4, 2, 2)))
            action = np.array([0.1, -0.2, 0.3, -0.4])
            obs, *_ = env.step(action)
            # Without randomization the true pose is reported. The newest frame comes last.
            np.testing.assert_allclose(env.points[-1], env.sim.get_positions())
            np.testing.assert_allclose(env.points[-2], env.points[0])
            np.testing.assert_allclose(env.head, [np.cos(env.sim.get_head_yaw()), np.sin(env.sim.get_head_yaw())])
            np.testing.assert_array_equal(env.action, action)
            np.testing.assert_array_equal(obs, get_observation(env.points, env.head, env.cpg, env.action, env.arena))


class EnvTests(unittest.TestCase):
    def test_gym_interface(self):
        with SnakeEnv(stage=4) as env:
            check_env(env)

    def test_starts(self):
        with SnakeEnv() as env:
            for number, stage in STAGES.items():
                env.set_stage(number)
                forward = np.array([np.cos(stage.yaw), np.sin(stage.yaw)])
                for seed in range(20):
                    _, info = env.reset(seed=seed)
                    self.assertEqual(info['stage'], number)
                    xy = env.sim.get_positions()
                    segments = xy[:-1] - xy[1:]
                    np.testing.assert_allclose(segments @ forward, np.linalg.norm(segments, axis=1))
                    self.assertIsNone(env.arena.failure(xy, START_MARGIN))
                    self.assertTrue(env.arena.connected(xy[0], env.arena.goal))
                    low, high = stage.tail_box
                    self.assertTrue(np.all((low <= xy[-1]) & (xy[-1] <= high)))
                    np.testing.assert_equal(env.arena.goal, WAYPOINTS[stage.waypoint])
            # The full course starts above the top line and has to go all the way around.
            self.assertTrue(np.all(xy[:, 1] > LINES[0][1][1]))
            self.assertGreater(info['route_distance'], 5.)

    def test_endings(self):
        for goal, tape, reason in (((0.65, 0.75), 1.5, 'success'), ((1.5, 0.75), 0.62, 'collision')):
            with SnakeEnv() as env:
                env.reset(seed=1)
                env.sim.set_pose((0.2, 0.75), 0., np.zeros(8))
                env.arena = Arena([((tape, 0.), (tape, 1.4))])
                env.arena.goal = np.array(goal)
                for _ in range(8):
                    _, _, done, timeout, info = env.step([0.2, 0., -1 / 3, 0.])
                    if done:
                        break
                self.assertTrue(done and not timeout)
                self.assertEqual(info['reason'], reason)

    def test_timeout(self):
        with SnakeEnv() as env:
            start = env.reset(seed=123)[1]['route_distance']
            env.sim.d.time = 59.98
            _, reward, done, timeout, info = env.step(np.zeros(4))
            self.assertTrue(timeout and not done)
            self.assertEqual(info['reason'], 'timeout')
            self.assertAlmostEqual(reward, step_reward(start - info['route_distance'], 0.02, 'timeout'))

    def test_randomization(self):
        with SnakeEnv() as env:
            m = env.sim.m
            def rollout(stage, seed=123):
                env.set_stage(stage)
                env.reset(seed=seed)
                start = env.sim.get_positions()
                physics = np.concatenate([np.ravel(p) for p in (
                    m.geom_friction, m.actuator_gainprm, m.actuator_biasprm, m.actuator_forcerange,
                    m.dof_frictionloss, env.sim.d.xfrc_applied)])
                return start, physics, env.step(np.zeros(4))[0]
            nominal, randomized = rollout(1), rollout(2)
            np.testing.assert_array_equal(nominal[0], randomized[0])
            self.assertFalse(np.array_equal(nominal[1], randomized[1]))
            self.assertFalse(np.array_equal(nominal[2], randomized[2]))
            for before, after in zip(nominal, rollout(1)):
                np.testing.assert_array_equal(before, after)
            for before, after in zip(randomized, rollout(2)):
                np.testing.assert_array_equal(before, after)
            self.assertFalse(np.array_equal(randomized[1], rollout(2, seed=124)[1]))


class CurriculumTests(unittest.TestCase):
    def test_promotion(self):
        with SnakeEnv(review=True) as train, SnakeEnv() as evaluation, redirect_stdout(StringIO()):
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
            self.assertEqual(callback.stage, len(STAGES))
            self.assertEqual(evaluation.reset()[1]['stage'], len(STAGES))
            self.assertEqual({train.reset(seed=i)[1]['stage'] for i in range(200)}, set(STAGES))


if __name__ == '__main__':
    unittest.main()
