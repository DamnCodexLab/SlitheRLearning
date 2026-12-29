import unittest
from importlib.util import find_spec
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest import mock

import numpy as np
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from envs import SnakeEnv
from envs.arena import Arena
from envs.config import (ACTION_RANGES, ACTION_SECONDS, COURSE_SECONDS, FORWARD_GAITS, MAPS, REAL_MAP,
                         STAGES, START_MARGIN, WALK)
from envs.policy_io import WINDOW, action_to_params, get_observation, observation_parts
from envs.reward import step_reward
from gait import CPG
import rl.callbacks
from rl.callbacks import EpochReport
from rl.sac import GaitSAC
from sim import Simulation


@unittest.skipUnless(find_spec('mujoco_warp'), 'Optional MuJoCo Warp backend')
class WarpTests(unittest.TestCase):
    def test_sac_checkpoint(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import torch
        from stable_baselines3 import SAC
        from rl.checkpoint import load_checkpoint, save_checkpoint
        from rl.warp_env import WarpEnv, WarpSAC

        batch = WarpEnv(2)
        self.addCleanup(batch.close)
        device = batch.snakes.device
        model = WarpSAC('MlpPolicy', batch, buffer_size=8, device=device, seed=42,
                        train_freq=1, learning_starts=0, gradient_steps=1, batch_size=8)
        before = next(model.actor.parameters()).detach().clone()
        model.learn(2)
        self.assertFalse(torch.equal(before, next(model.actor.parameters())))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'test.zip'
            save_checkpoint(model, path)
            restored = load_checkpoint(path, batch, device, WarpSAC)
            self.assertEqual(restored.replay_buffer.pos, 1)
            for key in model.replay_buffer.fields:
                self.assertTrue(torch.equal(getattr(model.replay_buffer, key),
                                            getattr(restored.replay_buffer, key)))
            cpu = SAC.load(path, device='cpu')
            obs = model._last_obs.cpu().numpy()
            np.testing.assert_allclose(model.predict(obs, deterministic=True)[0],
                                       cpu.predict(obs, deterministic=True)[0], atol=1e-5)

    def test_independent_worlds(self):
        import torch
        from envs.config import ACTION_SECONDS, EPISODE_SECONDS, BODY_RADIUS
        from rl.warp_env import WarpEnv, TensorReplay

        batch = WarpEnv(3, review=False)
        self.addCleanup(batch.close)
        snakes = batch.snakes
        arena = batch.template.arena
        for stage in reversed(STAGES):
            batch.env_method('set_stage', stage)
            obs = batch.reset()
            xy = snakes.frames[:, -1, :-1]
            for i in range(batch.num_envs):
                arena.goal = snakes.goal[i].cpu().numpy()
                pos = xy[i].cpu().numpy()
                self.assertFalse(arena.failure(pos, START_MARGIN))
                self.assertTrue(arena.valid_goal(arena.goal))
                self.assertAlmostEqual(arena.route_distance(pos.mean(axis=0)), snakes.remaining[i].item(), places=5)
        points = np.random.default_rng(5).uniform(0., arena.high, (20, 3, snakes.j, 2))
        masks = snakes.failure(torch.as_tensor(points, device=snakes.device), BODY_RADIUS)
        for mask, expected in zip(masks, arena.failure_masks(points)):
            np.testing.assert_array_equal(mask.cpu(), expected)

        # Exercise first-tick success, timeout and a continuing rollout in one batch.
        snakes.goal[0] = snakes.history[0, -1, 0]
        snakes.ticks[1] = round((EPISODE_SECONDS-ACTION_SECONDS)/snakes.dt)
        actions = torch.zeros_like(snakes.action)
        new, terminal, reward, ended, timeout, success = snakes.step(actions)
        self.assertEqual(success.tolist(), [True, False, False])
        self.assertEqual(timeout.tolist(), [False, True, False])
        self.assertEqual(snakes.ticks.tolist(), [0, 0, round(ACTION_SECONDS/snakes.dt)])
        self.assertTrue(torch.isfinite(new).all())
        self.assertFalse(torch.equal(new[1], terminal[1]))
        self.assertTrue(torch.equal(new[2], terminal[2]))
        cpg = batch.template.cpg
        cpg.set_params(**action_to_params(np.zeros(actions.shape[1])))
        cpg.advance(ACTION_SECONDS)
        np.testing.assert_allclose(snakes.wave[2, :snakes.j].cpu(), cpg.phi, atol=1e-10)
        np.testing.assert_allclose(snakes.wave[2, -4:].cpu(),
                                   [cpg.r[0], cpg.r_dot[0], cpg.offset, cpg.offset_dot], atol=1e-10)
        buffer = TensorReplay(6, batch.observation_space, batch.action_space, device=snakes.device, n_envs=3)
        buffer.add_batch(obs, terminal, actions, reward, ended, timeout)
        self.assertEqual((buffer.dones[0]*(1-buffer.timeouts[0])).tolist(), [1., 0., 0.])
        self.assertTrue(torch.equal(buffer.next_observations[0], terminal))
        self.assertEqual(buffer.sample(4).observations.device, obs.device)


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
        # The nearest way to end an episode: the tape's edge to the right, then the border below.
        metres, towards = arena.nearest((0.75, 0.5))
        self.assertAlmostEqual(metres, 0.09)
        np.testing.assert_allclose(towards, (1., 0.))
        metres, towards = arena.nearest((0.4, 0.1))
        self.assertAlmostEqual(metres, 0.1)
        np.testing.assert_allclose(towards, (0., -1.))
        # The open floor has no tape to go around.
        floor = Arena(())
        floor.goal = np.array([1.3, 0.5])
        self.assertAlmostEqual(floor.route_distance(np.array([0.3, 0.5])), 1.)

    def test_route(self):
        # Moving down the left corridor brings the goal closer by road, though not in a straight line.
        arena = Arena()
        arena.goal = np.array(MAPS['course'][1][0][-1])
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
        for sign in (-1, 1):
            self.assertAlmostEqual(step_reward(0.1, 0.5, None, sign * 20.), 0.75)
            self.assertAlmostEqual(step_reward(0.1, 0.5, None, sign * 21.), 0.75 - 0.196)
            self.assertAlmostEqual(step_reward(0.1, 0.5, None, sign * 30.), 0.75 - 0.40)

    def test_actions(self):
        for action, side in ((-1., 0), (1., 1)):
            params = action_to_params(np.full(len(ACTION_RANGES), action))
            self.assertEqual(params, {name: limits[side] for name, limits in ACTION_RANGES.items()})

    def test_observation(self):
        with SnakeEnv(randomize=False) as env:
            obs, _ = env.reset(seed=1)

            def arguments():
                return env.pictures, env.sim.time, env.actions, env.centre, (env.route[0], env.route[0])
            parts = observation_parts(*arguments())
            self.assertEqual(obs.shape, (80,))
            self.assertEqual({name: np.shape(part) for name, part in parts.items()}, dict(
                samples=(10, 6), actions=(3, 4), waypoints=(2, 2), phase=(2,), displacement=(2,)))
            np.testing.assert_array_equal(obs[76:], [0., 1., 0., 0.])
            # Without randomization the true pose is reported. There is one picture so far: every
            # look back is that one, not turned and no time old. The goal lies where the open
            # floor put it, seen from the snake.
            np.testing.assert_allclose(parts['samples'][:, [0, 1, 5]], [[1., 0., 0.]] * 10, atol=1e-9)
            yaw = env.sim.get_head_yaw()
            start = env.sim.get_positions().mean(axis=0)
            ahead = env.route[0] - start
            np.testing.assert_allclose(parts['waypoints'][0], [ahead @ [np.cos(yaw), np.sin(yaw)],
                                                               ahead @ [-np.sin(yaw), np.cos(yaw)]], atol=1e-6)
            action = np.array([0.1, -0.2, 0.3, -0.4])
            obs, *_ = env.step(action)
            np.testing.assert_array_equal(env.actions[-1], action)  # the newest comes last
            np.testing.assert_array_equal(env.actions[0], 0.)
            np.testing.assert_array_equal(obs, get_observation(*arguments()))
            # The last picture can precede the decision. Its own phase and heading apply.
            phase = env.fit[-1][2]
            np.testing.assert_allclose(obs[76:78], [np.sin(phase), np.cos(phase)], atol=1e-6)
            yaw = env.pictures[-1][1]
            moved = env.centre - start
            np.testing.assert_allclose(obs[78:], [moved @ [np.cos(yaw), np.sin(yaw)],
                                                  moved @ [-np.sin(yaw), np.cos(yaw)]], atol=1e-6)
            # Two seconds on: looks back 0.3 s apart, each the newest picture there was by then,
            # and beyond the start of the episode the first picture.
            env.step(action)
            late = observation_parts(*arguments())['samples'][:, 5] * 3. - 0.3 * np.arange(10)
            self.assertTrue(np.all(late[:7] > -1e-9) and np.all(late[:7] < env.tracker.gap + 1e-9))
            np.testing.assert_allclose(late[7:] + 0.3 * np.arange(7, 10), 2.)

    def test_heading(self):
        # A held gait swings the body by several degrees; the heading stays near the way it crawls.
        with SnakeEnv(randomize=False) as env:
            env.reset(seed=1)
            start = env.pictures[-1][1]
            # Let the gait settle for a full window before fitting the next one.
            for _ in range(round(2 * WINDOW / ACTION_SECONDS)):
                env.step(np.array([0., 0., 0., 0.]))
            body = np.array([direction for _, direction, _ in env.fit]) - start
            self.assertGreater(np.ptp(body), np.deg2rad(8.))
            time, heading = np.array(env.pictures)[:, :2].T
            self.assertLess(np.ptp(heading[time > time[-1] - 1.]), np.deg2rad(4.))


class EnvTests(unittest.TestCase):
    def test_gym_interface(self):
        with SnakeEnv(stage=4) as env:
            check_env(env)

    def test_starts(self):
        with SnakeEnv() as env:
            for number, stage in STAGES.items():
                env.set_stage(number)
                for seed in range(20):
                    _, info = env.reset(seed=seed)
                    self.assertEqual(info['stage'], number)
                    xy = env.sim.get_positions()
                    segments = xy[:-1] - xy[1:]
                    forward = (xy[0] - xy[-1]) / np.linalg.norm(xy[0] - xy[-1])
                    np.testing.assert_allclose(segments @ forward, np.linalg.norm(segments, axis=1))
                    self.assertIsNone(env.arena.failure(xy, START_MARGIN))
                    self.assertTrue(env.arena.connected(xy[0], env.arena.goal))
                    self.assertEqual(len(env.arena.lines) == 0, number == 1)  # only the first has no tape
                    if stage.metres:
                        left = np.linalg.norm(np.diff([xy[0], *env.route], axis=0), axis=1).sum()
                        self.assertTrue(stage.metres[0] - 0.05 < left < stage.metres[1] + 0.05)
            # The full course on the real floor starts at the beginning of a walk through its ways.
            next(seed for seed in range(50) if env.reset(seed=seed) and env.scene == REAL_MAP)
            self.assertTrue(WALK[0] - 0.5 < env.remaining < WALK[1])
            self.assertAlmostEqual(env.limit, COURSE_SECONDS * env.remaining)

    def test_endings(self):
        for goal, tape, reason in (((0.65, 0.75), 1.5, 'success'), ((1.5, 0.75), 0.62, 'collision')):
            with SnakeEnv() as env:
                env.reset(seed=1)
                env.sim.set_pose((0.2, 0.75), 0., np.zeros(8))
                env.arena = Arena([((tape, 0.), (tape, 1.4))])
                env.route = [np.array(goal)]
                env.arena.goal = env.route[0]
                for _ in range(8):
                    _, _, done, timeout, info = env.step([0.2, 0., -1 / 3, 0.])
                    if done:
                        break
                self.assertTrue(done and not timeout)
                self.assertEqual(info['reason'], reason)

    def test_timeout(self):
        with SnakeEnv() as env:
            start = env.reset(seed=123)[1]['route_distance']
            env.sim.d.time = env.limit - 0.02
            _, reward, done, timeout, info = env.step(np.zeros(4))
            self.assertTrue(timeout and not done)
            self.assertEqual(info['reason'], 'timeout')
            self.assertAlmostEqual(reward, step_reward(start - info['route_distance'], 0.02, 'timeout'))

    def test_independent_servo_targets(self):
        sim = Simulation(randomize=True)
        sim.reset(np.random.default_rng(42))
        motor = sim.random
        motor.settings['motor_noise'] = 0.
        angles = np.zeros(sim.n_joints)
        angles[3] = 30.
        expected = motor.offset.copy()
        expected[3] += 30. * motor.gain[3]
        np.testing.assert_allclose(motor.command(angles), expected)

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
            first, again, other = rollout(2), rollout(2), rollout(2, seed=124)
            for before, after in zip(first, again):
                np.testing.assert_array_equal(before, after)
            self.assertFalse(np.array_equal(first[1], other[1]))


class CurriculumTests(unittest.TestCase):
    def test_gait_warmup(self):
        with SnakeEnv() as env:
            model = GaitSAC('MlpPolicy', env, seed=42, buffer_size=32, device='cpu')
            low, high = np.array(list(ACTION_RANGES.values())).T
            gaits = 2 * (np.array(FORWARD_GAITS) - low) / (high - low) - 1
            # Simulate four vector steps with 16 parallel workers.
            for step in range(4):
                model.num_timesteps = step * 16
                actions, stored = model._sample_action(64, n_envs=16)
                np.testing.assert_array_equal(actions, stored)
                self.assertTrue(all(env.action_space.contains(a) for a in actions))
                # Some workers try a gait known from the floor, a little off it; the rest explore.
                self.assertTrue(model.guided.any() and not model.guided.all())
                off = np.abs(actions[:, None] - gaits).max(axis=2).min(axis=1)
                self.assertTrue(np.all(off[model.guided] < 0.5))

    def test_promotion(self):
        with SnakeEnv(review=True) as train, SnakeEnv() as evaluation, redirect_stdout(StringIO()):
            callback = EpochReport(Monitor(evaluation))
            vector = DummyVecEnv([lambda: Monitor(train)])
            callback.model = SimpleNamespace(get_env=lambda: vector)
            train.reset(seed=0)
            tests = []  # goals reached in each promotion test, of 30 fresh episodes

            def test(*args, **kwargs):
                callback._is_success_buffer = [True] * tests[-1] + [False] * (30 - tests[-1])

            def epoch(reward, rate, reached=None):
                tests.append(reached)
                callback.last_mean_reward = reward
                callback._advance(rate)
            with mock.patch.object(rl.callbacks, 'evaluate_policy', side_effect=test) as tested:
                epoch(50., 0.7)       # the best so far, but too few goals: no test
                epoch(40., 1.)        # every goal, but far from the best of the last epochs: no test
                self.assertEqual(tested.call_count, 0)
                epoch(60., 0.8, 29)   # tested, and one fresh episode fails
                self.assertEqual((tested.call_count, callback.stage), (1, 1))
                epoch(56., 1.)        # under 95 % of the best: no test
                epoch(58., 1., 29)    # within 5 % of it: tested
                self.assertEqual((tested.call_count, callback.stage), (2, 1))
                epoch(60., 0.8, 30)
                self.assertEqual(callback.stage, 2)
                self.assertEqual(train.episode_stage, 1)
                self.assertEqual(train.stage, 2)
                self.assertEqual(evaluation.reset()[1]['stage'], 2)
                epoch(10., 1., 30)    # a new stage starts its own record
                self.assertEqual(callback.stage, 3)
                for _ in range(10):
                    epoch(10., 1., 30)
            self.assertEqual(callback.stage, len(STAGES))
            self.assertEqual(evaluation.reset()[1]['stage'], len(STAGES))
            self.assertEqual({train.reset(seed=i)[1]['stage'] for i in range(200)}, set(STAGES))


if __name__ == '__main__':
    unittest.main()
