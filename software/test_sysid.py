"""Fast checks of the sysid tools (no hardware, no camera, no training).

    python -m unittest -v test_sysid
"""
import importlib.util
import tempfile
import time
import unittest
from pathlib import Path

import mujoco
import numpy as np

from sysid.common import N_JOINTS, local_poly, model_path, read_csv
from sysid.hardware.serial_bridge import HardwareConfig, SafetyError, SerialBridge, fit_clock
from sysid.model import ModelParams, Replayer
from sysid.model.params import apply_to_spec

HAS_SCIPY = importlib.util.find_spec('scipy') is not None
HAS_YAML = importlib.util.find_spec('yaml') is not None
HW = dict(servo_index=[7, 6, 5, 4, 3, 2, 1, 0], sign=[1] * 8, trim_deg=[0] * 8, center_us=1500,
          us_per_deg=10, soft_limit_deg=30, watchdog_ms=300, baud=115200)


class HardwareConfigTests(unittest.TestCase):
    def test_mapping(self):
        cfg = HardwareConfig(dict(HW, sign=[1, -1, 1, 1, 1, 1, 1, 1], trim_deg=[0, 0, 2, 0, 0, 0, 0, 0]))
        us = cfg.to_us([10, 10, 0, 0, 0, 0, 0, -20])
        # j01 (head) drives servo 7, j08 (tail) drives servo 0.
        self.assertEqual(us[7], 1600)
        self.assertEqual(us[6], 1400)           # sign -1
        self.assertEqual(us[5], 1520)           # trim 2 deg
        self.assertEqual(us[0], 1300)

    def test_rejects_bad_config(self):
        for bad in (dict(servo_index=[0] * 8), dict(sign=[2] * 8), dict(soft_limit_deg=80), dict(trim_deg=[20] * 8)):
            with self.assertRaises(ValueError):
                HardwareConfig(dict(HW, **bad))


class FakeBridgeTests(unittest.TestCase):
    def test_limits_logs_and_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with SerialBridge('fake', HardwareConfig(HW), log_dir=tmp) as bridge:
                with self.assertRaises(SafetyError):
                    bridge.arm()                       # nothing sent yet
                with self.assertRaises(SafetyError):
                    bridge.send([31] + [0] * 7)       # above the soft limit
                with self.assertRaises(SafetyError):
                    bridge.send([np.nan] + [0] * 7)
                bridge.sync(10)
                bridge.send(np.zeros(N_JOINTS))
                bridge.arm()
                self.assertEqual(bridge.state, 'armed')
                for _ in range(5):
                    bridge.send(np.full(N_JOINTS, 5.))
                    time.sleep(0.01)
                time.sleep(1.1)
                bridge.sync(10)
                time.sleep(0.4)                        # no commands: firmware watchdog disarms
                self.assertEqual(bridge.state, 'disarmed')
                self.assertIsNotNone(bridge.fault)
            cmds, acks, sync = (read_csv(tmp / f) for f in ('commands.csv', 'acks.csv', 'sync.csv'))
            self.assertEqual(len(cmds['seq']), 6)
            self.assertEqual(len(acks['seq']), 6)
            to_pc, info = fit_clock(sync)
            # FakeBoard stamps receipt 2 ms after the PC sends; its clock drifts 50 ppm.
            lag = to_pc(acks['arduino_rx_us']) - cmds['t_send']
            self.assertLess(np.max(np.abs(lag - 0.002)), 0.002)
            self.assertAlmostEqual(info['drift_ppm'], 50, delta=40)


class NumericsTests(unittest.TestCase):
    def test_local_poly_derivative(self):
        rng = np.random.default_rng(0)
        t = np.sort(rng.uniform(0, 2, 200))
        y = 3 * t ** 2 - t
        v = local_poly(t, y, [0.5, 1.0, 1.5], 0.1, order=2, deriv=1)
        np.testing.assert_allclose(v, 6 * np.array([0.5, 1.0, 1.5]) - 1, atol=1e-6)

    def test_actuator_static_map(self):
        from sysid.actuator_test import plateaus, static_map
        levels = [0, 10, 20, 30, 20, 10, 0, -10, -20, -30, -20, -10, 0]
        t_cmd = np.arange(0, 2 * len(levels), 0.02)
        cmd = np.repeat(levels, 100).astype(float)
        t = np.arange(0, t_cmd[-1], 1 / 30)
        theta = 0.9 * cmd[np.searchsorted(t_cmd, t)] + 2.
        fit = static_map(plateaus({'t_cmd': t_cmd, 'cmd': cmd, 't': t, 'theta': theta}))
        self.assertAlmostEqual(fit['gain'], 0.9, places=6)
        self.assertAlmostEqual(fit['offset_deg'], 2., places=6)


@unittest.skipUnless(HAS_YAML, 'pyyaml missing')
class CameraValidationTests(unittest.TestCase):
    def test_positions_match_still_holds(self):
        from sysid.camera_check import match_positions
        truth = np.array([[35., 30.], [140., 30.], [87.5, 75.], [35., 120.]])
        ids = ['P1', 'P2', 'P3', 'P4']
        bias = np.array([0.6, -0.4])                    # tracker error at every hold
        rng = np.random.default_rng(0)
        t, c, now = [], [], 0.
        for k, p in enumerate(truth):
            hold = np.arange(now, now + 4., 1 / 30)     # 4 s still on the mark
            t.append(hold)
            c.append(p + bias + rng.normal(0, 0.05, (len(hold), 2)))
            now = hold[-1] + 1 / 30
            if k + 1 < len(truth):                      # 1.5 s carried to the next mark
                move = np.arange(now, now + 1.5, 1 / 30)
                s = (move - now) / 1.5
                t.append(move)
                c.append(p + bias + np.outer(s, truth[k + 1] - p))
                now = move[-1] + 1 / 30
        found = match_positions(np.concatenate(t), np.concatenate(c), truth, ids)
        self.assertEqual(sorted(found), ids)
        for f in found.values():
            np.testing.assert_allclose(f['error_cm'], bias, atol=0.05)
            self.assertGreater(f['hold_s'], 2.)

    def test_summary_is_read_by_identify(self):
        import sysid.camera_check as cc
        from sysid.common import CONFIG, load_yaml, save_yaml
        from sysid.identify.config import load_config
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'camera'
            timing = {'frames': 600, 'fps_mean': 30., 'missing_frames_est': 2}
            quality = {'failure_rate': 0.01, 'position_jumps': 0, 'head_tail_flips': 0}
            save_yaml(out / 'pos' / 'positions.yaml', {'run': 'pos', 'rmse_cm': 1.2, 'matched': 5})
            save_yaml(out / 'still' / 'static.yaml', {'run': 'still', 'center_std_cm': 0.08,
                                                      'heading_std_deg': 0.2})
            save_yaml(out / 'push' / 'analyze.yaml', {'run': 'push', 'timing': timing, 'quality': quality})
            cc.main(['--out', str(out), 'summary'])
            cv = load_yaml(out / 'camera_validation.yaml')
            self.assertTrue(cv['passed'])
            self.assertAlmostEqual(cv['sigma']['position_m'], 0.012)
            cfg = load_yaml(CONFIG / 'sysid.yaml')
            cfg['sources'] = {'camera_validation': str(out / 'camera_validation.yaml')}
            save_yaml(Path(tmp) / 'sysid.yaml', cfg)
            loaded = load_config(Path(tmp) / 'sysid.yaml')
            self.assertAlmostEqual(loaded['_measurement']['position_m'], 0.012)
            # Heading jitter (0.2 deg) is below the configured 0.05 rad, which is kept.
            self.assertAlmostEqual(loaded['_measurement']['heading_rad'], cfg['measurement']['heading_rad'])
            self.assertFalse(any('WARNING' in n for n in loaded['_notes']))
            save_yaml(out / 'pos2' / 'positions.yaml', {'run': 'pos2', 'rmse_cm': 3.5, 'matched': 5})
            cc.main(['--out', str(out), 'summary'])
            loaded = load_config(Path(tmp) / 'sysid.yaml')
            self.assertTrue(any('position_rmse_cm' in n for n in loaded['_notes']))


class ModelTests(unittest.TestCase):
    P = {'wheel_mu': 0.7, 'wheel_crr': 0.04, 'wheel_damping': 2e-5, 'servo_kp': 3., 'servo_damping': 0.02,
         'servo_force': 0.15, 'servo_armature': 3e-4, 'servo_frictionloss': 0.004}

    def test_apply_restore_and_spec(self):
        m = mujoco.MjModel.from_xml_path(str(model_path('snake_8')))
        mp = ModelParams(m)
        before = m.geom_friction.copy(), m.dof_frictionloss.copy()
        mp.apply(m, self.P)
        for k, v in mp.read(m).items():
            self.assertAlmostEqual(v, self.P[k], places=9, msg=k)
        mp.restore(m)
        np.testing.assert_array_equal(m.geom_friction, before[0])
        np.testing.assert_array_equal(m.dof_frictionloss, before[1])
        with self.assertRaises(KeyError):
            mp.apply(m, {'not_a_parameter': 1})
        spec = mujoco.MjSpec.from_file(str(model_path('snake_8')))
        apply_to_spec(spec, self.P)
        m2 = spec.compile()
        for k, v in ModelParams(m2).read(m2).items():
            self.assertAlmostEqual(v, self.P[k], places=6, msg=k)

    @unittest.skipUnless(HAS_YAML, 'needs pyyaml')
    def test_physical_apply(self):
        from sysid import physical
        from sysid.common import save_yaml
        with tempfile.TemporaryDirectory() as tmp:
            params, out = Path(tmp) / 'p.yaml', Path(tmp) / 'm.xml'
            save_yaml(params, {'spec': {'joint_range_deg': 60, 'control_limit_deg': 55},
                               'measured': {'total_mass_kg': 0.212}})
            physical.main(['apply', '--params', str(params), '--out', str(out)])
            m = mujoco.MjModel.from_xml_path(str(out))
            self.assertAlmostEqual(m.body_subtreemass[1], 0.25, places=6)
            np.testing.assert_allclose(np.degrees(m.jnt_range[m.actuator_trnid[:, 0], 1]), 60, atol=1e-3)
            np.testing.assert_allclose(np.degrees(m.actuator_ctrlrange[:, 1]), 55, atol=1e-3)
            base = mujoco.MjModel.from_xml_path(str(model_path('snake_8')))
            head = m.body('m08').id         # no servo: scaled by the non-servo factor only
            self.assertLess(m.body_mass[head], base.body_mass[head])

    def test_randomization_optional_keys(self):
        from sim.randomization import Randomization
        m = mujoco.MjModel.from_xml_path(str(model_path('snake_8')))
        base = Randomization(m, True)
        base.reset(m, np.random.default_rng(3))
        ref = m.geom_friction.copy(), m.actuator_gainprm.copy(), base.gain.copy(), base.delay.copy()
        axle = m.dof_frictionloss[base.wheel_dofs].copy()
        base.restore(m)
        extra = Randomization(m, {'wheel_frictionloss': (1e-4, 2e-4), 'wheel_damping': (1e-5, 3e-5)})
        extra.reset(m, np.random.default_rng(3))
        # The default draws are unchanged: the optional ones come last.
        np.testing.assert_array_equal(m.geom_friction, ref[0])
        np.testing.assert_array_equal(m.actuator_gainprm, ref[1])
        np.testing.assert_array_equal(extra.gain, ref[2])
        np.testing.assert_array_equal(extra.delay, ref[3])
        fl = m.dof_frictionloss[extra.wheel_dofs]
        self.assertTrue(np.all((fl >= 1e-4) & (fl <= 2e-4)))
        extra.restore(m)
        np.testing.assert_array_equal(m.dof_frictionloss[extra.wheel_dofs], axle)


class ReplayTests(unittest.TestCase):
    def test_fit_pose_and_determinism(self):
        rp = Replayer()
        q = np.deg2rad([10, -15, 20, -5, 0, 12, -8, 3])
        rp.place((0.4, 0.3), 0.7, q)
        pts = rp.tracker_points().copy()
        xy, yaw, rms = rp.fit_pose(pts, q)
        np.testing.assert_allclose(xy, [0.4, 0.3], atol=1e-9)
        self.assertAlmostEqual(yaw, 0.7, places=9)
        self.assertLess(rms, 1e-9)
        t_cmd = np.arange(0, 2, 0.02)
        cmd = 20 * np.sin(2 * np.pi * t_cmd[:, None] - np.arange(8))
        init = {'t0': 0., 'xy': np.array([0.4, 0.3]), 'yaw': 0.7}
        rp.set_params({'wheel_mu': 0.6})
        a = rp.rollout(t_cmd, cmd, np.arange(0, 2, 1 / 30), init)['points']
        b = rp.rollout(t_cmd, cmd, np.arange(0, 2, 1 / 30), init)['points']
        np.testing.assert_array_equal(a, b)
        self.assertGreater(np.ptp(a[:, :, 0]), 0.)


@unittest.skipUnless(HAS_YAML, 'pyyaml missing')
class SuiteTests(unittest.TestCase):
    def test_suite(self):
        from sysid.cpg_suite import build_suite, commands_for
        exps = build_suite()
        self.assertEqual(len({e['id'] for e in exps}), len(exps))
        self.assertTrue({'calibration', 'validation'} <= {e['split'] for e in exps})
        for e in exps[:3]:
            t, cmd = commands_for(e)
            self.assertLessEqual(np.abs(cmd).max(), e['needs_limit_deg'] + 1e-6)
            static = t < e['static_s']
            np.testing.assert_array_equal(cmd[static], 0.)


if __name__ == '__main__':
    unittest.main()
