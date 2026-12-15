from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import numpy as np
import torch

from fpga.dwc.model import BinaryLookup, Controller, calibrate, quantize
from fpga.dwc.rtl import export_rtl, simulate


class DWCTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.rng = np.random.default_rng(7)

    def test_lut_address_order_all_64_addresses_and_gradient(self):
        addresses = torch.arange(64)
        x = ((addresses[:, None] >> torch.arange(6)) & 1).float()[:, None, :]
        x.requires_grad_()
        tables = (torch.randint(0, 2, (1, 64)).float() * 2 - 1).requires_grad_()
        out = BinaryLookup.apply(x, tables)
        torch.testing.assert_close(out[:, 0], (tables.detach()[0] >= 0).float())
        out.sum().backward()
        torch.testing.assert_close(tables.grad, torch.ones_like(tables))
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.abs().sum()), 0)

    def test_quantization_rounding_saturation_and_validation(self):
        q = quantize([[-40000., -2.5, -1.5, 1.5, 2.5, 40000.]], np.ones(6))
        np.testing.assert_array_equal(q, [[-32767, -2, -2, 2, 2, 32767]])
        with self.assertRaises(ValueError):
            quantize([np.nan], np.ones(1))
        with self.assertRaises(ValueError):
            quantize([1., 2.], np.ones(1))

    def test_export_matches_hard_training_and_numpy_for_signed_boundary_inputs(self):
        obs = self.rng.normal(size=(200, 8)).astype(np.float32)
        obs[:, -1] = 0  # constant/padded map coordinate
        scale, thresholds = calibrate(obs, 7)
        model = Controller(scale, thresholds, width=16, candidates=3)
        tx = torch.from_numpy(obs)
        hard = model(tx)
        hard.square().mean().backward()
        self.assertGreater(float(model.layers[0].routing.grad.abs().sum()), 0)
        self.assertGreater(float(model.layers[0].tables.grad.abs().sum()), 0)
        model.eval()
        with torch.no_grad():
            np.testing.assert_array_equal(hard.detach().numpy(), model(tx).numpy())
        with tempfile.TemporaryDirectory() as folder:
            student = model.export(Path(folder) / 'model.npz')
            np.testing.assert_allclose(hard.detach().numpy(), student.predict(obs),
                                       atol=0.5001 / 32767 + 1e-7, rtol=0)
            q = quantize(obs, scale)
            np.testing.assert_array_equal(student.predict_quantized(q)[0],
                                          student.predict_quantized(q[0]))
            with self.assertRaises(ValueError):
                student.predict_quantized(q.astype(float))
            with self.assertRaises(ValueError):
                student.predict_quantized(np.full((1, 8), 32768))

    @unittest.skipUnless(shutil.which('iverilog') and shutil.which('vvp'),
                         'Icarus Verilog not on PATH')
    def test_rtl_negative_threshold_equality_sentinels_popcount_endpoints(self):
        # Include equality, signed extremes, and always-on/off thresholds.
        scale = np.ones(6)
        thresholds = np.tile([-32768, -32767, -1, 0, 1, 32767, 32768], (6, 1))
        model = Controller(scale, thresholds, width=12, candidates=1)
        with torch.no_grad():
            for layer in model.layers:
                # Copy address bit 0, to exercise endpoint popcounts too.
                table = ((torch.arange(64) & 1) * 2 - 1).float()
                layer.tables.copy_(table.repeat(12, 1))
            model.layers[0].candidates[:, 0, 0] = torch.arange(12) % 42
            model.layers[1].candidates[:, 0, 0] = torch.arange(12)
        obs = np.array([[-32767]*6, [-1]*6, [0]*6, [1]*6, [32767]*6])
        obs = np.concatenate([obs, self.rng.integers(-32767, 32768, (32, 6))])
        with tempfile.TemporaryDirectory() as folder:
            student = model.export(Path(folder) / 'model.npz')
            export_rtl(student, folder, obs)
            self.assertIn('PASS: 37 vectors', simulate(folder))

    def test_real_sb3_zip_and_extracted_archive_have_identical_actor(self):
        import gymnasium as gym
        from stable_baselines3 import SAC
        from fpga.dwc.distill import load_teacher, check_spaces
        with gym.make('Pendulum-v1') as env, tempfile.TemporaryDirectory() as folder:
            # Loader intentionally supports this project's four actions only.
            with self.assertRaises(ValueError):
                check_spaces(type('Teacher', (), dict(observation_space=env.observation_space,
                                                     action_space=env.action_space))(),
                             type('Env', (), dict(observation_space=gym.spaces.Box(-1, 1, (7,)),
                                                 action_space=env.action_space))())
            env = FourActionEnv()
            original = SAC('MlpPolicy', env, policy_kwargs={'net_arch': [8, 8]},
                           buffer_size=10, device='cpu')
            path = Path(folder) / 'teacher.zip'
            original.save(path)
            extracted = Path(folder) / 'extracted'
            with zipfile.ZipFile(path) as archive:
                archive.extractall(extracted)
            zipped, _ = load_teacher(path)
            unpacked, _ = load_teacher(extracted)
            obs = np.array([0.1, -0.2, 0.3], np.float32)
            np.testing.assert_array_equal(original.predict(obs, deterministic=True)[0],
                                          zipped.predict(obs, deterministic=True)[0])
            np.testing.assert_array_equal(zipped.predict(obs, deterministic=True)[0],
                                          unpacked.predict(obs, deterministic=True)[0])


# Gym is only needed by integration tests, not the portable NumPy policy.
import gymnasium as gym


class FourActionEnv(gym.Env):
    observation_space = gym.spaces.Box(-1., 1., (3,), np.float32)
    action_space = gym.spaces.Box(-1., 1., (4,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(3, np.float32), {}


if __name__ == '__main__':
    unittest.main()
