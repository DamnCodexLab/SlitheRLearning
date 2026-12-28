from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch

from fpga.dwc.controller import quantize
from fpga.dwc.model import BinaryLookup, Controller, calibrate
from fpga.dwc.rtl import export_rtl, simulate
from fpga.dwc import gait, usb_board
from fpga.dwc.usb_link import Nexys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'training'))
from envs.policy_io import action_to_params                    # noqa: E402
import gait as training_gait                                   # noqa: E402


def simulate_usb(folder, *options):
    """Output, and the rows of answers.txt and pulses.txt."""
    subprocess.run(['iverilog', '-g2012', '-s', 'dwc_usb_tb', '-P', 'dwc_usb_tb.BIT=6', '-o', 'simulation',
                    'dwc_usb.sv', 'gait.sv', 'dwc_usb_tb.sv'], cwd=folder, check=True)
    result = subprocess.run(['vvp', 'simulation', *options], cwd=folder, capture_output=True, text=True)
    if 'PASS' not in result.stdout:
        raise AssertionError(result.stdout)
    return (result.stdout, *(np.loadtxt(Path(folder) / name, dtype=int) for name in ('answers.txt', 'pulses.txt')))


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

    @unittest.skipUnless(shutil.which('iverilog') and shutil.which('vvp'),
                         'Icarus Verilog not on PATH')
    def test_usb_circuit_answers_like_numpy(self):
        # Two sizes; thresholds include always, never and equality.
        def check(model):
            inputs = model.obs_dim
            q = np.concatenate([[[v] * inputs for v in (-32767, -1, 0, 1, 32767)],
                                np.random.default_rng(7).integers(-32767, 32768, (3, inputs))])
            with tempfile.TemporaryDirectory() as folder:
                usb_board.export(model, Path(folder), q, clock=1_000_000)
                return simulate_usb(folder)[0]
        with ThreadPoolExecutor() as pool:
            for output in pool.map(check, [self.any_controller(224, 256), self.any_controller(6, 12)]):
                self.assertIn('PASS: 10 answers', output)

    @unittest.skipUnless(shutil.which('iverilog') and shutil.which('vvp'),
                         'Icarus Verilog not on PATH')
    def test_servo_pulses_follow_the_gait_of_training(self):
        """Every pulse: walking, fading out after a stop, at rest and starting again."""
        # With one clock cycle per microsecond, which is just enough for the program.
        model = self.any_controller(6, 12)
        q = self.rng.integers(-32767, 32768, (3, 6))
        script = [(usb_board.WALK, 0, 12), (usb_board.WALK, 1, 15), (usb_board.STOP, 0, 64),
                  (usb_board.WALK, 2, 3), (usb_board.EVALUATE, 0, 1)]
        switch = 4   # joint 5 is turned 20 degrees by its switch
        host = [0x100 + 5]
        for command, row, frames in script:
            host += [*usb_board.question(q[row], command), 0x100, 0x100 + frames]
        actions = model.predict_quantized(q)
        with tempfile.TemporaryDirectory() as folder:
            usb_board.write_circuit(model, Path(folder), clock=1_000_000)
            usb_board.write_messages(Path(folder), host, b''.join(
                actions[row].astype('<i2').tobytes() for _, row, _ in script))
            _, bytes_, pulses = simulate_usb(folder, f'+switches={1 << switch:08b}')
        answers = bytes_.reshape(len(script), usb_board.ANSWER, 2)
        pulses = pulses[:len(pulses) // 8 * 8].reshape(-1, 8, 3)
        np.testing.assert_array_equal(pulses[:, :, 1], np.tile(np.arange(8), (len(pulses), 1)))
        # A frame begins with the program up to the first pulse.
        first = next(i for i, code in enumerate(gait.program(1_000_000)) if code >> 30 & 7 == gait.PULSE)
        begins = pulses[:, 0, 0] - pulses[:, 0, 2] - 8 * (first + 1)
        np.testing.assert_allclose(np.diff(begins), 20000, atol=20)   # 50 Hz

        robot = SimpleNamespace(n_joints=8, joint_limits=np.array([[-55., 55.]] * 8),
                                set_joints=lambda _: None, step=lambda dt: dt)
        cpg, silent, now, states = training_gait.CPG(robot), None, np.zeros(8), []
        for begin, frame in zip(begins, pulses):
            for (command, row, _), answer in zip(script, answers):
                if answer[-1, 0] < begin and not answer[0, 1] < 0:
                    if command == usb_board.WALK:
                        cpg.set_params(**action_to_params(actions[row] / 32767))
                        silent = 0
                    elif command == usb_board.STOP:
                        silent = 150
                    answer[0, 1] = -1   # done
            if silent is not None:
                silent += 1
                if silent >= 150:
                    cpg.set_params(amp=0., bias=0.)
                if silent == 200:   # at rest the phases return to the start within a few frames
                    cpg.set_params(freq=0., phase=45.)
                    cpg.phi = -np.arange(8) * np.pi / 4
                cpg.step()
            states.append((cpg.phi.copy(), cpg.r[0], cpg.offset))
            goal = cpg.get_angles() + 20. * (np.arange(8) == switch)
            now += np.clip(np.clip(goal, -55, 55) - now, -12, 12)
            angles = (frame[:, 2] - 1500) / gait.US_PER_DEG
            expected = np.array(gait.SIGN) * now + gait.TRIM_DEG
            np.testing.assert_allclose(angles, expected, atol=0.5 if not silent or silent < 149 else 4. if 200 <= silent < 212 else 1., err_msg=f'frame {len(states)}, silent {silent}')

        for i, answer in enumerate(answers):
            phi, r, offset = gait.decode(bytes(answer[9:-2, 1].tolist()))
            frame = np.searchsorted(begins, answer[56, 0]) - 1
            np.testing.assert_allclose(np.exp(1j * phi), np.exp(1j * states[frame][0]), atol=0.01, err_msg=str(i))
            np.testing.assert_allclose((r, offset), states[frame][1:], atol=0.3, err_msg=str(i))

    def test_usb_link_gives_the_actions_of_the_circuit(self):
        model = self.any_controller(8, 16)
        link = Nexys.__new__(Nexys)
        link.model, link.serial = model, mock.Mock()

        def reply(action, state=bytes(48)):
            data = action.astype('<i2').tobytes() + b'\0' + state + b'\0'
            link.serial.read.return_value = data + bytes([sum(data) & 0xFF])
        for obs in self.rng.normal(size=(50, 8)) * 40000:
            q = quantize(obs, model.scale)
            reply(model.predict_quantized(q))
            np.testing.assert_array_equal(link(obs), model.predict(obs))
            link.serial.write.assert_called_with(usb_board.question(q, usb_board.WALK))
        for broken in (b'', bytes(58) + b'\1'):
            link.serial.read.return_value = broken
            with self.assertRaises(OSError):
                link(obs)

    def any_controller(self, inputs, width):
        thresholds = np.tile([-32768, -32767, -1, 0, 1, 32767, 32768], (inputs, 1))
        with tempfile.TemporaryDirectory() as folder:
            return Controller(np.ones(inputs), thresholds, width=width, candidates=1).export(
                Path(folder) / 'model.npz')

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
