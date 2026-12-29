"""The circuit and the firmware see what inference/ and training/ see.

Run from the repository root in the environment of fpga/environment.yaml:
    python -m unittest fpga.cv_process.test_cv

This is the only file here that knows other folders, to compare with them. It needs iverilog
and a C++ compiler; the one inside Vivado is found by itself if vivado is on PATH. All pictures
are made up by scene.py, on a calibration that is made up as well: the one of 2026-12-25 with
the top 30 cm of the arena taken away.
"""
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from fpga.cv_process import export, scene
from inference import policy as robot, vision

HERE = Path(__file__).parent
SCALE = np.ones(max(export.OBS_DIMS)) / 3000  # exercise V3 and the appended distances


def pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def calibration(folder):
    arena = json.loads((export.CALIBRATION / 'arena.json').read_text(encoding='utf-8'))
    w, h = arena['real']
    if h != 100 * export.ARENA[1]:
        old = cv2.getPerspectiveTransform(np.float32([[0, h], [w, h], [w, 0], [0, 0]]), np.float32(arena['corners']))
        h = 100 * export.ARENA[1]
        arena['corners'] = cv2.perspectiveTransform(np.float32([[[0, h], [w, h], [w, 0], [0, 0]]]), old)[0].tolist()
        arena['real'] = [w, h]
    (folder / 'arena.json').write_text(json.dumps(arena), encoding='utf-8')
    shutil.copy(export.CALIBRATION / export.LENS, folder)


def compiler():
    vivado = shutil.which('vivado')
    inside = sorted(Path(vivado).parents[1].glob('tps/mingw/*/win64.o/nt/bin/g++.exe')) if vivado else []
    return shutil.which('g++') or (inside and str(inside[-1])) or None


def setUpModule():
    global FOLDER
    FOLDER = Path(tempfile.mkdtemp())
    calibration(FOLDER)
    camera = export.Camera(FOLDER)
    export.write_map(camera, FOLDER)
    export.write_config(camera, SCALE, FOLDER / 'config.hpp')
    flags = ['-dynamiclib', '-D__declspec(x)='] if sys.platform == 'darwin' else ['-shared', '-static']
    subprocess.run([compiler(), *flags, '-O2', '-Wall', '-I', FOLDER, '-o', FOLDER / 'host.dll',
                    HERE / 'firmware/host.cpp'], check=True)


def load(folder):
    code = ctypes.CDLL(str(folder / 'host.dll'))
    code.see.restype = ctypes.c_float
    return code


def icarus(folder, top, *files, **parameters):
    """answers.txt of a testbench as lists of numbers."""
    subprocess.run(['iverilog', '-g2012', '-s', top, *(f'-P{top}.{k}={v}' for k, v in parameters.items()),
                    '-o', 'simulation', *(HERE / f for f in files)], cwd=folder, check=True)
    subprocess.run(['vvp', 'simulation'], cwd=folder, check=True, capture_output=True)
    return [list(map(int, line.split())) for line in (folder / 'answers.txt').read_text().splitlines()]


def recognize(folder, seeds):
    """Mean error of the joints in cm, by the firmware and by inference/; inf if not found."""
    code, camera, errors = load(folder), export.Camera(folder), []
    table = export.node_table(camera)
    with mock.patch.object(vision, 'CALIBRATION', folder):
        reference = vision.Vision('Innomaker')
    reference.hold = True
    for seed in seeds:
        rng = np.random.default_rng(seed)
        joints, direction = scene.pose(rng)
        picture = cv2.imdecode(np.frombuffer(scene.jpeg(scene.draw(camera, joints, direction, rng)), np.uint8), 1)
        code.reset()
        for plane, bits in zip((3, 4), scene.cells(picture, table)):
            code.show(plane, pointer(bits))
        found = np.zeros((8, 2), np.float32)
        seen = code.look(1_000_000, 0, pointer(found))
        reference.tracker.reset()
        snake = reference.look(picture, 10. * seed)
        errors.append([np.linalg.norm(100 * p - joints, axis=1).mean() if ok else np.inf
                       for ok, p in ((seen, found), (snake, snake and snake.points))])
    return errors


class Circuit(unittest.TestCase):
    def test_planes_do_what_the_firmware_was_tested_with(self):
        rng, code = np.random.default_rng(1), load(FOLDER)
        seen = [cv2.GaussianBlur(rng.random((320, 512)), (0, 0), 3) > 0.535 for _ in range(3)]
        for plane, cells in zip((3, 4, 5), seen):
            code.show(plane, pointer(np.packbits(cells, axis=1, bitorder='little')))
        near4, near8, not_from, not_grown, only_new, point = (1 << i for i in range(10, 16))
        commands = [(into | plane << 2 | how, 0) for into, plane, how in (
            (0, 3, near8), (1, 4, near4), (2, 5, near8), (2, 0, near4 | not_from | not_grown), (0, 1, 1 << 8 | 2 << 5),
            (1, 1, 3 << 8 | 3 << 5), (2, 2, near8 | 1 << 8 | 4 << 5 | only_new), (0, 0, near8 | not_from | not_grown), (1, 1, 0))]
        commands += [(2 | point, y << 9 | x) for x, y in ((0, 0), (511, 319), (200, 77))]
        commands += [(2 | 2 << 2 | how | only_new, 0) for how in (near4, near8) * 3]
        commands += [(int(rng.integers(3) | rng.integers(6) << 2 | rng.integers(6) << 5 | rng.integers(128) << 8), 0)
                     for _ in range(12)]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'seen.hex').write_text('\n'.join(
                f'{(seen[0][y, x] + 2 * seen[1][y, x] + 4 * seen[2][y, x]) << 18 | y << 9 | x:x}'
                for y, x in np.argwhere(seen[0] | seen[1] | seen[2])))
            (folder / 'commands.hex').write_text('\n'.join(f'{p << 16 | c:x}' for c, p in commands))
            answers = icarus(folder, 'planes_tb', 'planes.sv', 'planes_tb.sv')
        for (command, at), answer in zip(commands, answers):
            expected = np.zeros(5, np.int32)
            code.run(command, at, pointer(expected))
            used = 5 if expected[0] else 1          # without cells the place means nothing
            self.assertEqual(answer[:used], expected[:used].tolist(), hex(command))
            self.assertLess(answer[5], 335)         # cycles
        words = np.array(answers[len(commands):], np.uint32).reshape(6, 320, 16)
        for plane in range(6):
            bits = np.zeros((320, 64), np.uint8)
            code.get(plane, pointer(bits))
            np.testing.assert_array_equal(words[plane], bits.view('<u4'), str(plane))

    def test_pixels_find_colour_and_place(self):
        rng, camera = np.random.default_rng(2), export.Camera(FOLDER)
        picture = np.zeros((1080, 1920, 3), np.uint8)
        lines, pairs = rng.integers(0, 1080, 20000), rng.integers(0, 960, 20000)
        colours = np.where(rng.random((20000, 1)) < .5, rng.integers(0, 256, (20000, 3)),
                           np.array(scene.GREEN) + rng.integers(-25, 25, (20000, 3)))
        for i in (0, 1):
            picture[lines, 2 * pairs + i] = colours
        colours = picture[lines, 2 * pairs].astype(int)      # the later one, where two fell together
        words = pairs << 35 | lines << 24 | colours[:, 2] << 16 | colours[:, 1] << 8 | colours[:, 0]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'pairs.hex').write_text('\n'.join(f'{w:x}' for w in words))
            for bank in range(4):
                shutil.copy(FOLDER / f'map{bank}.hex', folder)
            answers = np.array(icarus(folder, 'pixels_tb', 'jpeg.sv', 'pixels.sv', 'pixels_tb.sv', PAIRS=len(words)))
        self.assertGreater(len(answers), 1000)
        for colour, bits in zip((2, 3, 4), scene.cells(picture, export.node_table(camera))):
            plane = np.zeros((320, 512), np.uint8)
            hit = answers[answers[:, colour] == 1]
            plane[hit[:, 1], hit[:, 0]] = 1
            np.testing.assert_array_equal(plane, np.unpackbits(bits, axis=1, bitorder='little'))

    def test_jpeg_gives_the_colours(self):
        rng = np.random.default_rng(3)
        small = cv2.resize(rng.integers(0, 256, (6, 12, 3), np.uint8), (192, 64), interpolation=cv2.INTER_CUBIC)
        data = scene.jpeg(small)
        stream = scene.strip(data)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'stream.hex').write_text('\n'.join(f'{b:x}' for b in stream))
            (folder / 'pairs.hex').write_text('0')
            for bank in range(4):
                shutil.copy(FOLDER / f'map{bank}.hex', folder)
            answers = np.array(icarus(folder, 'pixels_tb', 'jpeg.sv', 'pixels.sv', 'pixels_tb.sv',
                                      COLUMNS=12, ROWS=8, BYTES=len(stream)))
        self.assertEqual(len(answers), 96 * 64)
        # Without smoothing the colours between pixels, as the circuit does it.
        ycc = np.zeros((64, 96, 3))
        ycc[answers[:, 1], answers[:, 0]] = answers[:, 2:]
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), 1)[..., ::-1].astype(float)
        expected = (expected[:, ::2] + expected[:, 1::2]) / 2
        self.assertLess(np.abs(ycc - expected).mean(), 3.)


class Firmware(unittest.TestCase):
    def test_finds_the_snake(self):
        """In at least 90 % of the made-up pictures the joints are within 2 cm, the goal of the team."""
        with ProcessPoolExecutor(6) as pool:
            parts = pool.map(recognize, [FOLDER] * 6, [range(i, 120, 6) for i in range(6)])
            errors = np.array([row for part in parts for row in part])
        good = (errors < 2).mean(axis=0)
        print(f'\nwithin 2 cm: {good[0]:.1%} here, {good[1]:.1%} by inference/; '
              f'median {np.median(errors[:, 0]):.2f} and {np.median(errors[:, 1]):.2f} cm')
        self.assertGreaterEqual(good[0], 0.9)

    def test_keeps_head_and_tail_while_running(self):
        code, camera = load(FOLDER), export.Camera(FOLDER)
        table = export.node_table(camera)
        rng = np.random.default_rng(5)
        joints, direction = scene.pose(rng, 35.)
        code.reset()
        found, before = np.zeros((8, 2), np.float32), None
        for step in range(6):                      # the tape at the head is hidden after the first picture
            picture = scene.draw(camera, joints + [step, 0], direction, rng)
            green, red, _ = scene.cells(picture, table)
            code.show(3, pointer(green))
            code.show(4, pointer(red if step == 0 else np.zeros_like(red)))
            self.assertTrue(code.look(step * 100_000, step > 0, pointer(found)))
            self.assertLess(np.linalg.norm(100 * found[0] - joints[0] - [step, 0]), 6.)
        before = found.copy()
        green, red, _ = scene.cells(scene.draw(camera, *scene.pose(np.random.default_rng(6)), rng), table)
        code.show(3, pointer(green))
        code.show(4, pointer(red))
        self.assertFalse(code.look(600_000, 1, pointer(found)))    # it cannot be there so soon
        np.testing.assert_array_equal(found, before)

    def test_task(self):
        sys.path.append(str(HERE.parents[1] / 'training'))
        from envs import config
        lines, _ = config.MAPS[config.REAL_MAP]
        self.assertEqual((export.ARENA, export.LINES, export.NODES, export.WAYS),
                         (config.ARENA_SIZE, lines, config.NODES, config.WAYS))
        self.assertEqual(list(export.NODES), list(config.NODES))
        self.assertEqual((export.MARGIN, 1 / robot.LINE_SCALE), (vision.MARGIN, 1 / 0.3))

    def test_observation(self):
        """The same pictures and gait give the same V3 observation as inference/policy.py."""
        rng, code = np.random.default_rng(0), load(FOLDER)
        with mock.patch.object(robot, 'SacActor') as actor:
            actor.return_value.obs_dim = len(SCALE)
            reference = robot.Policy('any.zip')
        code.policy_reset()
        t, phase, centre, turn = 4294.0, 0., np.array([1.0, 0.6]), 2.5     # the clock of the FPGA turns over at 4295 s
        next_action = t
        for _ in range(600):
            dt = rng.uniform(0.06, 0.25)     # pictures never overtake each other
            t += dt
            phase += 2 * np.pi * 0.7 * dt
            turn += 0.5 * dt
            gait = robot.CPGState(np.angle(np.exp(1j * (phase - np.arange(8) * 0.5))), 40., rng.uniform(-10, 10))
            back = turn + np.append(0, np.cumsum(np.deg2rad(20 * np.sin(phase - np.arange(7)))))
            points = np.vstack((np.zeros(2), -0.04875 * np.cumsum(np.column_stack((np.cos(back[:7]), np.sin(back[:7]))), 0)))
            points += centre + 0.4 * np.array([np.cos(turn / 3), np.sin(turn / 3)]) + rng.normal(0, .003, (8, 2))
            late = rng.uniform(0.03, 0.08)
            clock = [round(v * 1e6) for v in (t - late, t)]
            reference.see(points, gait, clock[0] / 1e6, clock[1] / 1e6)
            code.see(pointer(points.astype(np.float32)), pointer(np.float32([*gait.phi, gait.r, gait.offset])),
                     *(ctypes.c_uint(c % 2**32) for c in clock))
            if t < next_action:
                continue
            next_action = t + 1.
            route = [rng.uniform(0, 1.2, 2), rng.uniform(0, 1.2, 2)]
            seen, now = np.zeros(len(SCALE), np.float32), clock[1] + 5000
            code.observe(ctypes.c_uint(now % 2**32), pointer(np.float32(route)), pointer(seen))
            np.testing.assert_allclose(seen, reference.observe(now / 1e6, route), atol=2e-3)
            action = rng.uniform(-1, 1, 4).astype(np.float32)
            reference.actions.append(action)
            code.acted(pointer(action))

    def test_route(self):
        """From a snake to a goal, both anywhere, the waypoints of inference/policy.py."""
        rng, code = np.random.default_rng(4), load(FOLDER)
        for _ in range(1000):
            head, goal, angle = rng.uniform((0, 0), export.ARENA), rng.uniform((0, 0), export.ARENA), rng.uniform(-np.pi, np.pi)
            ahead, out = np.array([np.cos(angle), np.sin(angle)]), np.zeros((len(export.NODES) + 1, 2), np.float32)
            left = code.route_from(pointer(np.float32(head)), pointer(np.float32(ahead)), pointer(np.float32(goal)), pointer(out))
            expected = robot.route_from(head, ahead, goal)
            self.assertEqual(left, 0 if expected is None else len(expected))
            if left:
                np.testing.assert_allclose(out[:left], expected, atol=1e-6)

    def test_finds_the_disc(self):
        """The middle of the largest spot of the disc's colour, not a cable nor a smaller spot."""
        code, rng = load(FOLDER), np.random.default_rng(7)
        found = np.zeros(2, np.float32)
        code.show(5, pointer(np.zeros((320, 64), np.uint8)))
        self.assertFalse(code.disc(pointer(found)))
        for _ in range(20):
            x, y = rng.uniform((0.1, 0.1), np.array(export.ARENA) - 0.1)
            cells = np.zeros((320, 512), np.uint8)

            def cell(x, y):
                return round((100 * x + export.MARGIN) / export.CELL), round((100 * (export.ARENA[1] - y) + export.MARGIN) / export.CELL)
            cv2.circle(cells, cell(x, y), 10, 1, -1)                                  # 10 cm across
            cv2.circle(cells, cell(*rng.uniform(0.1, 1.0, 2)), 5, 1, -1)              # smaller
            cv2.line(cells, cell(*rng.uniform(0.1, 1.0, 2)), cell(*rng.uniform(0.1, 1.0, 2)), 1, 2)  # a cable
            code.show(5, pointer(np.packbits(cells, axis=1, bitorder='little')))
            self.assertTrue(code.disc(pointer(found)))
            self.assertLess(np.linalg.norm(found - (x, y)), 0.01)


if __name__ == '__main__':
    unittest.main()
