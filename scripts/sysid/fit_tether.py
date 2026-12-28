"""Fit a sliding floor contact to the 2026-12-28 Mega steering recordings.

Axial drag cannot distinguish two starting cable layouts. Use just the first
visible pre-motion bearing to initialize the contact. Compare the centre path
and resting pose on separate trials and write the results under sysid/data/.
Run from the repo root with python -m scripts.sysid.fit_tether. No board needed.
"""
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from training.gait import CONTROL_DT
from training.sim import Simulation
from training.sim.config import TETHER_SPEED
from . import steering, tether
from .bench import DATA, load_table, new_folder, save_table

# One straight run per side to fit. The four turns were recorded after selecting the model.
GROUPS = {
    'fit': ('115621', '120021'),
    'repeat': ('115823', '120148'),
    'earlier': ('112930', '115101', '113050', '113135', '113420'),
    'turns': ('130749', '130850', '130949', '131104'),
}
ARM = .025  # m behind the base COM, assumed near the rear edge of the tail coupler
FLOOR = 1.  # estimate from the measured sideways pull / weight, 210 / 212
GRID = list(product((2., 3., 4., 6.), (.10, .15, .20, .25, .35)))  # assumed gain, reach (m)


class FloorTether(Simulation):
    """A short cable segment ends at a frictional contact that slides as the tail moves."""

    def __init__(self, degrees, gain, reach):
        super().__init__(randomize=True)
        # This effective angle absorbs bending. It is not a measured force direction.
        self.bend = math.atan(gain * math.sin(math.radians(degrees)))
        self.reach = reach
        self.centre = self.d.xipos[self.tail]

    def set_pose(self, xy, yaw, angles):
        super().set_pose(xy, yaw, angles)
        ax, ay = self._tail_xmat[0], self._tail_xmat[3]
        c, s = math.cos(self.bend), math.sin(self.bend)
        self.px = self.centre[0] - ARM * ax - self.reach * (c * ax - s * ay)
        self.py = self.centre[1] - ARM * ay - self.reach * (s * ax + c * ay)

    def _apply_tether(self, limit):
        rx, ry = -ARM * self._tail_xmat[0], -ARM * self._tail_xmat[3]
        x, y = self.centre[0] + rx, self.centre[1] + ry
        dx, dy = x - self.px, y - self.py
        distance = math.hypot(dx, dy)
        if distance < 1e-8:
            self._tail_xfrc[:] = 0.
            return
        ux, uy = dx / distance, dy / distance
        if distance > self.reach:
            self.px, self.py = x - self.reach * ux, y - self.reach * uy

        # Use velocity at the application point. Force and moment together
        # remove energy when moving away and supply none on the return stroke.
        v = self.velocity
        speed = (v[3] - ry * v[2]) * ux + (v[4] + rx * v[2]) * uy
        pull = -limit * min(max(speed / TETHER_SPEED, 0.), 1.)
        force = self._tail_xfrc
        force[0], force[1] = pull * ux, pull * uy
        force[5] = rx * force[1] - ry * force[0]


def recording(key):
    folder = next(DATA.glob(f'20261228_{key}_steering_*'))
    result = load_table(folder / 'result.csv')
    tether.measure(folder)
    table = load_table(folder / 'tether.csv')
    angle = table['wire_relative_deg']
    before = (table['seconds'] <= 0) & np.isfinite(angle)
    if not before.any():
        raise SystemExit(f'{key}: no pre-motion cable angle')
    raw = np.loadtxt(folder / 'points.csv', delimiter=',', skiprows=1)[:len(table)]
    points = raw[:, 1:].reshape(-1, 8, 2)
    track = steering.trajectory(points)
    ticks = np.arange(1, round(steering.SECONDS / CONTROL_DT) + 1) * CONTROL_DT
    walking = np.column_stack([np.interp(ticks, raw[:, 0], col) for col in track.T])
    # Each of these clips has the same gait and a full three-cycle command.
    command = float(angle[before][0]), float(result['bias']), float(result['stop_s'])
    return command, np.vstack((walking, track[-1]))


def simulate(task):
    command, params, floor, seed = task
    degrees, bias, duration = command
    sim = FloorTether(degrees, *params) if params else Simulation(randomize=True)
    if floor:
        sim.randomizer.settings['friction'] = (FLOOR, FLOOR)
    sim.reset(np.random.default_rng(seed))
    track = steering.trajectory(steering.replay(sim, bias, duration))
    return np.vstack((track[1:round(duration / CONTROL_DT) + 1], track[-1]))


def residuals(real, predicted, span):
    """Mean squared centre-path and final-pose errors, both in cm²."""
    error = predicted - real
    path = np.mean(np.sum(error[:-1, 1:] ** 2, axis=1))
    # Rotating either end of a straight body moves it by a chord of radius span/2.
    angle, forward, left = error[-1]
    chord = span * math.sin(math.radians(angle) / 2)
    return path, forward**2 + left**2 + chord**2


def fit(pool, trials, span, output):
    rows = []
    for params in GRID:
        errors = []
        for key in GROUPS['fit']:
            command, real = trials[key]
            tasks = [(command, params, True, seed) for seed in range(500, 540)]
            runs = list(pool.map(simulate, tasks, chunksize=2))
            errors.append(residuals(real, np.median(runs, axis=0), span))
        rows.append([*params, *np.sqrt(np.mean(errors, axis=0)), np.sqrt(np.mean(errors))])
    save_table(output / 'grid.csv', ['gain', 'reach_m', 'path_cm', 'pose_cm', 'score_cm'], rows)
    return min(rows, key=lambda row: row[-1])[:2]


def evaluate(pool, trials, span, params, output):
    results, endpoints, paths = [], [], []
    seeds = range(1000, 1100)
    for key, (command, real) in trials.items():
        group = next(name for name, keys in GROUPS.items() if key in keys)
        for floor in ([True] if group == 'earlier' else [True, False]):
            for model, setting in [('axial', None), ('sliding', params)]:
                label = [key, group, 'floor' if floor else 'randomized', model]
                tasks = [(command, setting, floor, seed) for seed in seeds]
                runs = np.array(list(pool.map(simulate, tasks, chunksize=4)))
                pred = np.median(runs, axis=0)
                rms = np.sqrt(residuals(real, pred, span))
                results.append([*label, *command, *real[-1], *pred[-1], *rms])
                endpoints.extend([*label, seed, *run[-1]] for seed, run in zip(seeds, runs))
                paths.extend([*label, i * CONTROL_DT, *a, *b]
                             for i, (a, b) in enumerate(zip(real[:-1], pred[:-1]), 1))
        print(f'Checked {key}', flush=True)
    labels = ['trial', 'group', 'friction', 'model']
    values = [prefix + metric for prefix in ('real_', 'median_') for metric in steering.METRICS]
    save_table(output / 'trials.csv', [*labels, 'angle_deg', 'bias_deg', 'stop_s', *values,
                                       'path_rmse_cm', 'pose_rmse_cm'], results)
    save_table(output / 'seeds.csv', [*labels, 'seed', *steering.METRICS], endpoints)
    save_table(output / 'paths.csv', [*labels, 'time_s', *values], paths)


if __name__ == '__main__':
    trials = {key: recording(key) for keys in GROUPS.values() for key in keys}
    joints = Simulation().get_positions()
    span = 100 * np.linalg.norm(joints[0] - joints[-1])
    output = new_folder('tether_fit')
    print(output, flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        params = fit(pool, trials, span, output)
        print(f'Gain {params[0]:g}, contact reach {params[1]:g} m', flush=True)
        evaluate(pool, trials, span, params, output)
