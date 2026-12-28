"""Calibrate wheel, servo and cable response using the eight matched Mega runs.

Check the straight-run tether model on turns without changing training physics.
Run python -m scripts.sysid.fit_steering after fit_tether to get paired sensitivity
runs, whole-trial cross-validation and a separate fit on all eight recordings.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import numpy as np

from training.gait import CONTROL_DT
from training.sim.config import RANDOMIZATION
from . import fit_tether as ft, steering
from .bench import DATA, load_table, new_folder, save_table

TRIALS = ft.GROUPS['fit'] + ft.GROUPS['repeat'] + ft.GROUPS['turns']
PARAMS = ['friction', 'axle_mNm', 'wave_gain', 'pull_N', 'angle_gain', 'reach_m', 'bias_to_wave']
# Reference means of the Step 1 sliding model. Changes scale the same per-episode draws.
BASE = np.array([ft.FLOOR, .21, .625, .4, 3., .25, 1.])
# Assumed bounds for one-factor checks. The final column is a relative servo response.
LOW = np.array([.70, .14, .55, .18, 1., .12, .88])
HIGH = np.array([1.25, .28, .70, .52, 6., .38, 1.40])
ERRORS = ['turn_deg', 'forward_cm', 'side_cm', 'pivots_cm', 'amplitude_deg', 'centre_cm', 'bend_deg']
STEPS = round(steering.SECONDS / CONTROL_DT)


def sensitivity():
    rows = [BASE]
    for j in range(len(BASE)):
        for bound in (LOW, HIGH):
            row = BASE.copy()
            row[j] = bound[j]
            rows.append(row)
    return np.array(rows)


def candidates():
    # Assumed search ranges. Use a Latin hypercube plus a small set of reference settings.
    rng = np.random.default_rng(3939)
    n = 72
    lo = np.array([.78, .14, .555, .17, 1., .12, .62])
    hi = np.array([1.27, .275, .705, .49, 5.8, .375, 1.])
    u = np.stack([(rng.permutation(n) + .5) / n for _ in lo], axis=1)
    samples = lo + u * (hi - lo)
    samples[:, 6] /= samples[:, 2]  # convert steady gain to steady / oscillating
    refs = []
    for wave, steady in ((.625, .625), (.625, .8), (.625, .975), (.68, .68), (.68, .9)):
        for mu, pull in ((1., .4), (1., .25), (1.15, .35)):
            refs.append([mu, .21, wave, pull, 3., .25, steady / wave])
    # Test unattenuated mean steering at three drag levels on every shortlist.
    anchors = [[1., .21, .625, pull, 3., .25, 1 / .625] for pull in (.325, .35, .375)]
    return np.vstack((refs, samples, anchors))


def features(t, points):
    """Rest pose, six bend amplitudes and the 4 s pivot path in starting body coordinates."""
    a = points[0, 0] - points[0, -1]
    a /= np.linalg.norm(a)
    xy = (points - points[0].mean(axis=0)) @ np.array([[a[0], -a[1]], [a[1], a[0]]]) * 100
    axis = xy[:, 0] - xy[:, -1]
    yaw = np.degrees(np.unwrap(np.arctan2(axis[:, 1], axis[:, 0])))
    end = np.r_[yaw[-1] - yaw[0], xy[-1].mean(axis=0)]
    ticks = np.arange(1, STEPS + 1) * CONTROL_DT
    path = np.stack([np.interp(ticks, t, c) for c in xy.reshape(len(t), -1).T], axis=1)

    # Fundamental amplitude over the final two full gait cycles, before stopping.
    links = points[:, :-1] - points[:, 1:]
    directions = np.unwrap(np.arctan2(links[:, :, 1], links[:, :, 0]), axis=1)
    bends = -np.degrees(np.diff(directions, axis=1))
    hz = steering.GAIT['freq']
    grid = np.linspace(1 / hz, 3 / hz, 400, endpoint=False)
    phase = np.exp(2j * np.pi * hz * grid)
    samples = np.stack([np.interp(grid, t, b) for b in bends.T], axis=1)
    amplitude = np.abs(2 * (samples.T @ phase) / len(grid))
    return np.r_[end, amplitude, samples.mean(), path.ravel()]


@cache
def reference(key):
    folder = next(DATA.glob(f'20261228_{key}_steering_*'))
    result = load_table(folder / 'result.csv')
    wire = load_table(folder / 'tether.csv')
    angle = wire['wire_relative_deg']
    before = (wire['seconds'] <= 0) & np.isfinite(angle)
    raw = np.loadtxt(folder / 'points.csv', delimiter=',', skiprows=1)[:len(wire)]
    if (not result['complete'] or round(float(result['stop_s']) / CONTROL_DT) != STEPS
            or any(result[k] != x for k, x in steering.GAIT.items())):
        raise SystemExit(f'{key} needs a full three-cycle trial')
    if not before.any() or not np.isfinite(raw).all():
        raise SystemExit(f'{key} needs a starting angle and complete joint track')
    return (float(angle[before][0]), float(result['bias']),
            features(raw[:, 0], raw[:, 1:].reshape(-1, 8, 2)))


def simulate(task):
    key, row, seed = task
    mu, axle, wave, pull, gain, reach, ratio = row
    theta, bias, _ = reference(key)
    sim = ft.FloorTether(theta, gain, reach)
    settings = sim.randomizer.settings
    settings['friction'] = (mu, mu)
    for name, value, base in [('axle_friction', axle, BASE[1]), ('motor_gain', wave, BASE[2]),
                              ('tether_force', pull, BASE[3])]:
        settings[name] = tuple(x * (value / base) for x in RANDOMIZATION[name])
    sim.reset(np.random.default_rng(seed))
    # The CPG offset filter is linear. Scaling its input is equivalent to giving
    # the filtered steering term a separate servo gain here (no clipping at ±5°).
    p = steering.replay(sim, bias * ratio, steering.SECONDS)
    return features(np.arange(len(p)) * CONTROL_DT, p)


def residuals(pred, real):
    e = pred - real
    delta = e[10:].reshape(STEPS, 8, 2)
    path = np.sqrt(np.mean(np.sum(delta ** 2, axis=-1)))
    centre = np.sqrt(np.mean(np.sum(delta.mean(axis=1) ** 2, axis=-1)))
    amp = np.sqrt(np.mean(e[3:9] ** 2))
    return np.r_[np.abs(e[:3]), path, amp, centre, abs(e[9])]


def objective(errors):
    # Equal squared weights after scaling by the proposed endpoint tolerances,
    # 5 cm for the pivot path and the approximate 0.1 × 45° gain uncertainty.
    return np.mean((errors[:5] / [10., 5., 5., 5., 4.5]) ** 2)


def splits():
    yield 'all', ()
    for key in TRIALS:
        yield 'omit_' + key, (key,)
    for side, sign in [('upper', 1), ('lower', -1)]:
        yield 'omit_' + side, tuple(k for k in TRIALS if sign * reference(k)[0] > 0)


def calibrate(pool, output):
    models = candidates()
    stages = {'sensitivity': range(2000, 2008), 'screen': range(3000, 3006),
              'rank': range(4100, 4116), 'validate': range(5000, 5064)}
    checks = sensitivity()
    log = []

    @cache
    def evaluate(stage, i, key):
        row = checks[i] if stage == 'sensitivity' else models[i]
        seeds = stages[stage]
        tasks = [(key, row, seed) for seed in seeds]
        runs = np.array(list(pool.map(simulate, tasks)), dtype=np.float32)
        pred = np.median(runs, axis=0)
        _, _, real = reference(key)
        errors = residuals(pred, real)
        log.append([stage, i, key, *row, *real[:3], *pred[:3], *errors, objective(errors)])
        return objective(errors)

    for i, key in product(range(len(checks)), TRIALS):
        evaluate('sensitivity', i, key)
    shortlist_start = len(models) - 3
    validation = []
    for split, held in splits():
        train = [k for k in TRIALS if k not in held]

        def score(i, stage):
            return np.mean([evaluate(stage, i, k) for k in train])

        ranked = sorted(range(shortlist_start), key=lambda i: score(i, 'screen'))
        shortlist = ranked[:4] + list(range(shortlist_start, len(models)))
        best = min(shortlist, key=lambda i: score(i, 'rank'))
        print(split, best, models[best].round(4), flush=True)
        for key in held or TRIALS:
            evaluate('validate', 0, key)
            evaluate('validate', best, key)
            validation.append([split, key, best, *models[best]])
    save_table(output / 'splits.csv', ['split', 'trial', 'model', *PARAMS], validation)
    metrics = [p + m for p in ('real_', 'median_') for m in steering.METRICS]
    save_table(output / 'runs.csv', ['stage', 'model', 'trial', *PARAMS, *metrics, *ERRORS, 'loss'], log)


if __name__ == '__main__':
    output = new_folder('steering_fit')
    print(output, flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        calibrate(pool, output)
