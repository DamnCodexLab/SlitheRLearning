"""Compare the nine 2026-12-26 Mega gaits with randomized training physics.

Replay the exact commands so a change to the simulator can be checked without
another floor test. Report signed speeds, net turns and errors against the videos.
Run from the repo root with python -m scripts.sysid.replay path/to/gaits.h.
"""
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from training.sim import Simulation

# sim_to_real_notes.md section 6.3, cm/s and degrees left over six seconds.
# Gait 1 had inconsistent cable handling, so exclude it from the error.
REAL = np.array([[21., 65.], [7., 46.], [12.6, 82.], [10.3, 29.],
                 [12.6, 86.], [16.4, 131.], [3., -27.], [3.9, -22.]])


def commands(header):
    rows = re.findall(r'\{(\d+(?:,\s*\d+){7})\}', header.read_text())
    pulses = np.array([np.fromstring(row, sep=',') for row in rows]).reshape(9, 300, 8)
    # gaits.ino starts centered and limits each 20 ms tick to 133 us.
    current = np.full((9, 8), 1500.)
    for frame in pulses.transpose(1, 0, 2):
        current += np.clip(frame - current, -133, 133)
        frame[:] = current
    return (pulses - 1500.) * (180. / 2000.)


def replay(angles, seed):
    sim = Simulation(randomize=True)
    sim.reset(np.random.default_rng(seed))
    points = [sim.get_positions()]
    for target in angles:
        sim.set_joints(target)
        sim.step(0.02)
        points.append(sim.get_positions())

    xy = np.array(points) * 100
    center = xy.mean(axis=1)
    axis = xy[:, 0] - xy[:, -1]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    # Project each full second of travel on the mean body direction after startup.
    speeds = []
    for start in range(50, 300, 50):
        direction = axis[start:start + 50].mean(axis=0)
        speeds.append((center[start + 50] - center[start]) @ direction / np.linalg.norm(direction))
    yaw = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    return np.mean(speeds), np.degrees(yaw[-1] - yaw[0])


if __name__ == '__main__':
    gaits = commands(Path(sys.argv[1]))
    seeds = range(100, 120)  # fixed comparison set
    with Pool(4) as pool:
        results = pool.starmap(replay, [(gait, seed) for gait in gaits[1:] for seed in seeds])
    means = np.array(results).reshape(len(REAL), len(seeds), 2).mean(axis=1)
    print('Gait   speed (real/sim cm/s)   turn (real/sim deg)')
    for i, ((speed, turn), (v, angle)) in enumerate(zip(REAL, means), 2):
        print(f'{i:4}       {speed:5.1f} / {v:5.1f}         {turn:6.1f} / {angle:6.1f}')
    error = np.abs(means - REAL).mean(axis=0)
    print(f'Mean absolute error: {error[0]:.2f} cm/s, {error[1]:.2f} deg')
