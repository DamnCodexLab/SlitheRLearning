"""Fit the wheel axle friction to straight-line speeds measured on the real robot.

The measured CSV has one row per gait with columns freq (Hz), amp (deg),
phase (deg) and speed (cm/s). Each gait runs on an open floor with nominal
physics. The body centroid is measured over a window after the wave settles.
"""
import argparse
import csv

import numpy as np

from gait import CPG
from sim import Simulation

FRICTIONS = np.geomspace(5e-5, 2e-3, 17)  # N m, wheel on its axle


def sim_speed(sim, cpg, axles, friction, freq, amp, phase, settle=4., window=6.):
    sim.m.dof_frictionloss[axles] = friction
    sim.reset()
    cpg.reset()
    sim.set_pose((0.5, 0.5), 0., np.zeros(sim.n_joints))
    cpg.set_params(freq=freq, amp=amp, phase=phase, bias=0.)
    cpg.run(settle)
    start = sim.get_positions().mean(axis=0)
    cpg.run(window)
    return np.linalg.norm(sim.get_positions().mean(axis=0) - start) / window * 100


def calibrate(measured, model='snake_8'):
    with open(measured, newline='') as f:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
    real = np.array([row['speed'] for row in rows])
    sim = Simulation(model)
    cpg = CPG(sim)
    m = sim.m
    axles = [m.jnt_dofadr[j] for j in range(m.njnt) if '_wheel_' in m.joint(j).name]
    nominal = m.dof_frictionloss[axles].copy()
    speeds = np.array([[sim_speed(sim, cpg, axles, friction, row['freq'], row['amp'], row['phase'])
                        for row in rows] for friction in FRICTIONS])
    sim.m.dof_frictionloss[axles] = nominal
    sim.close()

    errors = np.sqrt(np.mean((speeds - real) ** 2, axis=1))
    best = int(np.argmin(errors))
    print('axle friction (N m)   RMSE (cm/s)')
    for friction, error in zip(FRICTIONS, errors):
        print(f'{friction:12.2e}  {error:12.2f}{"  <- best" if friction == FRICTIONS[best] else ""}')
    print(f'\nBest fit {FRICTIONS[best]:.2e} N m; model now uses {nominal.mean():.2e} N m')
    print('freq (Hz)  amp (deg)  phase (deg)  real (cm/s)  sim (cm/s)')
    for row, speed in zip(rows, speeds[best]):
        print(f"{row['freq']:9.2f}  {row['amp']:9.1f}  {row['phase']:11.1f}  {row['speed']:11.1f}  {speed:10.1f}")
    return FRICTIONS[best]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measured', help='CSV with columns freq, amp, phase, speed')
    parser.add_argument('--model', default='snake_8')
    calibrate(**vars(parser.parse_args()))
