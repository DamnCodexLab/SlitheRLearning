"""Check that the simulated snake crawls like the real one.

What: Runs a few fixed gaits on the robot, measures speed and turning from the
    video, and runs the same gaits in the simulation with several frictions.
Why:  This is the whole chain at once: mass, friction, servos and wheels. If the
    simulation crawls differently, a policy trained in it fails on the floor.
Goal: A table of real and simulated speeds, ideally within about 20 %. If another
    friction fits clearly better, change WHEEL_FRICTION in
    hardware/description/make_description.py and the ranges in
    training/sim/config.py. If no friction fits, look for another cause first:
    a pulling cable, weak power or a loose wheel.

Run from the repository root, with inference/arduino/cpg on the board and the camera
calibrated. Put the snake back at one end of the arena before every gait:
    python -m scripts.sysid.gait --camera C170 --port COM3
    python -m scripts.sysid.gait --compare scripts/sysid/data/<folder>/gaits.csv

Trust the hand measurements in README.md over this fit. Wheel-floor and axle
friction change the speed in similar ways, so speeds alone cannot separate them.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from .bench import Robot, film, find_snake, load_table, new_folder, save_table

# Hz, then degrees. The first one is known to move the robot.
GAITS = [dict(zip(('freq', 'amp', 'phase', 'bias'), gait)) for gait in (
    (2., 45., 45., 0.), (2., 30., 45., 0.), (1., 30., 45., 0.), (3., 30., 45., 0.),
    (2., 30., 75., 0.), (2., 30., 45., 10.), (2., 30., 45., -10.))]
SECONDS = 4.
SETTLE = 1.5  # ignore the start, in seconds


def motion(times, points, freq):
    """Speed (cm/s) and turn rate (deg/s), averaged over whole waves so the wiggling cancels."""
    wave = np.floor((times - times[0] - SETTLE) * freq)
    waves = range(int(wave.max()))  # the last one is incomplete
    center = np.array([np.nanmean(points[wave == w], axis=(0, 1)) for w in waves])
    along = np.array([np.nanmean(points[wave == w][:, 0] - points[wave == w][:, -1], axis=0) for w in waves])
    heading = np.unwrap(np.arctan2(along[:, 1], along[:, 0]))
    duration = (len(center) - 1) / freq
    return (np.linalg.norm(np.diff(center, axis=0), axis=1).sum() / duration * 100,
            np.degrees(heading[-1] - heading[0]) / duration)


def simulate(gait, floor, axle):
    """The same gait with another wheel-floor friction and axle friction (times the model's)."""
    from gait import CPG
    from sim import Simulation
    from sim.randomization import Randomization
    sim = Simulation()
    sim.m.geom('floor').friction[0] = 0.  # MuJoCo uses the larger of the two
    sim.m.geom_friction[sim.m.geom_contype != 0, 0] = floor
    sim.m.dof_frictionloss[Randomization(sim.m).axles] *= axle
    cpg, points = CPG(sim, **gait), []
    for _ in range(round(SECONDS / 0.02)):
        cpg.step()
        points.append(sim.get_positions())
    return motion(np.arange(len(points)) * 0.02, np.array(points), gait['freq'])


def measure(camera, port):
    folder, rows = new_folder('gait'), []
    for number, gait in enumerate(GAITS, 1):
        input(f'{number}/{len(GAITS)} {gait}\nPut the snake straight at the start, 1.5 m free ahead. Hands off, then press Enter: ')
        robot, part = Robot(port), folder / str(number)
        part.mkdir()

        def crawl():
            from gait import CPG
            robot.hold(np.zeros(robot.n_joints), 1.)
            CPG(robot, **gait).run(SECONDS)

        times, name = film(part, camera, crawl, robot.stop)
        points, _ = find_snake(part, name, times, smooth=False)
        crawling = times >= robot.sent[0][0] + 1.
        rows.append([*gait.values(), *motion(times[crawling], points[crawling], gait['freq'])])
        print(f'    {rows[-1][-2]:.1f} cm/s, {rows[-1][-1]:.0f} deg/s')
        if robot.board:
            robot.board.close()
    save_table(folder / 'gaits.csv', [*GAITS[0], 'speed', 'turn'], rows)
    return folder / 'gaits.csv'


def compare(path):
    real = load_table(path)
    gaits = [{name: row[name] for name in GAITS[0]} for row in real]

    def run(floor, axle):
        return np.array([simulate(gait, floor, axle) for gait in gaits])

    model = run(1., 1.)
    frictions = list(product((0.6, 0.8, 1., 1.2), (0.5, 1., 1.5, 2.)))
    results = [run(*friction) for friction in frictions]
    misses = [np.sqrt(np.mean((result[:, 0] - real['speed']) ** 2)) for result in results]
    best = int(np.argmin(misses))
    print('                          robot             model now         best friction')
    print('  Hz  amp phase bias   cm/s   deg/s      cm/s   deg/s      cm/s   deg/s')
    for gait, row, now, fitted in zip(gaits, real, model, results[best]):
        print('{freq:4.1f} {amp:4.0f} {phase:5.0f} {bias:4.0f}'.format(**gait)
              + ''.join(f'  {speed:5.1f}  {turn:6.0f}   ' for speed, turn in ((row['speed'], row['turn']), now, fitted)))
    print(f"\nSpeed error now: {np.sqrt(np.mean((model[:, 0] - real['speed']) ** 2)):.1f} cm/s")
    print(f'Best: {misses[best]:.1f} cm/s with wheel-floor friction {frictions[best][0]} '
          f'and {frictions[best][1]} x WHEEL_FRICTION')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', default='0', help='index or part of the name')
    parser.add_argument('--port', help='for example COM3; without it nothing moves')
    parser.add_argument('--compare', type=Path, metavar='GAITS.CSV', help='repeat the comparison of a recording')
    args = parser.parse_args()
    compare(args.compare or measure(args.camera, args.port))
