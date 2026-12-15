"""Measure how late, how fast and how far a real servo turns.

What: Swings one joint back and forth, films two printed markers next to it and
    reads the joint angle from the video. Then does the same in the simulation.
Why:  Training assumes a delay of 0-60 ms and the datasheet's 600 deg/s. Neither
    was measured. A policy trained with the wrong values steers too late.
Goal: Three numbers per joint, next to the simulation's: delay, speed and gain.
    If they differ, change motor_delay and motor_gain in training/sim/config.py
    and SERVO_VELOCITY in hardware/description/make_description.py.

Run from the repository root, with inference/arduino/cpg on the board and the camera
straight above the joint:
    python -m scripts.sysid.servo --markers                       # print markers.png at 100 %
    python -m scripts.sysid.servo --joint 4 --camera C170 --port COM3
    python -m scripts.sysid.servo --analyze scripts/sysid/data/<folder>

Stick marker 0 on the module behind the joint (tail side) and marker 1 on the
one in front, tops pointing the same way. Leave the snake on its wheels. Measure
a joint near the head, one in the middle and one near the tail.

The delay includes the camera's own latency, so it is an upper limit. At 30
frames per second it is good to about 10 ms. Compare the speed with the
simulation's line, not with the datasheet: short swings never reach top speed.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .bench import Robot, film, frames, load_table, new_folder, save_table

SWING = [25., -25.] * 6  # degrees, one after the other
HOLD = 1.                # seconds at each


def marker_angles(folder):
    """Joint angle in degrees for every frame; NaN where a marker is hidden."""
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    angles = []
    for frame in frames(folder):
        corners, ids, _ = detector.detectMarkers(frame)
        top = {}  # direction of each marker's top edge
        for i, corner in zip(np.ravel(ids) if ids is not None else (), corners):
            right = corner[0][1] - corner[0][0]
            top[i] = np.arctan2(-right[1], right[0])  # image y points down
        angles.append(top[1] - top[0] if {0, 1} <= top.keys() else np.nan)
    return np.degrees((np.array(angles) + np.pi) % (2 * np.pi) - np.pi)


def response(command_times, commands, times, angles):
    """Delay (s), speed (deg/s) and gain that best describe all swings together."""
    swings = []
    for i in np.flatnonzero(np.diff(commands)) + 1:
        t = times - command_times[i]
        before, after = (t > -0.3) & (t <= 0), (t > HOLD - 0.4) & (t < HOLD)
        start, end = np.nanmean(angles[before]), np.nanmean(angles[after])
        moving = (t > 0) & (t < 0.5) & np.isfinite(angles)
        swings.append((t[moving], (angles[moving] - start) * np.sign(end - start), abs(end - start),
                       (end - start) / (commands[i] - commands[i - 1])))

    def error(delay, speed):
        return sum(np.sum((np.clip(speed * (t - delay), 0, size) - turned) ** 2)
                   for t, turned, size, _ in swings)

    _, delay, speed = min((error(delay, speed), delay, speed)
                          for delay in np.arange(0, 0.3, 0.002) for speed in np.arange(50, 1000, 10))
    return delay, speed, np.mean([gain for *_, gain in swings])


def simulate(joint, command_times, commands):
    """The same commands on the nominal model."""
    from sim import Simulation
    sim = Simulation()
    angles, targets = [], np.zeros(sim.n_joints)
    for command in commands:
        angles.append(np.degrees(sim.d.qpos[sim.m.jnt_qposadr[sim.joints[joint - 1]]]))
        targets[joint - 1] = command
        sim.set_joints(targets)
        sim.step(0.02)
    return response(command_times, commands, command_times, np.array(angles))


def measure(joint, camera, port):
    robot, folder = Robot(port), new_folder(f'servo_{joint}')
    angles = np.zeros(robot.n_joints)

    def swing():
        robot.hold(angles, 1.)
        for angle in SWING:
            angles[joint - 1] = angle
            robot.hold(angles, HOLD)

    input(f'Joint {joint} will swing 25 degrees to both sides. Hands off, then press Enter: ')
    times, _ = film(folder, camera, swing, robot.stop)
    sent = np.array(robot.sent)
    save_table(folder / 'commands.csv', ['time', 'angle'], sent[:, [0, joint]])
    save_table(folder / 'angles.csv', ['time', 'angle'], zip(times, marker_angles(folder)))
    return folder


def analyze(folder):
    joint = int(folder.name.rsplit('_', 1)[1])
    commands, measured = load_table(folder / 'commands.csv'), load_table(folder / 'angles.csv')
    print(f"Joint {joint}: markers seen in {np.mean(np.isfinite(measured['angle'])):.0%} of the frames")
    print('              delay   speed      gain')
    for name, (delay, speed, gain) in (
            ('robot', response(commands['time'], commands['angle'], measured['time'], measured['angle'])),
            ('simulation', simulate(joint, np.arange(len(commands)) * 0.02, commands['angle']))):
        print(f'{name:11s} {delay * 1000:4.0f} ms  {speed:3.0f} deg/s  {gain:.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--markers', action='store_true', help='write markers.png and stop')
    parser.add_argument('--joint', type=int, default=4, choices=range(1, 9), help='1 is closest to the head')
    parser.add_argument('--camera', default='0', help='index or part of the name')
    parser.add_argument('--port', help='for example COM3; without it nothing moves')
    parser.add_argument('--analyze', type=Path, metavar='FOLDER', help='repeat the analysis of a recording')
    args = parser.parse_args()
    if args.markers:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        sheet = [cv2.copyMakeBorder(cv2.aruco.generateImageMarker(dictionary, i, 236), 60, 60, 60, 60,
                                    cv2.BORDER_CONSTANT, value=255) for i in (0, 1)]
        cv2.imwrite('markers.png', np.hstack(sheet))  # 20 mm each at 300 dpi
    else:
        analyze(args.analyze or measure(args.joint, args.camera, args.port))
