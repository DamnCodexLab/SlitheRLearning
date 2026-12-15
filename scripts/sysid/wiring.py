"""Check that every servo is plugged into the right pin and turns the right way.

What: Moves one joint at a time, head to tail, 20 degrees left and then right.
Why:  The policy speaks in "joint 1 at the head, positive is left". One swapped
    plug or mirrored servo makes every gait wrong, and it is hard to see while
    all eight move.
Goal: You saw eight joints move in order from head to tail, each one first to the
    left. If not, fix SERVO_PIN, SIGN or TRIM_DEG in
    inference/arduino/policy_servo/policy_servo.ino and upload it again.

Needed after touching the servos or their cables. Run from the repository root:
    python -m scripts.sysid.wiring --port COM3
"""
import argparse

import numpy as np

from .bench import Robot

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', required=True, help='for example COM3')
    robot = Robot(parser.parse_args().port)
    input('Every joint will move 20 degrees to both sides. Ctrl+C stops. Press Enter: ')
    for joint in range(1, robot.n_joints + 1):
        for angle, side in ((20., 'LEFT, seen from above and looking forward'), (-20., 'right'), (0., 'straight')):
            print(f'Joint {joint}: the part ahead of it turns {side}')
            angles = np.zeros(robot.n_joints)
            angles[joint - 1] = angle
            robot.hold(angles, 1.5)
