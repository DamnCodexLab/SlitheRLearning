"""Measure how much the recognized snake jitters and how often it is lost.

What: Films the snake lying still and runs the robot's own tracker on the video.
Why:  Training adds made-up recognition errors: 5 mm, 3 degrees and 5 % lost
    frames. If the real ones are larger, the policy has never seen such input.
Goal: The measured values in the form of RECOGNITION in training/sim/config.py,
    ready to copy. Use them as the minimum: a moving snake is harder to track.

Run from the repository root after calibrating the camera. Nothing moves:
    python -m scripts.sysid.recognition --camera C170

Repeat with the snake in the middle and near the edges of the arena. The delay
cannot be measured this way; servo.py gives an upper limit for it.
"""
import argparse
import threading

import numpy as np

from .bench import film, find_snake, new_folder, save_table

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', default='0', help='index or part of the name')
    parser.add_argument('--seconds', type=float, default=10.)
    args = parser.parse_args()

    folder, stop = new_folder('recognition'), threading.Event()
    times = film(folder, args.camera, lambda: stop.wait(args.seconds), stop)
    points, heads = find_snake(folder, args.camera, times, smooth=True)
    save_table(folder / 'track.csv', ['time', 'head'] + [f'{axis}{i}' for i in range(1, 9) for axis in 'xy'],
               np.column_stack([times, heads, points.reshape(-1, 16)]))

    noise = np.nanmean(np.nanstd(points, axis=0)) / 100
    turn = np.angle(np.exp(1j * (heads - heads[np.isfinite(heads)][0])))
    print(f'{len(times)} frames, {(len(times) - 1) / np.ptp(times):.0f} per second')
    print('Measured values for RECOGNITION in training/sim/config.py:')
    print(f'    noise={noise:.4f},')
    print(f'    heading_noise=np.deg2rad({np.degrees(np.nanstd(turn)):.1f}),')
    print(f'    drop={np.mean(np.isnan(heads)):.2f},')
