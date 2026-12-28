"""Measure the cable direction in a recorded Mega steering trial.

The tail swings with the gait. Compare its instantaneous cable angle with a
trailing circular mean before using either to explain sideways drift. Write
tether.csv next to the recording, without opening the camera or the board.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from inference.tracker import RIB_MIDDLE
from inference.vision import Vision
from .bench import load_table, save_table
from .steering import REST


def wrap(degrees):
    return (degrees + 180) % 360 - 180


def bearing(image, joints, scale):
    """Bearing in the floor view, counterclockwise from right. NaN if ambiguous.

    All distances below are in cm. The thresholds are estimates for the
    Innomaker recordings, where the first part is dark and the sleeve is green.
    """
    # Search around the last joint, masking out the body, including the labels.
    radius = int(np.ceil(24 / scale))
    x0, y0 = np.maximum(0, np.rint(joints[-1]).astype(int) - radius)
    patch = image[y0:y0 + 2 * radius + 1, x0:x0 + 2 * radius + 1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(hsv, (0, 0, 0), (179, 255, 130))
    green = cv2.inRange(hsv, (42, 48, 38), (96, 255, 215))
    sleeve = cv2.inRange(hsv, (65, 38, 48), (96, 255, 222))
    mask = dark | green | sleeve
    local = joints - [x0, y0]
    cv2.polylines(mask, [np.rint(local).astype(np.int32)], False, 0, round(7.5 / scale))
    y, x = np.nonzero(mask)
    cx, cy = local[-1]
    distance = np.hypot(x - cx, y - cy) * scale
    angle = np.degrees(np.arctan2(cy - y, x - cx))

    # Vote once per 1 cm ring within 14 degrees of each candidate direction.
    keep = (distance >= 5) & (distance <= 16.5)
    keep &= (dark[y, x] > 0) | ((distance >= 12) & (green[y, x] > 0))
    r, a = distance[keep], angle[keep]
    bins = np.zeros((17, 360), np.uint8)
    bins[r.astype(int), np.rint(a).astype(int) % 360] = 1
    votes = cv2.dilate(np.tile(bins, (1, 3)), np.ones((1, 29), np.uint8))
    support = votes[:, 360:720].sum(axis=0)
    peak = support.argmax()
    score = int(support[peak])
    if score < 8:
        return np.nan
    offsets = wrap(np.flatnonzero(support == score) - peak)
    base = peak + np.median(offsets[abs(offsets) < 30])
    other = support[abs(wrap(np.arange(360) - base)) > 45].max()
    outer = (abs(wrap(a - base)) <= 18) & (abs(r - 15) <= 1.5)
    if other >= score - 1 or outer.sum() < 5:
        return np.nan
    ray = wrap(base + np.median(wrap(a[outer] - base)))

    # Check beyond the measurement ring to reject tape and drawn arrows.
    ok = (distance > 17) & (distance <= 23) & (abs(wrap(angle - ray)) < 22) & (sleeve[y, x] > 0)
    if ok.sum() < 8 or np.unique(distance[ok].astype(int)).size < 2:
        return np.nan
    return ray


def cycle_mean(seconds, degrees, freq):
    """Mean direction of valid samples from the last gait period, including now."""
    first = np.searchsorted(seconds, seconds - 1 / freq)
    vectors = np.exp(1j * np.deg2rad(degrees))
    sums = np.r_[0, np.nancumsum(vectors)]
    count = np.r_[0, np.cumsum(np.isfinite(degrees))]
    total = sums[1:] - sums[first]
    total[count[1:] == count[first]] = np.nan
    return np.rad2deg(np.angle(total))


def measure(folder):
    result = load_table(folder / 'result.csv')
    if not result['complete']:
        raise SystemExit('Incomplete steering trial')
    rows = np.loadtxt(folder / 'points.csv', delimiter=',', skiprows=1)
    # Match the measurement window even if the operator saved the video later.
    end = np.searchsorted(rows[:, 0], result['stop_s'] + REST)
    seconds = rows[:end + 1, 0]
    points = rows[:end + 1, 1:].reshape(-1, 8, 2)
    vision = Vision('Innomaker')
    # Undo the height correction in Vision.look to locate J8 on the video.
    foot = np.array(vision.tracker.camera[:2])
    px = foot + (vision.to_cm.to_px(100 * points) - foot) * vision.tracker.raised(RIB_MIDDLE)
    video = cv2.VideoCapture(str(folder / 'arena.mp4'))
    wire = np.full(len(seconds), np.nan)
    head = np.zeros(len(seconds), int)
    try:
        for i, joints in enumerate(px):
            ok, image = video.read()
            if not ok:
                raise SystemExit(f'Missing video frame {i}')
            if np.isfinite(joints).all():
                wire[i] = bearing(image, joints, vision.to_cm.scale)
                # Negative control. No tether is attached to J1.
                head[i] = np.isfinite(bearing(image, joints[::-1], vision.to_cm.scale))
    finally:
        video.release()

    dx, dy = (px[:, -1] - px[:, -2]).T
    tail = np.degrees(np.arctan2(-dy, dx))
    relative = wrap(wire - tail)
    mean = cycle_mean(seconds, relative, result['freq'])
    ahead = points[0, 0] - points[0, -1]
    left = np.array([-ahead[1], ahead[0]]) / np.linalg.norm(ahead)
    drift = (points - points[0]).mean(axis=1) @ left * 100
    save_table(folder / 'tether.csv',
               ['seconds', 'wire_floor_deg', 'tail_floor_deg', 'wire_relative_deg',
                'causal_cycle_deg', 'head_control', 'left_cm'],
               zip(seconds, wire, tail, relative, mean, head, drift))
    print(f'{folder.name}: cable in {np.isfinite(wire).sum()}/{len(wire)} frames, '
          f'{head.sum()} head detections, final drift {drift[-1]:+.1f} cm left')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Innomaker steering recording')
    measure(parser.parse_args().folder)
