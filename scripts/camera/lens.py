"""Measure how much a wide-angle camera bends straight lines.

What: Films the empty arena for two seconds, finds its tape border and computes
    the lens distortion that makes the four sides straight again.
Why:  Both the arena calibration and the snake's position assume that straight
    tape looks straight. With our wide-angle camera it bulges by several pixels,
    which would shift the snake by centimetres.
Goal: inference/calibration/lens_<name>.json, with a remaining error of about
    1 pixel. Open the before/after picture lens_check.jpg: in its right half the
    tape must look straight, also the inner lines.

Needed once per camera model. Run from the repository root, then calibrate the
arena again with arena.py:
    python -m scripts.camera.lens --camera Innomaker
    python -m scripts.camera.lens --camera Innomaker --click   # border not found

The inner tape lines are not used for the fit. The present innomaker file was
fitted to the inner and outer rectangle together, so keep it unless the camera
or its resolution changes.
"""
import argparse
import json
import time

import cv2
import numpy as np

from inference.vision import CALIBRATION, Lens, camera_matrix, open_camera, side_points, tape_mask
from .tape import find_rectangles, order_corners


def empty_arena(capture, seconds=2.):
    """Median picture, so people walking by disappear."""
    for _ in range(15):  # the first pictures are dark
        capture.read()
    pictures, end = [], time.time() + seconds
    while time.time() < end:
        pictures.append(capture.read()[1])
    return np.median(pictures[::max(1, len(pictures) // 15)], axis=0).astype(np.uint8)


def click_corners(picture):
    corners, scale = [], min(1., 1280 / picture.shape[1])
    title = 'Click the 4 outer corners'
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, lambda event, x, y, *_: corners.append((x / scale, y / scale))
                         if event == cv2.EVENT_LBUTTONDOWN else None)
    while len(corners) < 4:
        view = cv2.resize(picture, None, fx=scale, fy=scale)
        for x, y in corners:
            cv2.circle(view, (int(x * scale), int(y * scale)), 5, (0, 0, 255), -1)
        cv2.imshow(title, view)
        cv2.waitKey(20)
    cv2.destroyAllWindows()
    return np.array(corners, np.float32)


def bend(sides, K, k1, k2):
    """Distance of every tape point from the straight line through its side, in pixels."""
    errors = []
    for points in sides:
        straight = cv2.undistortPoints(points.reshape(-1, 1, 2), K, np.array([k1, k2, 0, 0, 0]), P=K).reshape(-1, 2)
        centered = straight - straight.mean(axis=0)
        errors.append(centered @ np.linalg.svd(centered, full_matrices=False)[2][1])
    return np.concatenate(errors)


def fit(sides, K):
    """k1 and k2 that straighten all sides: try a grid, then finer ones around the best."""
    best, reach = np.array([-0.2, 0.1]), 0.4
    while reach > 1e-5:
        steps = np.linspace(-reach, reach, 9)
        best = min((best + [a, b] for a in steps for b in steps), key=lambda k: np.sum(bend(sides, K, *k) ** 2))
        reach /= 2
    return best


def main(camera, name, click, out_scale):
    capture, full_name = open_camera(camera)
    picture = empty_arena(capture)
    capture.release()
    rectangles = find_rectangles(picture)
    if click:
        corners = click_corners(picture)
    elif rectangles:
        corners = rectangles[0]['quad']
    else:
        raise SystemExit('Outer border not found. Run again with --click.')
    corners = order_corners(corners).astype(float)

    height, width = picture.shape[:2]
    f, cx, cy = 0.6 * width, (width - 1) / 2, (height - 1) / 2
    K, mask = camera_matrix((width, height), f, cx, cy), tape_mask(picture)
    sides = [side_points(mask, corners[i], corners[(i + 1) % 4]) for i in range(4)]
    sides = [side for side in sides if len(side) >= 20]
    if len(sides) < 2:
        raise SystemExit('Too little of the border is visible.')
    k1, k2 = fit(sides, K)
    before, after = (np.sqrt(np.mean(bend(sides, K, *k) ** 2)) for k in ((0., 0.), (k1, k2)))

    name = (name or full_name.split('-')[0].split()[0]).lower()
    data = dict(name=name, camera=full_name, saved=time.strftime('%Y-%m-%d %H:%M:%S'), size=[width, height],
                f=f, k1=round(k1, 5), k2=round(k2, 5), cx=cx, cy=cy, out_scale=out_scale,
                rms_before_px=round(before, 2), rms_after_px=round(after, 2))
    (CALIBRATION / f'lens_{name}.json').write_text(json.dumps(data, indent=2))
    cv2.imwrite('lens_check.jpg', np.hstack([picture, Lens(data).undistort(picture)])[::2, ::2])
    print(f'{full_name}: the sides were {before:.1f} pixels off a straight line, now {after:.1f}')
    print(f'Saved {CALIBRATION / f"lens_{name}.json"}. Check lens_check.jpg, then run scripts.camera.arena.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', default='0', help='index or part of the name')
    parser.add_argument('--name', help="part of the camera's name this lens belongs to; default: its first word")
    parser.add_argument('--click', action='store_true', help='click the corners instead of detecting them')
    parser.add_argument('--out-scale', type=float, default=0.92, help='zoom out so the corners still fit')
    main(**vars(parser.parse_args()))
