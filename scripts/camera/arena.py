"""Tell the robot's camera where the arena is.

What: Finds the outer tape rectangle and the lines inside it, shows the arena
    from above with the snake the tracker finds, and saves it all when you agree.
Why:  inference/ only sees pixels. This file turns them into metres. A camera
    that was moved without calibrating again puts the snake in the wrong place.
Goal: inference/calibration/arena.json. Before saving, check in the window that
    the red border lies on the outer tape, the lines lie on the inner tape and the
    numbers 1 to 8 sit on the snake, 1 at the head. The printed distance between
    these lines and the map the policy was trained on should be below about 2 cm;
    otherwise move the tape, or change training/envs/config.py and train again.

Run from the repository root after moving the camera. Keep people out of the
arena for the first 3 seconds; the snake may lie in it:
    python -m scripts.camera.arena --camera Innomaker

Keys, all in the one window:
    s  save and quit           q  quit without saving
    d  find the tape again     c  click the 4 outer corners yourself, in any order
    k  click the snake, if the tracker follows something else
    y  click the red tape on its head, if head and tail are swapped
"""
import argparse
import json
import time

import cv2
import numpy as np

from inference.policy import ARENA_SIZE, LINES
from inference.tracker import PxToReal, SnakeTracker
from inference.vision import CALIBRATION, find_lens, flat_size, flatten, open_camera, refine_quad
from .tape import consensus_quad, find_rectangles, find_segments, order_corners

REAL = (ARENA_SIZE * 100).tolist()  # cm
SIZE = flat_size(REAL)
TO_CM = PxToReal(SIZE, REAL)


def watch(read, seconds=3.):
    """Corners most pictures agree on (or None), and some of the pictures."""
    found, pictures, end = [], [], time.time() + seconds
    while time.time() < end:
        picture = read()
        pictures.append(picture)
        found += find_rectangles(picture)[:1]
    return consensus_quad(found)[0], pictures[::max(1, len(pictures) // 20)]


def inner_lines(pictures, corners, tracker):
    """Lines in the top view, the four sides first. The median picture hides moving people."""
    top = np.median([flatten(picture, corners, SIZE) for picture in pictures], axis=0).astype(np.uint8)
    return find_segments(top, exclude=tracker.segment(top))


def compare_with_map(lines):
    """Print every inner line next to the closest one the policy was trained on."""
    for line in lines[4:]:
        ends = TO_CM(line)
        off, closest = min((max(np.linalg.norm(ends - order, axis=1)), i + 1)
                           for i, known in enumerate(LINES * 100) for order in (known, known[::-1]))
        print(f'  ({ends[0][0]:5.1f}, {ends[0][1]:5.1f}) to ({ends[1][0]:5.1f}, {ends[1][1]:5.1f}) cm: '
              f'{off:.1f} cm from line S{closest} of the training map')


def main(camera):
    capture, name = open_camera(camera)
    lens, tracker = find_lens(name), SnakeTracker()
    tracker.cm_per_px = TO_CM.scale
    corners, lines, clicks, colours, clicking = None, [], [], {}, None
    print(f'Camera {name}, lens: {lens.tag() if lens else "none"}')

    def read():
        ok, picture = capture.read()
        if not ok:
            raise SystemExit('The camera stopped')
        return lens.undistort(picture) if lens else picture

    def measure(chosen=None):
        nonlocal corners, lines
        print('Looking for the tape, keep the arena clear...')
        found, pictures = watch(read)
        corners = chosen if chosen is not None else found
        if corners is None:
            print('Outer border not found. Press c and click its corners.')
            return
        tracker.reset()
        lines = inner_lines(pictures, corners, tracker)
        tracker.tape_segments = lines
        print(f'Found {len(lines) - 4} lines inside the border:')
        compare_with_map(lines)

    cv2.namedWindow('arena')
    cv2.setMouseCallback('arena', lambda event, x, y, *_: clicks.append((x, y))
                         if event == cv2.EVENT_LBUTTONDOWN else None)
    for _ in range(15):  # the first pictures are dark
        read()
    measure()
    try:
        while True:
            picture = read()
            if clicking == 'corners' or corners is None:
                scale = 1280 / picture.shape[1]
                view = cv2.resize(picture, None, fx=scale, fy=scale)
                for x, y in clicks:
                    cv2.circle(view, (x, y), 5, (0, 0, 255), -1)
                if clicking and len(clicks) == 4:
                    rough = order_corners(np.array(clicks) / scale)
                    snapped, why = refine_quad(picture, rough, reach=60.)
                    print(f'Using the clicked corners: {why}' if snapped is None else 'Moved the corners onto the tape')
                    clicking = None
                    measure(rough if snapped is None else snapped)
                    clicks.clear()
                    continue
            else:
                top = flatten(picture, corners, SIZE)
                if clicking and clicks:
                    if clicking == 'snake':
                        tracker.set_color_from_patch(top, *clicks[-1])
                        colours.update(hsv_lo=tracker.hsv_lo, hsv_hi=tracker.hsv_hi)
                    else:
                        tracker.set_marker_from_patch(top, *clicks[-1])
                        colours.update(marker_ranges=tracker.marker_ranges)
                    clicking = None
                    clicks.clear()
                view = top.copy()
                for i, line in enumerate(lines):
                    cv2.line(view, *line.astype(int).tolist(), (0, 0, 255) if i < 4 else (255, 255, 0), 2)
                tracker.draw(view, tracker.update(top, time.perf_counter()), TO_CM, 'cm')
            text = f'click: {clicking}' if clicking else 's save  q quit  d find tape  c corners  k snake  y head tape'
            cv2.putText(view, text, (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow('arena', view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('c'), ord('k'), ord('y')):
                clicking = {ord('c'): 'corners', ord('k'): 'snake', ord('y'): 'red head tape'}[key]
                clicks.clear()
            if key == ord('d'):
                clicking = None
                measure()
            if key == ord('q'):
                return
            if key == ord('s') and corners is not None:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    data = dict(saved=time.strftime('%Y-%m-%d %H:%M:%S'), corners=np.round(corners, 2).tolist(), real=REAL,
                lens=lens.tag() if lens else '', colours=colours,
                segments=[dict(p1=p1, p2=p2) for p1, p2 in (TO_CM(line).round(2).tolist() for line in lines)])
    (CALIBRATION / 'arena.json').write_text(json.dumps(data, indent=2, default=float))
    print(f'Saved {CALIBRATION / "arena.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', default='0', help='index or part of the name')
    main(**vars(parser.parse_args()))
