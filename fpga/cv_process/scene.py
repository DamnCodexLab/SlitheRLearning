"""Made-up camera pictures of the snake, for test_cv.py.

What: draw the snake of the CAD on the course as the calibrated camera would see it.
Why: there are no recordings in this repository, and the circuit needs pictures to be tested on.
Goal: a JPEG as the camera sends it, and where the eight joints in it really are.

Colours are the ones measured on the real floor (inference/README.md, inference/tracker.py).
Real light, hands and cable heaps are missing, so this says nothing about how often the real
snake is found.
"""
import cv2
import numpy as np

from fpga.cv_process.export import ARENA, LINES

GREEN, DARK, RED, TAPE, FLOOR = (95, 130, 40), (45, 42, 40), (70, 60, 200), (40, 38, 38), (176, 174, 172)  # BGR
PITCH, AHEAD, HALF_WIDTH, HALF_THICK, TOP = 4.875, 0.875, 2.46, 1.375, 6.


def pose(rng, amplitude=None):
    """Joints in cm, 8 x 2, head first, and the directions of the 9 modules, head first."""
    phase, lag = rng.uniform(0, 2 * np.pi), np.deg2rad(rng.uniform(25, 35))
    amplitude = rng.uniform(20, 50) if amplitude is None else amplitude
    bend = np.deg2rad(0.625 * np.clip(amplitude * np.sin(phase - lag * np.arange(8)) + rng.uniform(-25, 25), -55, 55))
    while True:
        direction = np.append(np.cumsum(bend[::-1])[::-1], 0.) + rng.uniform(-np.pi, np.pi)
        steps = PITCH * np.column_stack((np.cos(direction[1:8]), np.sin(direction[1:8])))
        joints = np.vstack((np.cumsum(steps[::-1], 0)[::-1], np.zeros(2)))
        joints += rng.uniform((15, 15), 100 * np.array(ARENA) - 15) - joints.mean(0)
        if np.all(joints > 8) and np.all(joints < 100 * np.array(ARENA) - 8):
            return joints, direction


def box(at, direction, back, front, half, low, high):
    """Its four sides and the top, as corners in cm."""
    along = np.array([np.cos(direction), np.sin(direction)])
    side = np.array([-along[1], along[0]])
    ring = [at + a * along + b * side for a, b in ((back, -half), (front, -half), (front, half), (back, half))]
    for i in range(4):
        yield [(*ring[i], low), (*ring[(i + 1) % 4], low), (*ring[(i + 1) % 4], high), (*ring[i], high)]
    yield [(*p, high) for p in ring]


def draw(camera, joints, direction, rng):
    """The camera picture, 1080 x 1920 x 3."""
    picture = np.empty((1080, 1920, 3), np.uint8)
    picture[:] = FLOOR

    def fill(corners, colour):
        corners = np.asarray(corners, float)       # straight edges bend in the lens
        edge = np.concatenate([np.linspace(a, b, 8, endpoint=False) for a, b in zip(corners, np.roll(corners, -1, 0))])
        cv2.fillPoly(picture, [np.int32(np.rint(camera.pixel(edge) * 16))], colour, cv2.LINE_AA, 4)
    w, h = 100 * np.array(ARENA)
    for a, b in [*(100 * np.array(LINES)), *np.array([[[0, 0], [w, 0]], [[w, 0], [w, h]], [[w, h], [0, h]], [[0, h], [0, 0]]])]:
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        fill([(*p, 0.) for p in (a - d - n, b + d - n, b + d + n, a - d + n)], TAPE)
    # The tether cable: a thin green wire behind the tail.
    back = joints[-1] - joints[-2]
    wire = joints[-1] + np.outer(np.arange(2, 40), back / np.linalg.norm(back))
    wire += np.outer(np.cumsum(np.cumsum(rng.normal(0, 0.03, 38))), [-back[1], back[0]]) / np.linalg.norm(back)
    cv2.polylines(picture, [np.int32(camera.pixel(np.column_stack((wire, np.ones(38)))))], False, GREEN, 3, cv2.LINE_AA)
    parts = []
    for i in range(8):
        parts += [(p, DARK) for p in box(joints[i], direction[i + 1], -PITCH, 0, 1.2, 1., 4.5)]
        parts += [(p, GREEN) for p in box(joints[i], direction[i], AHEAD - HALF_THICK, AHEAD + HALF_THICK, HALF_WIDTH, .3, TOP)]
    parts += [(p, DARK) for p in box(joints[0], direction[0], AHEAD + HALF_THICK, 5., 1.5, 1., 4.5)]
    parts += [(list(box(joints[0], direction[0], 0.2, 1.6, 0.8, 0, TOP + .05))[-1], RED)]
    eye = np.array([*camera.foot, camera.height])
    for corners, colour in sorted(parts, key=lambda part: -np.linalg.norm(np.mean(part[0], 0) - eye)):
        shade = 1. if np.ptp([c[2] for c in corners]) == 0 else 0.8
        fill(corners, tuple(shade * c for c in colour))
    light = 1 + 0.12 * np.linspace(-1, 1, 1920)[None, :, None]
    noise = rng.normal(0, 3, picture.shape)
    return np.clip(cv2.GaussianBlur(picture, (3, 3), 0) * light + noise, 0, 255).astype(np.uint8)


def jpeg(picture):
    """As the camera sends it: baseline, 4:2:2."""
    done, data = cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, 85, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                                cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422])
    assert done
    return data.tobytes()


def strip(data):
    """What fpga/ethernet/sender.cpp sends of a JPEG: both tables and the coded data."""
    out, at = bytearray(128), 2
    while data[at + 1] != 0xDA:
        size = data[at + 2] << 8 | data[at + 3]
        if data[at + 1] == 0xDB:
            for p in range(at + 4, at + 2 + size, 65):
                out[64 * data[p]:64 * data[p] + 64] = data[p + 1:p + 65]
        at += 2 + size
    at += 2 + (data[at + 2] << 8 | data[at + 3])
    out += data[at:data.rindex(b'\xff\xd9')].replace(b'\xff\x00', b'\xff')
    return bytes(out) + bytes(-(len(out) + 8) % 1024 + 8)


def cells(picture, table):
    """What pixels.sv makes of a decoded picture: green, red and disc, as bits of 320 x 512 cells.
    table: export.node_table."""
    p = picture.astype(int)
    p = (p[:, ::2] + p[:, 1::2] + 1) >> 1
    b, g, r = p[..., 0], p[..., 1], p[..., 2]
    high, d = p.max(-1), np.ptp(p, -1)
    green = np.where(g == high, 15 * (b - r) >= -11 * d, 3 * (r - g) <= -2 * d) & (r != high) & (17 * d >= 4 * high) & (high >= 30)
    red = (r == high) & (20 * (g - b) <= 7 * d) & (20 * (g - b) >= -11 * d) & (17 * d >= 5 * high) & (high >= 140)
    disc = (r == high) & (5 * (g - b) >= 2 * d) & (5 * (g - b) <= 4 * d) & (17 * d >= 6 * high) & (high >= 120)

    def between(a, b, part):
        return a + ((b - a) * part + 16 >> 5)
    line, pair = np.mgrid[:1080, :960]
    i, j, fi, fj = pair >> 4, line >> 5, ((pair & 15) << 1)[..., None], (line & 31)[..., None]
    at = between(between(table[j, i], table[j, i + 1], fi), between(table[j + 1, i], table[j + 1, i + 1], fi), fj)
    x, y = np.moveaxis(at, -1, 0)
    inside = (x >= 0) & (x < 512 * 32) & (y >= 0) & (y < 320 * 32)
    out = []
    for seen in (green & inside, red & inside, disc & inside):
        plane = np.zeros((320, 512), bool)
        plane[y[seen] >> 5, x[seen] >> 5] = True
        out.append(np.packbits(plane, axis=1, bitorder='little'))
    return out
