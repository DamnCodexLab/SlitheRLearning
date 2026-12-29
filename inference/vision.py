"""Camera picture -> where the snake is, in arena metres.

open_camera opens the camera. Vision undoes the lens distortion, flattens the
arena into a top view and runs the tracker on it. It needs the files in
calibration/, which scripts/camera/ writes.
"""
import json
import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .tracker import PxToReal, SnakeTracker

CALIBRATION = Path(__file__).with_name('calibration')
FLAT_WIDTH = 800     # pixels of the arena's long side in the top view; the tracker is tuned for this
# cm of floor the top view shows around the border. The body stands some cm high and so shows
# 3-5 cm further out than it is at the far border, and the tracker drops what touches the
# picture's edge: with the edge 6 cm beyond the snake it was found in 84 % of the pictures,
# at 10 cm in 99 % (61 recordings, 2026-12-28). 20 is assumed: the snake may also reach over
# the border as long as its centre is inside.
MARGIN = 20.
FLOOR = (170, 170, 170)  # painted where the camera sees no floor. Assumed; the floor is 154-221.
FOLLOW_SECONDS = 1.  # how often to correct a slowly drifting camera
MAX_DRIFT = 30.      # pixels; a larger jump is a mistake


class Snake(NamedTuple):
    points: np.ndarray  # servo axes head first, 8 x 2, in metres from the bottom-left corner
    head: np.ndarray    # direction the head module faces, a unit vector


# ---------------------------------------------------------------- camera
def list_cameras() -> list[str]:
    """Camera names in the order OpenCV's DirectShow backend numbers them."""
    if sys.platform == "win32":
        try:
            from pygrabber.dshow_graph import FilterGraph
            return FilterGraph().get_input_devices()
        except ImportError:
            pass
    # Fallback: probe indices without names.
    names = []
    for i in range(8):
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            break
        names.append(f"camera {i}")
        cap.release()
    return names


COMPRESSED = {"MJPG", "H264", "HEVC", "H265"}


def best_mode(index: int) -> tuple[int, int, str | None]:
    """Best native (width, height, fourcc) for the camera; (0, 0, None) if unknown."""
    if sys.platform != "win32":
        return 0, 0, None
    try:
        from pygrabber.dshow_graph import FilterGraph
        g = FilterGraph()
        g.add_video_input_device(index)
        formats = g.get_input_device().get_formats()
    except Exception:
        return 0, 0, None
    if not formats:
        return 0, 0, None
    # The largest uncompressed size is the real sensor size; bigger compressed
    # modes are driver upscales (C170). At or below it, take the largest mode
    # that still runs >= 15 fps, preferring uncompressed on ties: some cameras
    # (Innomaker U20CAM) only do 1080p at 5 fps raw but 30 fps as MJPG.
    area = lambda f: f["width"] * f["height"]
    raw = [f for f in formats if f["media_type_str"] not in COMPRESSED]
    cap_area = max(map(area, raw)) if raw else max(map(area, formats))
    ok = [f for f in formats if area(f) <= cap_area and f["max_framerate"] >= 15] or formats
    f = max(ok, key=lambda f: (area(f), f["media_type_str"] not in COMPRESSED, f["max_framerate"]))
    return f["width"], f["height"], f["media_type_str"]


# Per-camera driver settings, by part of the camera name. Innomaker U20CAM's
# default colours are pale (snake ribs S~59, red marker S<120): max saturation.
CAMERA_TWEAKS = {
    "innomaker": {cv2.CAP_PROP_SATURATION: 110},
}


def open_camera(camera):
    """Open a camera by index or part of its name. Returns it and its full name."""
    if sys.platform == 'darwin':
        # Keep the AVFoundation index paired with the name used for lens calibration.
        for device in cv2.videoio_registry.enumerateDevices(cv2.CAP_AVFOUNDATION):
            match = int(camera) == device.cam_idx if camera.isdigit() else camera.lower() in device.cam_name.lower()
            if not match:
                continue
            cap = cv2.VideoCapture(device.cam_idx, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                raise SystemExit(f'Cannot open camera {device.cam_name}')
            lens = find_lens(device.cam_name)
            if lens:
                width, height = lens.data['size']
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                if (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != (width, height):
                    cap.release()
                    raise SystemExit(f'Cannot open the calibrated {width} x {height} camera mode')
            return cap, device.cam_name
        raise SystemExit(f'Camera not found: {camera}')
    names = list_cameras()
    if camera.isdigit():
        index = int(camera)
    else:
        index = next((i for i, name in enumerate(names) if camera.lower() in name.lower()), None)
    if index is None or index >= len(names):
        sys.exit(f"No camera '{camera}'. Available: {names}")
    # CAP_DSHOW opens much faster than the default backend on Windows.
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera '{names[index]}'")
    width, height, fourcc = best_mode(index)
    # DirectShow drivers differ on the order: C170 wants the pixel format
    # before the size, Innomaker after it (else it falls back to 5-fps YUY2).
    # Setting it on both sides works for both.
    fourcc = cv2.VideoWriter_fourcc(*fourcc) if fourcc and len(fourcc) == 4 else None
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    for key, settings in CAMERA_TWEAKS.items():
        if key in names[index].lower():
            for setting, value in settings.items():
                cap.set(setting, value)
    return cap, names[index]


# ---------------------------------------------------------------- lens
def camera_matrix(size, f, cx, cy):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float64)


class Lens:
    """Straightens the picture of a wide-angle camera (a few ms at 1080p)."""

    def __init__(self, data):
        self.data = data
        self.maps = None

    def undistort(self, frame):
        height, width = frame.shape[:2]
        if self.maps is None:
            data, scale = self.data, width / self.data['size'][0]
            K = camera_matrix((width, height), data['f'] * scale, data['cx'] * scale, data['cy'] * scale)
            # Zoomed out, so the stretched corners still fit into the picture.
            zoomed = K.copy()
            zoomed[0, 0] *= data['out_scale']
            zoomed[1, 1] *= data['out_scale']
            self.maps = cv2.initUndistortRectifyMap(K, np.array([data['k1'], data['k2'], 0, 0, 0]), None,
                                                    zoomed, (width, height), cv2.CV_16SC2)
        return cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)

    def tag(self):
        """Identifies the lens an arena calibration was made with."""
        data = self.data
        return (f"{data['name']} k1={data['k1']:.4f} k2={data['k2']:.4f}"
                f" centre=({data['cx']:.0f}, {data['cy']:.0f})"
                + (f" out_scale={data['out_scale']:g}" if data['out_scale'] != 1 else ''))


def find_lens(camera_name):
    """The measured lens whose name is part of the camera's name, or None."""
    for path in sorted(CALIBRATION.glob('lens_*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        if data['name'] in camera_name.lower():
            return Lens(data)
    return None


# ---------------------------------------------------------------- arena
def tape_mask(frame: np.ndarray) -> np.ndarray:
    """Binary mask of thin dark lines (tape) on a lighter floor."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    k = max(9, (min(gray.shape) // 30) | 1)  # a bit wider than the tape
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    otsu, _ = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu is pulled up by very dark tape (e.g. an inner rectangle) and then loses
    # lighter / far-away tape, so cap it; keep a floor against wood-grain noise.
    thr = float(np.clip(otsu, 12, 18))
    return np.where(blackhat > thr, 255, 0).astype(np.uint8)


def side_points(mask: np.ndarray, a: np.ndarray, b: np.ndarray, reach: float = 35,
                n: int = 120, skip: float = 0.06) -> np.ndarray:
    """Tape points along the side a-b: for each step, the centre of the tape
    found within +-reach px across the straight chord (the bowed tape)."""
    h, w = mask.shape
    d = (b - a) / np.linalg.norm(b - a)
    nrm = np.array([-d[1], d[0]])
    offs = np.arange(-reach, reach + 1)
    ts, cands = [], []          # every tape-like run across the chord, per step
    for t in np.linspace(skip, 1 - skip, n):    # skip the corner marks
        p = a + t * (b - a)
        q = np.rint(p[None, :] + offs[:, None] * nrm[None, :]).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        hit = np.zeros(len(offs), bool)
        hit[ok] = mask[q[ok, 1], q[ok, 0]] > 0
        idx = np.nonzero(hit)[0]
        runs = np.split(idx, np.nonzero(np.diff(idx) > 2)[0] + 1) if len(idx) else []
        c = [float(offs[r].mean()) for r in runs if 2 <= len(r) <= 25]   # not blobs
        ts.append(t)
        cands.append(c)
    ts = np.array(ts)
    # The tape is a smooth (bowed) curve across the chord; cables, legs and the
    # snake are not. Fit a quadratic through all candidates robustly, then keep
    # at each step only the candidate on that curve.
    T = np.array([t for t, c in zip(ts, cands) for _ in c])
    R = np.array([v for c in cands for v in c])
    if len(T) < 10:
        return np.zeros((0, 2))
    # RANSAC: the quadratic that most candidates agree on (clutter such as the
    # snake or cables inside the search band must not pull the fit), then refine.
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(T), size=(300, 3))
    A = np.stack([T[idx] ** 2, T[idx], np.ones_like(T[idx])], axis=2)     # (300, 3, 3)
    ok = np.abs(np.linalg.det(A)) > 1e-6
    if not ok.any():
        return np.zeros((0, 2))
    K = np.linalg.solve(A[ok], R[idx[ok]][..., None])[..., 0]            # a, b, c per trial
    K = K[np.abs(K[:, 0]) <= 2 * reach]   # far more bowed than any tape side
    if not len(K):
        return np.zeros((0, 2))
    inl = np.abs(R[None, :] - (K[:, :1] * T ** 2 + K[:, 1:2] * T + K[:, 2:])) < 3.0
    # count distinct steps (not candidates) that agree with each trial
    tq = np.round(T * 1e4).astype(np.int64)
    score = [len(np.unique(tq[m])) for m in inl]
    keep = inl[int(np.argmax(score))]
    if keep.sum() < 6:
        return np.zeros((0, 2))
    for tol in (3.0, 2.0):
        if keep.sum() < 6:
            break
        k = np.polyfit(T[keep], R[keep], 2)
        keep = np.abs(R - np.polyval(k, T)) < tol
    out = []
    for t, c in zip(ts, cands):
        if not c:
            continue
        e = np.polyval(k, t)
        v = min(c, key=lambda v: abs(v - e))
        if abs(v - e) < 3.0:
            out.append(a + t * (b - a) + v * nrm)
    return np.array(out, np.float64).reshape(-1, 2)


def refine_quad(frame: np.ndarray, quad: np.ndarray, reach: float = 20.0, min_pts: int = 25,
                max_rms: float = 2.0) -> tuple[np.ndarray | None, str]:
    """The outer border re-measured near `quad` (TL, TR, BR, BL), for following a
    slowly drifting camera: on each side, the tape within +-reach px of it is
    fitted with a straight line and the corners are where the lines meet.
    Returns (corners, "") or (None, why) when a side is hidden or not straight."""
    mask = tape_mask(frame)
    q = np.asarray(quad, np.float64)
    lines = []
    for i in range(4):
        p = side_points(mask, q[i], q[(i + 1) % 4], reach=reach, skip=0.08, n=100)
        if len(p) < min_pts:
            return None, f"side {i + 1} hidden ({len(p)} pts)"
        vx, vy, x0, y0 = cv2.fitLine(p.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        r = (p - [x0, y0]) @ np.array([-vy, vx])
        rms = float(np.sqrt(np.mean(r ** 2)))
        if rms > max_rms:
            return None, f"side {i + 1} not straight (rms {rms:.1f} px)"
        lines.append(np.cross([x0, y0, 1.0], [x0 + vx, y0 + vy, 1.0]))
    out = []
    for i in range(4):              # corner i = side i-1 meets side i
        c = np.cross(lines[i - 1], lines[i])
        if abs(c[2]) < 1e-9:
            return None, "parallel sides"
        out.append(c[:2] / c[2])
    return np.array(out, np.float32), ""


def flat_size(real, margin=0.):
    """Pixels of the top view of an arena of this size, with this much floor around it."""
    scale = FLAT_WIDTH / max(real)
    return round((real[0] + 2 * margin) * scale), round((real[1] + 2 * margin) * scale)


def flatten(frame, corners, size, target=None, flags=cv2.INTER_LINEAR, fill=0):
    """The arena seen from straight above. corners: top-left, top-right, bottom-right, bottom-left.

    target: where they go in the top view; its own corners if not given. fill: the colour
    where the camera saw nothing."""
    width, height = size
    if target is None:
        target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(corners, target), size, flags=flags,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def camera_position(corners, real, lens):
    """Where the camera hangs: x, y in the arena and height, in cm."""
    data = lens.data
    f = data['f'] * data['out_scale']
    floor = np.array([[0, real[1], 0], [real[0], real[1], 0], [real[0], 0, 0], [0, 0, 0]], np.float64)
    _, turn, shift = cv2.solvePnP(floor, np.float64(corners), camera_matrix(None, f, data['cx'], data['cy']), None)
    return (-cv2.Rodrigues(turn)[0].T @ shift).ravel()


class Vision:
    """Finds the snake. smooth=True lets the tracker filter the points over time: steadier
    when the snake lies still, 50-240 ms late when it crawls. Training has no such filter."""

    def __init__(self, camera_name, smooth=False):
        arena = json.loads((CALIBRATION / 'arena.json').read_text(encoding='utf-8'))
        self.lens = find_lens(camera_name)
        if arena['lens'] != (self.lens.tag() if self.lens else ''):
            sys.exit(f"The arena was calibrated with lens '{arena['lens'] or 'none'}', but camera "
                     f"'{camera_name}' uses another one. Run: python -m scripts.camera.arena")
        self.corners = np.array(arena['corners'], np.float32)  # in the straightened picture
        width, height = arena['real']
        self.size = flat_size(arena['real'], MARGIN)
        self.to_cm = PxToReal(self.size, arena['real'], MARGIN)
        self.border = np.float32(self.to_cm.to_px([[0, height], [width, height], [width, 0], [0, 0]]))
        self.tracker = SnakeTracker(smooth=smooth, **arena.get('colours', {}))
        self.tracker.cm_per_px = self.to_cm.scale
        self.tracker.arena_px = FLAT_WIDTH
        self.tracker.tape_segments = [self.to_cm.to_px([line['p1'], line['p2']]) for line in arena['segments']]
        if self.lens:  # the lens file belongs to the resolution the corners were measured at
            *foot, height = camera_position(self.corners, arena['real'], self.lens)
            self.tracker.camera = (*self.to_cm.to_px(foot), height)
        self.checked = -np.inf  # when the corners were last compared with the tape
        self.followed = False   # were they ever corrected?
        # run.py sets this while the snake runs: the corners stay. Fitting them takes as long
        # as a picture, and with a snake and hands at the tape it pulled a corner up to
        # 46 pixels away in the recordings of 2026-12-26.
        self.hold = False
        self.seen = self.unseen = None  # where the lens gives a picture; where the top view has none
        self.flat = self.state = None

    def look(self, frame, t):
        """The snake in a camera picture taken at time t, or None if it is hidden."""
        if self.seen is None:
            self.seen = np.full(frame.shape[:2], 255, np.uint8)
            if self.lens:
                self.seen = self.lens.undistort(self.seen)
        if self.lens:
            frame = self.lens.undistort(frame)
        corners = self.corners
        self._follow(frame, t)
        if self.unseen is None or self.corners is not corners:
            self.unseen = flatten(self.seen, self.corners, self.size, self.border, cv2.INTER_NEAREST) == 0
        self.flat = flatten(frame, self.corners, self.size, self.border, fill=FLOOR)
        self.flat[self.unseen] = FLOOR  # black there would count as the snake's dark servos
        self.state = self.tracker.update(self.flat, t)
        if self.state is None or self.state.held:
            return None
        angle = np.radians(self.to_cm.heading(self.state.head_dir_deg))
        return Snake(self.to_cm(self.tracker.ground(self.state.points)) / 100, np.array([np.cos(angle), np.sin(angle)]))

    def _follow(self, frame, t):
        """Move the corners with the tape when the camera drifts."""
        if self.hold or t - self.checked <= FOLLOW_SECONDS:
            return
        self.checked = t
        # The first time it may have drifted far since the calibration.
        reach, limit, share = (20., MAX_DRIFT, 0.3) if self.followed else (60., 3 * MAX_DRIFT, 1.)
        corners, _ = refine_quad(frame, self.corners, reach)
        if corners is not None:
            change = corners - self.corners
            if np.linalg.norm(change, axis=1).max() <= limit:
                self.corners = (self.corners + share * change).astype(np.float32)
                self.followed = True

    def goal(self):
        """Where the disc cut from an envelope lies in the last picture, in metres, or None.

        Its colour in the top view was hue 16-18, saturation 110-132 and brightness above 250
        in 166 pictures of 2026-12-28; the largest such patch of 40 cm2 or more is taken."""
        hsv = cv2.cvtColor(self.flat, cv2.COLOR_BGR2HSV)
        mask = cv2.morphologyEx(cv2.inRange(hsv, (12, 90, 120), (24, 255, 255)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            return None
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[largest, cv2.CC_STAT_AREA] * self.to_cm.scale ** 2 < 40.:
            return None
        return self.to_cm(centres[largest][None])[0] / 100

    def picture(self):
        """The top view with what the tracker found drawn on it, and the border where it is taken to be."""
        view = self.flat.copy()
        cv2.polylines(view, [np.int32(self.border)], True, (0, 200, 0), 1, cv2.LINE_AA)
        self.tracker.draw(view, self.state, self.to_cm, 'cm')
        return view
