"""Camera recording and offline tracking built on inference/webcam.

Recording keeps the raw frames (video.avi) and the PC time of every frame
(frames.csv), so tracking can be rerun later with other settings. Tracking uses
webcam/lens.py, the arena_warp homography and SnakeTracker as they are; the arena
calibration and its lens file are copied into every run folder.
"""
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ..common import CsvLog, import_webcam, read_csv


def _cv2():
    try:
        import cv2
    except ImportError:
        sys.exit('OpenCV is missing: pip install opencv-python')
    return cv2


def _webcam():
    return import_webcam('arena_warp'), import_webcam('snake_tracker'), import_webcam('webcam_live')


# j1..j8: SnakeTracker's joint pivots, J1 = head end (sim j01_V), as in arena_warp --log.
TRACK_HEADER = (['frame', 't', 'state', 'cx', 'cy', 'heading_deg', 'head_dir_deg', 'length',
                 'head_x', 'head_y', 'tail_x', 'tail_y', 'cable']
                + [f'j{i}_{a}' for i in range(1, 9) for a in 'xy'])


# ---------------------------------------------------------------- recording
class CameraRecorder(threading.Thread):
    """Grab frames as fast as the camera delivers them and log their PC times.

    t_grab is the PC time right after cap.read() returned. The exposure happened
    earlier by the camera latency, which is not measured (see README, limitations)."""

    def __init__(self, spec, out_dir, t0, width=0, height=0):
        super().__init__(daemon=True)
        cv2 = _cv2()
        _, _, wl = _webcam()
        names = wl.list_cameras()
        self.index = wl.resolve_camera(str(spec), names)
        self.cap = wl.open_camera(self.index, width, height)
        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open camera {spec}')
        self.name = names[self.index] if self.index < len(names) else f'camera {self.index}'
        self.out_dir = Path(out_dir)
        self.t0 = t0
        self.cv2 = cv2
        self.log = CsvLog(self.out_dir / 'frames.csv', ['frame', 't_grab', 't_request', 'cap_msec'])
        self.writer = None
        self.lock = threading.Lock()
        self.latest = None
        self.count = 0
        self.failures = 0
        self.stop_event = threading.Event()
        self.error = None

    def info(self):
        cv2 = self.cv2
        return {'name': self.name, 'index': self.index,
                'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'nominal_fps': float(self.cap.get(cv2.CAP_PROP_FPS) or 0)}

    def run(self):
        cv2 = self.cv2
        try:
            while not self.stop_event.is_set():
                t_request = time.perf_counter() - self.t0
                ok, frame = self.cap.read()
                t_grab = time.perf_counter() - self.t0
                if not ok:
                    self.failures += 1
                    if self.failures > 50:
                        self.error = 'camera stopped delivering frames'
                        return
                    continue
                if self.writer is None:
                    h, w = frame.shape[:2]
                    fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.
                    self.writer = cv2.VideoWriter(str(self.out_dir / 'video.avi'),
                                                  cv2.VideoWriter_fourcc(*'MJPG'), fps, (w, h))
                self.writer.write(frame)
                self.log.write([self.count, t_grab, t_request, float(self.cap.get(cv2.CAP_PROP_POS_MSEC))])
                with self.lock:
                    self.latest = (self.count, t_grab, frame)
                self.count += 1
        except Exception as error:  # keep the control loop informed instead of dying silently
            self.error = f'camera thread: {error}'

    def frame(self):
        with self.lock:
            return self.latest

    def close(self):
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=2.)
        self.cap.release()
        if self.writer is not None:
            self.writer.release()
        self.log.close()


def calibration_lens(calib):
    """The webcam/lens.py lens an arena calibration was made with (None = raw picture).

    arena_warp stores the lens tag in the calibration; the matching lens file is the copy in
    the calibration's folder (lens.json, in a run folder) or one of webcam/calibrations/lens_*.json."""
    tag = calib.get('lens')
    if tag is None:
        raise ValueError(f"{calib['path']}: no 'lens' entry (calibration from before webcam/lens.py); "
                         'recalibrate with webcam/arena_warp.py')
    if not tag:
        return None
    ln = import_webcam('lens')
    local = Path(calib['path']).parent / 'lens.json'
    for path in ([local] if local.exists() else []) + sorted(ln.LENS_DIR.glob('lens_*.json')):
        lens = ln.Lens.load(path)
        if lens.tag() == tag:
            return lens
    raise ValueError(f"{calib['path']}: no lens file matches its lens '{tag}'")


def copy_calibration(name, out_dir):
    """Keep the arena calibration used for a run, and its lens file, next to its data."""
    aw, _, _ = _webcam()
    calib = aw.load_calib(name)
    lens = calibration_lens(calib)
    dst = Path(out_dir) / 'arena_calib.json'
    shutil.copyfile(calib['path'], dst)
    if lens is not None:
        shutil.copyfile(lens.path, Path(out_dir) / 'lens.json')
    return dst


class Arena:
    """Camera pixels -> warped arena image -> arena centimetres (y up)."""

    def __init__(self, calib_path, out_long=800):
        aw, st, _ = _webcam()
        calib = aw.load_calib(str(calib_path))
        self.quad = calib['corners']        # in the lens's undistorted picture
        self.real = tuple(calib['real'])
        self.size = aw.output_size(self.quad, self.real, out_long)
        self.conv = st.PxToReal(self.size, self.real)
        self.calib = calib
        self.lens = calibration_lens(calib)
        # Tape lines in warped pixels: the tracker ignores dark pixels on them (as in arena_warp).
        self.tape_px = [self.conv.to_px(np.array([g['p1'], g['p2']], float)) for g in calib.get('segments', [])]
        self._aw, self._st = aw, st

    def undistort(self, frame):
        return frame if self.lens is None else self.lens.undistort(frame)

    def warp(self, frame):
        return self._aw.warp(self.undistort(frame), self.quad, self.size)

    def tracker(self):
        """SnakeTracker set up as arena_warp sets it up, without its output smoothing
        (identification wants the raw measurements)."""
        tracker = self._st.SnakeTracker(smooth=False)
        tracker.cm_per_px = self.conv.scale
        tracker.tape_segments = self.tape_px
        return tracker

    def camera_to_arena(self, px, frame_size):
        """Raw camera pixel(s) -> arena cm: lens undistortion, then the floor homography.
        frame_size = (w, h) of the raw camera frame."""
        cv2 = _cv2()
        W, H = self.size
        dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
        M = cv2.getPerspectiveTransform(self.quad.astype(np.float32), dst)
        p = np.asarray(px, np.float64).reshape(-1, 2)
        if self.lens is not None:
            if tuple(frame_size) != self.lens.size:
                raise ValueError(f'frame size {tuple(frame_size)} differs from the lens calibration {self.lens.size}')
            p = self.lens.undistort_points(p)
        flat = cv2.perspectiveTransform(p.reshape(-1, 1, 2).astype(np.float32), M).reshape(-1, 2)
        return self.conv(flat)


def iter_video(path):
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {path}')
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


# ---------------------------------------------------------------- offline tracking
def track_run(run_dir, calib=None, seed=None, overlay=False, out_long=800, every=1):
    """Run SnakeTracker on a recorded video with its recorded timestamps -> track.csv."""
    cv2 = _cv2()
    run_dir = Path(run_dir)
    arena = Arena(calib or run_dir / 'arena_calib.json', out_long)
    times = read_csv(run_dir / 'frames.csv')['t_grab']
    tracker = arena.tracker()
    out = CsvLog(run_dir / 'track.csv', TRACK_HEADER)
    video = None
    n_frames = 0
    try:
        for i, frame in enumerate(iter_video(run_dir / 'video.avi')):
            if i >= len(times):
                break
            n_frames += 1
            if i % every:
                continue
            flat = arena.warp(frame)
            if i == 0 and seed is not None:
                tracker.set_color_from_patch(flat, *seed)
            s = tracker.update(flat, float(times[i]))
            if s is None:
                out.write([i, float(times[i]), 'missing'] + [''] * (len(TRACK_HEADER) - 3))
            else:
                conv = arena.conv
                c, hd, tl = conv(s.center), conv(s.head), conv(s.tail)
                state = 'held' if s.held else 'partial' if s.partial else 'ok'
                pts = conv(s.points)
                out.write([i, float(times[i]), state, *map(float, c), conv.heading(s.heading_deg),
                           conv.heading(s.head_dir_deg), float(s.length_px * conv.scale),
                           *map(float, hd), *map(float, tl), int(tracker.tail_by_cable)]
                          + [float(v) for v in pts.ravel()])
            if overlay:
                view = flat.copy()
                tracker.draw(view, s, arena.conv, 'cm')
                if video is None:
                    video = cv2.VideoWriter(str(run_dir / 'track_overlay.avi'),
                                            cv2.VideoWriter_fourcc(*'MJPG'), 15., arena.size)
                video.write(view)
    finally:
        out.close()
        if video is not None:
            video.release()
    return run_dir / 'track.csv', n_frames


# ---------------------------------------------------------------- ArUco markers
def aruco_detector(dictionary='DICT_4X4_50'):
    cv2 = _cv2()
    if not hasattr(cv2, 'aruco'):
        sys.exit('This OpenCV has no aruco module: pip install opencv-contrib-python or opencv-python>=4.7')
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    if hasattr(cv2.aruco, 'ArucoDetector'):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(d, params)
        return lambda gray: det.detectMarkers(gray)[:2]
    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda gray: cv2.aruco.detectMarkers(gray, d, parameters=params)[:2]


def detect_markers(frame, detector):
    """{id: (center_px, angle_deg, side_px)}; angle of the marker's top edge in IMAGE axes (y down)."""
    cv2 = _cv2()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    corners, ids = detector(gray)
    out = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel()):
        c = c.reshape(4, 2)                      # TL, TR, BR, BL
        across = (c[1] - c[0]) + (c[2] - c[3])   # both horizontal edges, pointing right
        down = (c[2] - c[1]) + (c[3] - c[0])     # both vertical edges, pointing down
        # Rotate the vertical edges by -90 deg so all four edges vote for one direction.
        z = complex(*across) / abs(complex(*across)) + complex(down[1], -down[0]) / abs(complex(*down))
        side = float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)))
        out[int(i)] = (c.mean(axis=0), float(np.degrees(np.angle(z))), side)
    return out
