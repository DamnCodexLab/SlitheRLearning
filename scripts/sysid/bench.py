"""Shared by the scripts in this folder; not a script itself.

It drives the real servos, films the robot and finds the snake in the video,
with the same camera and tracker code the robot uses in inference/.
"""
import csv
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from inference.webcam import webcam_live
from inference.webcam.arena_warp import load_calib, output_size, warp
from inference.webcam.lens import Lens
from inference.webcam.snake_link import SerialLink
from inference.webcam.snake_tracker import PxToReal, SnakeTracker

REPO = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO / 'training'))  # gait and sim
DATA = Path(__file__).with_name('data')  # recordings, not in git


class Robot:
    """The real snake with the interface gait.CPG drives. Without a port nothing moves.

    The board runs policy_servo: it clamps to 55 degrees and straightens the
    body 0.25 s after the last command, so ending a script is always safe.
    """
    n_joints = 8
    joint_limits = np.array([[-55., 55.]] * n_joints)

    def __init__(self, port):
        self.link = SerialLink(port) if port else None
        self.target = np.zeros(self.n_joints)
        self.sent = []  # (time, joint 1 to 8 in degrees)
        self.stop = threading.Event()
        self.next = None

    def set_joints(self, angles):
        self.target[:] = angles

    def step(self, dt):
        """Send the target and wait for the next command time."""
        if self.stop.is_set():
            raise SystemExit('Stopped')
        if self.link:
            self.link.send(self.target)
            self.link.poll()
        now = time.perf_counter()
        self.sent.append((now, *self.target))
        self.next = (self.next or now) + dt
        time.sleep(max(0., self.next - time.perf_counter()))
        return dt

    def hold(self, angles, seconds):
        self.set_joints(angles)
        for _ in range(round(seconds / 0.02)):
            self.step(0.02)


def new_folder(name):
    folder = DATA / f'{time.strftime("%Y%m%d_%H%M%S")}_{name}'
    folder.mkdir(parents=True)
    return folder


def film(folder, camera, action, stop):
    """Film while action() runs. Returns the time of every frame.

    Keys in the window: space, q or Esc set stop.
    """
    names = webcam_live.list_cameras()
    capture = webcam_live.open_camera(webcam_live.resolve_camera(camera, names))
    times, video = [], None
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(action)
        try:
            while not running.done():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError('The camera stopped')
                times.append(time.perf_counter())
                if video is None:
                    size = frame.shape[1::-1]
                    video = cv2.VideoWriter(str(folder / 'video.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 30, size)
                video.write(frame)
                cv2.imshow('space = STOP', cv2.resize(frame, None, fx=0.5, fy=0.5))
                if cv2.waitKey(1) & 0xFF in (ord(' '), ord('q'), 27):
                    stop.set()
        finally:
            stop.set()
            capture.release()
            cv2.destroyAllWindows()
    video.release()
    running.result()  # raises what went wrong in action
    return np.array(times)


def frames(folder):
    video = cv2.VideoCapture(str(folder / 'video.avi'))
    while True:
        ok, frame = video.read()
        if not ok:
            return
        yield frame


def find_snake(folder, camera, times, smooth):
    """Servo axes (frames x 8 x 2, cm, head first) and head direction (rad) in arena
    coordinates. Frames without the snake are NaN. smooth filters like on the robot."""
    names = webcam_live.list_cameras()
    index = webcam_live.resolve_camera(camera, names)
    lens = Lens.for_camera(names[index] if index < len(names) else '')
    arena = load_calib('latest')
    size = output_size(arena['corners'], arena['real'], 800)
    to_cm = PxToReal(size, arena['real'])
    tracker = SnakeTracker(smooth=smooth)
    tracker.cm_per_px = to_cm.scale
    tracker.tape_segments = [to_cm.to_px(np.array([line['p1'], line['p2']])) for line in arena['segments']]
    points, heads = np.full((len(times), 8, 2), np.nan), np.full(len(times), np.nan)
    for i, (t, frame) in enumerate(zip(times, frames(folder))):
        flat = warp(lens.undistort(frame) if lens else frame, arena['corners'], size)
        snake = tracker.update(flat, t)
        if snake and not snake.held:
            points[i] = to_cm(snake.points)
            heads[i] = np.radians(to_cm.heading(snake.head_dir_deg))
    return points, heads


def save_table(path, header, rows):
    with open(path, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def load_table(path):
    """Columns by name."""
    return np.genfromtxt(path, delimiter=',', names=True)
