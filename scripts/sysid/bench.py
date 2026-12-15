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

from inference.run import Board
from inference.vision import Vision, open_camera

REPO = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO / 'training'))  # gait and sim
DATA = Path(__file__).with_name('data')  # recordings, not in git


class Robot:
    """The real snake with the interface gait.CPG drives. Without a port nothing moves.

    The board runs inference/arduino/cpg: it clamps to 55 degrees and straightens
    the body 0.25 s after the last command, so ending a script is always safe.
    """
    n_joints = 8
    joint_limits = np.array([[-55., 55.]] * n_joints)

    def __init__(self, port):
        self.board = Board(port) if port else None
        if self.board:
            self.board.state()  # is it the right sketch?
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
        if self.board:
            self.board.send(b'A', np.round(self.target * 100).astype('<i2').tobytes())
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
    """Film while action() runs. Returns the time of every frame and the camera's name.

    Keys in the window: space, q or Esc set stop.
    """
    capture, name = open_camera(camera)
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
    return np.array(times), name


def frames(folder):
    video = cv2.VideoCapture(str(folder / 'video.avi'))
    while True:
        ok, frame = video.read()
        if not ok:
            return
        yield frame


def find_snake(folder, camera_name, times, smooth):
    """Servo axes (frames x 8 x 2, m, head first) and head direction (rad). Frames
    without the snake are NaN. smooth filters the positions like on the robot."""
    vision = Vision(camera_name, smooth)
    points, heads = np.full((len(times), 8, 2), np.nan), np.full(len(times), np.nan)
    for i, (t, frame) in enumerate(zip(times, frames(folder))):
        snake = vision.look(frame, t)
        if snake:
            points[i], heads[i] = snake.points, np.arctan2(*snake.head[::-1])
    return points, heads


def save_table(path, header, rows):
    with open(path, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def load_table(path):
    """Columns by name."""
    return np.genfromtxt(path, delimiter=',', names=True)
