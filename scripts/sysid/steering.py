"""Measure the Mega's response to one steering bias and replay it in MuJoCo.

Use the same onboard CPG as inference, without policy corrections. Compare the
resting body before and after each run to separate net turning from head swing.
Each trial leaves a timestamped video index, joint positions and a result in data/.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from inference.policy import ARENA_SIZE
from inference.run import Board, Camera
from inference.vision import Vision, open_camera
from .bench import DATA, load_table, new_folder, save_table

# Test protocol, not fitted parameters. Face left, with room for the turn.
GAIT = dict(freq=0.75, amp=45., phase=30.)
BIASES = (0, 5, -5, 10, -10)
SECONDS = 3 / GAIT['freq']
REST = 2.  # includes the Mega's 1 s fade and time for the camera to catch up
WINDOW = 'Steering'


def start_axes(bias):
    # The +10 deg trial from the middle reached the 15 cm guard while straightening.
    y = .75 + {10: .20, -10: -.20}.get(bias, 0.)
    return np.array([[1.20, y], [1.54, y]])  # head and tail axes in metres


def previous_layout(bias):
    """Show the last completed floor trial. A stiff cable springs away from a drawn template."""
    for photo in sorted(DATA.glob(f'*_steering_{bias:+d}/layout.jpg'), reverse=True):
        result = photo.with_name('result.csv')
        if result.exists() and load_table(result)['complete']:
            print(f'Cable reference: {photo.parent.name}', flush=True)
            return cv2.imread(str(photo))


def camera_for_test(name):
    if sys.platform != 'darwin':
        return open_camera(name)
    # FFmpeg and OpenCV can number the same macOS cameras in opposite orders.
    if not hasattr(cv2.videoio_registry, 'enumerateDevices'):
        raise SystemExit('On macOS use OpenCV with videoio_registry.enumerateDevices.')
    for device in cv2.videoio_registry.enumerateDevices(cv2.CAP_AVFOUNDATION):
        if name.lower() in device.cam_name.lower():
            cap = cv2.VideoCapture(device.cam_idx, cv2.CAP_AVFOUNDATION)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            if (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != (1920, 1080):
                cap.release()
                raise SystemExit('Cannot open the calibrated 1080p camera mode')
            return cap, device.cam_name
    raise SystemExit(f'Camera not found: {name}')


def trajectory(points):
    """Turn in degrees and displacement in cm along and left of the initial axis."""
    axis = points[:, 0] - points[:, -1]
    yaw = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    delta = (points - points[0]).mean(axis=1) * 100
    ahead = axis[0] / np.linalg.norm(axis[0])
    return np.column_stack((np.degrees(yaw - yaw[0]), delta @ ahead, delta @ [-ahead[1], ahead[0]]))


def motion(points):
    return trajectory(points)[-1]


def replay(sim, bias, seconds):
    """Replay a trial from a reset simulator. Return joint positions at every command tick."""
    from training.gait import CPG, CONTROL_DT

    sim.set_pose(start_axes(bias)[1], np.pi, np.zeros(sim.n_joints))
    cpg = CPG(sim)  # reset at the board's default phase before receiving G
    cpg.set_params(**GAIT, bias=bias)
    points = [sim.get_positions().copy()]
    ticks = round(seconds / CONTROL_DT)
    for i in range(ticks + round(REST / CONTROL_DT)):
        if i == ticks:
            cpg.set_params(amp=0., bias=0.)
        if i < ticks + round(1 / CONTROL_DT):
            cpg.step()
        else:
            sim.set_joints(np.zeros(sim.n_joints))
            sim.step(CONTROL_DT)
        points.append(sim.get_positions().copy())
    return np.array(points)


def simulate(bias, seed, seconds):
    from training.sim import Simulation

    sim = Simulation(randomize=True)
    sim.reset(np.random.default_rng(seed))
    return motion(replay(sim, bias, seconds))


def compare(folder):
    result = load_table(folder / 'result.csv')
    if result['complete'] != 1:
        raise SystemExit('Incomplete trial. Check the video and repeat.')
    bias = float(result['bias'])
    samples = np.array([simulate(bias, seed, float(result['stop_s'])) for seed in range(100, 120)])
    save_table(folder / 'simulation.csv', ['seed', *METRICS],
               [[seed, *row] for seed, row in enumerate(samples, 100)])
    print(f'Bias {bias:+g}    real    sim P10     P50     P90')
    for key, values in zip(METRICS, samples.T):
        print(f'{key:11} {float(result[key]):6.1f}   ', *np.round(np.percentile(values, [10, 50, 90]), 1))


METRICS = ['turn_deg', 'forward_cm', 'left_cm']


def trial(camera, vision, board, bias):
    axes = start_axes(bias)
    guide = np.rint(vision.to_cm.to_px(axes * 100)).astype(int)
    reference = previous_layout(bias)
    ready_since = None
    while True:
        frame, t = camera.newest()
        snake = vision.look(frame, t)
        view = vision.picture()
        ready = snake is not None and np.max(np.linalg.norm(snake.points[[0, -1]] - axes, axis=1)) < .06
        if not ready:
            ready_since = None
        elif ready_since is None:
            ready_since = t
        ready = ready and t - ready_since >= .6
        if reference is not None:
            # The inset is only for setup. Tracking and recording use the live frame alone.
            h, w = view.shape[:2]
            inset = cv2.resize(reference[:, w // 2:], (w // 4, h // 2))
            view[65:65 + h // 2, 10:10 + w // 4] = inset
            cv2.putText(view, 'PREVIOUS CABLE', (10, 56), 0, .6, (0, 0, 180), 2)
        for p, label in zip(guide, ('HEAD', 'TAIL')):
            cv2.circle(view, p, round(6 / vision.to_cm.scale), (255, 170, 0), 2)
            cv2.putText(view, label, p + [-22, -30], 0, .55, (255, 170, 0), 2)
        status = 'g to record + walk (max 4s)' if ready else 'Align head and tail, hold still'
        if not board:
            status = 'Preview only'
        show(view, f'Bias {bias:+d}   {status}   h flip   q quit')
        key = cv2.waitKey(10) & 255
        if key in (27, 32, ord('q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        if key == ord('h'):
            vision.tracker.flip_head()
            ready_since = None
        if key == ord('g') and ready and board:
            break

    folder = new_folder(f'steering_{bias:+d}')
    print(folder, flush=True)
    cv2.imwrite(str(folder / 'layout.jpg'), vision.flat)
    view = vision.picture()
    video = cv2.VideoWriter(str(folder / 'arena.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 20, vision.size)
    if not video.isOpened():
        raise RuntimeError('Cannot record video')
    vision.hold = True
    rows = []
    reason = 'complete'
    stopped = []
    lock = threading.Lock()

    def stop():
        with lock:
            if not stopped:
                board.stop()
                stopped.append(time.perf_counter() - start)

    def record():
        xy = snake.points if snake else np.full((8, 2), np.nan)
        rows.append([t - start, *xy.ravel()])
        video.write(view)

    timer = threading.Timer(SECONDS, stop)  # independent of capture and tracking
    start = time.perf_counter()
    try:
        board.walk(**GAIT, bias=bias)
        timer.start()
        record()
        refreshed = False
        finish = False
        seen = start
        while True:
            frame, t = camera.newest()
            snake = vision.look(frame, t)
            now = time.perf_counter()
            settled = bool(stopped) and t - start >= stopped[0] + REST
            if snake and not settled:
                seen = t
                xy = snake.points
                # Assumed guard margins. The operator still watches the whole robot.
                if np.min(np.minimum(xy, ARENA_SIZE - xy)) < .15:
                    reason = 'edge'
            if not settled and now - seen > .4:
                reason = 'tracking lost'
            if not stopped and not refreshed and now - start >= 2.5:
                reason = 'missed command'
            if reason != 'complete':
                stop()
            view = vision.picture()
            status = 'g stop + save' if not stopped else 'Stopped: g to save'
            if finish:
                status = 'Settling, saving automatically'
            show(view, f'REC   Bias {bias:+d}   {now-start:.1f}s   {status}   SPACE abort')
            record()
            key = cv2.waitKey(1) & 255
            if key == ord('g'):
                stop()
                finish = True
            if key in (27, 32, ord('q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                reason = 'manual stop'
            if reason != 'complete' or (finish and settled):
                break
            with lock:
                elapsed = time.perf_counter() - start
                if not refreshed and not stopped and SECONDS / 2 <= elapsed < 2.5:
                    board.walk(**GAIT, bias=bias)
                    refreshed = True
    finally:
        timer.cancel()
        stop()
        video.release()
        save_table(folder / 'points.csv', ['seconds', *(f'{a}{i}' for i in range(1, 9) for a in 'xy')], rows)
    # A late second g extends the video, not the measurement window.
    samples = np.array(rows)
    end = np.searchsorted(samples[:, 0], stopped[0] + REST)
    points = samples[:end + 1, 1:].reshape(-1, 8, 2)
    valid = np.isfinite(points).all(axis=(1, 2))
    if reason == 'complete' and (not valid[-1] or valid.mean() < .9):
        reason = 'insufficient data'
    if np.max(np.linalg.norm(np.diff(points[valid], axis=0), axis=2), initial=0.) > .17:
        if reason == 'complete':
            reason = 'tracking jump'
    values = motion(points[valid])
    save_table(folder / 'result.csv', [*GAIT, 'bias', 'stop_s', 'complete', *METRICS],
               [[*GAIT.values(), bias, stopped[0], int(reason == 'complete'), *values]])
    print(reason, dict(zip(METRICS, values.round(1).tolist())), flush=True)


def show(view, text):
    cv2.putText(view, text, (10, len(view) - 18), 0, .65, (0, 0, 200), 2)
    cv2.imshow(WINDOW, view)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', default='Innomaker')
    parser.add_argument('--port', help='omit for preview only')
    parser.add_argument('--bias', type=int, choices=BIASES, default=0)
    parser.add_argument('--compare', type=Path, help='recording folder, no camera or board')
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        capture, name = camera_for_test(args.camera)
        camera = Camera(capture)
        board = None
        try:
            vision = Vision(name)
            if args.port:
                board = Board(args.port)
                board.state()
            print(f'{name}, {args.port}, bias {args.bias:+d}', flush=True)
            trial(camera, vision, board, args.bias)
        finally:
            if board:
                board.close()
            camera.close()
            cv2.destroyAllWindows()
