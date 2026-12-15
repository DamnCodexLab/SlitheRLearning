"""Let the trained policy drive the real snake.

Camera -> vision.py -> policy.py -> CPG -> servo angles -> arduino/policy_servo.
Every 0.5 s the policy picks a new gait; the angles go out 50 times a second.

From the repository root, after calibrating the camera with scripts/camera/:
    python -m inference.run --camera Innomaker --port COM3
    python -m inference.run --camera Innomaker          # dry run, nothing moves

Keys in the window:
    g      go / stop
    click  set the goal, while stopped
    h      swap head and tail, if the tracker has them the wrong way round
    q      quit

Stopping sends nothing more; the board then straightens the snake by itself.
Every run is kept in runs_real/<time>/ to find out what went wrong:
    decisions.csv  what the policy saw and chose, every 0.5 s
    commands.csv   the angles sent to the servos
    arena.mp4      the window
    log.txt        start, stop and why, and what the board said
"""
import argparse
import csv
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .policy import ACTION_SECONDS, ARENA_SIZE, CPG, GOAL_RADIUS, Policy
from .vision import Vision, open_camera

GOAL = (2.03, 1.10)  # m; training used 1.93-2.13 x 1.00-1.20
LOST_SECONDS = 1.    # stop when the snake is hidden this long
BORDER = 0.02        # m; stop when a joint gets this close to the edge
HERE = Path(__file__).parent


class Board:
    """Serial connection to arduino/policy_servo: takes the eight servo angles."""

    def __init__(self, port, on_line=print):
        import serial
        self.serial = serial.Serial(port, 115200, timeout=0)
        self.on_line = on_line  # called with every line the board prints
        self.received = b''
        time.sleep(2.)  # the Mega restarts when the port opens

    def send(self, angles):
        """Degrees, head first. Positive turns the module ahead of the joint left."""
        body = np.round(np.asarray(angles) * 100).astype('<i2').tobytes()
        self.serial.write(b'\xA5\x5A' + body + struct.pack('B', sum(body) & 0xFF))

    def read(self):
        *lines, self.received = (self.received + self.serial.read(self.serial.in_waiting or 0)).split(b'\n')
        for line in lines:
            self.on_line(line.decode(errors='replace').strip())

    def close(self):
        self.serial.close()


class Body(threading.Thread):
    """Runs the CPG in real time, beside the slower camera loop, and moves the servos."""

    def __init__(self, board, log_row):
        super().__init__(daemon=True)
        self.board, self.log_row = board, log_row
        self.cpg, self.lock = CPG(), threading.Lock()
        self.walking = False
        self.error = None

    def run(self):
        tick = time.perf_counter()
        try:
            while True:
                tick = max(tick + 0.02, time.perf_counter())
                with self.lock:
                    if self.walking:
                        now = time.perf_counter()
                        steps = round((now - self.computed) / CPG.DT)
                        self.cpg.advance(steps * CPG.DT)
                        self.computed += steps * CPG.DT
                        angles = self.cpg.angles()
                        if self.board:
                            self.board.send(angles)
                        self.log_row([now, *angles])
                if self.board:
                    self.board.read()
                time.sleep(max(0., tick - time.perf_counter()))
        except Exception as error:  # for example an unplugged cable
            self.error = error

    def walk(self, params):
        """Change the gait, starting to walk if necessary."""
        with self.lock:
            self.cpg.set_params(**params)
            if not self.walking:
                self.computed = time.perf_counter()
                self.walking = True

    def stop(self):
        with self.lock:
            self.walking = False
            self.cpg.reset()


class Run:
    """One try: from pressing g until the snake arrives, gets lost or is stopped."""

    def __init__(self, policy, body, goal):
        self.policy, self.body, self.goal = policy, body, goal
        policy.reset()
        self.next = self.seen = time.perf_counter()
        self.snake = None

    def update(self, snake, now):
        """Returns why the run ended, or None, and the decision made now, if any."""
        if snake:
            self.snake, self.seen = snake, now
        if self.body.error:
            return f'board: {self.body.error}', None
        if now - self.seen > LOST_SECONDS:
            return 'the snake is hidden', None
        if self.snake is None:
            return None, None
        points = self.snake.points
        if np.linalg.norm(points[0] - self.goal) <= GOAL_RADIUS:
            return 'GOAL REACHED', None
        if np.any(points < BORDER) or np.any(points > ARENA_SIZE - BORDER):
            return 'the snake is at the border', None
        if now < self.next:
            return None, None
        late = now - self.next
        self.next = self.next + ACTION_SECONDS if late < ACTION_SECONDS else now + ACTION_SECONDS
        with self.body.lock:
            observation = self.policy.observe(self.snake, self.body.cpg, self.goal)
        params = self.policy.decide(observation)
        self.body.walk(params)
        return None, [now, now - self.seen, late, *params.values(), *observation]


def main(camera, port, model):
    folder = HERE / 'runs_real' / time.strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True)
    log, decisions, commands = (open(folder / name, 'w', newline='', buffering=1)
                                for name in ('log.txt', 'decisions.csv', 'commands.csv'))

    def say(text):
        print(text)
        log.write(f'{time.perf_counter():.3f} {text}\n')

    policy = Policy(model)
    csv.writer(decisions).writerow(['time', 'snake_age', 'late', 'freq', 'amp', 'phase', 'bias']
                                   + [f'obs{i}' for i in range(policy.model.obs_dim)])
    csv.writer(commands).writerow(['time'] + [f'joint{i}' for i in range(1, 9)])
    capture, name = open_camera(camera)
    vision = Vision(name)
    board = Board(port, on_line=lambda line: log.write(f'{time.perf_counter():.3f} board: {line}\n')) if port else None
    body = Body(board, csv.writer(commands).writerow)
    body.start()
    say(f'Model {model}, camera {name}, {"board " + port if port else "dry run: nothing moves"}')

    goal, run, video = np.array(GOAL), None, None

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and run is None:
            goal[:] = vision.to_cm([x, y]) / 100
            say(f'Goal {goal.round(2)}')

    def stop(why):
        nonlocal run
        body.stop()
        run = None
        say(f'STOP: {why}')

    cv2.namedWindow('snake')
    cv2.setMouseCallback('snake', on_mouse)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise SystemExit('The camera stopped')
            now = time.perf_counter()
            snake = vision.look(frame, now)
            if run:
                why, decision = run.update(snake, now)
                if decision:
                    csv.writer(decisions).writerow(decision)
                if why:
                    stop(why)

            view = vision.picture()
            center = vision.to_cm.to_px(goal * 100).astype(int).tolist()
            cv2.circle(view, center, round(GOAL_RADIUS * 100 / vision.to_cm.scale), (0, 200, 0), 2, cv2.LINE_AA)
            cv2.putText(view, 'WALKING (g = stop)' if run else 'g = go, click = goal, h = swap head, q = quit',
                        (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if run else (0, 120, 0), 2)
            cv2.imshow('snake', view)
            if video is None:
                video = cv2.VideoWriter(str(folder / 'arena.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 15, vision.size)
            if run:
                video.write(view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('h'):
                vision.tracker.flip_head()
            if key == ord('g'):
                if run:
                    stop('key')
                else:
                    run = Run(policy, body, goal)
                    say(f'GO to {goal.round(2)}')
    finally:
        body.stop()
        capture.release()
        cv2.destroyAllWindows()
        if video:
            video.release()
        if board:
            board.close()
        print(f'Saved in {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', default='0', help='index or part of the name')
    parser.add_argument('--port', help='for example COM3; without it nothing moves')
    parser.add_argument('--model', type=Path, default=HERE / 'best_model.zip', help='.zip from training/models/')
    main(**vars(parser.parse_args()))
