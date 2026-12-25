"""Let the trained policy drive the real snake.

Camera -> vision.py -> policy.py -> gait -> arduino/cpg, which moves the servos.
Every 0.5 s the policy sees where the snake is and picks a new gait.

From the repository root, after calibrating the camera with scripts/camera/:
    python -m inference.run --camera Innomaker --port COM3
    python -m inference.run --camera Innomaker      # only show what the camera finds

To see what the policy would do without moving, switch the servo supply off and
leave the board connected.

Keys in the window:
    g      go / stop
    click  set the goal, while stopped
    h      swap head and tail, if the tracker has them the wrong way round
    q      quit

The wave fades out within a second after stopping, and also when the computer or
the cable fails. Every run is kept in runs_real/<time>/:
    decisions.csv  what the policy saw and chose, every 0.5 s
    arena.mp4      the window
    log.txt        go, stop and why
"""
import argparse
import csv
import struct
import time
from pathlib import Path

import cv2
import numpy as np

from .policy import ACTION_SECONDS, ARENA_SIZE, GOAL_RADIUS, CPGState, Policy
from .vision import Vision, open_camera

GOAL = (2.03, 1.10)  # m; training used 1.93-2.13 x 1.00-1.20
LOST_SECONDS = 1.    # stop when the snake is hidden this long
BORDER = 0.02        # m; stop when a joint gets this close to the edge
HERE = Path(__file__).parent


class Board:
    """The Arduino running arduino/cpg, which describes the messages."""

    def __init__(self, port):
        import serial
        self.serial = serial.Serial(port, 115200, timeout=0.1)
        time.sleep(2.)  # the Mega restarts when the port opens

    def send(self, letter, data=b''):
        self.serial.write(b'\xA5' + letter + data + bytes([sum(data) & 0xFF]))

    def state(self):
        self.serial.reset_input_buffer()
        self.send(b'S')
        answer = self.serial.read(43)
        if len(answer) < 43 or answer[:2] != b'\xA5S' or sum(answer[2:-1]) & 0xFF != answer[-1]:
            raise OSError('The board does not answer. Is arduino/cpg on it?')
        *phi, r, r_dot = struct.unpack('<10f', answer[2:-1])
        return CPGState(np.array(phi), np.full(8, r), np.full(8, r_dot))

    def walk(self, freq, amp, phase, bias):
        """Hz, then degrees. Repeat within a second or the snake stops."""
        self.send(b'G', struct.pack('<4f', freq, amp, phase, bias))

    def stop(self):
        self.send(b'X')

    def close(self):
        self.serial.close()


class Run:
    """One try: from pressing g until the snake arrives, gets lost or is stopped."""

    def __init__(self, policy, board, goal):
        self.policy, self.board, self.goal = policy, board, goal
        policy.reset()
        self.next = self.seen = time.perf_counter()
        self.snake = None

    def update(self, snake, now):
        """Returns why the run ended, or None, and the decision made now, if any."""
        if snake:
            self.snake, self.seen = snake, now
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
        try:
            observation = self.policy.observe(self.snake, self.board.state(), self.goal)
            params = self.policy.decide(observation)
            self.board.walk(**params)
        except OSError as error:
            return str(error), None
        return None, [now, now - self.seen, late, *params.values(), *observation]


def main(camera, policy, board, title):
    """board: a Board or the same methods for another one, or None to only watch."""
    folder = HERE / 'runs_real' / time.strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True)
    log, decisions = (open(folder / name, 'w', newline='', buffering=1) for name in ('log.txt', 'decisions.csv'))

    def say(text):
        print(text)
        log.write(f'{time.perf_counter():.3f} {text}\n')

    csv.writer(decisions).writerow(['time', 'snake_age', 'late', 'freq', 'amp', 'phase', 'bias']
                                   + [f'obs{i}' for i in range(policy.model.obs_dim)])
    capture, name = open_camera(camera)
    vision = Vision(name)
    if board:
        board.state()  # fails now rather than after pressing g
    say(f'{title}, camera {name}')

    goal, run, video = np.array(GOAL), None, None

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and run is None:
            goal[:] = vision.to_cm([x, y]) / 100
            say(f'Goal {goal.round(2)}')

    def stop(why):
        nonlocal run
        board.stop()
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
            if key == ord('g') and board:
                if run:
                    stop('key')
                else:
                    run = Run(policy, board, goal)
                    say(f'GO to {goal.round(2)}')
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if video:
            video.release()
        if board:
            board.stop()
            board.close()
        print(f'Saved in {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', default='0', help='index or part of the name')
    parser.add_argument('--port', help='for example COM3; without it only the camera runs')
    parser.add_argument('--model', type=Path, default=HERE / 'best_model.zip', help='.zip from training/models/')
    args = parser.parse_args()
    main(args.camera, Policy(args.model), Board(args.port) if args.port else None,
         f'Model {args.model}, {"board " + args.port if args.port else "no board"}')
