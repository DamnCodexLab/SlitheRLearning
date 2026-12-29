"""Let the trained policy drive the real snake.

Camera -> vision.py -> policy.py -> gait -> arduino/cpg, which moves the servos.
Every picture in which the snake is found goes into what the policy knows, together with
the state of the gait on the board at that moment. Every second the policy picks a new gait.

From the repository root, after calibrating the camera with scripts/camera/:
    python -m inference.run --camera Innomaker --port COM3
    python -m inference.run --camera Innomaker      # only show what the camera finds

To see what the policy would do without moving, switch the servo supply off and
leave the board connected.

Keys in the window:
    g      go / stop. The centre leaving the arena stops a run. Interior tape does not.
    click  while stopped: go to that point only, as on the open floor of training
    r      while stopped: forget the click and go to the disc again
    h      while stopped: swap head and tail, if the tracker has them the wrong way round
    p      on Mac, show or hide the placement guide while stopped
    d      while stopped: toggle 30 cm subgoals and the original route
The goal is the disc cut from an envelope, wherever it lies. The diamonds mark the
waypoints, found anew with every picture until go. The arrow is the heading the policy is told. Check both
by eye before going: after that, head and tail stay the way they were and the goal stays
where it was. The thin green frame is where the border is taken to be; it follows the tape
until go and must lie on it.
    q      quit

The wave fades out within a second after stopping, and also when the computer or
the cable fails. Every run is kept in runs_real/<time>/:
    decisions.csv  what the policy saw and chose, every second
    pictures.csv   every picture while walking: the joints, the board's gait, the heading
    arena.mp4      the window
    log.txt        go, stop and why
"""
import argparse
import csv
import hashlib
import struct
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .policy import (ACTION_SECONDS, ARENA_SIZE, GOAL_RADIUS, NODES, SAMPLE_SECONDS, WAYPOINT_RADIUS,
                     CPGState, Policy, route_from)
from .tracker import RIB_MIDDLE
from .vision import Snake, Vision, open_camera

# Stop when the snake is hidden this long. The policy is told how old each picture is, as a
# share of 3 s, and training never left it without a picture for longer. A decision; was 1 s.
LOST_SECONDS = 3.
# A picture is not used when its points lie further from those of the last picture used than
# half the body, 17 cm, plus what the snake can crawl in between. 0.2 m/s is assumed: twice
# the fastest gait measured, 11 cm/s.
JUMP, SPEED = 0.17, 0.2
STILL = CPGState(np.zeros(8), 0., 0.)  # the gait when no board is connected: straight
HERE = Path(__file__).parent
SUBGOAL_SPACING = 0.30  # m, an experimental target spacing on long straight legs


def spaced_route(head, route):
    """Subdivide each straight leg evenly, preserving every original turn and the exact goal."""
    points = []
    for end in route:
        count = max(1, int(np.linalg.norm(end - head) / SUBGOAL_SPACING + 0.5))
        points.extend(head + (end - head) * i / count for i in range(1, count))
        points.append(end)
        head = end
    return np.asarray(points)


@lru_cache(maxsize=16)
def label(text, colour):
    """Render the Mac guide once per label, in OpenCV channel order."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', 19)
    box = Image.new('RGB', (int(font.getlength(text)) + 20, 32), colour)
    ImageDraw.Draw(box).text((10, 4), text, font=font, fill='white')
    return np.asarray(box)


def placement(view, vision, snake, goal):
    """Show the straight start on the top corridor. Only draw on the display copy."""
    tracker = vision.tracker
    tail = NODES['TL'] * 100
    head = tail + [(tracker.n_joints - 1) * tracker.joint_pitch, 0.]
    targets = np.array([tail, head, NODES['TR'] * 100])
    pixels = vision.to_cm.to_px(targets)
    if tracker.camera:
        foot = np.array(tracker.camera[:2])
        pixels[:2] = foot + (pixels[:2] - foot) * tracker.raised(RIB_MIDDLE)
    positions = [None, None, goal] if snake is None else [snake.points[-1], snake.points[0], goal]
    tail_px, head_px, disc_px = np.rint(pixels).astype(int)
    for x in range(tail_px[0], head_px[0], 14):
        cv2.line(view, (x, tail_px[1]), (x + 7, tail_px[1]), (255, 220, 80), 4)
    cv2.arrowedLine(view, head_px + [16, 0], head_px + [80, 0], (190, 0, 160), 4, tipLength=.3)
    cv2.rectangle(view, disc_px - 20, disc_px + 20, (0, 200, 255), 3)
    for i, (name, point, target, px) in enumerate(zip(('尾巴放這裡', '蛇頭朝右', '黃片放這裡'),
                                                   positions, targets, np.rint(pixels).astype(int))):
        # 4 cm is a visual placement tolerance only. It never changes the route or the controls.
        aligned = point is not None and np.linalg.norm(point * 100 - target) < 4.
        colour = (58, 124, 0) if aligned else ((0, 94, 168) if i == 2 else (164, 71, 12))
        tag = label(name, colour)
        x, y = px
        left = x - tag.shape[1] // 2
        view[34:66, left:left + tag.shape[1]] = tag
        cv2.arrowedLine(view, (x, 66), (x, y - 22), colour, 3, tipLength=.25)
        if i != 2:
            cv2.drawMarker(view, (x, y), colour, cv2.MARKER_CROSS, 24, 3)
    hint = label('放好後標籤會變綠    g 開跑    h 對調頭尾    p 隱藏提示', (55, 41, 27))
    view[-38:-6, 10:10 + hint.shape[1]] = hint


class Camera:
    """Reads pictures as fast as the camera gives them and keeps only the newest.

    A picture that waits in the driver while the last one is recognized is old before anyone
    looks at it: 0.15-0.68 s from a light changing to its recognition being done, where the
    camera alone took 0.06-0.19 s (scripts/sysid/latency.py, 2026-12-27)."""

    def __init__(self, capture):
        self.capture = capture
        self.fresh = threading.Condition()
        self.picture = None  # the newest one nobody took yet, and when it was read
        self.open = True
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while self.open:
            ok, frame = self.capture.read()
            with self.fresh:
                self.picture = frame, time.perf_counter()
                self.open = self.open and ok
                self.fresh.notify()

    def newest(self):
        """Waits for a picture newer than the last one taken. Returns it and when it was read."""
        with self.fresh:
            if not self.fresh.wait_for(lambda: self.picture or not self.open, timeout=2.) or not self.open:
                raise SystemExit('The camera stopped')
            picture, self.picture = self.picture, None
        return picture

    def close(self):
        self.open = False
        self.thread.join(1.)
        self.capture.release()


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
        answer = self.serial.read(47)
        if len(answer) < 47 or answer[:2] != b'\xA5S' or sum(answer[2:-1]) & 0xFF != answer[-1]:
            raise OSError('The board does not answer. Is the arduino/cpg of this commit on it?')
        *phi, r, _, offset = struct.unpack('<11f', answer[2:-1])
        return CPGState(np.array(phi), r, offset)

    def walk(self, freq, amp, phase, bias):
        """Hz, then degrees. Repeat within 3 s or the snake stops."""
        self.send(b'G', struct.pack('<4f', freq, amp, phase, bias))

    def stop(self):
        self.send(b'X')

    def close(self):
        self.serial.close()


class Run:
    """One try: from pressing g until the snake arrives, gets lost or is stopped."""

    def __init__(self, policy, board, route):
        self.policy, self.board, self.route = policy, board, list(route)  # the waypoints left
        policy.reset()  # as an episode of training starts: the policy knows nothing from before
        self.next = self.seen = time.perf_counter()
        self.snake = None
        self.sent = self.recorded = 0
        self.gap = False

    def usable(self, reason=None):
        # The last action needs a next decision or a terminal state, as in training/real.py.
        terminal = not self.gap and reason in ('out_of_bounds', 'GOAL REACHED')
        return self.recorded if terminal else max(0, self.recorded - 1)

    def steady(self, snake, now):
        """This picture's snake with head and tail as in the last picture used; None if it jumped.

        The tracker swaps the two now and then and keeps them swapped for up to 4 s: 10 times
        in 18 minutes of recordings without a hand (2026-12-28). The snake cannot turn round
        between two pictures, and which end is the head was checked by eye before going."""
        if snake is None or self.snake is None:
            return snake
        last = self.snake.points
        if np.abs(snake.points[::-1] - last).sum() < np.abs(snake.points - last).sum():
            points = snake.points[::-1]
            ahead = points[0] - points[1]
            snake = Snake(points, ahead / np.linalg.norm(ahead))
        far = np.linalg.norm(snake.points - last, axis=1).mean()
        return snake if far <= JUMP + SPEED * (now - self.seen) else None

    def update(self, snake, now):
        """After the policy has seen this picture. snake: None if it was not found in it.

        Returns why the run ended, or None, and the decision made now, if any."""
        if snake:
            if self.snake is not None and now - self.seen > SAMPLE_SECONDS:
                self.gap = True
            if not self.gap:
                self.recorded = self.sent
            self.snake, self.seen = snake, now
        if now - self.seen > LOST_SECONDS:
            return 'the snake is hidden', None
        if self.snake is None:
            return None, None
        points = self.snake.points
        # As in SnakeEnv, the centre is the mean of all eight servo axes.
        # Check every recognized picture, before awarding a goal or sending a gait.
        centre = points.mean(axis=0)
        if np.any(centre < 0.) or np.any(centre > ARENA_SIZE):
            return 'out_of_bounds', None
        if len(self.route) > 1 and np.linalg.norm(points[0] - self.route[0]) <= WAYPOINT_RADIUS:
            self.route.pop(0)  # reached: the next waypoint is the goal now
        if len(self.route) == 1 and np.linalg.norm(points[0] - self.route[0]) <= GOAL_RADIUS:
            return 'GOAL REACHED', None
        if now < self.next:
            return None, None
        late = now - self.next
        self.next = self.next + ACTION_SECONDS if late < ACTION_SECONDS else now + ACTION_SECONDS
        observation = self.policy.observe(now, self.route)
        params = self.policy.decide(observation)
        try:
            self.board.walk(**params)
        except OSError as error:
            return str(error), None
        self.sent += 1
        if snake and not self.gap:
            self.recorded = self.sent
        return None, [now, now - self.seen, late, len(self.route), *params.values(), *observation]


def main(camera, policy, board, title, dense=True):
    """board: a Board or the same methods for another one, or None to only watch."""
    folder = HERE / 'runs_real' / time.strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True)
    log, decisions, pictures = (open(folder / name, 'w', newline='', buffering=1)
                                for name in ('log.txt', 'decisions.csv', 'pictures.csv'))

    def say(text):
        print(text)
        log.write(f'{time.perf_counter():.6f} {text}\n')

    csv.writer(decisions).writerow(['time', 'snake_age', 'late', 'waypoints_left', 'freq', 'amp', 'phase', 'bias']
                                   + [f'obs{i}' for i in range(policy.model.obs_dim)])
    csv.writer(pictures).writerow(['taken', 'recognized'] + [f'{axis}{i}' for i in range(1, 9) for axis in 'xy']
                                  + [f'phase{i}' for i in range(1, 9)] + ['amplitude', 'offset', 'heading'])
    capture, name = open_camera(camera)
    vision = Vision(name)
    if board:
        board.state()  # fails now rather than after pressing g
    say(f'{title}, camera {name}')

    route, clicked, run, video = None, False, None, None  # route: None until snake and disc are found
    guide = sys.platform == 'darwin'
    goal = None

    def on_mouse(event, x, y, *_):
        nonlocal route, clicked
        if event == cv2.EVENT_LBUTTONDOWN and run is None and not guide:
            route, clicked = vision.to_cm([x, y])[None] / 100, True
            say(f'Goal {route[0].round(2)}')

    def to_px(point):
        return vision.to_cm.to_px(np.asarray(point) * 100).astype(int).tolist()

    walks = samples = 0

    def stop(why):
        nonlocal run, walks, samples
        board.stop()
        walks += int(run.sent > 0)
        samples += run.usable(why)
        run, vision.hold = None, False
        say(f'STOP: {why}')
        print(f'{walks} walks, {samples} usable actions')

    cv2.namedWindow('snake')
    cv2.setMouseCallback('snake', on_mouse)
    camera = Camera(capture)
    try:
        while True:
            frame, taken = camera.newest()
            # The gait now, and not when the recognition is done: the picture shows this moment.
            state = STILL
            if board:
                try:
                    state = board.state()
                except OSError as error:
                    if run:
                        stop(str(error))
            snake = vision.look(frame, taken)
            now = time.perf_counter()
            if run:
                snake = run.steady(snake, now)
            elif not clicked:
                goal = vision.goal()
                if snake and goal is not None:
                    tail_to_head = snake.points[0] - snake.points[-1]
                    route = route_from(snake.points[0], tail_to_head / np.linalg.norm(tail_to_head), goal)
                    if dense and route is not None:
                        route = spaced_route(snake.points[0], route)
                else:
                    route = None
            ahead = policy.see(snake.points, state, taken, now) if snake else None
            if run and snake:
                csv.writer(pictures).writerow([taken, now, *snake.points.ravel(), *state.phi, state.r,
                                               state.offset, ahead])
            if run:
                why, decision = run.update(snake, now)
                if decision:
                    csv.writer(decisions).writerow(decision)
                if why:
                    stop(why)

            view = vision.picture()
            guiding = guide and run is None and not clicked
            left = run.route if run else [] if route is None else route
            for i, point in enumerate(left[:-1]):
                x, y = to_px(point)
                colour = (40, 170, 0) if i else (225, 85, 0)
                cv2.drawMarker(view, (x, y), colour, cv2.MARKER_DIAMOND, 18, 3)
                cv2.putText(view, str(i + 1), (x - 7, y + 33), cv2.FONT_HERSHEY_SIMPLEX, .65, colour, 2)
            if len(left) and not guiding:
                cv2.drawMarker(view, to_px(left[-1]), (0, 190, 255), cv2.MARKER_SQUARE, 30, 3)
            mode = 'Direct goal' if clicked else '30 cm subgoals' if dense else 'Original route'
            banner = f'{policy.model.obs_dim} inputs | {mode} | ' + (f'{len(left)-1} subgoals + goal' if len(left) else 'No route')
            if not run:
                banner += ' | d = change route spacing'
            cv2.rectangle(view, (0, 0), (view.shape[1], 30), (55, 41, 27), -1)
            cv2.putText(view, banner, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
            if ahead is not None and not guiding:
                tip = policy.centre + 0.2 * np.array([np.cos(ahead), np.sin(ahead)])
                cv2.arrowedLine(view, to_px(policy.centre), to_px(tip), (255, 0, 255), 2, cv2.LINE_AA, tipLength=0.3)
            if guiding:
                placement(view, vision, snake, goal)
            else:
                cv2.putText(view, 'WALKING (g = stop)' if run else 'g = go, click = goal, r = course, h = swap head, q = quit',
                            (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if run else (0, 120, 0), 2)
            count = samples + (run.usable() if run else 0)
            status = f'{walks} walks complete | {count} usable actions'
            if run and run.gap:
                status += ' | tracking gap: stop and reset'
            cv2.putText(view, status, (10, view.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 0, 0), 2)
            cv2.imshow('snake', view)
            if video is None:
                video = cv2.VideoWriter(str(folder / 'arena.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 15, vision.size)
            if run:
                video.write(view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                if run:
                    stop('key')
                break
            if key == ord('h') and run is None:
                vision.tracker.flip_head()
            if key == ord('p') and run is None and sys.platform == 'darwin':
                guide = not guide
            if key == ord('r') and run is None:
                clicked = False
            if key == ord('d') and run is None and not clicked:
                dense = not dense
            if key == ord('g') and board:
                if run:
                    stop('key')
                elif route is None:
                    say('No way to go: the snake, the disc or a way between them was not found')
                else:
                    say(f'{policy.model.obs_dim} inputs, {mode}')
                    run, vision.hold = Run(policy, board, route), True
                    say(f'GO to {np.asarray(route).tolist()}')
    finally:
        camera.close()
        cv2.destroyAllWindows()
        if video:
            video.release()
        if board:
            board.stop()
            board.close()
        say('CLOSED')
        log.close()
        decisions.close()
        pictures.close()
        print(f'Saved in {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', default='0', help='index or part of the name')
    parser.add_argument('--port', help='for example COM3; without it only the camera runs')
    parser.add_argument('--model', type=Path, default=HERE / 'best_model.zip', help='.zip from training/models/')
    parser.add_argument('--original-route', action='store_true', help='Start with the original waypoints, as with d')
    args = parser.parse_args()
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    main(args.camera, Policy(args.model), Board(args.port) if args.port else None,
         f'Model {args.model}, sha256={digest}, {"board " + args.port if args.port else "no board"}',
         dense=not args.original_route)
