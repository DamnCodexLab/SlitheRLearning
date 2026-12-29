"""Pictures of the snake and the gait on the board -> which gait it should use next, with a trained model.

This repeats training/envs/policy_io.py and what it needs of the task, because the
computer at the robot has no training environment. test_policy.py compares them: run it
after every change on either side.
"""
from __future__ import annotations

import io
import pickle
import zipfile
from collections import OrderedDict, deque
from pathlib import Path
from typing import NamedTuple

import numpy as np

# The task the model was trained on: training/envs/config.py
ARENA_SIZE = np.array([2.13, 1.20])  # m
LINES = np.array([
    ((1.469, 0.312), (1.472, 0.906)), ((1.272, 0.904), (1.834, 0.908)), ((0.626, 0.000), (0.629, 0.605)),
    ((0.973, 0.308), (1.469, 0.312)), ((1.831, 0.299), (1.837, 0.669)), ((0.283, 0.898), (0.645, 0.901)),
    ((0.299, 0.304), (0.305, 0.613)), ((0.981, 0.608), (0.981, 0.909)),
])
LINE_WIDTH = 0.02
# The ways through the maze: nodes in the middle of its corridors and the straight ways
# between them. Training walks them; route_from finds the way from the snake to the goal.
NODES = {name: np.array(point) for name, point in dict(
    TL=(0.15, 1.05), J1=(0.80, 1.05), J2=(1.12, 1.05), TR=(1.98, 1.05), RC=(1.98, 0.79), BR=(1.98, 0.15),
    BE=(1.65, 0.15), PK=(1.65, 0.79), CB=(0.80, 0.15), J3=(0.80, 0.46), J0=(0.80, 0.75), RM=(1.12, 0.46),
    UR=(0.47, 0.75), BC=(0.47, 0.15), LB=(0.15, 0.15), LM=(0.15, 0.75)).items()}
WAYS = tuple(way.split() for way in (
         'TL J1', 'J1 J2', 'J2 TR', 'TR RC', 'RC BR', 'BR BE', 'BE CB', 'BE PK', 'PK RC', 'CB J3', 'J3 J0',
         'J0 J1', 'J3 RM', 'RM J2', 'J0 UR', 'UR BC', 'BC LB', 'LB LM', 'LM TL', 'LM UR'))
WAYPOINT_RADIUS = 0.10
GOAL_RADIUS = 0.05
ACTION_SECONDS = 1.0
ACTION_RANGES = dict(freq=(0.5, 1.), amp=(30., 50.), phase=(25., 35.), bias=(-15., 15.))

# What the policy sees: training/envs/policy_io.py, which says why
SAMPLES = 10
SAMPLE_SECONDS = 0.3
MOTION_SECONDS = 1.0
ACTIONS = 3
OBS_DIM = SAMPLES * 6 + ACTIONS * len(ACTION_RANGES) + 4 + 2 + 2  # waypoints, phase, displacement
RAY_ANGLES = np.deg2rad(np.arange(-90, 91, 30))
RAY_RANGE = 0.60  # m, two corridor widths
RAY_OBS_DIM = OBS_DIM + len(RAY_ANGLES)
WINDOW = 2.0
SMOOTH = 0.5
GAIN = 0.625       # the middle of motor_gain in training/sim/config.py
LINE_SCALE = 0.3
JOINT_LIMIT = 55.  # deg, where the model and the board clip a command


def action_to_params(action):
    """CPG settings for an action, clipped to [-1, 1]."""
    return {name: (high + low) / 2 + (high - low) / 2 * a
            for (name, (low, high)), a in zip(ACTION_RANGES.items(), np.clip(action, -1, 1))}


class CPGState(NamedTuple):
    """The gait generator on the board. Only the board knows it: clocks drift apart."""
    phi: np.ndarray  # rad, per joint, head first
    r: float         # deg, amplitude
    offset: float    # deg, steering


def angles(cpg):
    """The joint angles the board commands in that state, in degrees, head first."""
    return np.clip(cpg.r * np.sin(cpg.phi) + cpg.offset, -JOINT_LIMIT, JOINT_LIMIT)


def body_direction(points, angles):
    """Which way the body lies, in radians: the commanded shape turned until it lies on the points."""
    bend = np.deg2rad(GAIN * np.asarray(angles)[1:-1])
    link = np.append(np.cumsum(bend[::-1])[::-1], 0.)  # each link against the last one, head first
    steps = np.column_stack((np.cos(link), np.sin(link)))
    shape = np.vstack((np.cumsum(steps[::-1], axis=0)[::-1], np.zeros(2)))
    p = shape - shape.mean(axis=0)
    o = points - points.mean(axis=0)
    turn = np.arctan2(p[:, 0] @ o[:, 1] - p[:, 1] @ o[:, 0], np.sum(p * o))
    return turn + link.mean()


def heading(samples):
    """Where the snake is heading at the newest sample, in radians: its direction over the
    last WINDOW seconds without the part that swings with the CPG's phase.
    samples: per picture the time in s, body_direction and the phase of one joint, newest last
    """
    time, direction, phase = np.asarray(samples).T
    X = np.column_stack((np.ones_like(time), time - time[-1], np.sin(phase), np.cos(phase)))
    gram = X.T @ X
    gram[1:, 1:] += SMOOTH * np.eye(3)
    return direction[-1] + np.linalg.solve(gram, X.T @ (direction - direction[-1]))[0]


def turned(vector, angle):
    """An arena vector as the snake sees it: along its heading, then to its left."""
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(vector) @ np.array([[c, -s], [s, c]])


def on_way(point, way):
    """How far the point lies from a way, and how far along it from its first node, in metres."""
    start, end = NODES[way[0]], NODES[way[1]]
    along = (end - start) / np.linalg.norm(end - start)
    at = float(np.clip((point - start) @ along, 0., np.linalg.norm(end - start)))
    return float(np.linalg.norm(start + at * along - point)), at


def route_from(head, ahead, goal):
    """The waypoints from a snake to a goal, both anywhere in the maze: along the ways as
    training walks them (training/envs/snake_env.py), never back the way it came, the shortest
    such. None if there is none.
    head, goal: m; ahead: the unit vector from tail to head
    """
    # The way the snake lies on: of those within WAYPOINT_RADIUS of the nearest, the one, and
    # the direction along it, that points most the way the snake does; of two such the nearer.
    far = min(on_way(head, way)[0] for way in WAYS)

    def fits(way):
        along = NODES[way[1]] - NODES[way[0]]
        return round(float(along @ ahead / np.linalg.norm(along)), 3), -on_way(head, way)[0]
    first = max(((a, b) for way in WAYS if on_way(head, way)[0] <= far + WAYPOINT_RADIUS for a, b in (way, way[::-1])),
                key=fits)
    # The way the goal lies on. Beyond a corner two are as near: the first, also in the FPGA's arithmetic.
    near = min(on_way(goal, way)[0] for way in WAYS)
    last = next(way for way in WAYS if on_way(goal, way)[0] <= near + 1e-4)
    if set(first) == set(last) and (goal - head) @ (NODES[first[1]] - NODES[first[0]]) > 0:
        return np.array([goal])
    best = [np.inf, None]

    def walk(names, metres):
        if metres >= best[0]:
            return
        if names[-1] in last and names[-2] not in last:  # there: along the last way to the goal
            metres += np.linalg.norm(goal - NODES[names[-1]])
            if metres < best[0] - 1e-4:  # of two ways of the same length the first, also in the FPGA's arithmetic
                best[:] = metres, names[1:]
            return
        for a, b in WAYS:
            if names[-1] in (a, b) and names[-2] not in (a, b):
                name = b if a == names[-1] else a
                if name not in names[1:]:
                    walk(names + [name], metres + np.linalg.norm(NODES[name] - NODES[names[-1]]))

    walk(list(first), np.linalg.norm(NODES[first[1]] - head))
    return None if best[1] is None else np.array([NODES[name] for name in best[1]] + [goal])


def nearest(point):
    """Metres from the point to the border or to the edge of a tape, whichever is closer, and
    the unit vector towards it: training/envs/arena.py."""
    gaps = point[0], ARENA_SIZE[0] - point[0], point[1], ARENA_SIZE[1] - point[1]
    side = int(np.argmin(gaps))
    best, towards = gaps[side], np.array([(-1., 0.), (1., 0.), (0., -1.), (0., 1.)][side])
    for start, end in LINES:
        along = end - start
        reach = start + np.clip((point - start) @ along / (along @ along), 0., 1.) * along - point
        far = np.linalg.norm(reach)
        if 0. < far and far - LINE_WIDTH / 2 < best:
            best, towards = far - LINE_WIDTH / 2, reach / far
    return best, towards


def ray_distances(centre, heading, lines):
    """Right to left, distance to the border or a rounded tape edge, scaled to [0, 1]."""
    angles = heading + RAY_ANGLES
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    if np.any(centre <= 0.) or np.any(centre >= ARENA_SIZE):
        return np.zeros(len(angles))
    wall = np.where(direction > 0., ARENA_SIZE - centre, -centre)
    with np.errstate(divide='ignore'):
        distance = np.where(direction != 0., wall / direction, np.inf).min(axis=1)

    # The long sides of each tape in its local frame. A ray can enter a
    # rounded end even if it misses both sides, so check both end discs too.
    radius = LINE_WIDTH / 2
    segment = lines[:, 1] - lines[:, 0]
    lengths = np.linalg.norm(segment, axis=1)
    along = segment / lengths[:, None]
    normal = np.column_stack((-along[:, 1], along[:, 0]))
    offset = centre - lines[:, 0]
    x = (offset * along).sum(axis=1)
    y = (offset * normal).sum(axis=1)
    if np.any((x - x.clip(0., lengths)) ** 2 + y ** 2 <= radius ** 2):
        return np.zeros(len(angles))
    dy = direction @ normal.T
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (np.copysign(radius, y) - y) / dy
        at = x + t * (direction @ along.T)
    enters = (np.abs(y) > radius) & (t >= 0.) & (at >= 0.) & (at <= lengths)
    distance = np.minimum(distance, np.where(enters, t, np.inf).min(axis=1, initial=RAY_RANGE))

    ends = lines.reshape(-1, 2) - centre
    forward = direction @ ends.T
    side = direction[:, 0, None] * ends[:, 1] - direction[:, 1, None] * ends[:, 0]
    chord = radius ** 2 - side ** 2
    entry = forward - np.sqrt(np.maximum(chord, 0.))
    caps = np.where((chord >= 0.) & (entry >= 0.), entry, np.inf)
    return np.minimum(distance, caps.min(axis=1, initial=RAY_RANGE)) / RAY_RANGE


class Policy:
    """A trained model with the memory it needs. Call reset before every run."""

    def __init__(self, path):
        self.model = SacActor(path)
        if self.model.obs_dim not in (OBS_DIM, RAY_OBS_DIM):
            raise SystemExit(f'This model takes {self.model.obs_dim} inputs, expected {OBS_DIM} or {RAY_OBS_DIM}')
        self.reset()

    def reset(self):
        self.fit = deque()       # per picture: when it was taken, body_direction, the phase of joint 1
        self.pictures = deque()  # recognition time, heading, tape distance and direction, centre, phase, read time
        self.actions = deque(np.zeros((ACTIONS, len(ACTION_RANGES))), maxlen=ACTIONS)
        self.centre = np.zeros(2)

    def see(self, points, cpg, taken, now):
        """Take in a picture in which the snake was found. Returns its heading in radians.

        points: servo axes head first, in arena metres
        cpg: the board's state when the picture was taken, at `taken` s
        now: when the recognition was done, in s. From then on the policy can know the picture
        """
        direction = body_direction(points, angles(cpg))
        if self.fit:  # on from the last picture, not jumping by a whole turn
            direction += 2 * np.pi * round((self.fit[-1][1] - direction) / (2 * np.pi))
        self.fit.append((taken, direction, cpg.phi[0]))
        while self.fit[0][0] < taken - WINDOW - 1e-9:
            self.fit.popleft()
        self.centre = points.mean(axis=0)
        ahead = heading(self.fit)
        metres, towards = nearest(self.centre)
        self.pictures.append((now, ahead, metres, *turned(towards, ahead), *self.centre, cpg.phi[0], taken))
        # One picture stays that is older than the furthest look back.
        while len(self.pictures) > 1 and self.pictures[1][0] <= now - SAMPLES * SAMPLE_SECONDS:
            self.pictures.popleft()
        return ahead

    def observe(self, now, route):
        """What the model sees at `now` s, after at least one picture. route: the waypoints left, in arena metres."""
        pictures = np.asarray(self.pictures)
        # Newest look first. While no picture is as old as a look back asks for, it gets the oldest.
        at = np.searchsorted(pictures[:, 0], now - SAMPLE_SECONDS * np.arange(SAMPLES) + 1e-9) - 1
        time, ahead, metres, *towards = pictures[np.maximum(at, 0), :5].T
        yaw, phase = pictures[-1, 1], pictures[-1, 7]
        back = ahead - yaw
        # Measure motion between pictures using read times, independent of recognition latency.
        taken = pictures[:, 8]
        before = max(0, np.searchsorted(taken, taken[-1] - MOTION_SECONDS + 1e-9) - 1)
        parts = (
            np.column_stack((np.cos(back), np.sin(back), metres / LINE_SCALE, *towards,
                             (now - time) / (SAMPLES * SAMPLE_SECONDS))),
            self.actions,
            turned(np.array([route[0], route[min(1, len(route) - 1)]]) - self.centre, yaw),
            (np.sin(phase), np.cos(phase)),
            turned(self.centre - pictures[before, 5:7], yaw),
        )
        if self.model.obs_dim == RAY_OBS_DIM:
            parts += (ray_distances(self.centre, yaw, LINES),)
        return np.concatenate([np.ravel(part) for part in parts]).astype(np.float32)

    def decide(self, observation):
        """The next CPG settings."""
        self.actions.append(np.clip(self.model(observation).astype(float), -1, 1))
        return action_to_params(self.actions[-1])


# ---------------------------------------------------------------- reading the .zip without torch
_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
       "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_}


def _load_state_dict(raw: bytes) -> dict:
    z = zipfile.ZipFile(io.BytesIO(raw))
    root = z.namelist()[0].split("/")[0]

    def rebuild(storage, offset, size, stride, *_):
        n = int(np.prod(size)) if size else 1
        a = np.lib.stride_tricks.as_strided(
            storage[offset:], shape=tuple(size),
            strides=tuple(s * storage.itemsize for s in stride)) if size else storage[offset:offset + 1]
        return np.array(a[:n] if not size else a)

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "collections" and name == "OrderedDict":
                return OrderedDict
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if mod == "torch" and name in _DT:
                return name
            raise pickle.UnpicklingError(f"not allowed: {mod}.{name}")

        def persistent_load(self, pid):
            _, stype, key, _loc, _n = pid
            dt = _DT[stype if isinstance(stype, str) else stype]
            return np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dt)

    return U(io.BytesIO(z.read(f"{root}/data.pkl"))).load()


class SacActor:
    """The deterministic actor of a Stable-Baselines3 .zip: tanh(mu(relu(W2 relu(W1 obs)))).

    Only the tensors are read: the unpickler allows nothing but the few names a state_dict needs."""

    def __init__(self, path: str | Path):
        with zipfile.ZipFile(path) as z:
            sd = _load_state_dict(z.read("policy.pth"))
        self.layers = []
        i = 0
        while f"actor.latent_pi.{i}.weight" in sd:
            self.layers.append((sd[f"actor.latent_pi.{i}.weight"], sd[f"actor.latent_pi.{i}.bias"]))
            i += 2
        self.mu = (sd["actor.mu.weight"], sd["actor.mu.bias"])
        self.obs_dim = self.layers[0][0].shape[1]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, np.float32).reshape(-1)
        if x.size != self.obs_dim:
            raise ValueError(f"observation has {x.size} values, the model wants {self.obs_dim}")
        for w, b in self.layers:
            x = np.maximum(w @ x + b, 0.0)
        return np.tanh(self.mu[0] @ x + self.mu[1])
