"""What the policy sees and what its actions mean.

Everything is told from the snake's own place and heading, never in arena coordinates: a
left turn then looks the same wherever it happens and on whatever map.

To change the observation, edit observation_parts. Its size follows by itself.
To change the actions, edit ACTION_RANGES in config.py. Each name is a CPG setting.

Then make inference/policy.py do the same, until
inference/test_policy.py passes, and train a new policy.
"""
import numpy as np

from sim.config import RANDOMIZATION
from .config import ACTION_RANGES, ARENA_SIZE, LINE_WIDTH

# The camera's pictures come unevenly, 5 to 30 a second, so the policy does not get them one
# by one. It gets SAMPLES looks back, SAMPLE_SECONDS apart, each the newest picture that was
# there by then, together with how old that picture is: the last 2.7 s on any camera.
SAMPLES = 10
SAMPLE_SECONDS = 0.3
MOTION_SECONDS = 1.0  # Assumed lookback for centre displacement, about one action.
ACTIONS = 3           # actions the policy sees; the newest is the one the CPG is running
# Seconds of pictures the heading is fitted on: one gait cycle at 0.5 Hz. In the model the
# heading is then 2 deg (rms) off the true one while a gait is held, where the body's own
# direction is 7 deg off, and 3 deg off when a random action replaces the gait every 2 s. That
# holds from 5 to 30 pictures a second and for pictures up to 0.6 s late, although a late
# picture is fitted with the CPG's commands of now. If every picture were late by a time of
# its own, 0.15-0.84 s, it would be 3.5 and 4 deg (10 episodes of 60 s each, 2026-12-27). Longer
# windows were worse when they were tried at 10 pictures a second: 5 deg with 2.5 s, 6 with 3 s.
WINDOW = 2.0
# Keeps the fit from inventing a swing or a turn out of a handful of pictures, as at the start
# of an episode. Small against the 10 to 60 pictures of a full window. Assumed.
SMOOTH = 0.5
# Share of a commanded angle that a joint reaches: the middle of what the model draws from.
GAIN = float(np.mean(RANDOMIZATION['motor_gain']))
LINE_SCALE = 0.3      # m, about the width of a corridor on the real course
OBS_DIM = SAMPLES * 6 + ACTIONS * len(ACTION_RANGES) + 4 + 2 + 2  # waypoints, phase, displacement
# Assume a forward fan every 30 degrees, reaching two corridor widths.
RAY_ANGLES = np.deg2rad(np.arange(-90, 91, 30))
RAY_RANGE = 0.60  # m
RAY_OBS_DIM = OBS_DIM + len(RAY_ANGLES)


def action_to_params(action):
    """CPG settings for an action, clipped to [-1, 1]."""
    return {name: (high + low) / 2 + (high - low) / 2 * a
            for (name, (low, high)), a in zip(ACTION_RANGES.items(), np.clip(action, -1, 1))}


def body_direction(points, angles):
    """Which way the body lies, in radians: the mean direction of its seven links, tail to head.

    The commanded angles say what shape the body has. That shape is turned until it lies on
    the recognized points, which uses all eight of them and not only the two ends.
    points: recognized servo axes in metres, head first, joints x 2
    angles: CPG commands in degrees, head first; the first and the last bend nothing between the axes
    """
    bend = np.deg2rad(GAIN * np.asarray(angles)[1:-1])
    link = np.append(np.cumsum(bend[::-1])[::-1], 0.)  # each link against the last one, head first
    steps = np.column_stack((np.cos(link), np.sin(link)))
    shape = np.vstack((np.cumsum(steps[::-1], axis=0)[::-1], np.zeros(2)))
    p = shape - shape.mean(axis=0)
    o = points - points.mean(axis=0)
    turn = np.arctan2(p[:, 0] @ o[:, 1] - p[:, 1] @ o[:, 0], np.sum(p * o))
    return turn + link.mean()


def heading(samples):
    """Where the snake is heading now, in radians.

    The body swings left and right with every gait cycle. Over the last WINDOW seconds its
    direction is split into a steady part that may drift and a part that follows the CPG's
    phase; the steady part at the newest sample is the heading.
    samples: per picture of the last WINDOW seconds the time in s, body_direction and the
        CPG phase of one joint, newest last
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


def observation_parts(pictures, now, actions, centre, waypoints, lines=None):
    """Everything the policy sees, in order, about [-1, 1] except distances in metres.

    Use only what the real robot also knows: these arguments, never the simulation.
    pictures: one row per recognized picture, oldest first, reaching back SAMPLES * SAMPLE_SECONDS
        or as far as there are any: the time in s, heading() then, the metres from the snake's
        centre to the nearest tape or border, the unit vector towards it as the snake saw it then,
        the centre of the eight recognized axes in arena metres and the CPG phase of joint 1
    now: the time in s
    actions: the last ACTIONS actions, oldest first
    centre: mean of the recognized servo axes in the newest picture, in arena metres
    waypoints: the one ahead and the one after it, in arena metres; twice the goal at the end
    lines: tape segments on the current map, or None to omit the seven distances
    """
    pictures = np.asarray(pictures)
    # Newest look first. While no picture is as old as a look back asks for, it gets the oldest.
    at = np.searchsorted(pictures[:, 0], now - SAMPLE_SECONDS * np.arange(SAMPLES) + 1e-9) - 1
    time, ahead, metres, *towards = pictures[np.maximum(at, 0), :5].T
    yaw, phase = pictures[-1, 1], pictures[-1, 7]
    back = ahead - yaw
    # Look back from the newest picture so a missed frame leaves the displacement unchanged.
    taken = pictures[:, 0]
    before = max(0, np.searchsorted(taken, taken[-1] - MOTION_SECONDS + 1e-9) - 1)
    parts = dict(
        samples=np.column_stack((np.cos(back), np.sin(back), metres / LINE_SCALE, *towards,
                                 (now - time) / (SAMPLES * SAMPLE_SECONDS))),
        actions=actions,
        waypoints=turned(np.asarray(waypoints) - centre, yaw),
        phase=(np.sin(phase), np.cos(phase)),
        displacement=turned(centre - pictures[before, 5:7], yaw),
    )
    if lines is not None:
        parts['rays'] = ray_distances(centre, yaw, lines)
    return parts


def get_observation(*args):
    """The parts as one flat vector."""
    parts = observation_parts(*args).values()
    return np.concatenate([np.ravel(part) for part in parts]).astype(np.float32)
