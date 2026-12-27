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
from .config import ACTION_RANGES

SAMPLE_SECONDS = 0.1  # between two samples of the heading and of the nearest tape
SAMPLES = 30          # samples the policy sees: the last three seconds
ACTIONS = 3           # actions the policy sees; the newest is the one the CPG is running
# Seconds of samples the heading is fitted on: one gait cycle at 0.5 Hz. In the model the
# heading is then 1.4 deg (rms) off the true one while a gait is held, where the body's own
# direction is 9 deg off, and 4 deg off when a random action replaces the gait every 2 s;
# with 2.5 s that is 5 deg and with 3 s 6 deg (15 episodes each, 2026-12-27).
WINDOW = 2.0
# Keeps the fit from inventing a swing or a turn out of a handful of samples, as at the start
# of an episode. Small against the 20 samples of a full window. Assumed.
SMOOTH = 0.5
# Share of a commanded angle that a joint reaches: the middle of what the model draws from.
GAIN = float(np.mean(RANDOMIZATION['motor_gain']))
LINE_SCALE = 0.3      # m, about the width of a corridor on the real course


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
    samples: rows of time in s, body_direction and the CPG phase of one joint, newest last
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


def observation_parts(headings, lines, actions, centre, waypoints):
    """Everything the policy sees, in order, about [-1, 1] except distances in metres.

    Use only what the real robot also knows: these arguments, never the simulation.
    headings: heading() at the last SAMPLES samples, oldest first
    lines: per sample the metres from the snake's centre to the nearest tape or border and the
        unit vector towards it as the snake saw it then
    actions: the last ACTIONS actions, oldest first
    centre: mean of the recognized servo axes now, in arena metres
    waypoints: the one ahead and the one after it, in arena metres; twice the goal at the end
    """
    headings = np.asarray(headings)
    back = headings - headings[-1]
    return dict(
        heading=np.column_stack((np.cos(back), np.sin(back))),
        lines=np.asarray(lines) * [1 / LINE_SCALE, 1., 1.],
        actions=actions,
        waypoints=turned(np.asarray(waypoints) - centre, headings[-1]),
    )


def get_observation(*args):
    """The parts as one flat vector."""
    parts = observation_parts(*args).values()
    return np.concatenate([np.ravel(part) for part in parts]).astype(np.float32)
