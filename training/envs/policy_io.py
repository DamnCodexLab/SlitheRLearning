"""What the policy sees and what its actions mean.

To change the observation, edit observation_parts. Its size follows by itself.
To change the actions, edit ACTION_RANGES in config.py. Each name is a CPG setting.

Then make inference/webcam/policy_obs.py do the same, until
inference/test_policy_obs.py passes, and train a new policy.
"""
import numpy as np

from .config import ACTION_RANGES

HISTORY = 10                         # earlier frames kept, one per action
AMPLITUDE = ACTION_RANGES['amp'][1]  # deg, the largest CPG amplitude an action can set
AMPLITUDE_RATE = 50.                 # deg/s, about the fastest the CPG amplitude changes


def action_to_params(action):
    """CPG settings for an action, clipped to [-1, 1]."""
    return {name: (high + low) / 2 + (high - low) / 2 * a
            for (name, (low, high)), a in zip(ACTION_RANGES.items(), np.clip(action, -1, 1))}


def scale_position(xy, arena):
    """Arena metres to about [-1, 1], with one scale for both axes to keep angles."""
    return (np.asarray(xy) - (arena.low + arena.high) / 2) / (np.max(arena.high - arena.low) / 2)


def observation_parts(points, head, cpg, action, arena):
    """Everything the policy sees, in order, scaled to about [-1, 1].

    Use only what the real robot also knows: these arguments, never the simulation.
    points: recognized servo axes in metres, (HISTORY + 1) x joints x 2, oldest first
    head: recognized direction of the head module, a unit vector
    """
    # CPG phases grow without bound. Wrap them here only: the CPG couples phase differences.
    phase = np.mod(cpg.phi + np.pi, 2 * np.pi) - np.pi
    return dict(
        points=scale_position(points, arena),
        head=head,
        cpg=np.column_stack((phase / np.pi, cpg.r / AMPLITUDE, cpg.r_dot / AMPLITUDE_RATE)),
        action=action,  # the previous one
        goal=scale_position(arena.goal, arena),
        lines=scale_position(arena.lines, arena),
    )


def get_observation(*args):
    """The parts as one flat vector."""
    parts = observation_parts(*args).values()
    return np.concatenate([np.ravel(part) for part in parts]).astype(np.float32)
