"""What the policy sees and what its actions mean. inference/ must do exactly the same."""
import numpy as np
from gymnasium import spaces

from .config import ACTION_RANGES

HISTORY = 10
N_ACTIONS = len(ACTION_RANGES)
AMPLITUDE = ACTION_RANGES['amp'][1]  # deg, the largest CPG amplitude an action can set
AMPLITUDE_RATE = 50.                 # deg/s, about the fastest the CPG amplitude changes


def action_to_params(action):
    """CPG settings for an action, clipped to [-1, 1]."""
    return {name: (high + low) / 2 + (high - low) / 2 * a
            for (name, (low, high)), a in zip(ACTION_RANGES.items(), np.clip(action, -1, 1))}


def scale_position(xy, low, high):
    """Arena coordinates to about [-1, 1], with one scale for both axes to keep angles."""
    return (np.asarray(xy) - (low + high) / 2) / (np.max(high - low) / 2)


def get_observation(positions, head, phi, r, r_dot, action, goal, lines, low, high):
    """Tracked XY frames oldest first, head direction, per-joint CPG state head first,
    last action, then map coordinates, all scaled to about [-1, 1]."""
    # CPG phases grow without bound. Wrap them here only: the CPG couples phase differences.
    phase = np.mod(phi + np.pi, 2 * np.pi) - np.pi
    state = np.column_stack((phase / np.pi, r / AMPLITUDE, r_dot / AMPLITUDE_RATE))
    return np.concatenate((
        scale_position(positions, low, high).ravel(), head, state.ravel(), action,
        scale_position(goal, low, high), scale_position(lines.reshape(-1, 2), low, high).ravel(),
    )).astype(np.float32)


def action_space():
    return spaces.Box(-1., 1., (N_ACTIONS,), np.float32)


def observation_space(n_joints, n_lines):
    size = (2 * (HISTORY + 1) + 3) * n_joints + 2 + N_ACTIONS + 2 + 4 * n_lines
    return spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
