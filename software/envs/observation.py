import numpy as np
from gymnasium import spaces

HISTORY = 10
N_ACTIONS = 4


def get_observation(positions, head, phi, r, r_dot, action, goal, lines):
    """Tracked XY frames oldest first, head direction, per-joint CPG state head first,
    last action, then map coordinates."""
    # CPG phases grow without bound. Wrap them here only: the CPG couples phase differences.
    phase = np.mod(phi + np.pi, 2 * np.pi) - np.pi
    state = np.column_stack((phase, r, r_dot))
    return np.concatenate((np.asarray(positions).ravel(), head, state.ravel(), action,
                           goal, lines.ravel())).astype(np.float32)


def observation_space(n_joints, n_lines):
    size = (2 * (HISTORY + 1) + 3) * n_joints + 2 + N_ACTIONS + 2 + 4 * n_lines
    return spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
