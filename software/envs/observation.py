import numpy as np
from gymnasium import spaces

HISTORY = 10


def get_observation(positions, joint_angles, joint_velocities, phi, r, r_dot, goal, lines):
    """XY frames oldest first, per-joint state head first, then map coordinates."""
    state = np.column_stack((joint_angles, joint_velocities, phi, r, r_dot))
    return np.concatenate((np.asarray(positions).ravel(), state.ravel(),
                           goal, lines.ravel())).astype(np.float32)


def observation_space(n_joints, n_lines):
    size = (2 * (HISTORY + 1) + 5) * n_joints + 2 + 4 * n_lines
    return spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
