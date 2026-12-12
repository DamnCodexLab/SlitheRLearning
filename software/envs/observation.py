"""World XY in metres. No dependency on MuJoCo or the controller."""
import numpy as np
from gymnasium import spaces


def get_observation(snake_positions, obstacle_lines, goal):
    """Head first, then both endpoints of each tape line, then the goal."""
    return np.concatenate([
        np.asarray(snake_positions).reshape(-1),
        np.asarray(obstacle_lines).reshape(-1),
        np.asarray(goal).reshape(2),
    ]).astype(np.float32)


def observation_space(n_joints, n_lines):
    sample = get_observation(np.zeros((n_joints, 2)), np.zeros((n_lines, 2, 2)), (0, 0))
    return spaces.Box(-np.inf, np.inf, shape=sample.shape, dtype=np.float32)
