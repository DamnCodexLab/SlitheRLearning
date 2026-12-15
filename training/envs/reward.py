import numpy as np

from .config import (DISTANCE_COST, DISTANCE_DECAY, END_REWARD, GOAL_RADIUS, PROGRESS_REWARD,
                     TIME_COST)


def step_reward(route_distance, elapsed, reason, progress):
    """Reward of one action. Progress is how far the route distance shrank, in metres."""
    # Physical arrival takes precedence over grid rounding.
    gap = 0. if reason == 'success' else max(0., route_distance - GOAL_RADIUS)
    distance_cost = DISTANCE_COST * elapsed * np.expm1(-gap / DISTANCE_DECAY)
    return (float(distance_cost) - TIME_COST * elapsed + PROGRESS_REWARD * progress
            + END_REWARD.get(reason, 0.))
