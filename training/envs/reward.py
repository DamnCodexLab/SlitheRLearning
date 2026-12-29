from .config import (ACTION_RANGES, END_REWARD, PROGRESS_REWARD, STEERING_CHANGE_COST,
                     STEERING_CHANGE_THRESHOLD, TIME_COST, TOUCH_COST)

BIAS_SCALE = (ACTION_RANGES['bias'][1] - ACTION_RANGES['bias'][0]) / 2


def step_reward(progress, elapsed, reason, bias_change_deg=0., touching=0.):
    """Above the threshold, charge for the full change in normalized steering. touching: seconds of `elapsed`."""
    reward = PROGRESS_REWARD * progress - TIME_COST * elapsed - TOUCH_COST * touching + END_REWARD.get(reason, 0.)
    if abs(bias_change_deg) > STEERING_CHANGE_THRESHOLD:
        reward -= STEERING_CHANGE_COST * (bias_change_deg / BIAS_SCALE) ** 2
    return reward
