from .config import END_REWARD, PROGRESS_REWARD, STEERING_CHANGE_COST, TIME_COST


def step_reward(progress, elapsed, reason, steering_change=0.):
    """Pay for route progress, charge for time and abrupt changes in normalized steering."""
    return (PROGRESS_REWARD * progress - TIME_COST * elapsed
            - STEERING_CHANGE_COST * steering_change ** 2 + END_REWARD.get(reason, 0.))
