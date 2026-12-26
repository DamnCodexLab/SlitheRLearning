from .config import END_REWARD, PROGRESS_REWARD, TIME_COST


def step_reward(progress, elapsed, reason):
    """Reward of one action: the metres the route to the goal shrank, less its seconds, and once the end."""
    return PROGRESS_REWARD * progress - TIME_COST * elapsed + END_REWARD.get(reason, 0.)
