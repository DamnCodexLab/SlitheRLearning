from .config import END_REWARD, PROGRESS_REWARD


def step_reward(progress, reason):
    """Reward of one action: the metres the route to the goal shrank, and once the end."""
    return PROGRESS_REWARD * progress + END_REWARD.get(reason, 0.)
