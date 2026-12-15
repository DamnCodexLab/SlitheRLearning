"""The task: map, stages, action ranges and reward.

Metres, seconds, degrees and Hz unless noted. The origin is the bottom-left
corner of the arena. Changing the map, the history or the action ranges changes
what a policy means: retrain it, and update inference/ to match.
"""
from math import pi
from typing import NamedTuple

# Map
ARENA_SIZE = (1.75, 1.50)
LINES = (  # S1 to S4
    ((0.300, 1.200), (1.750, 1.200)),
    ((1.400, 0.300), (1.400, 1.200)),
    ((0.300, 0.300), (0.300, 1.200)),
    ((0.300, 0.300), (1.400, 0.300)),
)
LINE_WIDTH = 0.02
GOAL_RADIUS = 0.05
GOAL_BOX = ((1.55, 1.00), (1.75, 1.20))  # goal centre, (low, high) corners

# Robot footprint: a disk this large at every servo axis covers its module.
BODY_RADIUS = 0.034
# Extra room around a straight start for the first lateral swing.
START_MARGIN = 0.04


class Stage(NamedTuple):
    name: str
    yaw: float       # rad
    tail_box: tuple  # tail servo axis, (low, high) corners


RIGHT_CORRIDOR = ((1.55, 0.05), (1.75, 0.25))
BOTTOM_LEFT = ((0., 0.), (0.25, 0.25))
STAGES = {
    1: Stage('Straight', pi / 2, RIGHT_CORRIDOR),
    2: Stage('Straight with domain randomization', pi / 2, RIGHT_CORRIDOR),
    3: Stage('Bottom-right turn', 0., ((0.90, 0.05), (1.10, 0.25))),
    4: Stage('Across the bottom', 0., BOTTOM_LEFT),
    5: Stage('Two turns', -pi / 2, ((0.05, 1.10), (0.15, 1.40))),
    6: Stage('Full course', pi, ((1.55, 1.25), (1.75, 1.50))),
}
REVIEW_RATE = 0.1  # share of training episodes that repeat an earlier stage

# Stage 0 runs one fixed gait up the right corridor to a goal this far ahead.
CHECK_TAIL_BOX = ((1.60, 0.16), (1.65, 0.23))
CHECK_DISTANCE = 0.50

# Episode
EPISODE_SECONDS = 60
ACTION_SECONDS = 0.5

# Policy actions in [-1, 1] span these ranges, in this order.
ACTION_RANGES = dict(
    freq=(0.5, 3.),
    amp=(10., 45.),
    phase=(30., 75.),
    bias=(-15., 15.),
)

# Reward
DISTANCE_COST = 0.30   # per second, far from the goal
DISTANCE_DECAY = 2.0   # m, keeps a gradient along the roughly 5 m full route
PROGRESS_REWARD = 10.  # per metre gained along the route
END_REWARD = dict(success=100., collision=-50., out_of_bounds=-50., timeout=-30.)
