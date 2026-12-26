"""The task: map, stages, action ranges and reward.

Metres, seconds, degrees and Hz unless noted. The origin is the bottom-left
corner of the arena. Changing the map, the history or the action ranges changes
what a policy means: retrain it, and update inference/ to match.
"""
from math import pi
from typing import NamedTuple

# Map, as calibrated on the real floor on 2026-12-15
# (inference/calibration/arena.json, segments 5, 7, 8 and 6)
ARENA_SIZE = (2.13, 1.50)
LINES = (  # S1 to S4: top, right, left, bottom
    ((0.269, 1.212), (2.130, 1.215)),
    ((1.811, 0.309), (1.821, 1.215)),
    ((0.271, 0.302), (0.269, 1.212)),
    ((0.271, 0.302), (1.811, 0.309)),
)
LINE_WIDTH = 0.02
GOAL_RADIUS = 0.05
GOAL_BOX = ((1.93, 1.00), (2.13, 1.20))  # goal centre, (low, high) corners

# Robot footprint: a disk this large at every servo axis covers its module.
BODY_RADIUS = 0.034
# Extra room around a straight start for the first lateral swing.
START_MARGIN = 0.04


class Stage(NamedTuple):
    name: str
    yaw: float       # rad
    tail_box: tuple  # tail servo axis, (low, high) corners


RIGHT_CORRIDOR = ((1.93, 0.05), (2.13, 0.25))
STAGES = {
    1: Stage('Straight', pi / 2, RIGHT_CORRIDOR),
    2: Stage('Straight with domain randomization', pi / 2, RIGHT_CORRIDOR),
    3: Stage('Bottom-right turn', 0., ((1.28, 0.05), (1.48, 0.25))),
    4: Stage('Across the bottom', 0., ((0., 0.), (0.25, 0.25))),
    5: Stage('Two turns', -pi / 2, ((0.05, 1.10), (0.15, 1.40))),
    6: Stage('Full course', pi, ((1.93, 1.25), (2.13, 1.50))),
}
REVIEW_RATE = 0.1  # share of training episodes that repeat an earlier stage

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

# Forward motion on the floor, not demonstrations of reaching a goal.
# Serpentine (video frequency), then fixed gaits 1, 2, 6 and 7 from 2026-12-26.
# Same order and units as ACTION_RANGES.
FORWARD_GAITS = (
    (0.56, 30., 32.73, 0.),
    (0.8, 45., 30., 0.),
    (1., 45., 30., 0.),
    (1.5, 30., 30., 0.),
    (2., 30., 30., 0.),
)

# Reward
# Time costs the same every second. The policy cannot see the clock, so a single
# penalty at the time limit would be unpredictable to it.
TIME_COST = 0.50       # per second, 30 over a full episode
DISTANCE_COST = 0.30   # per second, far from the goal
DISTANCE_DECAY = 2.0   # m, keeps a gradient along the roughly 5 m full route
PROGRESS_REWARD = 10.  # per metre gained along the route
END_REWARD = dict(success=100., collision=-50., out_of_bounds=-50.)  # a timeout adds nothing
