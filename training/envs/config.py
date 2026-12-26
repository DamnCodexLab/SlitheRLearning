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
# No faster than 1 Hz: from 1.25 Hz the wheels of the real snake slid sideways and it crawled
# slower with every step up to 2 Hz, while the model got faster. At 0.8 Hz the two agreed
# (videos of 2026-12-26, one run per gait). Was 3 Hz.
# Phase lag around 30 deg: there the real snake crawled 12-14 cm/s, at 60 deg only 3-4.
# Below 30 deg it was never tried on the floor. Was 30-75 deg.
ACTION_RANGES = dict(
    freq=(0.5, 1.),
    amp=(10., 45.),
    phase=(15., 45.),
    bias=(-15., 15.),
)

# Forward motion on the floor within ACTION_RANGES, not demonstrations of reaching a goal.
# Serpentine (video frequency), then fixed gaits 1 and 2 from 2026-12-26.
# Same order and units as ACTION_RANGES.
FORWARD_GAITS = (
    (0.56, 30., 32.73, 0.),
    (0.8, 45., 30., 0.),
    (1., 45., 30., 0.),
)

# Reward
# Only getting closer pays, so standing still or far away gives no reward of its own and
# the reward stays the same size all along the route. The hurry comes from the discount.
PROGRESS_REWARD = 10.  # per metre gained along the route, as before; 60 over the full course
END_REWARD = dict(success=100., collision=-50., out_of_bounds=-50.)  # a timeout adds nothing
