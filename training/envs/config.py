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
# Middle of the right corridor, halfway between the edge of the right tape (1.83) and the
# arena edge (2.13). The gait that crawls takes 22-25 cm of these 30 cm in the model, so
# the snake starts on this line and the goal lies on it. A decision, not a measurement.
CORRIDOR_X = 1.98
# The route, set by hand: the middle of each corridor at its corner, then the goal. The policy
# is shown one waypoint at a time as its goal. When the head comes within WAYPOINT_RADIUS of
# it, the next one takes its place; the last one is the goal and needs GOAL_RADIUS.
# Decisions, not measurements.
WAYPOINTS = (
    (0.13, 1.36),        # top-left corner
    (0.13, 0.15),        # bottom-left corner
    (CORRIDOR_X, 0.15),  # bottom-right corner
    (CORRIDOR_X, 1.10),  # the goal; was anywhere in 1.93-2.13 x 1.00-1.20
)
WAYPOINT_RADIUS = 0.10  # assumed; the corridors are 27-30 cm wide

# Robot footprint: a disk this large at every servo axis covers its module.
BODY_RADIUS = 0.034
# Switch for a training trial. True: an episode ends only when the centre of the snake (the
# mean of its servo axes), as a point, touches tape or leaves the arena, so the body may
# swing over the tape. False: when any part of the body does. Our own rule, not a measurement.
CENTRE_ONLY = True
# Extra room around a straight start for the first lateral swing.
START_MARGIN = 0.04


class Stage(NamedTuple):
    name: str
    yaw: float       # rad
    tail_box: tuple  # tail servo axis, (low, high) corners
    waypoint: int    # the first of WAYPOINTS still ahead of this start


RIGHT_CORRIDOR = ((CORRIDOR_X, 0.05), (CORRIDOR_X, 0.25))  # was 1.93-2.13 across
STAGES = {
    1: Stage('Straight', pi / 2, RIGHT_CORRIDOR, 3),
    2: Stage('Bottom-right turn', 0., ((1.28, 0.05), (1.48, 0.25)), 2),
    3: Stage('Across the bottom', 0., ((0., 0.), (0.25, 0.25)), 2),
    4: Stage('Two turns', -pi / 2, ((0.05, 1.10), (0.15, 1.40)), 1),
    5: Stage('Full course', pi, ((1.93, 1.25), (2.13, 1.50)), 0),
}
REVIEW_RATE = 0.1  # share of training episodes that repeat an earlier stage

# Episode
EPISODE_SECONDS = 60
ACTION_SECONDS = 2.0   # a decision every two gait cycles at 1 Hz; was 0.5 s. A trial, not tuned

# Policy actions in [-1, 1] span these ranges, in this order.
# No faster than 1 Hz: from 1.25 Hz the wheels of the real snake slid sideways and it crawled
# slower with every step up to 2 Hz, while the model got faster. At 0.8 Hz the two agreed
# (videos of 2026-12-26, one run per gait). Was 3 Hz.
# Phase lag close to 30 deg, the only lag at which the real snake is known to crawl well:
# 12-14 cm/s there, at 39 deg two thirds of that (44 against 69 cm in 6 s, cable carried,
# 2026-12-26) and at 60 deg only 3-4 cm/s. Below 30 deg it was never tried on the floor, and
# at 15 deg the body no longer carries a wave: it flips from side to side as a C. The model
# crawls fastest at 25-35 deg too (11 cm/s at 1 Hz and 50 deg, 6 at 15 deg, 8 at 45 deg).
# A decision until other lags are recorded. Was 15-45 deg.
ACTION_RANGES = dict(
    freq=(0.5, 1.),
    amp=(30., 50.),
    phase=(25., 35.),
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
# Getting closer pays the same anywhere on the route. Time costs every second: without it
# the stage 3 policy wriggled in place at the smallest swing until the time limit (6 of 8
# episodes on 2026-12-26), because standing still was worth 0 and a crash -50.
PROGRESS_REWARD = 10.  # per metre gained along the route, as before; 56 over the full course
TIME_COST = 0.50       # per second, as before; 30 over a full episode, less than a crash
END_REWARD = dict(success=100., collision=-50., out_of_bounds=-50.)  # a timeout adds nothing
