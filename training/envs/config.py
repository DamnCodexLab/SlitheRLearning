"""The task: maps, stages, action ranges and reward.

Metres, seconds, degrees and Hz unless noted. The origin is the bottom-left
corner of the arena. Changing the observation or the action ranges changes
what a policy means: retrain it, and update inference/ to match.
"""
from typing import NamedTuple

# The arena was 1.50 m high until the evening of 2026-12-28, when the team took the top
# 30 cm away. 1.20 is what the team said; the width was not measured again. The lens sees the
# border 1.773 times as wide as high, and 2.13 / 1.20 is 1.775.
ARENA_SIZE = (2.13, 1.20)
# The course that lay on the real floor until 2026-12-28, as calibrated on 2026-12-15
# (inference/calibration/arena.json, segments 7, 8 and 6). Its fourth tape, at the top
# (y 1.21), lay where the border is now.
LINES = (  # right, left, bottom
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
# Maps: tape lines and the routes through them, set by hand. A route starts where the tail
# lies at the start of the full course, passes the middle of each corridor at its corner and
# ends at the goal. The policy is shown the waypoint ahead and the one after it. When the head
# comes within WAYPOINT_RADIUS of the one ahead, the next takes its place; the last is the
# goal and needs GOAL_RADIUS. The policy never sees the map itself, only what lies around the
# snake, so one policy serves every map. Decisions, not measurements.
#
# The real course has no routes. The snake is to reach the goal, a disc cut from an envelope,
# wherever the two lie, so the maze has a network of ways: nodes in the middle of its
# corridors, at corners and junctions, and the straight ways between them, 12 cm or more from
# the tape's centre line. An episode walks from a point on one way along others, never back
# the way it came, and its goal lies WALK metres on. That includes U-turns round the end of a
# tape between corridors 30 cm apart: for a quarter of the places of snake and disc the robot
# finds no way without one (4325 of 16800 tried, 2026-12-28). The model of that evening,
# with a decision every 2 s and 15 deg of steering, lost 11 % of its episodes at every
# quarter turn and 27 % at the second turn of a U-turn, half of them when the cable pulled
# against the turn (400 walks, 2026-12-29). Hence ACTION_SECONDS below; a wider bias was tried too.
NODES = dict(
    TL=(0.15, 1.05), J1=(0.80, 1.05), J2=(1.12, 1.05), TR=(1.98, 1.05), RC=(1.98, 0.79), BR=(1.98, 0.15),
    BE=(1.65, 0.15), PK=(1.65, 0.79), CB=(0.80, 0.15), J3=(0.80, 0.46), J0=(0.80, 0.75), RM=(1.12, 0.46),
    UR=(0.47, 0.75), BC=(0.47, 0.15), LB=(0.15, 0.15), LM=(0.15, 0.75))
WAYS = tuple(way.split() for way in (
         'TL J1', 'J1 J2', 'J2 TR', 'TR RC', 'RC BR', 'BR BE', 'BE CB', 'BE PK', 'PK RC', 'CB J3', 'J3 J0',
         'J0 J1', 'J3 RM', 'RM J2', 'J0 UR', 'UR BC', 'BC LB', 'LB LM', 'LM TL', 'LM UR'))
# Metres from where the tail may lie to the goal, the nearest and the farthest the robot can
# be asked for: the snake is 0.34 m long and starts up to 0.15 m on, so the goal lies 0.1 m
# or more before its head; and the longest way inference/policy.py finds between a snake and
# a goal on these ways is 5.0 m from the head (16800 pairs tried, 2026-12-28). A decision.
WALK = (0.6, 5.5)
MAPS = dict(
    # The course on the real floor from the evening of 2026-12-28: a maze of eight pieces of
    # tape on a grid of 30 cm, laid by the team and changed once that evening. These are their
    # ends as the camera found them in one picture of the cleared floor, good to about 1 cm.
    maze=((((1.469, 0.312), (1.472, 0.906)), ((1.272, 0.904), (1.834, 0.908)), ((0.626, 0.000), (0.629, 0.605)),
           ((0.973, 0.308), (1.469, 0.312)), ((1.831, 0.299), (1.837, 0.669)), ((0.283, 0.898), (0.645, 0.901)),
           ((0.299, 0.304), (0.305, 0.613)), ((0.981, 0.608), (0.981, 0.909))), ()),
    # The four below exist in simulation only, one route each. `slant` was to be the real
    # course, after a sketch by Aaron, and was trained on for an afternoon: slanted tape and
    # one bent piece. `course` lay on the real floor until 2026-12-28, with a corridor along
    # the top that is gone. These two lost what lay above 1.20 m; the last two were 1.50 m
    # high and are now 0.8 times that.
    slant=((((0.25, 0.70), (0.45, 0.00)), ((0.60, 0.95), (0.75, 1.05)), ((0.75, 1.05), (0.90, 1.05)),
            ((0.65, 0.50), (0.95, 0.55)), ((1.05, 1.20), (1.35, 0.45)), ((1.27, 0.65), (1.90, 1.05))),
           (((0.15, 1.00), (0.50, 0.78), (1.02, 0.80), (1.15, 0.50), (1.36, 0.15), (1.80, 0.50)),)),
    course=(LINES, (((0.13, 1.05), (0.13, 0.15), (CORRIDOR_X, 0.15), (CORRIDOR_X, 1.05)),)),
    zigzag=((((0.71, 0.), (0.71, 0.76)), ((1.42, 0.44), (1.42, 1.20))),
            (((0.35, 0.20), (0.35, 0.98), (1.065, 0.98), (1.065, 0.22), (1.775, 0.22), (1.775, 1.00)),)),
    hairpin=((((0., 0.60), (1.55, 0.60)),),
             (((0.25, 0.90), (1.84, 0.90), (1.84, 0.30), (0.25, 0.30)),)),
)
REAL_MAP = 'maze'
# Every other episode walks the real course as it lies on the floor. The rest draw a map, flip
# it left-right or bottom-top, run a route forward or backward and end it up to GOAL_SLIDE
# short of its last point, so the goal is not always in the same place. Assumed, not tuned.
REAL_RATE = 0.5
GOAL_SLIDE = 0.30
WAYPOINT_RADIUS = 0.10  # assumed; the corridors of the real course are 27-30 cm wide

# Robot footprint: a disk this large at every servo axis covers its module.
BODY_RADIUS = 0.034
# An episode ends when the centre of the snake (the mean of its servo axes), as a point,
# touches tape or leaves the arena: the reward follows the way round the tape, so a snake
# that may cross it would be paid for the short cut. Any of these disks may lie on tape or
# over the border, at a price: TOUCH_COST. Our own rule, not a measurement. Ending the episode
# instead was tried on 2026-12-29 for the third to the sixth servo axis as points (d7847bd)
# and for every disk (022bc3c), as before 2026-12-26.
# Extra room around a straight start for the first lateral swing.
START_MARGIN = 0.04


class Stage(NamedTuple):
    name: str
    metres: tuple   # route between head and goal at the start, (low, high); None: see STAGES
    seconds: float  # time limit; None: it follows the distance, see OPEN_FLOOR and COURSE_SECONDS


# Stage 1 has no tape: the snake starts anywhere on the open floor, facing anywhere, and the
# goal lies ahead or to a side of it (OPEN_FLOOR). From stage 2 on the snake lies straight on
# the route of a map, its head `metres` before the goal; the last stage starts at the
# beginning of the route. The ranges end at what the old stages measured on the real course
# (0.85, 1.32, 2.55 and 3.63 m), so that their time limits hold on every map.
# Time limits: twice (the median time of successful evaluation episodes + 15 s), from the
# runs of 2026-12-26 with a 60 s limit (10, 34, 44, 44 s; 72 s estimated for the full course
# at the 8 cm/s of the stage before it). On the open floor the limit follows the distance.
STAGES = {
    1: Stage('Open floor', None, None),
    2: Stage('Straight', (0.50, 0.85), 50.),
    3: Stage('One turn', (1.05, 1.32), 98.),
    4: Stage('Long way to one turn', (1.60, 2.55), 118.),
    5: Stage('Two turns', (2.90, 3.63), 118.),
    6: Stage('Full course', None, None),
}
# The stage before the last is left with this share of goals in one evaluation, without the
# 30 fresh episodes the others need: the full course practises its routes too. A decision
# of 2026-12-29, made while no part of the body was allowed to touch tape.
EASY_PROMOTION = 0.5
# The full course has ways of many lengths, so its limit follows them: this many seconds for
# every metre from the centre of the snake to the goal. That gives the longest fixed route,
# 3.5 m, the 174 s it had before. A decision.
COURSE_SECONDS = 50.
REVIEW_RATE = 0.1  # share of training episodes that repeat an earlier stage
# Open floor: the snake cannot back up or stop and turns on a radius of 19-33 cm (see
# ACTION_RANGES), so starts and goals it cannot make are left out. Assumed.
OPEN_FLOOR = dict(
    border=0.35,          # the centre of the snake starts at least this far from the border
    goal=(0.40, 1.20),    # from the head to the goal
    goal_border=0.15,     # the goal lies at least this far from the border
    goal_angle=120.,      # the goal lies within this of straight ahead, to either side
    # Time limit: so many seconds to turn towards the goal, and so many for every metre from
    # the head to it. Tight enough that wandering there fails, loose enough for the slowest
    # floor the model draws: there the fastest gait crawls 4 cm/s, which is 25 s a metre
    # (40 draws, 2026-12-27; the median is 11 cm/s). The policy of 2026-12-27 needed 12 s for
    # 0.8 m on average. A decision.
    seconds=(15., 30.),
)
# How far a start on a route lies off it; assumed, a hand does not place the snake exactly.
START_SIDE = 0.03   # m to either side
START_YAW = 10.     # deg to either side
START_TAIL = 0.15   # m, how far along the route the tail may lie at the start of the full course
# Training only, split equally between a sideways shift and a turn about the centre.
# Assumed practice ranges, subject to the same tape clearance as ordinary starts.
RECOVERY_RATE = 0.25
RECOVERY_SIDE = (0.05, 0.08)  # m to either side
RECOVERY_YAW = (20., 30.)     # deg to either side

# Episode
# A decision every second. With one every 2 s the centre of the snake moved 12 cm per action
# (median) while it had 11 cm of room to the tape or the border, and an episode that ended
# there looked like any other two decisions before (400 walks of the real maze, 2026-12-29).
# Not shorter: a picture is 0.15-0.84 s old when it arrives, and the three actions the policy
# sees now reach back as far as its pictures do, 3 s. Was 2 s, before that 0.5 s. Not tuned.
ACTION_SECONDS = 1.0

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
# Steering of 15 deg again. With 25 deg, tried from the night to the noon of 2026-12-29, the
# real snake bent into a hook and thrashed: in five recorded runs (computer route, model of
# 02:29) 42 % of the decisions asked for more than 22 deg, 17 % went from hard one way to hard
# the other, and the bearing to the waypoint that the policy was told jumped by 38 deg from
# one decision to the next (median), where it is 13 deg in the model. None reached the disc.
# The steering offset acts up to 1.6 times stronger at the real servos than the wave does
# (sim/config.py: steering_response), so 25 deg commanded may bend a joint as 40 deg would in
# the model that learned with it. In the model 25 deg turned on a radius of 17 cm (median) at
# 1 Hz and a swing of 30 deg, 15 deg on 19 cm (16 draws, both sides, 2026-12-29). A decision
# of the team, not tuned.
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
# per second, as before. Over a whole time limit that is 25-87: on the long stages more than a
# crash costs, since the limits doubled. Crawling pays more than it costs from 5 cm/s on.
TIME_COST = 0.50
STEERING_CHANGE_THRESHOLD = 20.  # deg, chosen maximum change between bias targets without a penalty
# Assumed cost per squared change in normalized bias. A full reversal costs 4 cm of progress.
STEERING_CHANGE_COST = 0.10
END_REWARD = dict(success=100., collision=-50., out_of_bounds=-50.)  # a timeout adds nothing
# per second in which a disk of the body lies on tape or over the border while the episode
# goes on. Assumed, not tuned: four times the cost of time, so 25 s of it cost what a crash does.
TOUCH_COST = 2.
