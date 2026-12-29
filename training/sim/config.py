"""How the real robot differs from the nominal model.

Measurements from scripts/sysid/ that do not fit in the robot XML go here. Masses, nominal
friction and servo strength belong in hardware/description/make_description.py.
Every episode draws from these ranges. There used to be a first stage with ideal servos:
its joints swung the full command, so what it taught did not fit the real snake.
"""
from typing import Any

import numpy as np

# Switches for training trials: False leaves that effect out.
# The values below stay as they were measured.
TETHER = True          # the cable pulls on the tail
# Drag ramps from zero at rest to full strength at this speed away along the cable.
# Assumed small compared with a crawl of 5–15 cm/s.
TETHER_SPEED = 0.01    # m/s
# The cable does not stay on one side: its angle drifts in a straight line from one value
# drawn from tether_angle to the next, each taking this long, 3-4 changes in a run of 60 s.
# A decision; how fast it changes on the floor was not measured.
TETHER_DRIFT = 15.     # s
CAMERA_DELAY = True    # pictures arrive late
# On since 2026-12-29. It was off for the runs of 2026-12-28 and of that night; the model of
# that night thrashed on the floor (see ACTION_RANGES in envs/config.py). With the response
# fixed at 1.6 that model lost 11 points in the model too: 69 % against 80 % of 400 walks.
STEERING_RESPONSE = True   # the steering offset acts stronger at the servos

RANDOMIZATION: dict[str, Any] = dict(
    # Contact
    friction=(0.5, 1.3),             # wheel on floor; the sideways pull measured 1.0
    wheel_scale=(0.8, 1.2),          # per wheel, times friction; assumed
    axle_friction=(1.4e-4, 2.8e-4),  # N m per wheel, 0.75-1.5x the measured 1.84e-4
    # Servos, drawn per servo; assumed
    motor_delay=(0., 0.060),         # s
    motor_offset=(-4., 4.),          # deg
    # Joints swung 0.70 of the command at a phase lag of 30 deg and 0.58 at 60 deg, read
    # from video on 2026-12-26 (good to about 0.1); not a bench measurement
    motor_gain=(0.55, 0.70),
    motor_noise=1.,                  # deg, standard deviation of every 20 ms command
    kp_scale=(0.8, 1.2),
    torque_scale=(0.8, 1.),          # also scales the top speed
    # Axial drag of 0.36 and 0.41 N matched the speeds in two recordings
    # from 2026-12-24/25 (serpentine and a policy replay). No scale measurement.
    tether_force=(0.35, 0.45),       # N
    # Assumed ranges for SnakeEnv. The upper steering response
    # comes from the 2026-12-28 fixed-gait fit at ±5°. The response is drawn once
    # per episode; the angle drifts within its range (TETHER_DRIFT).
    tether_angle=(-30., 30.),        # degrees from the tail's rearward axis
    steering_response=(1., 1.6),     # multiplier on the filtered steering offset
)

# Video recognition. Pictures do not come at a steady beat: an episode draws how many are
# recognized per second, and each comes up to `jitter` of that spacing early or late.
RECOGNITION: dict[str, Any] = dict(
    noise=0.005,                     # m, standard deviation per coordinate; assumed
    heading_noise=np.deg2rad(3.),    # rad, standard deviation; assumed
    # s, from a light changing to the recognition of that picture being done. With an LED on
    # 2026-12-27 (scripts/sysid/latency.py, camera -> computer): the camera alone 0.06-0.19
    # (5-95 % of 197 switches), the recognition 0.045-0.31 a picture on top, and 0.15-0.68 in
    # all (155 switches) with pictures waiting in the driver while another program loaded
    # the computer. The range covers that run and one that reads the newest picture.
    # Was 0.24-0.46.
    delay=(0.10, 0.70),
    # s. The delay is not fixed: in that run it wandered over nearly the whole range, slowly.
    # Two switches 1 s apart differed by 0.06 s (median) and their delays correlated 0.66,
    # 5 s apart 0.36, 10 s apart 0.17. So it drifts in a straight line from one value drawn
    # from the range to the next, each taking this long. Was one value for an episode.
    drift=5.,
    # That run recognized 8.5 a second, the one of 2026-12-17 13, and the camera gives 27-30.
    # The range is assumed around them and reaches down to 5 for a slower computer.
    fps=(5., 30.),
    jitter=0.3,                      # assumed
    drop=0.05,                       # chance that the snake is not found in a picture; assumed
)
