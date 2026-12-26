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
# The pull is fully there once the tail moves forward this fast and fades to nothing at
# rest, so the force has no jump. Assumed; small against a crawl of 5-15 cm/s.
TETHER_SPEED = 0.01    # m/s
CAMERA_DELAY = False   # pictures arrive late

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
    # Cable dragging on the tail, straight back along the tail module, only while the tail
    # moves forward. Not measured with
    # a scale: 0.36 and 0.41 N along the head-to-tail line make the model crawl as fast
    # as two recordings of 2026-12-24/25 (serpentine and a policy replay)
    tether_force=(0.35, 0.45),       # N
)

# Video recognition; noise and drop rates assumed
RECOGNITION: dict[str, Any] = dict(
    noise=0.005,                     # m, standard deviation per coordinate
    heading_noise=np.deg2rad(3.),    # rad, standard deviation
    delay=(0.24, 0.46),              # s
    drop=0.05,                       # chance that a frame repeats the last report
)
