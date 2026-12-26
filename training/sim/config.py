"""How the real robot differs from the nominal model.

Measurements from scripts/sysid/ that do not fit in the robot XML go here. Masses, nominal
friction and servo strength belong in hardware/description/make_description.py.
Stage 1 ignores this file. Each episode of stages 2-6 draws from these ranges.
"""
from typing import Any

import numpy as np

RANDOMIZATION: dict[str, Any] = dict(
    # Contact
    friction=(0.5, 1.3),             # wheel on floor; the sideways pull measured 1.0
    wheel_scale=(0.8, 1.2),          # per wheel, times friction; assumed
    axle_friction=(1.4e-4, 2.8e-4),  # N m per wheel, 0.75-1.5x the measured 1.84e-4
    # Delay, noise and kp spread assumed. Offset and torque are effective
    # fits to the 2026-12-26 gaits, not measured servo specifications.
    motor_delay=(0., 0.060),         # s
    motor_offset=(-2.5, 5.5),        # deg, +1.5 mean to approximate left drift
    motor_gain=(0.6, 0.8),           # approximate range from Dec 24–25 video
    motor_noise=1.,                  # deg, standard deviation of every 20 ms command
    kp_scale=(0.8, 1.2),
    torque_scale=(0.5, 0.7),         # also scales the top speed
    tether_force=(0.30, 0.40),       # N along the tail, fitted to replay speeds
)

# Video recognition; noise and drop rates assumed
RECOGNITION: dict[str, Any] = dict(
    noise=0.005,                     # m, standard deviation per coordinate
    heading_noise=np.deg2rad(3.),    # rad, standard deviation
    delay=(0.24, 0.46),              # s
    drop=0.05,                       # chance that a frame repeats the last report
)
