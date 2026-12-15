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
    # Servos, drawn per servo; assumed
    motor_delay=(0., 0.060),         # s
    motor_offset=(-4., 4.),          # deg
    motor_gain=(0.9, 1.1),
    motor_noise=1.,                  # deg, standard deviation of every 20 ms command
    kp_scale=(0.8, 1.2),
    torque_scale=(0.8, 1.),          # also scales the top speed
    # Hand-held cable pulling the tail; assumed
    tether_force=(0., 0.1),          # N
)

# Video recognition; assumed
RECOGNITION: dict[str, Any] = dict(
    noise=0.005,                     # m, standard deviation per coordinate
    heading_noise=np.deg2rad(3.),    # rad, standard deviation
    delay=(0.05, 0.25),              # s, fixed for the episode; the tracker's smoothing alone adds 45-75 ms
    drop=0.05,                       # chance that a frame repeats the last report
)
