"""System identification for the 8-joint wheeled snake (see sysid/README.md).

Step tools, run as `python -m sysid.<tool>`:
  audit, camera_check, track, actuator_test, cpg_suite, identify, synthetic
Libraries:
  common      paths, yaml/csv logs, numerics
  runs        recorded run folders -> commands, tracker points and the initial pose on one clock
  hardware/   serial bridge to arduino/policy_servo, camera recording, run supervisor (rig)
  model/      MuJoCo side: identified parameters, command replay, effective servo model
  identify/   config, data, objective, optimize, report, export, cli
"""
import sys as _sys
from pathlib import Path as _Path

# The simulation packages (sim, gait, envs) live in training/; sysid runs from the repo root.
_TRAINING = str(_Path(__file__).resolve().parents[1] / 'training')
if _TRAINING not in _sys.path:
    _sys.path.append(_TRAINING)
