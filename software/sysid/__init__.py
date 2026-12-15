"""System identification for the 8-joint wheeled snake (see sysid/README.md).

Step tools, run as `python -m sysid.<tool>`:
  audit, camera_check, track, physical, actuator_test, contact, cpg_suite, identify, synthetic
Libraries:
  common      paths, yaml/csv logs, numerics
  runs        recorded run folders -> commands, tracker points and the initial pose on one clock
  hardware/   serial bridge to arduino/sysid_bridge, camera recording, run supervisor (rig)
  model/      MuJoCo side: identified parameters, command replay, effective servo model
  identify/   config, data, objective, optimize, report, export, cli
"""
