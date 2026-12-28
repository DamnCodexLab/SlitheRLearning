# Working in this repository

A snake robot learns to crawl through a taped course in simulation and then does
it on the floor. Read this before adding or moving a file.

## Where things go

| Folder | Job | Reads | Produces |
| --- | --- | --- | --- |
| `hardware/` | What the robot is: CAD and the physics model | measured masses and friction | `snake_8.xml` |
| `training/` | Train a policy in simulation | `snake_8.xml` | a model `.zip` |
| `inference/` | Let that policy drive the real snake | the `.zip`, `calibration/` | motion |
| `fpga/` | Turn the policy into a circuit and let it drive the snake without an Arduino | a checkpoint in `models/` | `model.npz`, RTL, motion |
| `scripts/` | Measure or set up something, once in a while | anything | numbers or a file for the folders above |

- **Folders hand each other files, not code.** `hardware/`, `training/` and
  `inference/` import nothing from other top-level folders, except that
  `inference/test_policy.py` compares two of them. `scripts/` may use anything.
- **Everything for the FPGA is in `fpga/`,** and no other folder imports it. It uses others
  only where a copy would drift apart: `distill.py` and the tests use the simulation in
  `training/`, and `run.py` the camera side of `inference/`.
- **Nothing imports `scripts/`.** Training and the robot must still run when it
  is deleted. If a tool does not run every time, it belongs there.
- **Inside `training/` calls only go down:** `train.py` → `rl/` → `envs/` →
  `gait/` → `sim/`. Only `sim/` imports `mujoco`.
- **The map and the ranges are decisions, not measurements.** They live in
  `training/envs/config.py`. The camera only checks that the tape matches.

## One place for every number

- Robot physics that fit in the XML: `hardware/description/make_description.py`
- Randomization and recognition errors: `training/sim/config.py`
- Map, stages, actions, reward: `training/envs/config.py`

Say next to a number whether it was measured or is assumed. Never invent a
measurement, and do not add a second way to set a value, such as an override file
or a command line option.

`inference/policy.py`, `inference/arduino/cpg/cpg.h`, `fpga/dwc/gait.py` and `fpga/cv_process/`
(`export.py`, `firmware/snake.hpp`) repeat parts of `training/` on purpose: the robot has neither
MuJoCo nor PyTorch. Change all sides and
run `python -m unittest inference.test_policy fpga.dwc.test_dwc fpga.cv_process.test_cv`.

## Keep it small

We removed thousands of lines of well-written code that nobody needed. Before adding
something, ask what breaks without it.

- No frameworks, plug-in points, settings files or base classes for one user.
- No options nobody asked for, and no checks for cases that cannot happen.
- Delete what is unused. Git remembers it.
- Prefer changing an existing file to adding one. A new top-level folder needs a
  decision by the team.
- Every script starts with a docstring that says *What* it does, *Why* we need it
  and the *Goal*: what you have when it is done.

## Before you are done

```sh
(cd training && python -m unittest test_snake)
python -m unittest inference.test_policy
python -m unittest fpga.dwc.test_dwc
python -m unittest fpga.cv_process.test_cv
```

- When restructuring, prove that nothing changed: same seeds, same rollouts, same
  weights, or the same pictures through the old and the new code.
- When something could only be tested without the robot or the camera, say so.
- Do not change another person's algorithm, such as `inference/tracker.py`, while
  moving it. It was tuned on real pictures that are not in this repository.
- A change to the observation, actions, map, CPG or physics makes existing models
  useless. Say so in the commit message.
