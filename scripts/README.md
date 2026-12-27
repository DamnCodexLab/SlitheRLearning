# scripts/

Tools you run once in a while: to measure something or to set something up.
Each one leaves behind numbers or a file that the rest of the repository uses.

**Nothing outside this folder may import it.** Training and the robot must
still run when `scripts/` is deleted. The scripts may use any other folder.

Every script starts with the same three answers: *What* it does, *Why* we need
it and the *Goal*, meaning what you should have when it is done. Please keep
that when you add one.

| Script | Question it answers | When to run it | Where the answer goes |
| --- | --- | --- | --- |
| [camera/lens.py](camera/lens.py) | How much does the camera bend straight lines? | Once per camera model | `inference/calibration/lens_<name>.json` |
| [camera/arena.py](camera/arena.py) | Where is the arena in the picture, and is the tape where training expects it? | Every time the camera moved | `inference/calibration/arena.json` |
| [sysid/wiring.py](sysid/wiring.py) | Is every servo on the right pin, turning the right way? | After touching the servos | `inference/arduino/cpg/cpg.ino` |
| [sysid/servo.py](sysid/servo.py) | How late and how fast are the real servos? | Once, and after changing servos or the power supply | `training/sim/config.py`, `hardware/description/make_description.py` |
| [sysid/latency_fpga.py](sysid/latency_fpga.py) | How old is a camera picture when the FPGA has decoded it? | After changing the camera, `sender.cpp` or the decoder | `training/sim/config.py` |
| [sysid/recognition.py](sysid/recognition.py) | How much does the recognized snake jitter? | After moving the camera or changing the tracker | `training/sim/config.py` |
| [sysid/gait.py](sysid/gait.py) | Does the simulated snake crawl like the real one? | After changing the robot, the floor or the model | The same two files |

Run them from the repository root, for example `python -m scripts.camera.arena --help`.
See [sysid/README.md](sysid/README.md) for the measurements: setup, order and what we know so far.
