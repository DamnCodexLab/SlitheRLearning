# System identification

Training happens in a simulation. These measurements tell us which numbers to
put into it, so a policy that works there also works on the floor.

## Setup

- `pip install -r inference/requirements.txt mujoco`, and `opencv-contrib-python`
  instead of `opencv-python` if `cv2.aruco` is missing
- `inference/arduino/policy_servo` on the board and a separate 5–6 V supply
- For `recognition.py` and `gait.py`: a camera calibrated with
  `python -m scripts.camera.arena`

A script that moves the robot waits for Enter first. Space in the video window
stops it, and the board then straightens the snake. Without `--port` nothing
moves. Recordings go to `data/`, which is not in git.

## Order

1. **Weigh and pull the snake by hand**, as below. No script needed.
2. **`wiring.py`**, to be sure that commands reach the right servos.
3. **`servo.py`** for one joint near the head, one in the middle and one near the tail.
4. **`recognition.py`** with the snake in the middle and near the edges.
5. **`gait.py`** last, because it checks all the other numbers together.

After changing a number in `make_description.py`, run
`python hardware/description/make_description.py 8 10`. Then train again.

## Measured by hand

2026-12-15, straight snake on the arena floor with its on-board wires, without the
tether. Pull slowly and low, near the wheels, and read the scale when it starts to move.

| Measurement | Result | Used for |
| --- | --- | --- |
| Weight | 212 g | `WEIGHED` in `make_description.py` |
| Pull forward | 40 gw, another reading 40–45 gw | `WHEEL_FRICTION` = 0.392 N × 7.5 mm / 16 wheels = 1.84e-4 N m |
| Pull sideways | 210 gw | Wheel–floor friction 210 / 212 ≈ 1.0 |

Still missing: how hard the hand-held cable pulls on the tail. `tether_force` in
`training/sim/config.py` assumes up to 0.1 N (10 gw). Hook a scale to the cable
where it leaves the snake.

## Worth knowing

- **Compare averages, not paths.** The wheels stick and slip, so the same gait
  ends several centimetres apart after 10 s, even in the simulation with a
  0.1 % change in friction.
- **Speeds alone cannot tell the frictions apart.** More grip and easier wheels
  change the speed alike. That is why the hand measurements come first.
- **Recognized positions shift outward near the edges**, up to a few centimetres.
  The camera calibration is for the floor, and the ribs sit 4–6 cm above it.
- **The camera's latency is unknown.** It is part of the delay `servo.py` reports.
- **The servo torque is the datasheet value.** Only a stall test could measure it.
