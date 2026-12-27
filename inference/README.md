# inference/

Runs a trained policy on the real snake. Only what is needed for every run lives
here; measuring and calibrating is in [scripts/](../scripts/README.md).

```
camera ─→ vision.py ─→ policy.py ─→ run.py ─→ arduino/cpg ─→ servos
          where is it   which gait   the loop   the wave itself
                        ↑                       │
                        └── state of the wave ──┘   with every picture; a new gait every 2 s
```

| File | Job |
| --- | --- |
| `run.py` | The program: camera loop, waypoints, go and stop, talking to the board, log |
| `vision.py` | Opens the camera, straightens the picture, views the arena from above |
| `tracker.py` | Finds the snake in that view: eight servo axes and the head's direction |
| `policy.py` | Builds the observation, runs the model and turns its action into a gait |
| `calibration/` | Written by `scripts/camera/`: the lens, and where the arena is in the picture |
| `test_policy.py` | Checks `policy.py` and the board's CPG against `training/` |
| `arduino/` | [The sketches](arduino/README.md) |

The same without an Arduino, on an FPGA: [fpga/dwc](../fpga/dwc/README.md#drive-the-snake).

## Run

1. `pip install -r inference/requirements.txt`
2. Upload `arduino/cpg`. Copy a model to `inference/best_model.zip`.
3. If the camera moved: `python -m scripts.camera.arena --camera Innomaker`
4. `python -m inference.run --camera Innomaker --port COM3`
5. Lay the snake on the course. The arrow must point the way it would crawl; if it points
   backward, press `h`. Press `1` to `4` for the waypoint that comes first (`1` is the full
   course from the top right), or click a point on an open floor. Then press `g`.

Without `--port` it only shows what the camera finds.

## When training changes

`policy.py` repeats the observation, the actions and the real course of `training/`, so
this computer needs neither MuJoCo nor PyTorch. `arduino/cpg/cpg.h` repeats the
CPG. Change both sides, then:

```sh
python -m unittest inference.test_policy    # in the training environment
```

`test_board` in it needs a C++ compiler (`c++`); the other two run without one.

## Where it stands

2026-12-28. `policy.py`, `run.py` and `arduino/cpg` follow the
[76 values](../training/README.md#change-the-task) training uses since 2026-12-27. A model
with another observation is refused at the start. **Not yet run with the camera or the robot:** the loop was
tried with a made-up snake and a made-up board only. `fpga/dwc` still builds the old
observation and does not run with this folder at present.

How the loop differs from training:

- **It always reads the newest picture.** On 2026-12-27 pictures waited in the driver while
  the recognition ran: 0.15–0.68 s from a light changing to its recognition being done,
  where the camera alone took 0.06–0.19 s.
- **It asks the board for the CPG's state when it takes the picture up,** not when the
  recognition is done. In the model, with every picture late by its own time, these two
  together bring the heading's error from 3.5° to 1.8° (rms, gait held).
- **A waypoint counts as reached when the recognized head is within 10 cm,** checked with
  every picture. Training checks the true head after every physics step.

Open:

- **The tracker smooths the points over time** (`smooth=True`, a one-euro filter). Training
  lays the CPG's shape on unsmoothed points with 5 mm noise. What the filter does to the
  heading is not measured.
- **Nothing stops the snake at the tape or the border.** A person watches and presses `g`.
  The run still ends by itself at the goal and when the snake is hidden for 3 s.
- **The delay of this loop is not measured.** `scripts/sysid/latency.py` measured the old
  loop, which read every picture in turn.

Decided, not built:

- **Two routes, in this order:** camera → computer → Arduino → servos first, then
  camera → Pi → FPGA → servos. One model serves both, which is why the observation counts
  seconds and not pictures.
- **Finding the snake moves to the FPGA** once it works here.

Measured on the recognition, which training assumes to be robust:

- 49 tracked recordings of 2026-12-26, 31,508 pictures: the snake was not found in 14%, in
  12% with every axis 20 cm or more from the border and in 41% nearer than that. 71 times
  it was lost for ten pictures or more in a row. Hands are in these recordings.
- LED run of 2026-12-27 with the snake lying still: found in all 1,701 pictures, 8.5 a
  second. A picture took 113 ms (median), and one in eleven took 313 ms.
