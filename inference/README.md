# inference/

Runs a trained policy on the real snake. Only what is needed for every run lives
here; measuring and calibrating is in [scripts/](../scripts/README.md).

```
camera ─→ vision.py ─→ policy.py ─→ run.py ─→ arduino/cpg ─→ servos
          where is it   which gait   the loop   the wave itself
                        ↑                       │
                        └── state of the wave ──┘   with every picture; a new gait every second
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
3. If the camera or the border moved: `python -m scripts.camera.arena --camera Innomaker`
4. `python -m inference.run --camera Innomaker --port COM3`
5. Lay the disc anywhere and the snake in a corridor, facing along it. The arrow must point
   the way it would crawl; if it points backward, press `h`. The thin green frame must lie on
   the border's tape. It follows the tape until you go. The numbered diamonds mark
   the waypoints. Check the banner for a valid route before pressing `g`.

Without `--port` it only shows what the camera finds.

### Mac floor sessions (76 or 83 inputs)

From the worktree root in the `slitherbot-sw` Conda environment, use the connected
Mega's port. The example is the port seen on this Mac on 2026-12-29.

```sh
env -u DYLD_LIBRARY_PATH python -m inference.run --camera Innomaker --port /dev/cu.usbmodem1201
```

1. Match the camera border to the tape. The blue crosses mark the tail and head
   of a straight start across the top corridor. Put the disc in the yellow box.
   Labels turn green within 4 cm. These are placement hints only. Check the head
   and the real disc before starting. Use `h` for reversed ends and `p` to toggle
   the guide. With the guide hidden, clicking sets a single goal and `r` restores
   the disc and route. The banner shows the model input count and route mode.
   The default divides long legs into roughly 30 cm intervals, keeping all
   original turns and the disc. Use `--original-route` to start with the original
   waypoints, or toggle with `d` while stopped. Each walk logs its mode and exact points.
2. Press `g` to start or stop a walk. Wait for motion to stop before resetting.
   The loop sends stop if the mean of the eight axes leaves the arena, the head
   reaches the disc's original position, or tracking is lost for 3 s. Camera
   delay and the board's fade mean the robot can keep moving after detection.
3. Count several walks in one window. Roughly 10 walks or 200 usable actions is
   a starting target. Press `q` to close the session. No training runs here.
4. To train once, replace SESSION with the folder name printed on exit. Several
   names from the same policy can be passed together. The Mac training process
   uses the Conda OpenMP library, separate from the camera process.

```sh
DYLD_LIBRARY_PATH="$CONDA_PREFIX/lib" python training/real.py SESSION
```

The first batch uses `training/models/real76/original.zip`, a copy of the
original `inference/best_model.zip`. An update creates a separate candidate in
`training/models/real76/` or `training/models/real83/`. Select it explicitly using `--model PATH` on both
commands for the next batch. Keep earlier recordings for replay and pass only
new session names. Leave out any session you want to reserve for evaluation.

Use `--rays` on the training command to expand a 76-input model. The original
inputs stay in place. Seven distances span right to left at 30° intervals,
scaled to 0–1 and capped at 60 cm. They use the tracked centre and heading,
the fixed tape map and the arena border. Tape moved on the floor requires an
updated map. Old sessions use the picture known at each decision. The new
input weights start at zero in the actor, critics and target critics. When
continuing an 83-input model, the trainer and inference infer the size from
the checkpoint. The Arduino still receives the same four gait parameters.

The trainer uses the recorded actions and observations, route progress, elapsed
time and steering change. Leaving the arena ends a walk with the usual penalty.
Centre contact with interior tape costs 5 once per affected action and the
walk continues. A manual stop drops the unfinished action. A tracking gap
over 0.3 s cuts replay at the last complete action before the gap.

## When training changes

`policy.py` repeats the observation, the actions and the real course of `training/`, so
this computer needs neither MuJoCo nor PyTorch. `arduino/cpg/cpg.h` repeats the
CPG. Change both sides, then:

```sh
python -m unittest inference.test_policy    # in the training environment
```

`test_board` in it needs a C++ compiler (`c++`); the other two run without one.

## Where it stands

The Mac used the [76 values](../training/README.md#change-the-task) on the
floor with the Arduino on 2026-12-29. The 83-input variant adds distances at
the latest pose. Inference accepts only these two sizes. The FPGA build needs
its own matching model and hardware validation.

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

- **Interior tape does not stop a walk.** Watch the robot and use `g` to stop it manually.
- **The delay of this loop is not measured.** `scripts/sysid/latency.py` measured the old
  loop, which read every picture in turn.

Decided, not built:

- **Two routes, in this order:** camera → computer → Arduino → servos first, then
  camera → Pi → FPGA → servos. One model serves both, which is why the observation counts
  seconds and not pictures.
- **Finding the snake moves to the FPGA** once it works here.

## Recognition

Training assumes the snake is found wherever it is: 5 mm noise, 5 % of the pictures
missing. Measured on 2026-12-28, with `vision.py` and `tracker.py` as they were before the changes below, on 61
recordings (40,719 pictures, 30 a second) and on still scenes checked with a ruler. The
recordings and the scripts of that day are not in the repository.

**Good as it is**

- **Positions on the floor:** three tape crosses, six distances to the border: the top view
  and the ruler differ by 0.7 cm at most.
- **The snake's position:** lying still 6 cm from the far border and 11 cm from the right
  one, the head end is 0.4–0.7 cm from where the ruler has it (ruler read to 0.5 cm).
- **Lost pictures away from the edge:** 1.80 % of all, 0.17 % with no hand within 20 cm of
  the snake and 7.5 % with one. The longest gap was 2.3 s, with a hand; none passed the 3 s
  at which the run stops. (14 % and 41 % stood here before. They came from how the
  pictures were picked for that count, not from the tracker.)
- **Slanted tape is found** by `scripts/camera/tape.py`: a piece of 51.6 cm at 53°.

**Changed on 2026-12-28**

| What was measured | What was done |
| --- | --- |
| The snake is lost when it comes near the edge of the top view: found in 99 % of the pictures with the edge 10 cm beyond its outermost axis, 84 % at 6 cm, 53 % at 4 cm, 26 % at 0 cm. A track that was already running does not help. On the floor, 6 cm from the far border: not found in the first 10 pictures, head and tail swapped in the next 4. The body stands some cm high, so it shows 3–5 cm further out than it is, and the tracker drops green that touches the picture's edge. | The top view shows 20 cm around the border (`MARGIN`). With that, 100 % in the same test. 20 cm is assumed: 10 cm were enough in the recordings, and the snake may reach over the border as long as its centre is inside. Coordinates do not change. Where the camera sees no floor, below the near border, the view is painted grey. |
| `tracker.py` scales its pixel sizes by the picture's width, 800 pixels. A wider picture would change them by 1.19 although the snake is as large as before. | The tracker is told how many pixels the arena is wide (`arena_px`) and scales by that. |
| Smoothing takes the jitter of a still snake from 1.08 mm to 0.49 mm. While crawling it lags 50, 125 and 242 ms at 30, 10 and 5 pictures a second, and the CPG's shape then fits the points to 8.1, 15.8 and 24.3 mm where it fits the unsmoothed ones to 6.1 mm. | Smoothing off, as in training. |
| The corners of the border are fitted again once a second. That picture takes 84 ms where the others take 44 ms (computer otherwise idle; 271 and 128 ms with other work running, which matches the LED run). In 9 of 59 recordings the fit pulled a corner more than 5 pixels away, 46 at most, which is 12 cm. Why was not looked for. | The corners follow the tape until `g` is pressed and are held while the snake runs. The camera does not move during a run. The top view shows the border as a thin green frame, to check before going. |
| Head and tail are swapped 10 times in 32,030 pictures without a hand, once in 107 s of recording, and stay swapped for 5 to 115 pictures. The full course allowed 174 s then. The tail's red and orange wires fall into the colour range of the head's tape (checked on the colours, not case by case). | While the snake runs, `run.py` keeps head and tail the way they were at go: a picture that fits the last one better turned round is turned round. A picture whose points are then still further than 17 cm, plus 0.2 m/s since the last one, from those of the last picture used is not used. |

What the changes do was checked on recorded pictures only, not yet with the camera and the
robot running:

- **Without the margin the changed code answers as the old one:** 61 recordings, 41,329
  pictures, the same pictures found, the same points.
- **With the margin, at the border:** the snake lying still 6 cm from the far border is
  found in 166 of 166 pictures (156 before); lying half outside the top left corner, in 222
  of 237 (108 before). Its position 13 to 25 cm from the far border and at the right border
  stays the same to 0.2 cm.
- **With the margin, in the 61 recordings,** where the snake was seldom near the border,
  nothing is gained: 735 pictures lost against 739. The centres are 0.12 cm apart in the
  median; in 175 pictures, 61 of them without a hand, more than 5 cm.
- **Head and tail:** in the recordings `run.py`'s rule turns 719 pictures round and leaves
  out 153, of which 123 are one recording where the snake was carried a metre by hand.
  Elsewhere it leaves out no picture without a hand at the snake.
- **Still open:** without the head's tape the eight points can sit one joint, 4.9 cm, too
  far toward the tail when green wires leave it. Seen in the scene 6 cm from the far border,
  recorded before the tail's wires were wrapped: there the margin moved all eight points by
  one joint. The head's tape was found in 6 of 633 pictures of four still scenes.

**The goal marker** is a disc cut from an orange-brown envelope, lying flat. Its centre is
found once before the run and held: the snake crawls over it at the end.

| On the floor | Hue | Saturation | Found by its colour alone |
| --- | --- | --- | --- |
| Floor | | 0–23 | |
| Envelope | 16–18 | 112–132 | In all 166 pictures and nothing else; centre steady to 0.2 cm |
| White breadboard | 105 | 41–60 | Yes in one picture, with 18 of 255 to spare |
| Yellow sticky note | 36–66 | 14–63 | Half of it |
| Pink paper | | 6–18 | No |

The camera shows pale colours as nearly white. The head's red tape is at hue 0–10, six
below the envelope: check again when the light changes.

**Known, left for later**

- The eight points slide one or two joints along the body onto the green wires behind the
  tail: 54 times without a hand. Lying still at the far border it put the last point 1.6 cm
  off.
- With the body across a tape line the snake is lost in 0.33 % of the pictures, 0.96 %
  near a right angle, against 0.13 % elsewhere. Probably the tracker cuts it in two where
  it wipes the line out; not checked picture by picture.
- A black cable on the floor was taken for 32 cm of tape. The map to come has slanted
  lines, so cables can no longer be told from tape by their direction.
- The loop's delay with the camera and the robot is still to be measured.

**Order of the work**

1. The changes above, checked on the recordings.
2. Open loop on the present course, then closed loop.
3. The next map. `slant` was trained on for an afternoon and never laid. On the evening of
   2026-12-28 the team laid `maze` in an arena 120 cm high instead of 150; its numbers in
   `training/envs/config.py` are what the camera measured, and `policy.py` repeats them. The
   model is trained on from where it is. The team changed the tape once more that evening;
   the eight pieces and a network of ways through them are in both files. The goal is the
   disc wherever it lies: `Vision.goal` finds it by its colour and `policy.route_from` the
   shortest way to it along the network, onward from the way the snake lies on and faces
   along, never back. Both were tried on two pictures and made-up poses only, not with the
   snake. The arena must be calibrated again. To run on the old course, check out commit 9922598.
4. The same through the Pi and the FPGA. The Pi only passes pictures on; snake, lines and
   goal are found on the FPGA.
