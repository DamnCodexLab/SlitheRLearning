# System identification

Training happens in a simulation. These measurements tell us which numbers to
put into it, so a policy that works there also works on the floor.

## Setup

- In the `slitherbot-sw` environment, install the packages in
  `inference/requirements.txt` and MuJoCo. Use `opencv-contrib-python`
  if the OpenCV build lacks `cv2.aruco`.
- `inference/arduino/cpg` on the board and a separate 5–6 V supply
- For `recognition.py`, `gait.py` and `steering.py`, a camera calibrated with
  `python -m scripts.camera.arena`

Steering waits for g. The other motion tests wait for Enter. Space in the video window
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

## Steering on the Mega

Run `python -m scripts.sysid.steering --port /dev/cu.usbmodem1201 --bias 0`
from the repository root. Substitute the board's port. Omit the port to preview.
On macOS this uses OpenCV's `videoio_registry.enumerateDevices` to match the
Innomaker by name before opening it at 1080p. FFmpeg can number cameras differently.
Opening the port resets the Mega and may straighten the joints.

Clear the floor, keep the cable slack and check the green border. Align the
head and tail axes with HEAD and TAIL, facing left. Press h if reversed.
For +10° and -10° the circles move 20 cm up and down respectively to leave
room for the turn.

For short floor trials, move the laptop, board and supply outside the path.
Lay the tether loosely behind the tail. Move the board or feed more slack
until the cable rests on its own without twisting the tail. Let go and wait
for it to settle. Do not fasten the cable to the floor or touch it during
the trial. If the cable could pull tight or catch, do not start.

The program saves the starting view as `layout.jpg`. The next trial with the
same bias shows the previous completed trial's cable on the left during setup.
Match the board location, cable bend and slack by eye. Only the head and tail
positions are checked automatically. The inset clears when recording starts.

With hands clear, tap g in Steering to record and walk. Tap g again to stop
and save. Walking stops automatically at 4 s even if recording continues.
The recording includes 2 s of settling after motion stops. Space aborts.
Keep power cutoff within reach. The edge and tracking guards cannot detect
obstacles. Let the snake straighten and wait for the window to close.

Run `python -m scripts.sysid.steering --compare scripts/sysid/data/20261228_115621_steering_+0`
to replay the measured command duration in 20 randomized simulations.
Check `arena.mp4` against `points.csv`
(one row per frame, time relative to start, x/y in metres, head first).
The MP4 playback rate is fixed. Use CSV times for analysis. `result.csv` records
net body rotation and displacement from rest to rest, positive left. Inspect
each trial before progressing through +5, -5, +10 and -10 degrees. Repeat
the baseline and both signs to check variation before changing the model.

Run `python -m scripts.sysid.tether scripts/sysid/data/20261228_115621_steering_+0`
with a local steering recording and the matching Innomaker calibration. It writes
`tether.csv` through the first frame at stop + 2 s. Both analysis commands run
offline. The recordings and generated tables stay in the ignored `data/` folder.

## 2026-12-28 · Steering and tether direction

**The same straight gait veered to opposite sides with two cable layouts.**
The mean net turns differed by 37.6° and the mean sideways displacements by
26.4 cm. The starting angle helped predict the side in these four trials.
The cable stiffness, slack and tension were not measured separately.

### Straight runs with the cable on the floor

The Mega ran the CPG at 0.75 Hz, 45° amplitude, 30° phase and zero bias for
three cycles (4 s), followed by 2 s to straighten and settle. The robot faced
left. The cable rested on the floor without hand support. Times identify
`data/20261228_HHMMSS_steering_+0`. Sideways displacement uses the mean of
the eight joints projected onto the initial left axis. Positive turn is left.

| Start | Cable in overhead view | Initial angle | Side at 2 s | Final side | Forward | Net turn |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 11:56:21 | Upper right | +31.4° | +4.3 cm | +15.9 cm | 33.5 cm | +19.0° |
| 11:58:23 | Upper right | +28.4° | +3.0 cm | +15.3 cm | 34.0 cm | +21.0° |
| 12:00:21 | Lower right | −28.7° | −5.4 cm | −12.7 cm | 38.9 cm | −15.7° |
| 12:01:48 | Lower right | −34.7° | −3.6 cm | −8.8 cm | 36.8 cm | −19.5° |

We excluded the 11:51:01 pilot and the misplaced 11:59:27 trial. Using the
first frame before motion, the angle sign agreed with the side at 2 s and
at rest in all four runs. This is a retrospective check with two repeats per
layout. Using the other run on the same side to estimate final drift gave
2.24 cm mean absolute error. In an earlier layout (11:29:30), a similar
−33.4° start produced only −2.2 cm of drift, 8.6 cm less than the lower-right
mean. The angle alone gives little assurance about the size of the correction.

### What the camera can measure

`tether.py` masks the body, follows the dark cable out to about 15 cm from J8
and checks for green sleeve at 17–23 cm. The relative angle runs counterclockwise
from the J7 → J8 extension to that ray. Missing readings are NaN. The mean
uses only valid unit vectors from the preceding gait period (1.33 s here).

- **Coverage.** The detector returned 632/636 bearings (99.37%). All four misses were in
  the 12:00:21 clip where the blue overlay crossed the cable. At 0.5 s intervals,
  52 approximate protractor readings of the cable bearing differed from the
  detector by 1.07° on average in absolute value. Both used the same J8 location.
- **Stability.** During the 4 s command, the raw angle had the same sign as at
  start in 316/410 valid frames. The trailing mean kept that sign in 414/414
  frames, including the four gaps. These frames come from just four runs.
- **Control.** Running the same detector at J1 gave 0/636 false detections.
  On four separate hand-supported ±10° turns (11:43:33, 11:44:13, 11:44:56,
  11:45:37), it returned 618/628 tail bearings. It also reported a cable at
  J1 in 20 frames, all at 11:44:56 near other wires. Coverage alone cannot
  establish accuracy.

### Steering and simulation checks

The first sweep mixed cable handling. The ±5° floor trials turned +44.6°
and −43.0°. Two +10° attempts (11:32:10 and 11:33:22) lacked a complete
result. We moved the start away from the edge for the larger turns. With
hand support, the 11:42:47 straight trial advanced 59.1 cm. The following
+10° trials turned +127.1° and +157.0°, and the −10° trials turned −98.8°
and −133.2°. Median simulated turns were +64.2° and −80.7° respectively
with the default axial drag (seeds 100–119).

In a separate zero-bias sensitivity check, we rotated the simulated drag
axis by 0°, ±15°, ±30° and ±45° relative to the tail (seeds 100–139 each).
At +30° and −30° the median drifts were +14.0 and −10.7 cm, but median turns
were +39.1° and −49.8°, much larger than the observed +20.0° and −17.6°.
The imposed force angles were assumptions. The image angle is not a force
measurement. The simulator still uses axial drag and the policy still takes
76 values. A proposed comparison would train both policies with the same
directional drag model and give only one the sine and cosine of the estimated
cable angle (78 inputs). The policy comparison is still pending.

### Offline floor tether fit, 2026-12-28

Run `python -m scripts.sysid.fit_tether` from the repository root with the
local recordings and their Innomaker calibration. It reads video and joint
tracks, refreshes each `tether.csv` and writes the grid, trial medians, seed
endpoints and centre paths to `data/YYYYMMDD_HHMMSS_tether_fit/`. No hardware
is needed. Only this replay uses the new model. Training retains axial drag.

The first valid cable bearing θ at or before the command sets a floor contact
behind the tail at an effective angle `atan(gain × sin θ)` from straight back.
The contact slides when the distance exceeds the fitted reach. Drag points
towards the contact and acts only on motion away from it. Force and yaw moment
act at an assumed point 2.5 cm behind the tail module's centre of mass. The
existing 0.35–0.45 N limit and speed ramp are unchanged. Later video frames
are used only for scoring.

We fit 11:56:21 and 12:00:21 with nominal floor friction 1.0, retaining wheel
and servo variation. Each of 20 candidates used seeds 500–539. We scored the
median trajectory by averaging squared centre errors over the 4 s walk and giving
equal weight to the squared resting pose error after 2 s of settling. Pose
error combines centre distance and the displacement of either end due to yaw
in quadrature. **Gain 3 and reach 25 cm** scored 3.96 cm. Gain 6 with 20 cm
scored 4.05 cm. These are effective parameters. The data cannot identify cable
stiffness, slack or tension separately.

Each comparison below uses the same 100 new seeds (1000–1099) for both models.
Endpoint errors are mean absolute differences between the video and simulated
medians. Path error is centre RMSE. Values go from axial to sliding drag.

| Recordings | Floor friction | Side (cm) | Forward (cm) | Turn (°) | Path (cm) |
| --- | --- | ---: | ---: | ---: | ---: |
| Straight repeats 11:58:23 and 12:01:48 | 1.0 | 12.08 → 0.88 | 3.15 → 0.36 | 20.24 → 2.35 | 6.24 → 3.25 |
| Same repeats | 0.5–1.3 | 12.08 → 2.24 | 7.80 → 3.11 | 20.24 → 3.36 | 6.94 → 3.45 |
| Earlier straight 11:29:30 and pilot 11:51:01 | 1.0 | 9.87 → 3.38 | 5.70 → 1.93 | 12.57 → 13.27 | 5.98 → 3.67 |
| Earlier ±5° at 11:30:50 and 11:31:35 | 1.0 | 8.54 → 11.41 | 4.78 → 2.75 | 8.37 → 21.16 | 4.10 → 5.53 |

Only two recordings repeat the fitted layouts. Comparing individual simulation
draws to these videos gave 4.50 cm mean absolute side error for sliding drag.
In separate checks, using the last pre-command frame gave 1.63 cm median-based
error. The three best grid candidates gave 0.49–1.27 cm with the first frame.
We kept the original fit throughout.

Earlier trials had different cable setups. At +10° (11:34:20) the real turn
was +133.6°, versus +75.0° axial and +41.4° sliding.

### Four new turns, 2026-12-28

We froze the straight-run fit before collecting these four trials. The same
three-cycle gait ran with ±5° steering and the cable on the floor. We used
the first valid pre-command bearing relative to J7→J8. The layouts match
by side, with some variation in the initial angle and slack. All 625 frames
in the measurement windows had joint positions, 622 had a cable detection
and one had a detection at the head. The camera found the cable at the start
of every run. These counts measure coverage, not angular accuracy.

The `turns` rows from `python -m scripts.sysid.fit_tether` are held out from
the grid search. Predictions below use median resting turns from the same
100 seeds per model with nominal friction 1.0. Left is positive.

| Start | Bias | Layout | Bearing | Real turn | Axial | Sliding | Real forward | Real side |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 13:07:49 | +5° | Upper right | +18.7° | +68.9° | +35.1° | +48.7° | 19.5 cm | +43.3 cm |
| 13:08:50 | −5° | Upper right | +12.6° | −30.1° | −35.8° | −18.1° | 33.8 cm | −14.5 cm |
| 13:09:49 | −5° | Lower right | −11.2° | −58.8° | −35.8° | −41.3° | 18.3 cm | −28.8 cm |
| 13:11:04 | +5° | Lower right | −12.5° | +54.7° | +35.1° | +17.0° | 28.7 cm | +37.9 cm |

Changing from lower to upper shifted turns left at both biases. At +5° the
observed shift was 14.2° and the model predicted 31.7°. At −5° the values
were 28.7° and 23.2°. Sliding drag underestimated turn magnitude in every
trial. Turn MAE rose from 20.50° to 21.86°, side MAE fell from 15.15 to
14.02 cm and centre path RMSE fell from 6.81 to 6.29 cm. With training
friction randomization, turn MAE rose from 22.12° to 25.13°. One trial per
condition cannot establish repeatability. Keep the model offline.

At fixed cable side, the difference between +5° and −5° averaged 106.3° on
the floor, 70.9° with axial drag and 62.6° with sliding drag. At fixed bias,
the upper-minus-lower difference averaged 21.4°, 0° and 27.5° respectively.
The largest remaining discrepancy in this set is the response to steering.
These comparisons group by cable side. They do not control the exact bearing
or measure the force.

Separate checks used the same seeds and nominal friction. Using the last
pre-command frame instead of the first gave 24.41° turn MAE. Removing all
drag gave 10.91° turn MAE but increased forward MAE to 23.25 cm. Across the
last two commanded gait cycles, the mean signed bend of the six visible
interior joints differed from the sliding model's median by 0.37° on average
in absolute value. This is an estimate from tracked joint positions. It
cannot isolate individual motor response, wheel slip or cable tension.

### Steering calibration on eight runs, 2026-12-28

Run `python -m scripts.sysid.fit_steering` after `fit_tether` has produced
`tether.csv`. It uses only the four matched straight runs and four new turns.
`runs.csv` records predictions, parameters and residuals for each stage.
`splits.csv` identifies the selected model for each evaluation. The all-data
fit is descriptive. Evaluate transfer with the omitted trials.

Compare each median replay to the video in its initial body frame. The loss
averages five normalized squared errors. The scales are 10° for the final
turn, 5 cm each for forward and lateral displacement, 5 cm for the eight
pivot paths at 20 ms intervals and 4.5° for the six visible bend amplitudes.
Amplitudes use the 0.75 Hz component over the last two commanded cycles.
The camera estimates joint locations from the body outline.

The sensitivity sweep changes one setting at a time with eight paired seeds.
Each split screens 87 settings with six seeds and compares its top four and
three full steady-response settings with 16 other seeds. Both baseline and
selected models use the same 64 fresh seeds for the final comparison. One
check leaves out each trial in turn. A second holds out every trial from
one cable side, then reverses sides. The input bearing comes from before
the command. All eight recordings had already been inspected.

| Evaluation | Runs | Turn MAE | Forward MAE | Side MAE |
| --- | ---: | ---: | ---: | ---: |
| Original sliding model, paired baseline | 4 turns | 22.41° | 5.75 cm | 14.49 cm |
| Leave one trial out | 4 turns | 8.17° | 3.76 cm | 9.15 cm |
| Leave one trial out | All 8 | 5.14° | 2.71 cm | 5.78 cm |
| Leave one cable side out | 4 turns | 9.98° | 2.60 cm | 9.27 cm |
| Leave one cable side out | All 8 | 6.09° | 2.22 cm | 6.49 cm |

Seven of eight individual omissions and the all-data fit chose model 89.
The oscillatory servo gain kept its mean of 0.625. The steady bias response
used 1.6 times that gain, giving a mean of 1.0 at the top of the search.
The mean drag cap changed from 0.40 to 0.375 N. The other reference settings
stayed the same. This is an effective fit for the measured gait. Scaling the
filtered offset in simulation does not prescribe sending larger commands to
the Mega.

In a separate comparison on the four training-set turns, changing only the
mean drag cap gave 21.54° turn MAE. Changing only the steady response gave
5.70°. With both changes it was 5.80°. These checks isolate model terms,
not the physical cause. Use the held-out numbers above for prediction.

Omitting 13:11:04 selected a different model and exposed the largest miss.
The +5° lower-right trial turned 54.7° and moved 37.9 cm left. The prediction
was 27.9° and 16.4 cm. Straight side MAE also rose from 1.99 to 2.40 cm.

At 13:30:20 we repeated +5° with the cable on the lower right. The cable
started at −31.5° relative to the last link, compared with −12.5° at 13:11:04.
All 156 frames had both the joint track and a cable detection. After 4.005 s
of commands and 2 s to settle, the robot turned 43.6°, advanced 35.0 cm and
moved 31.9 cm left. Using the new starting bearing, frozen model 89 predicted
31.6°, 35.6 cm and 21.3 cm respectively (medians over seeds 5000–5063).
Both runs turned and moved left more than predicted. The starting angles
differed, so these two runs cannot establish variability at a fixed bearing.
The repeat remains outside the eight-run fit. Training is unchanged.

### Stage 6 course checks

With `best_model_stage_6.zip` the real course logs show six starts on the
four-waypoint route. All ended by key press. Five reached at least the first
waypoint in the decision logs and one reached the second. None logged a goal.
The sessions were 11:09:14, 12:10:41, 12:14:27 and 12:16:17 in
`inference/runs_real/`. Two single-goal starts are excluded. These were
operator-stopped trials with different durations.

Simulated completions on the course used the centre of the snake for tape and
boundary checks (seeds 0–29 per condition). The drag limits are model settings.

| Tail drag limit | Camera delay | Completions |
| --- | --- | ---: |
| 0.35–0.45 N | On | 27/30 |
| 0.20 N | On | 20/30 |
| 0 N | On | 11/30 |
| 0.35–0.45 N | Off | 25/30 |

The separate whole-body check flagged a tape or boundary violation in every
simulation. The physical tape-contact rule is still open. The current objective
is to follow the corridors to the goal.

### Closed-loop course replay, 2026-12-28 at 13:37

We ran the same Stage 6 checkpoint on the real map with the original camera
delay, 2 s decisions, 174 s limit and centre-only checks. Each row uses seeds
0–29. Initial poses, observations and first actions matched across conditions.
The baseline reproduced all 30 archived outcomes, waypoint times and endpoints.
The floor contact uses gain 3 and reach 25 cm. We assumed ±30° starting cable
bearings and kept the same 0.35–0.45 N cap and friction draws in every group.

| Cable model | Steering response | WP1 | WP2 | WP3 | Goal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Axial | 1× | 30 | 30 | 29 | 27 |
| Sliding, upper right | 1× | 29 | 28 | 28 | 27 |
| Sliding, lower right | 1× | 29 | 28 | 27 | 26 |
| Axial | 1.6× | 24 | 22 | 18 | 13 |
| Sliding, upper right | 1.6× | 23 | 11 | 9 | 6 |
| Sliding, lower right | 1.6× | 23 | 22 | 17 | 14 |
| Axial, extra offset limited to ±3° | 1.6× up to ±5° | 26 | 23 | 21 | 18 |

Only the simulated joint targets received the extra filtered steering offset,
before motor gain and with the usual joint limits. The actor and heading
estimator kept the original command. The 1.6× factor came from fixed-gait
calibration at ±5°. Of 1,488 baseline decisions, 572 exceeded that range.
The last row caps the extra offset at 0.6 × 5° to check this extrapolation.
These are sensitivity tests. No physical course run measured a constant gain.

On the opening straight we counted sign reversals between successive steering
requests of at least 10° magnitude each, before WP1 or stop. Six real starts
had 11/78 such pairs, versus 1/362 in the baseline and 217/1,000 with sliding
contact and stronger steering across both sides. In the real 12:10:41 run the
estimated centre error fell from 10.4 cm left to 2.3 cm left between 6 and 8 s.
The next commands alternated +9.9°, −13.2°, +12.5° and −14.9°. These logs
show that returning near the centre can coexist with repeated large corrections.
Run lengths vary and successive decisions are correlated.

Local outputs in `data/20261228_133734_course_feedback/` include `course.png`,
`summary.csv`, `reversals.csv`, per-seed traces and replay scripts. The capped
check is in `capped/`. Training, the checkpoint and the Mega were unchanged.

## Replay comparison

Run `python -m scripts.sysid.replay /path/to/gaits.h` with the nine six-second
gaits from December 26. The older six ten-second recordings use a different
header. For each gait the script averages 20 randomized trials, seeds 100–119,
then compares the mean to the video estimates. Gait 1 had inconsistent cable
handling. The other eight each have only one recording.

The original ranges at 1d2a42b gave mean absolute errors of 6.71 cm/s and
80.5°. With `motor_gain` updated to 0.55–0.70 (and `real2sim` servo/cable
ranges) the errors across all eight pre-trim recordings are 6.70 cm/s and
79.39°: these recordings predate the hardware `TRIM_DEG` correction and include
1.25–2 Hz gaits above the 1 Hz action cap. Several physical effects can produce
similar motion. The fitted values do not identify their individual causes.

## Camera timing before servo tests

2026-12-17, Innomaker-U20CAM-1080p-S1, external LED on Mega D12.
Upload `inference/arduino/latency_led` with servo power off. Run
`python -m scripts.sysid.latency --camera Innomaker --port COM8`, select the LED
and press Enter. Repeat with `--loaded` and the snake in view to run
`Vision.look` between reads. Restore `inference/arduino/cpg` before servo tests.

| Run | FPS | Valid events | LED to frame P5 / P50 / P95 (ms) |
| --- | ---: | ---: | ---: |
| Capture only, 10:37:23 | 29.5 | 198/200 | 60.15 / 77.78 / 95.97 |
| With tracking, 11:14:49 | 13.0 | 197/200 | 102.97 / 172.45 / 287.25 |

Loaded LED to processing completion was 259.62 ms (median). Tracking succeeded
on 1889/2589 frames and deteriorated late in the run. Long-run stability remains open.
Neither run measures the full policy loop.

### Through the Pi into the FPGA

2026-12-28, Innomaker-U20CAM-1080p-S1 on the Pi, the light in rows 704-767 of the picture,
read on a laptop over the board's USB cable (COM7 there).

| Run | FPS | Valid events | Light to decoded picture P5 / P50 / P95 (ms) |
| --- | ---: | ---: | ---: |
| Pi and FPGA, 00:14:04 | 29.4 | 200/200 | 49.56 / 63.18 / 79.20 |

`latency_fpga.py` answers the same question for the FPGA route. The board
switches its own two RGB LEDs, LD16 and LD17, and times until its decoder has finished a
picture that shows it. The number has no tracking, policy or servos in it: tracking does
not exist on this route yet. A delay above about 0.6 s comes out as invalid events.

1. In `scripts/sysid/fpga`, with JP1 on QSPI and the board on USB:
   `vivado -mode batch -source build.tcl`, about 6 minutes, then
   `vivado -mode batch -source program.tcl -tclargs build/latency_fpga.bin`.
   The LEDs now switch every 0.8 to 1.7 s. The flash holds one design. Write the other one
   back with the same `program.tcl` afterwards.
2. Connect the Pi to the board with the network cable and the camera to the Pi. In
   `fpga/ethernet` on the Pi: `make`, `sudo ip link set eth0 up`, `sudo ./sender camera eth0 /dev/video0`
3. Point the camera at the board, with the LEDs in the middle of the picture on VGA. The
   camera reads its rows one after the other, so the height in the picture matters. Then
   keep the screen itself out of the picture, as it shows the LEDs again, later.
4. On the computer with the USB cable, about 4 minutes:
   `python -m scripts.sysid.latency_fpga --port COM5`

For joint 4, print `markers.png` from `python -m scripts.sysid.servo --markers`
with each black square 20 mm wide. Keep the white borders. Place 0 on the
tail side and 1 on the head side with their tops aligned. Keep the camera
directly above the joint. Run `python -m scripts.sysid.servo --joint 4 --camera Innomaker --port COM8`.

## Worth knowing

- **Compare averages, not paths.** The wheels stick and slip, so the same gait
  ends several centimetres apart after 10 s, even in the simulation with a
  0.1 % change in friction.
- **Speeds alone cannot tell the frictions apart.** More grip and easier wheels
  change the speed alike. That is why the hand measurements come first.
- **Recognized positions no longer shift outward near the edges.** The camera
  calibration is for the floor and the ribs reach 6 cm above it, so until
  2026-12-26 positions were up to about 3 cm off. `inference/vision.py` now
  corrects this. Older `track.csv` files still have the shift.
- **Servo delay includes camera latency.** The script records video and detects markers
  offline. Keep the fitted delay as an upper bound. Neither LED run reproduces
  this recording workload or the angle fitting method, so avoid subtracting a fixed median.
- **The servo torque is the datasheet value.** Only a stall test could measure it.
