# System identification (sysid)

These tools reduce the MuJoCo-vs-robot gap of `snake_8` before sim-to-real SAC. They reuse:

- `gait.CPG`;
- `sim/`;
- `webcam/snake_tracker.py` and `arena_warp.py`;
- the Arduino servo mapping.

Read [model_audit.md](model_audit.md) first: it lists which parameters exist, where they come from, and which can be identified.

Commands run from `software/`.

| Machine | Setup |
|---|---|
| Linux/WSL, for identify and the simulation | `conda env update -f environment.yaml` (adds scipy and pyyaml) |
| Hardware PC, for camera and serial | `pip install -r sysid/requirements.txt` |

Folders:

- `sysid/data/` holds raw recordings and is git-ignored. Runs are never overwritten.
- `sysid/results/` holds analysis outputs.
- `sysid/models/` holds generated model copies. `hardware/description/*.xml` is never modified.

Code layout:

| Path | Contents |
|---|---|
| `audit.py`, `camera_check.py`, `track.py`, `physical.py`, `actuator_test.py`, `contact.py`, `cpg_suite.py`, `synthetic.py` | Step tools (`python -m sysid.<tool>`) |
| `identify/` | Step 6–7: `config`, `data`, `objective` (features and losses), `optimize` (fit, Jacobian, covariance), `report`, `export`, `cli` |
| `hardware/` | `serial_bridge` (sysid_bridge protocol, limits, clock sync), `camera` (recording, arena, offline tracking, markers), `rig` (run supervisor and stops) |
| `model/` | `params` (parameter ↔ MjModel mapping), `replay` (command replay in MuJoCo), `servo` (effective servo model) |
| `runs.py`, `common.py` | Recorded-run loading on one clock; paths, logs, numerics |
| `config/` | Editable inputs (hardware mapping, CPG suite, sysid settings, templates) |

## Safety (all hardware tools)

- Upload `arduino/sysid_bridge/sysid_bridge.ino` (Mega). Servos stay **detached** until the PC arms them.
- **Nothing moves without `--arm`.** Without it, commands are only logged. `--port fake` runs everything without a board.
- Limits:
  - The PC refuses commands above `soft_limit_deg` in `config/hardware.yaml` (55°, 5° inside the ±60° mechanical stop).
  - The firmware clamps pulses to 1500 ± 600 µs.
  - The firmware watchdog (300 ms) detaches all servos if the PC stops sending.
- Stop: Space, Esc or `q` in the preview, or Ctrl+C. Any of these disarms immediately. Runs also stop when:
  - a time limit is reached;
  - there is a serial or camera fault;
  - the robot is within 10 cm of the arena edge (geofence).
- Every run folder stores `meta.yaml`, with status and stop reason, plus a copy of `hardware.yaml` and of the arena calibration.

## Steps

### 0. Audit

```
python -m sysid.audit
```

- **Output:** the actual model values.
- **Accept:** you have read model_audit.md and noted which assumptions you want to measure.

### 1. Camera and tracker validation (no motors)

The goal is a reliable **robot position**: the centre of the tracked body and its heading. This step is not a motion-capture accuracy study. Run folders are named `<date>_<time>_<name>` under `sysid/data/camera/`; replace `<positions run>` and the others below with those names.

1. **Arena calibration.** Use the existing tool. Keep the arena clear for the first 3 s, check the corners, then press `w` to save `webcam/calibrations/latest.json`, which `record` copies into every run:
   ```
   python webcam/arena_warp.py --camera C170
   ```
2. **Measured positions.** Tape a small cross on the floor at 4–5 places spread over the arena, including near the edges. Measure each one with a tape measure from the arena origin (bottom-left corner of the outer tape, x right, y up). Write the numbers into `sysid/config/camera_positions.csv`. Mark the middle of the robot's green body once (straight robot: half way between the two ends).

   Record while you place the straight robot with that mark over each cross in turn. Hold it still for **at least 4 s** with your hands out of view, then carry it to the next cross:
   ```
   python -m sysid.camera_check record --camera C170 --name positions --seconds 60
   ```
3. **Static jitter.** Place the robot anywhere, hands away:
   ```
   python -m sysid.camera_check record --camera C170 --name static --seconds 10
   ```
4. **Dynamic tracking.** Push the robot slowly around the arena by hand (servos off) for about 20 s, keeping your hand off the green body as much as possible:
   ```
   python -m sysid.camera_check record --camera C170 --name push --seconds 20
   ```
5. **Track and analyse:**
   ```
   python -m sysid.track sysid/data/camera
   python -m sysid.camera_check positions sysid/data/camera/<positions run>
   python -m sysid.camera_check static sysid/data/camera/<static run>
   python -m sysid.camera_check analyze sysid/data/camera/<push run>
   python -m sysid.camera_check summary
   ```
   - `track` writes `track.csv` in every recording under the folder. Add `--overlay` to check the tracker by eye.
   - `positions` finds the still holds automatically, matches each to the nearest cross (within 10 cm) and reports the error per position and the RMSE.
   - `static` reports the position standard deviation, heading standard deviation and drift.
   - `analyze` reports FPS, missing frames, the tracking failure rate, abnormal position jumps (> 60 cm/s) and head/tail flips. The tracker tells head from tail by the tether cable.
   - `summary` writes `sysid/results/camera/camera_validation.yaml` with the checks (pass/fail) and the measurement sigmas that identify reads:
     - position σ = the larger of the position RMSE and the static std;
     - heading σ = the static heading std, used only if it is larger than the value in `sysid.yaml`.

   `summary` combines every result under `sysid/results/camera/`. To redo the validation, move the old result folders away first.

**Accept** (the defaults of `summary`, printed as ok/FAIL):

| Check | Limit |
|---|---|
| position RMSE | ≤ 2 cm |
| positions matched | ≥ 4 |
| static position std | ≤ 0.3 cm |
| FPS | ≥ 25 |
| missing frames | ≤ 2 % |
| failure rate | ≤ 5 % |
| position jumps | 0 |
| head/tail flips | 0 |

If a check fails, fix the cause (recalibrate the arena, improve the lighting, fix the camera mount) and repeat. identify still runs, but prints a warning and writes it into the report.

### 2. Physical parameters

**Measure:** only the total mass. Weigh the whole robot with the tether lifted off the scale, and write the reading into `measured.total_mass_kg` in `config/physical_params.yaml`.

```
python -m sysid.physical show
python -m sysid.physical apply
```

- `show` lists every value with its source and says what is still to measure.
- `apply` writes `sysid/models/snake_8_measured.xml` and a list of changes. To use the result, set `model:` in `config/sysid.yaml`.

| Source | Values | Measured here? |
|---|---|---|
| CAD (`hardware/mechanical`, via `make_description.py`) | joint pitch, wheel radius, width and track, rib height | No |
| Datasheet (MG90S) | servo mass 13.4 g, stall torque, no-load speed | No. Step 3 measures the servo response; `--stall-torque` there replaces the datasheet torque. |
| Spec (`physical_params.yaml`) | joint range ±60° (mechanical stop), control limit ±55° | No |
| Estimate (model) | printed parts at solid-PLA density, wiring 5 g + 2 g per section | Replaced by the scale reading |
| Measured | total mass | **Yes** |

`apply` always sets the joint range to ±60° and the ctrlrange to ±55°. If the total mass is measured, it keeps the datasheet servo masses and scales the rest of every body (printed parts and wiring) to match the reading. Inertias scale with each body's mass, and centres of mass do not move. Without a mass reading, the model mass estimate is kept and `apply` says so. `soft_limit_deg` in `config/hardware.yaml` is already 55°.

**Accept:** the mass reading is filled in, and `apply` reports the new total.

### 3. Actuator identification

```
python -m sysid.actuator_test markers --out markers.png
python -m sysid.actuator_test sign --port COM3 --arm
python -m sysid.actuator_test run --test reference --joint 4 --port COM3 --camera C170
python -m sysid.actuator_test run --test sweep --joint 4 --load air   --port COM3 --camera C170 --arm
python -m sysid.actuator_test run --test step  --joint 4 --load air   --port COM3 --camera C170 --arm
python -m sysid.actuator_test run --test sine  --joint 4 --load air   --port COM3 --camera C170 --arm
python -m sysid.actuator_test analyze <sweep> <step> <sine> --reference <reference run>
python -m sysid.actuator_test summary sysid/results/actuator/j*_air.yaml
```

- `markers`: print the sheet and stick marker A on the tail-side module and B on the head-side module of the joint.
- `sign`: moves each joint +10° and asks which way it turned. Then set `sign`, and `sign_verified: true`, in hardware.yaml.
- `reference`: servos limp, joint held straight.
- `analyze` writes `results/actuator/j04_air.yaml` and a plot.
- `summary` writes `results/actuator/actuator_model.yaml`.

Repeat the runs with `--load floor` (module on its wheels) and for at least 3 joints (head, middle, tail).

`analyze` fits, per joint:

- gain, offset and hysteresis;
- step onset, rise time, overshoot and peak speed;
- sine gain and phase;
- an **effective** servo model: delay, ω_max and small-signal T.

Delays have the serial time removed using the clock sync, but **not the camera latency**, which is not measured. `delay_s` and `onset_s` are therefore upper bounds on the servo delay. Only ω_max = F/b, T = b/kp and the delay are identifiable. F is the datasheet value unless you pass `--stall-torque`, so kp and damping are effective values, not servo internals.

**Accept:**

- marker visibility > 90 %;
- static-map residual < 1°;
- model residual < 2°;
- delay consistent across joints (± 15 ms).

If the air and floor results differ strongly, use the floor values for locomotion.

### 4. Contact (optional)

Fill `config/pull_tests.csv`: longitudinal and lateral pulls, ≥ 3 repeats, mass, added load, speed, breakaway and steady force. Then:

```
python -m sysid.contact analyze --csv sysid/config/pull_tests.csv
python -m sysid.contact simulate --params sysid/results/contact/contact_model.yaml
```

- `analyze` writes `results/contact/contact_model.yaml`, which gives fit starting values.
- `simulate` reproduces the pulls in MuJoCo.
- Lateral pulls give `wheel_mu` (sliding). Longitudinal pulls give `wheel_crr` (rolling, as axle friction). The rolling ratio is never used as sliding friction.

**Accept:** repeat spread < 20 %; simulated pulls within 20 % of measured.

**Skipping:** identify then starts from the model values and fits `wheel_mu` and `wheel_crr` from locomotion alone, which is less certain (see recovery below).

### 5. Open-loop CPG data

```
python -m sysid.cpg_suite show
python -m sysid.cpg_suite run --port fake --camera none --session dry
python -m sysid.cpg_suite run --port COM3 --camera C170 --calib latest --session day1 --arm --track
```

- `show` lists the 23 combinations × 3 repeats (validation combinations held out) and the limit each needs.
- The `--port fake` run is a dry run with no hardware.

Each run:

1. holds all joints at 0 for 3 s (initial pose);
2. runs `gait.CPG` for 6–15 s (≥ 4 cycles);
3. stops for 1.5 s.

Every source is logged at its own rate:

- video and frame times;
- commands and Arduino acks;
- clock sync;
- CPG states;
- meta, with the stop reason.

Runs that need more than `soft_limit_deg` (55°) are refused. Put the robot back at the start mark between runs. The tool prompts you, and resumes a session if interrupted.

**Accept:** ≥ 2 completed repeats per combination; tracking `ok` > 95 % per run; the robot never reached the geofence.

### 6. Identification

```
python -m sysid.track sysid/data/cpg/day1
python -m sysid.identify sensitivity --data sysid/data/cpg/day1 --profiles
python -m sysid.identify recovery --data sysid/data/cpg/day1 --trials 4
python -m sysid.identify fit --data sysid/data/cpg/day1
python -m sysid.identify validate --fit sysid/results/sysid/fit_<time> --data sysid/data/cpg/day1
```

- `track` is only needed if you did not pass `--track` in step 5.
- `sensitivity`: Jacobian, correlations, identifiability, and cost profiles.
- `recovery`: refits synthetic copies of your runs with known parameters.
- `fit`: fits the calibration split.
- `validate`: compares start and fitted parameters on all runs and writes `report_sysid.md`.

Config: `config/sysid.yaml`. The defaults fit only `wheel_mu` and `wheel_crr`. Delay, gain, offset and servo dynamics come from `actuator_model.yaml`, and starting values from `contact_model.yaml`.

Replay matches the real runs on:

- the initial pose (Procrustes fit to the static phase);
- board-receive command times;
- joint order and control rate;
- tracker points as measured (arena homography, no parallax or latency correction), compared with the model resampled the same way.

Domain randomization is off during replay.

Losses use robot-level observations only (body centre and heading):

- segments, restarted from the measured pose each cycle;
- per-cycle windows;
- smoothed forward, lateral and yaw velocity;
- cycle statistics.

Two groups are not used:

- the `shape` loss (body-frame tracker points) is off by default, because per-point accuracy is not validated;
- joint angles are not estimated from video.

Each loss is normalized by the camera sigma and the repeat-to-repeat spread. Absolute 10-s trajectories are **not** used: the contact dynamics are chaotic (see the audit).

**Accept:**

- sensitivity marks every fitted parameter identifiable (|corr| < 0.9);
- recovery finds each parameter in ≥ 3 of 4 trials;
- validation runs improve over the start, and held-out speed and turn rate errors are < 20 %.

If a parameter fails, disable it in sysid.yaml and fix it from bench or pull tests instead.

### 7. Use the result

```
python -m sysid.identify export --fit sysid/results/sysid/fit_<time> --name snake_8_cal
python train.py --sim-config sysid/models/snake_8_cal_sim.yaml
```

- `export` writes `sysid/models/snake_8_cal.xml` and `snake_8_cal_sim.yaml`. The sim yaml holds the model path and randomization ranges centred on the fit, ±2σ with a 15 % minimum.
- `train.py --sim-config` trains on the calibrated sim. Only run this when you decide to.

Without `--sim-config`, training and evaluation are unchanged. Per-joint gain and offset (and `trim_deg`) belong in the deployment hardware mapping, not in the sim.

## Testing without hardware

```
python -m unittest -v test_sysid
python -m sysid.synthetic session --out /tmp/syn --ids C00,C05 --params wheel_mu=0.6,wheel_crr=0.03
python -m sysid.identify selfcheck
```

- `unittest`: about 5 s.
- `synthetic session`: rendered videos in the real run format. Then run `track` and `identify` on them.
- `selfcheck`: replay determinism.

`synthetic` data is labelled `synthetic: true` in meta.yaml. Keep it out of `sysid/data`.

## Known limitations

- **Friction from locomotion alone is uncertain.** In synthetic recovery tests (17 calibration runs, true values known; earlier joint-angle segment loss), `wheel_mu` was within 1–16 % in 4 of 6 fits, and `wheel_crr` within 4–30 % in 3 of 6 (63–95 % off otherwise). For low-friction cases the fit slid along their correlation: one case gave mu 0.30 for a true 0.22, and crr 0.088 for a true 0.054, with a cost *below* the cost at the true values. The reported σ was 2–8× too small in those tests. A short re-check with the current centre + heading loss (2 trials) gave the same picture: one trial recovered both (mu 6 %, crr 8 % off), and the low-friction case again slid to mu 0.30 / crr 0.085 (true 0.22 / 0.054).
  - Do the pull tests (step 4) so at least `wheel_crr` is measured.
  - Check `identify recovery` on your own runs.
  - Keep the export randomization wide (`--min-spread`).
- Delay is only weakly identifiable from locomotion (μ and crr compensate it), so it must come from the bench tests.
- The servo torque limit is the datasheet value unless you stall-test it.
- Wheel axle damping is velocity-dependent and needs pull tests at several speeds.
- **Robot-level observations only.** identify sees where the robot is and which way it points, not how each joint moved. Consequences:
  - **Servo dynamics cannot be identified from locomotion.** Delay, speed limit, response time and per-joint gain/offset change the gait only indirectly, and friction parameters can compensate them. They come from the bench tests (step 3) or stay at the model values. If the bench tests are skipped, the calibrated friction also absorbs servo errors: it then fits this robot's gait, but not for the right physical reason.
  - The bench tests measure joint angles with ArUco markers at the camera frame rate (about 30 fps). Effects faster than about two frame periods (≈ 70 ms), such as a short dead time or fast step transients, are poorly resolved.
  - Camera latency is not measured. Bench delays include it, so they are upper bounds, and video frames are slightly late relative to the commands in identify. Cycle-averaged speed and turn rate are unaffected; velocity and window losses see a small phase shift.
- **No parallax correction.** The homography is exact on the floor; the green ribs sit a few cm above it, so tracked positions shift outward from the camera axis by roughly rib height × distance from the axis / camera height. The position check includes this error in its RMSE. Keep the camera high and centred.
- Tracker points are equal-arc centres of the green ribs, not joints.
