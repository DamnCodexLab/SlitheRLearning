# System identification

Training happens in a simulation. These measurements tell us which numbers to
put into it, so a policy that works there also works on the floor.

## Setup

- `pip install -r inference/requirements.txt mujoco`, and `opencv-contrib-python`
  instead of `opencv-python` if `cv2.aruco` is missing
- `inference/arduino/cpg` on the board and a separate 5–6 V supply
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
