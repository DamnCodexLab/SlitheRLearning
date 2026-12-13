# arduino/: open-loop gait on the real robot

The goal here is simple: **does the current assembly crawl?** There are no sensors and no learned policy. An Arduino Mega 2560 plays the same travelling sine wave as `software/sinusoidal`, and you steer it from the Serial Monitor.

```
arduino/
├── snake_gait/
│   ├── snake_gait.ino     the sketch: 8 servos, all side to side (tail -> head), start-up sweep, f / b / s / v
│   └── gait.h             the gait maths (plain C++, shared with the PC test)
├── serpentine/
│   └── serpentine.ino     mvipin/slitherbot's original gait, ported to this robot (see below)
├── test_gait.cpp          runs gait.h on the PC for a scripted set of commands
├── replay_in_sim.py       compares that output with the Python gait and plays it on the MuJoCo model
└── results/               replay plot
```

## Wiring

| What | Where |
|---|---|
| Servo signal j1 … j8 (tail → head, all side to side) | Mega pins 2 … 9 (`SERVO_PIN`) |
| Servo + (red) | **separate 5–6 V supply, 3 A or more.** Eight MG90S can draw over 4 A when stalled, far more than the Mega's 5V pin or USB can give. |
| Servo − (brown) | supply GND **and** Mega GND (common ground) |

## Upload

With the Arduino IDE, open `snake_gait/snake_gait.ino`, choose board "Arduino Mega or Mega 2560", and upload. Or from the command line:

```bash
arduino-cli compile --fqbn arduino:avr:mega software/arduino/snake_gait
```

```bash
arduino-cli upload -p COM3 --fqbn arduino:avr:mega software/arduino/snake_gait
```

Use your own port in place of `COM3`.

## Use

All eight servos swing side to side (`LAYOUT = "VVVVVVVV"`; in `gait.h` a `V` joint is one that swings side to side). With a 45° phase lag between neighbours the body holds one full sine wave. On power-up all eight servos go to −20°, 0°, +20°, 0°, five seconds each, so you can see that they respond. Then, in the Serial Monitor at 115200 baud:

| Key | Effect |
|---|---|
| `f` | go forward: the wave fades in over about 2 s |
| `b` | go backward. Switching between `f` and `b` while moving fades out, flips the wave, then fades back in. |
| `s` | stop: the wave fades out and the body ends straight |
| `v` | print the commanded angles 10 times a second (on/off). Tools → Serial Plotter shows them as curves. MG90S servos have no position feedback, so these are targets, not measured angles. |

The gait settings (amplitude 20°, 0.5 Hz, phase lag 45°); the sketch also clamps every servo to ±20° (`LIMIT_DEG`) are at the top of `gait.h`.

## What the simulation predicts (earlier VHVHVHVH layout, vh8_bare, `replay_in_sim.py`)

These numbers are for the earlier layout with four side-to-side and four lifting joints. There is no simulation model yet for the all side-to-side robot.

The PC test runs the sketch's own `gait.h`. It matches the Python gait to 0.0005°, and no joint target changes by more than 4.3° between 50 Hz updates. Its output played on the model:

| Command (from) | Wheels on bare M2 screw | Ideal wheels |
|---|---|---|
| `g`, forward (0 s) | 121 mm/s | 253 mm/s |
| `l l`, bias +10° (12 s) | 92 mm/s, turns left | 136 mm/s, turns left |
| `B-10`, bias −10° (20 s) | 106 mm/s, turns right | 148 mm/s, turns right |
| `c b`, backward (28 s) | 102 mm/s | 234 mm/s |
| `s` (40 s) | stops | stops |

No servo reaches its torque limit. So with your current wheels the snake should crawl at about 10 cm/s forward. If the real robot only wiggles in place, look at the wheels first: they should roll freely forward and hardly slide sideways. Then check servo power: the supply voltage must not sag while the snake moves.

```bash
python software/arduino/replay_in_sim.py --plot replay.png
```

## serpentine/: the original Slitherbot gait

`serpentine/serpentine.ino` is `serpentine.ino` from [mvipin/slitherbot](https://github.com/mvipin/slitherbot), the project our body design comes from, kept as it is except for the lines our hardware needs. Those lines are marked `[Mega port]`. Upload it in place of `snake_gait` (same wiring). It needs no Serial Monitor: on power-up it goes to the start pose, waits 1 s, then crawls forward without stopping. When the IR sensor sees an obstacle it backs up one wave and turns, then goes on.

| Changed line | Original | Here | Why |
|---|---|---|---|
| Servo driver | PCA9685 board (`Adafruit_PWMServoDriver`, `pwm.writeMicroseconds(i, …)`) | `Servo` library on Mega pins 2 … 9 (`servo[i].writeMicroseconds(…)`), j1 = tail | no PCA9685 on our robot |
| `SERVO_NUM_MAX` | 16 | 8 | we have 8 servos |
| `irpin` | 7 | 10 | pin 7 drives a servo here |
| `offset[]` | 16 trims for the original's servos (up to −20°) | 8 zeros | our servos were centred before assembly; put your own trims here |

Everything else is the original: the wave `90 + amplitude · cos(arg + (high − i) · lag) + offset[i]`, the pulse mapping (90° = 1485 µs), amplitude 30°, lag 0.5712 rad, one wave every 360 × 7 ms ≈ 2.5–3 s, and the turn (+30 µs on every servo).

Things to know:

- The IR pin is a plain `INPUT`, as in the original. With no sensor connected it floats, may read "blocked", and the snake then backs up and turns at random. Connect the sensor, or tie pin 10 to 5 V.
- 90° maps to 1485 µs here, not the 1500 µs `snake_gait` uses, so the straight pose is about 1.4° off from before.
- With 8 servos and the original lag (32.7° per joint) the body holds only 0.64 of a wave; the original's 16 servos held 1.3. If the snake wiggles but makes little headway, try `lag = 0.785` (45°) or `0.898` (one full wave).
- The amplitude is 30°, not the ±20° of `snake_gait`.
