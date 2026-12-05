# arduino/: open-loop gait on the real robot

The goal here is simple: **does the current assembly crawl?** There are no sensors and no learned policy. An Arduino Mega 2560 plays the same travelling sine wave as `software/sinusoidal`, and you steer it from the Serial Monitor.

```
arduino/
├── snake_gait/
│   ├── snake_gait.ino     the sketch: 8 servos, VHVHVHVH (tail -> head), start-up sweep, f / b / s / v
│   └── gait.h             the gait maths (plain C++, shared with the PC test)
├── test_gait.cpp          runs gait.h on the PC for a scripted set of commands
├── replay_in_sim.py       compares that output with the Python gait and plays it on the MuJoCo model
└── results/               replay plot
```

## Wiring

| What | Where |
|---|---|
| Servo signal j1 … j8 (tail → head, V H V H V H V H) | Mega pins 2 … 9 (`SERVO_PIN`) |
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

On power-up the V servos 1, 3, 5 and 7 go to −20°, 0°, +20°, 0°, five seconds each, so you can see that they respond. The H servos 2, 4 and 6 stay straight; servo 8 (the outermost H) lifts the head by `HEAD_LIFT_DEG` (20°) from power-up on. Then, in the Serial Monitor at 115200 baud:

| Key | Effect |
|---|---|
| `f` | go forward: the wave fades in over about 2 s |
| `b` | go backward. Switching between `f` and `b` while moving fades out, flips the wave, then fades back in. |
| `s` | stop: the wave fades out and the body ends straight |
| `v` | print the commanded angles 10 times a second (on/off). Tools → Serial Plotter shows them as curves. MG90S servos have no position feedback, so these are targets, not measured angles. |

The gait settings (amplitude 20°, 0.5 Hz, phase lag 45°); the sketch also clamps every servo to ±20° (`LIMIT_DEG`) are at the top of `gait.h`.

## What the simulation predicts (vh8_bare, 8 servos, `replay_in_sim.py`)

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
