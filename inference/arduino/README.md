# Arduino sketches (Mega 2560, 8 MG90S servos)

Signal pins 2 … 9: pin 2 is the servo at the **head**, pin 9 the one at the tail (checked on the robot with `scripts/sysid/wiring.py`). Servo power comes from a separate 5–6 V / 3 A supply, with GND shared with the Mega.

```
arduino/
├── cpg/cpg.ino                 runs the gait the policy chooses (run.py)
├── latency_led/latency_led.ino switches the D12 LED for scripts/sysid/latency.py
└── serpentine/serpentine.ino   the original Slitherbot open-loop gait, ported to the Mega
```

Only one sketch is on the Mega at a time; uploading one replaces the current sketch.

```
arduino-cli compile --fqbn arduino:avr:mega inference/arduino/cpg
arduino-cli upload -p COM4 --fqbn arduino:avr:mega inference/arduino/cpg
```

(or `inference/arduino/serpentine`; in the Arduino IDE choose board "Arduino Mega or Mega 2560" and the port.)

## cpg/: the policy's gait

`cpg.ino` runs the gait generator and moves the servos. `inference/run.py` sends it a new gait every second. The messages and the safety limits are described at the top of the sketch. The generator itself is in `cpg.h`, so that `inference/test_policy.py` can compile it on a computer and compare it with training.

The servo tests in `scripts/sysid/` use the same sketch to set single servo angles. Pins, directions and trims are therefore in one place; check them with `scripts/sysid/wiring.py`.

## serpentine/: the original Slitherbot gait

`serpentine/serpentine.ino` is `serpentine.ino` from [mvipin/slitherbot](https://github.com/mvipin/slitherbot), the project our body design comes from, kept as it is except for the lines our hardware needs. Those lines are marked `[Mega port]`. Upload it in place of `cpg` (same wiring). It needs no Serial Monitor: on power-up it goes to the start pose, waits 1 s, then crawls forward without stopping. When the IR sensor sees an obstacle it backs up one wave and turns, then goes on.

| Changed line | Original | Here | Why |
|---|---|---|---|
| Servo driver | PCA9685 board (`Adafruit_PWMServoDriver`, `pwm.writeMicroseconds(i, …)`) | `Servo` library on Mega pins 2 … 9 (`servo[i].writeMicroseconds(…)`) | no PCA9685 on our robot |
| `SERVO_NUM_MAX` | 16 | 8 | we have 8 servos |
| `irpin` | 7 | 10 | pin 7 drives a servo here |
| `offset[]` | 16 trims for the original's servos (up to −20°) | 8 zeros | our servos were centred before assembly; put your own trims here |

Everything else is the original: the wave `90 + amplitude · cos(arg + (high − i) · lag) + offset[i]`, the pulse mapping (90° = 1485 µs), amplitude 30°, lag 0.5712 rad, one wave every 360 × 7 ms ≈ 2.5–3 s, and the turn (+30 µs on every servo).

Things to know:

- The IR pin is a plain `INPUT`, as in the original. With no sensor connected it floats, may read "blocked", and the snake then backs up and turns at random. Connect the sensor, or tie pin 10 to 5 V.
- 90° maps to 1485 µs here, not the 1500 µs `cpg` uses, so the straight pose is about 1.4° off from it.
- With 8 servos and the original lag (32.7° per joint) the body holds only 0.64 of a wave; the original's 16 servos held 1.3. If the snake wiggles but makes little headway, try `lag = 0.785` (45°) or `0.898` (one full wave).
- The amplitude is 30°.
- On our robot pin 2 (servo 0) is at the **head** (checked with `scripts/sysid/wiring.py`). If the snake crawls tail first, the wave runs the wrong way for this wiring.
