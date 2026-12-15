# Model audit: snake_8 (training model)

The values come from `python -m sysid.audit`, which reads `hardware/description/snake_8.xml` and lets the robot settle for 1 s. Their sources are the constants in `hardware/description/make_description.py`, `sim/randomization.py`, `gait/`, `webcam/` and `arduino/`.

## Parameters

| Parameter | Value in sim | Source | Reasonable? | Identifiable from |
|---|---|---|---|---|
| Total mass | 212 g; modules 22–29 g, base 15 g, head 7 g | 13.4 g per servo (datasheet); printed parts (PLA × mesh volume) and wiring estimate scaled together to the weighed total | **Measured** (scale, tether lifted off) | `WEIGHED` in `make_description.py`. Locomotion data cannot separate mass from friction. |
| Wheel radius / width | 7.5 mm / 7 mm | CAD | Plausible; check tyre wear | CAD; not re-measured |
| Load distribution | All weight on 16 wheels (32 contacts, 0.08–0.15 N each); base, tail and head never touch | Geometry | Check that the real tail/tether does not drag | Look at the robot from the side. A dragging tether adds friction the model lacks. |
| Joint range | ±55° (joint and ctrlrange) | `JOINT_LIMIT` in `make_description.py` | Same limit as the sketch (`policy_servo` LIMIT_DEG) and the hardware tools' soft limit | Not a SysID target |
| Sliding friction (wheel–floor) | μ = 1 on wheel geoms and floor (max mixing) | Default; the lateral pull (210 gw for 212 g) matches it | Training randomizes μ 0.5–1.3 and zeroes the floor | **Yes:** lateral pull test (`config/pull_tests.csv`), or from locomotion (`wheel_mu`) |
| Rolling resistance | condim 3, so MuJoCo ignores the geom rolling coefficient (0.005). It enters as wheel axle Coulomb friction 1.84e-4 N·m (`wheel_crr` 0.19), with a 4 ms friction time constant, plus axle damping 1e-5 N·m·s/rad | make_description `WHEEL_FRICTION` (forward pull: 40 gw × 7.5 mm / 16 wheels), `WHEEL_DAMPING` | Coulomb part measured; axle damping (velocity-proportional drag F = b·v/r²) unverified | **Yes:** longitudinal pull test, or `wheel_crr` (mapped to axle frictionloss = crr·r·N). Velocity-proportional axle damping needs a speed sweep, so it is off by default. |
| Wheel axle joint friction / damping | Same as above | — | Not to be confused with sliding friction. In MuJoCo it resists wheel spin, not sliding. | As above |
| Servo position gain kp | 2 N·m/rad | Hand-set | Effective value only | **Not unique.** With damping and force limit it sets the speed and the response time. |
| Servo joint damping | 0.0168 N·m·s/rad | `SERVO_EFFORT / SERVO_VELOCITY` (back-EMF) | Saturated speed ω = F/b = 10.5 rad/s, the datasheet's 0.1 s/60° | Effective: bench test gives ω_max; damping = F/ω_max |
| Servo force limit | ±0.176 N·m | MG90S datasheet (1.8 kg·cm at 4.8 V) | Upper bound; real torque depends on supply voltage | Not from no-load tests. Needs a stall test; otherwise keep the datasheet value. |
| Servo armature / frictionloss | 2e-4 kg·m² / 0.005 N·m | Hand-set | Plausible order | Weak; folded into the effective response |
| Small-signal servo time constant | b/kp = 8.4 ms | Derived | Probably too fast: hobby servos usually show tens of ms of dead time plus slew limiting (to be measured) | Bench step/sine tests (`actuator_test`) |
| Command delay | 0–60 ms randomized, 0 nominal | `sim/randomization.py` | Range unverified | Bench test (an upper bound: camera latency is not measured). **Weakly identifiable from locomotion**, because μ and crr compensate it. |
| Gain / offset per joint | 0.9–1.1 / ±4° randomized | `sim/randomization.py` | Range unverified | **Yes:** static sweep with markers |
| µs per degree | 2000/180 = 11.1 µs/° | `policy_servo.ino` (`US_PER_DEG`) | One sketch for policy and SysID | Static sweep (gain absorbs any error) |
| Servo speed limit | 600°/s on every servo (400°/s before 2026-12-15) | `policy_servo.ino` (`MAX_RATE`) | Matches the simulated servo (ω_max ≈ 10.5 rad/s) and the MG90S no-load speed | Part of every bench and CPG measurement, because SysID uses the same sketch |
| Joint ↔ servo order | MuJoCo j01 = head ↔ servo 1 (pin 2); j08 ↔ pin 9 | `policy_servo.ino` (`PIN_OF`, `SIGN`, `TRIM_DEG`) | Checked on the robot | `python webcam/snake_link.py COM3 --test` |
| Contact solver | timestep 2 ms, implicitfast, elliptic cone, impratio 10, solref 0.02 | `make_description.py` | Friction holds until its Coulomb limit instead of creeping | Not a SysID target |
| Tracker points vs joints | The tracker places the joint pivots J1…J8 on the traced centre line by the model's joint layout: the same points as `sim.Simulation.get_positions()` | `webcam/snake_tracker.py` | Compare like with like | `replay` observes the model at its joint anchors. |
| Camera | Homography for the floor plane only | `webcam/arena_warp.py` | Ribs sit about 4–6 cm above the floor, so parallax up to a few cm at the arena edges | Not corrected. `camera_check positions` measures the total robot-position error (calibration + parallax) at 4–5 measured positions. |

## Consequences for the design

1. **Do not identify a unique kp, damping or torque limit.** From no-load bench data only delay, slew speed ω_max and response time T are observable. `actuator_test` fits these, keeps F at the datasheet value, and sets damping = F/ω_max and kp = damping/T.
2. **Do not treat μ_rolling as sliding friction.** With condim 3, rolling resistance can only enter through axle frictionloss or damping. `wheel_crr` is a dimensionless coefficient mapped to axle frictionloss. `wheel_mu` sets the sliding coefficient on the wheel geoms and zeroes the floor, the same convention `Randomization` uses. When `wheel_crr` is fitted, the nominal axle damping (1e-5) stays in place, so the fitted crr is the Coulomb part on top of it. Enable `wheel_damping` only with pull tests at several speeds.
3. **Locomotion is chaotic** (stick-slip at the 16 wheel contacts). In noise-free sim, a 0.1 % change in μ or a 0.1 ms change in delay moves the end position after 10 s by 2–13 cm. Absolute open-loop trajectories are therefore not usable as a loss. `identify` uses:
   - restarts from the measured pose every gait cycle, comparing body centre and heading (segment loss);
   - per-cycle windows;
   - smoothed velocities;
   - whole-run cycle statistics.
4. **Fit few shared parameters:** `wheel_mu` and `wheel_crr` by default. Take delay, gain, offset and servo response from the bench tests (`actuator_model.yaml`), and the masses from the scale (`WEIGHED` in `make_description.py`).
5. **Excluded by default as unidentifiable from the planned data:**
   - per-wheel friction;
   - armature;
   - servo frictionloss;
   - force limit;
   - wheel axle damping (needs a speed sweep).

   `identify sensitivity` and `recovery` re-check this on the real data before any fit.
6. **Stale files:** the `snake_v8_bare` and `snake_v8_full` XMLs reference meshes that are not in the repo. Only `snake_8` (and `snake_10`) load.
