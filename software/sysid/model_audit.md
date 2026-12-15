# Model audit: snake_8 (training model)

The values come from `python -m sysid.audit`, which reads `hardware/description/snake_8.xml` and lets the robot settle for 1 s. Their sources are the constants in `hardware/description/make_description.py`, `sim/randomization.py`, `gait/`, `webcam/` and `arduino/`.

## Parameters

| Parameter | Value in sim | Source | Reasonable? | Identifiable from |
|---|---|---|---|---|
| Total mass | 313 g; modules 31–43 g, base 16 g, head 13 g | Solid PLA (1240 kg/m³ × mesh volume) + 13.4 g per servo + wiring estimate | **Doubtful.** Printed parts are not solid, so PLA mass is likely too high. | **Scale** (total mass only). `physical apply` keeps the datasheet servo masses and scales the rest. Locomotion data cannot separate mass from friction. |
| Wheel radius / width | 7.5 mm / 7 mm | CAD | Plausible; check tyre wear | CAD; not re-measured |
| Load distribution | All weight on 16 wheels, 0.11–0.23 N each; base, tail and head never touch | Geometry | Check that the real tail/tether does not drag | Look at the robot from the side. A dragging tether adds friction the model lacks. |
| Joint range | ±55° (joint and ctrlrange) | "carried over from the previous design" | Mechanical stop is ±60° (design spec) | Spec, in `physical_params.yaml`. `physical apply` sets joint range ±60° and ctrlrange ±55°; hardware tools use a 55° soft limit. |
| Sliding friction (wheel–floor) | μ = 1 on wheel geoms and floor (max mixing) | Default | **Unknown.** Training randomizes μ 0.5–1.3 and zeroes the floor. | **Yes:** lateral pull test, or from locomotion (`wheel_mu`) |
| Rolling resistance | condim 3, so MuJoCo ignores the geom rolling coefficient (0.005). Only effect: wheel axle damping 1e-5 N·m·s/rad, frictionloss 0 | make_description `WHEEL_DAMPING` | **Unverified.** Axle damping acts as velocity-proportional rolling drag F = b·v/r²: at 0.15 m/s that is 0.027 N per wheel, about 14 % of the wheel load (equivalent c_rr ≈ 0.14), and zero when the robot is at rest. Real rolling resistance is mostly Coulomb-like. | **Partly:** longitudinal pull test, or `wheel_crr` (mapped to axle frictionloss = crr·r·N). Velocity-proportional axle damping needs a speed sweep, so it is off by default. |
| Wheel axle joint friction / damping | Same as above | — | Not to be confused with sliding friction. In MuJoCo it resists wheel spin, not sliding. | As above |
| Servo position gain kp | 2 N·m/rad | Hand-set | Effective value only | **Not unique.** With damping and force limit it sets the speed and the response time. |
| Servo joint damping | 0.01 N·m·s/rad | Hand-set | Implies saturated speed ω = F/b = 17.6 rad/s, faster than the datasheet's 10.5 rad/s (0.1 s/60°). The URDF velocity is not enforced in MJCF. | Effective: bench test gives ω_max; damping = F/ω_max |
| Servo force limit | ±0.176 N·m | MG90S datasheet (1.8 kg·cm at 4.8 V) | Upper bound; real torque depends on supply voltage | Not from no-load tests. Needs a stall test; otherwise keep the datasheet value. |
| Servo armature / frictionloss | 2e-4 kg·m² / 0.005 N·m | Hand-set | Plausible order | Weak; folded into the effective response |
| Small-signal servo time constant | b/kp = 5 ms | Derived | Probably too fast: hobby servos usually show tens of ms of dead time plus slew limiting (to be measured) | Bench step/sine tests (`actuator_test`) |
| Command delay | 0–60 ms randomized, 0 nominal | `sim/randomization.py` | Range unverified | Bench test (an upper bound: camera latency is not measured). **Weakly identifiable from locomotion**, because μ and crr compensate it. |
| Gain / offset per joint | 0.9–1.1 / ±4° randomized | `sim/randomization.py` | Range unverified | **Yes:** static sweep with markers |
| µs per degree | `snake_gait` 10 µs/°; `servo_set_angle` 11.1 µs/° | Arduino code | **Inconsistent** between sketches. `sysid_bridge` uses `hardware.yaml` (10). | Static sweep (gain absorbs it) |
| Joint ↔ servo order | MuJoCo j01 = head (m08) ↔ Arduino servo 7 (pin 9); j08 ↔ servo 0 (pin 2) | Code | Sign **unverified** | `actuator_test sign` |
| Contact solver | timestep 2 ms, implicitfast, pyramidal cone, solref 0.02 | Default | Fine for speed; stick-slip is stiff | Not a SysID target |
| Tracker points vs joints | The tracker gives 8 equal-arc centres of the green ribs, **not joint positions**. Its length is about 39 cm in sim renders, vs 36.9 cm between the model's tip points. | `webcam/snake_tracker.py` | Compare like with like | `replay` resamples the model polyline the same way. `tracker_tips` in `sysid.yaml` sets the visible ends. |
| Camera | Homography for the floor plane only | `webcam/arena_warp.py` | Ribs sit about 4–6 cm above the floor, so parallax up to a few cm at the arena edges | Not corrected. `camera_check positions` measures the total robot-position error (calibration + parallax) at 4–5 measured positions. |

## Consequences for the design

1. **Do not identify a unique kp, damping or torque limit.** From no-load bench data only delay, slew speed ω_max and response time T are observable. `actuator_test` fits these, keeps F at the datasheet value, and sets damping = F/ω_max and kp = damping/T.
2. **Do not treat μ_rolling as sliding friction.** With condim 3, rolling resistance can only enter through axle frictionloss or damping. `wheel_crr` is a dimensionless coefficient mapped to axle frictionloss. `wheel_mu` sets the sliding coefficient on the wheel geoms and zeroes the floor, the same convention `Randomization` uses. When `wheel_crr` is fitted, the nominal axle damping (1e-5) stays in place, so the fitted crr is the Coulomb part on top of it. Enable `wheel_damping` only with pull tests at several speeds.
3. **Locomotion is chaotic** (stick-slip at the 16 wheel contacts). In noise-free sim, a 0.1 % change in μ or a 0.1 ms change in delay moves the end position after 10 s by 2–13 cm. Absolute open-loop trajectories are therefore not usable as a loss. `identify` uses:
   - restarts from the measured pose every gait cycle, comparing body centre and heading (segment loss);
   - per-cycle windows;
   - smoothed velocities;
   - whole-run cycle statistics.
4. **Fit few shared parameters:** `wheel_mu` and `wheel_crr` by default. Take delay, gain, offset and servo response from the bench tests (`actuator_model.yaml`), and the masses from the scale (`physical apply`).
5. **Excluded by default as unidentifiable from the planned data:**
   - per-wheel friction;
   - armature;
   - servo frictionloss;
   - force limit;
   - wheel axle damping (needs a speed sweep).

   `identify sensitivity` and `recovery` re-check this on the real data before any fit.
6. **Stale files:** the `snake_v8_bare` and `snake_v8_full` XMLs reference meshes that are not in the repo. Only `snake_8` (and `snake_10`) load.
