# SlitheRLearning

A MuJoCo snake learns to reach a goal without touching tape lines. A
Stable-Baselines3 SAC policy sets the frequency, amplitude, phase lag and
steering offset of a yaw [CPG](https://arxiv.org/abs/2312.03223v1).

## Quick start

From the repository root, create the Conda environment once.

```sh
cd training
conda env create -f environment.yaml
conda activate slitherbot-sw
```

Run these commands from `training/` with the environment active.

```sh
python demo.py       # Watch the gait. On macOS use mjpython demo.py
python train.py      # Train with randomized friction and motor response
python eval.py       # Evaluate the newest best_model.zip, or the .zip you name, over 20 episodes
python -m unittest -v test_snake
(cd .. && python -m unittest inference.test_policy)  # Does the robot code still match?
```

The default uses one CPU environment. On a GPU node with CUDA-enabled
PyTorch, run `python train.py --n-envs 32 --device cuda`. MuJoCo still
runs in CPU workers. Omit `--device cuda` for CPU-only parallel training.
Evaluation starts on the first batch crossing each 5,000-transition mark.
Training pauses while up to 30 separate workers evaluate 30 episodes.
SAC uses batches of 2048 and one gradient update per four collected transitions
after a warm-up of 10,000 transitions (`train_freq=4`, `gradient_steps=n_envs`),
with a learning rate of 6e-4, twice the SB3 default.

During warm-up each worker chooses every two seconds between uniform random
actions and holding one perturbed [forward gait](envs/config.py), with equal
probability. These three gaits moved the real snake forward within the configured
action ranges. The simulator supplies the actual transitions and rewards,
including any collisions. After warm-up SAC controls all four parameters without
guidance.

Start a fresh run after the December 26 physics change. Earlier checkpoints
still load, but their buffers and curriculum scores describe different dynamics.

### GPU training (experimental)

**Does not run at present.** The GPU copy of the environment,
[envs/tensor_snake.py](envs/tensor_snake.py), still has the rules from before the
waypoints: every module ends an episode, one goal is drawn from a box, the cable always
pulls and time costs nothing. It stops at start-up because `GOAL_BOX` no longer exists.
Train without `--warp` until it follows [envs/snake_env.py](envs/snake_env.py) again.

With CUDA-enabled PyTorch, install the optional backend in the training environment:

```sh
python -m pip install "mujoco==4.1.0" "mujoco-warp==4.1.0" "warp-lang==1.20.1"
python -m unittest test_snake.WarpTests
python train.py --device cuda --warp --n-envs 32
```

On Slurm, submit from the repository root with
`sbatch training/job/train.sh`. For now this starts one CPU environment per
requested CPU, without `--warp`. With `--warp` the first run compiles Warp kernels,
and the world count is set with e.g. `--n-envs 128`; the requested CPUs then run
30-episode CPU evaluation in parallel alongside host tasks and video encoding.
Keep the same count when resuming a replay buffer.

With `--warp`, training physics, episode resets, randomization, CPG,
observations, route rewards, replay sampling and SAC run on CUDA. Evaluation
and video trajectories run on CPU workers using standard MuJoCo (up to the
available CPU cores), since single-episode latency is much lower on CPU.
Other CPU work includes startup tables, warm-up action sampling, logging,
checkpoint I/O and video encoding.
The default million-transition replay uses about 1.8 GB of device memory.
Checkpoints include a CPU-readable buffer. The action and observation formats
are unchanged. The GPU random stream and solver produce different rollouts.
Compare evaluation success and transitions per second before scaling up.
The unit test can also run Warp on CPU, which does not exercise CUDA graphs.

### Checkpoints

Use `--fine-tune models/<run>/best_model_stage_6.zip` to start a new run at
stage 1 with a compatible model's actor, critics, target critics and entropy
coefficient. The optimizers, replay buffer and curriculum start fresh.
Use a trusted checkpoint with the same observation and action meanings.

Every run writes `best_model.zip` and `final.zip` to its own folder
`models/sac_<date>_<time>/`, or to the one given with `--path`. `--resume` keeps
writing to the folder of the checkpoint. Models trained before 2026-12-15 belong
to the old 175 cm map and see wrong positions.
It also saves the best checkpoint for each evaluated stage as
`best_model_stage_1.zip`, `best_model_stage_2.zip`, and so on.
Every 5,000 steps, it also records the current policy in
`videos/epoch_001.mp4`, `epoch_002.mp4`, and so on.
Each video uses seed 48763 and deterministic actions in a separate episode
that does not count toward the 30 evaluation episodes.

## Layout

Calls only go down this table. Training reads the robot from
`hardware/description/snake_8.xml` and imports nothing from the other
top-level folders.

| Path | Job | Called by |
| --- | --- | --- |
| `train.py`, `eval.py`, `demo.py` | Commands. `train.py` holds the SAC settings | You |
| `rl/` | Evaluation, promotion, checkpoints and videos | `train.py` |
| `envs/` | The RL environment: map, stages, actions, observation and reward | SAC, `rl/` |
| `gait/` | CPG: turns gait settings into joint angles and steps the simulation | `envs/` |
| `sim/` | MuJoCo and everything that imitates the real robot and camera. Only this folder imports `mujoco` | `gait/`, `envs/` |

The simulation checks for a collision after every physics step through the
`on_physics` callback the environment gives it.

Change numbers in two files:

- [envs/config.py](envs/config.py): map, stages, action ranges and reward
- [sim/config.py](sim/config.py): randomization and recognition errors,
  including measurements that do not fit in the robot XML

[envs/policy_io.py](envs/policy_io.py) defines what the policy sees and what
its actions mean:

- **Observation:** add, remove or reorder the entries of `observation_parts`.
  The observation space follows.
- **Actions:** edit `ACTION_RANGES` in `envs/config.py`. Each name is a setting
  of the [CPG](gait/cpg.py), so a new one needs an attribute there.

Then change `inference/policy.py` to match until
`inference.test_policy` passes, and train a new policy.

## Curriculum

Stage 0 prints how fast the nominal robot crawls at 2 Hz, 45° amplitude and
45° phase lag, the gait that moves the real robot. It does not train the policy.

All five stages use the same four tape segments, with S1 extending to
the right boundary at (213, 121.5) cm. They are the tape measured on the real
floor on 2026-12-15. Each episode starts straight, facing
up in stage 1, right in stages 2–3, down in stage 4 and left in stage 5.
All stages randomize friction and motor response.
The tail position is randomized within the boxes below. The route is four waypoints set by
hand in [envs/config.py](envs/config.py): the middle of the corridor at the top-left (13 × 136),
bottom-left (13 × 15) and bottom-right (198 × 15) corners, then the goal (198 × 110). The policy
is shown one at a time as its goal; when the head comes within 10 cm, the next one takes its
place. A stage starts with the first waypoint still ahead of it. At reset,
the body must clear the boundary and tape by an extra 4 cm for lateral motion.
Coordinates are X × Y in cm. Each observation includes all 224 values.

| Stage | Task | Tail | First waypoint |
| --- | --- | --- | --- |
| 1 | Up the right corridor | 198 × 5–25 | 198 × 110 |
| 2 | Bottom-right turn | 128–148 × 5–25 | 198 × 15 |
| 3 | Across the bottom | 0–25 × 0–25 | 198 × 15 |
| 4 | Two turns | 5–15 × 110–140 | 13 × 15 |
| 5 | Full course | 193–213 × 125–150 | 13 × 136 |

Stage 6 starts above S1 and ends below it. The only route goes left across
the top, down the left corridor, right along the bottom and up the right side.

All stages share one SAC model
and replay buffer. From stage 2, 10% of training resets sample an earlier
stage uniformly. Evaluation and video always use the current stage.

Two consecutive evaluations with at least 24 successes out of 30 advance
the task on the next reset. The default is 4,000,000 steps (800 epochs). It may end before stage 6; continue with `--resume`.
The best mean reward resets on promotion. The first evaluation of the new
stage updates `best_model.zip`. Each earlier stage keeps its own checkpoint.
`eval.py` reads the stage from
the saved model. Use `evaluate(stage=6)` to test the full map explicitly.

## Control the snake

```python
from gait import CPG
from sim import Simulation

sim = Simulation()  # show=True opens a window
gait = CPG(sim, freq=0.5, amp=30, phase=45)
gait.run(2)
gait.set_params(bias=10)  # Steering eases in over about half a second
gait.run(1)
print(sim.get_positions())
sim.close()
```

Models load from [hardware/description](../hardware/description). Joint 1
is closest to the head. Frequency is in Hz, angles in degrees and time in seconds.

## Change the task

- [Observation](envs/policy_io.py) is a flat float32 vector of 224 values. It holds
  only what the real robot has: the video recognition's eight servo axis
  points and head direction, and the controller's own CPG state and last action.
  Every group is scaled to about [−1, 1]: positions by `scale_position`
  (arena centre at 0, half the longer side as 1), phase by π, amplitude by
  45° and amplitude rate by 50°/s.

  | Slice | Values |
  | --- | --- |
  | 0:176 | Eleven recognized frames from t−10 through t, each with eight servo axis XY points head first (scaled) |
  | 176:178 | Direction the head module faces at t, as a unit vector |
  | 178:202 | Eight rows of CPG phase wrapped to [−π, π) / π, amplitude / 45°, amplitude rate / (50°/s) |
  | 202:206 | Previous action, zero after reset |
  | 206:208 | Goal XY (scaled) |
  | 208: | Tape endpoints x1, y1, x2, y2 per line (scaled) |

  History advances once per RL step (2 s). Reset fills missing
  frames with the initial pose. Retrain policies after changing input size.

  [Tracking](sim/tracking.py) stands in for the video recognition. In
  stages 2–6 frames arrive 50–250 ms late, points carry 5 mm noise, the head
  direction 3° noise, and 5% of frames repeat the last report. These values
  are assumptions until the recognition is measured. Rewards and failures use
  the true body.
- [Reward](envs/reward.py) is one field over the arena: the shortest route around the tape, on a 2 cm grid with diagonal steps, from
  the centre of the snake (the mean of its eight servo axes) to the waypoint ahead, plus the
  straight legs between the waypoints after it. The step
  reward is `10 * (route_distance_before - route_distance_after) - 0.50 * elapsed_seconds`:
  getting closer pays the same amount anywhere on the route, and every second costs,
  30 over the 60 seconds. Without the time cost the policy wriggled in place. Success
  adds 100, collision or leaving the arena costs 50, a timeout adds nothing. Physical arrival
  still uses the straight-line distance from the head to the goal center.
- [envs/config.py](envs/config.py) sets the action ranges and episode limits.
  The full 5 cm radius goal must clear tape and fit inside the arena.
- [Arena](envs/arena.py) spans 213 cm right and 150 cm up from the bottom
  left origin. A four-neighbour grid (spacing up to 2 cm) checks head-to-goal
  connectivity with a 3.4 cm body radius and 2 cm extra tape clearance.
  This conservative check may reject narrow passages. It does not verify
  turning limits or whether the policy can finish within 60 seconds.
- [sim/config.py](sim/config.py) sets friction, motor delay, angle error and
  wheel axle friction ranges. In stages 2–6 the hand-held cable pulls the tail
  with 0.35–0.45 N straight back along the tail module, but only while the tail moves forward: the cable resists, it never drags the snake backward.
  This range was fitted to two recordings, not measured with a scale. Servo joint damping models back-EMF, so a servo
  turns at most about 600°/s (`SERVO_VELOCITY` in
  [make_description.py](../hardware/description/make_description.py)). Stages 2–6
  scale each servo's torque, and with it its top speed, by 0.8–1.0. Each servo receives its own CPG target
  with per-servo gain, offset, noise and delay. Mechanical interactions occur
  in MuJoCo. See [the replay comparison](../scripts/sysid/README.md)
  for calibration limits. The nominal XML and the Arduino commands are unchanged.

## Calibrate wheel friction

Measurements on the straight real snake (212 g with its on-board wires,
without the tether), pulled low near the wheels:

| Pull | Starts moving at | Model value |
| --- | --- | --- |
| Forward | 40 gw | Axle friction `WHEEL_FRICTION` = 0.392 N × 7.5 mm / 16 wheels = 1.84e-4 N m |
| Sideways | 210 gw (slides) | Wheel–floor friction 210 / 212 ≈ 1.0, the existing default |

The model's printed parts and wiring are scaled so it weighs 212 g
(`WEIGHED` in [make_description.py](../hardware/description/make_description.py)).
MuJoCo's default soft friction creeps under any load, so the model uses
elliptic friction cones with `impratio="10"` and a 4 ms wheel friction time
constant. With these, the simulated snake also holds until 40 gw forward and
slides at 1.0 × its weight sideways. Stages 2–6 draw each wheel's axle
friction from 1.4e-4 to 2.8e-4 N m and the wheel–floor friction from 0.5 to 1.3.

The tools in [scripts/sysid/](../scripts/sysid/README.md) measure the servos and
the recognition and compare real gaits with simulated ones. Copy their results
into `make_description.py` and [sim/config.py](sim/config.py), so training has
one source for every value.
