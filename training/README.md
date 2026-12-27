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

Stage 1 has no tape: the snake starts anywhere on the open floor, at least 35 cm from the
border and facing anywhere, and the goal lies 40-120 cm from its head, within 120° of
straight ahead. From stage 2 on the snake lies straight on the route of a map, its head a
set distance before the goal. Every other episode runs the course of the real floor (four
tape segments measured on 2026-12-15) as it lies there. The rest draw one of three maps
from [envs/config.py](envs/config.py), flip it, run its route forward or backward and end
it up to 30 cm short, so that turns go both ways and the goal moves. A route is waypoints
set by hand: the middle of each corridor at its corner, then the goal. When the head comes
within 10 cm of the one ahead, the next takes its place. At reset the body must clear the
border and tape by an extra 4 cm. All stages randomize friction and motor response.

| Stage | Task | Route from head to goal | Time limit |
| --- | --- | --- | --- |
| 1 | Open floor | 40–120 cm, no tape | 15 s + 30 s per metre: 27–51 s |
| 2 | Straight | 50–85 cm | 50 s |
| 3 | One turn | 105–132 cm | 98 s |
| 4 | Long way to one turn | 160–255 cm | 118 s |
| 5 | Two turns | 290–363 cm | 118 s |
| 6 | Full course | from the start of the route | 174 s |

From stage 2 the time limits are twice the median time successful episodes took on the
real course plus 15 s. On the open floor the limit follows the distance, so that wandering
to the goal fails; on the slowest floor the model draws, the fastest gait needs 25 s a metre.
Maps other than the real course exist in simulation only.

All stages share one SAC model
and replay buffer. From stage 2, 10% of training resets sample an earlier
stage uniformly. Evaluation and video always use the current stage.

Promotion: when an evaluation scores at least 95% of the best mean reward of the stage's
last ten epochs and at least 24 goals out of 30, the policy runs 30 fresh episodes and advances only if it
reaches the goal in all of them. Two evaluations of 80 % in a row used to be enough, and
promoted policies that then reached 61 %.
The default is 4,000,000 steps (800 epochs). It may end before stage 6; continue with `--resume`.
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

- [Observation](envs/policy_io.py) is a flat float32 vector of 76 values. It holds
  only what the real robot has, the video recognition's eight servo axis points, the
  controller's own CPG and the map, and tells all of it from the snake's own place and
  heading. Nothing is in arena coordinates, so one policy serves every map.

  | Slice | Values |
  | --- | --- |
  | 0:60 | Ten looks back, 0.3 s apart, newest first, six values each: the heading then against the heading in the newest picture (cos, sin); metres from the snake's centre to the nearest tape or border / 0.3; the unit vector towards it as the snake saw it then; the age of the picture / 3 s |
  | 60:72 | The last three actions, the newest still running; zero after reset |
  | 72:76 | The waypoint ahead and the one after it, in metres ahead and to the left; twice the goal at the end |

  The camera's pictures come unevenly, so a look back is the newest picture that was there
  by then, and its age says how old it really is. The same ten looks come out of 5 or of 30
  pictures a second. Until the episode is 2.7 s old, the furthest looks are the first picture.

  The heading: the commanded joint angles give the body's shape, which is turned until it
  lies on the eight points. That direction swings with every gait cycle, so the last 2 s
  of it are split into a steady part and a part that follows the CPG phase; the steady
  part is the heading. Every recognized picture goes into this fit. In the model it is
  2° (rms) off while a gait is held, where the body's own direction is 7° off, from 5 to 30
  pictures a second and for pictures up to 0.6 s late. Retrain policies after changing the
  observation.

  [Tracking](sim/tracking.py) stands in for the video recognition. An episode draws 5 to 30
  recognized pictures a second, each up to 30% of that spacing early or late. A picture is
  0.10-0.70 s old, and that delay drifts to a new value every 5 s (`CAMERA_DELAY`, from LED runs), with 5 mm noise on the points; in 5% of the
  pictures the snake is not found. Rate, jitter, noise and misses are assumed. Rewards and
  failures use the true body.
- [Reward](envs/reward.py) is one field over the arena: the shortest route around the tape, on a 2 cm grid with diagonal steps, from
  the centre of the snake (the mean of its eight servo axes) to the waypoint ahead, plus the
  straight legs between the waypoints after it. The step
  reward is `10 * (route_distance_before - route_distance_after) - 0.50 * elapsed_seconds`:
  getting closer pays the same amount anywhere on the route, and every second costs.
  Without the time cost the policy wriggled in place. Success
  adds 100, collision or leaving the arena costs 50, a timeout adds nothing. Physical arrival
  still uses the straight-line distance from the head to the goal center.
- [envs/config.py](envs/config.py) sets the action ranges and episode limits.
  The full 5 cm radius goal must clear tape and fit inside the arena.
- [Arena](envs/arena.py) spans 213 cm right and 150 cm up from the bottom
  left origin. A four-neighbour grid (spacing up to 2 cm) checks head-to-goal
  connectivity with a 3.4 cm body radius and 2 cm extra tape clearance.
  This conservative check may reject narrow passages. It does not verify
  turning limits or whether the policy can finish within the time limit.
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
