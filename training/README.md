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

Start a fresh run for [V3](#change-the-task). Its 80 inputs require new weights
and a new replay buffer. Earlier 76-input models cannot resume or fine-tune here.

### Seven optional obstacle distances

V3 keeps its 80 inputs by default. From `training/`, use a trusted V3
checkpoint to add seven distances and continue at the saved stage.

```sh
python train.py --rays-from models/sac_v3/best_model.zip --n-envs 16 --steps 100000
```

The new columns start at zero in the actor, both critics and their targets.
The transfer keeps the entropy coefficient and training counters. It starts
fresh optimizers and collects 10,000 transitions with the inherited actor
before updating because the old replay lacks distances. Use `--resume` on
the resulting `latest.zip` or `final.zip` for subsequent runs. To train
87 inputs from scratch, use `python train.py --rays`.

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
`models/sac_<date>_<time>/`, or to the one given with `--path`. Without an
explicit `--path`, `--resume` writes to the folder of the checkpoint.
Models trained before 2026-12-15 belong
to the old 175 cm map and see wrong positions.
It also saves the best checkpoint for each evaluated stage as
`best_model_stage_1.zip`, `best_model_stage_2.zip`, and so on.
Every 5,000 steps, it also records the current policy in
`videos/epoch_001.mp4`, `epoch_002.mp4`, and so on.
Each video uses seed 48763 and deterministic actions in a separate episode
that does not count toward the 30 evaluation episodes.

#### Earlier 76-input checkpoints

These shared models in `training/models/classmate/` predate V3. The commands
below apply only to a checkout with their original observations and actions.

| File | Saved stage | Steps | Source |
| --- | --- | ---: | --- |
| `best_model.zip` | 5 | 900,032 | The policy inside the Dec 29 floor test bundle |
| `best_model_stage_6.zip` | 6 | 2,255,008 | The earlier full-course policy |

Use the inner model file for the floor test. The outer `floor.zip` also contains
the robot launcher. Both models use 16 workers and store 16 gradient updates
per rollout. From `training/`, choose the source and create a separate output
folder so the original weights and evaluation history stay intact.

```sh
source_model=models/classmate/best_model.zip
run=$(mktemp -d models/recovery.XXXXXXXX) &&
python train.py --n-envs 16 --resume "$source_model" --path "$run"
```

For a Slurm GPU job, use the same two variables and replace the Python command
with `sbatch --cpus-per-task=16 job/train.sh --resume "$source_model" --path "$run"`.
The job runs the standard MuJoCo environment on CPU workers and SAC on CUDA.

Both best models start with empty replay. Their step counts already exceed the
warm-up threshold, so SAC updates begin after the first rollout. A fresh output
folder resets the best score. Reserve `latest.zip` and `final.zip` for continuing
the same experiment because they include transitions with the old rewards and
dynamics. Treat the shared weights as a starting point and measure success again.
The input and output counts alone cannot establish the decision interval or steering range.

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
`on_physics` callback the environment gives it. An episode ends when the centre
of the snake (the mean of its eight servo axes), as a point, touches tape or leaves
the arena. The rest of the body may lie on tape or over the border, and every second
it does costs reward: a disk of 3.4 cm at each servo axis covers its module. That is
our own rule. Ending the episode instead was tried on 2026-12-29 for the third to the
sixth servo axis (`d7847bd`) and for every part of the body (`022bc3c`).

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
set distance before the goal. Every other episode runs the course of the real floor as it
lies there: from the evening of 2026-12-28 that is `maze`, eight pieces of tape on a grid of
30 cm in an arena that became 120 cm high instead of 150, as the camera measured them in
one picture. The snake is to reach the goal, a disc that may lie anywhere, from wherever it
lies. So the maze has no routes but a network of ways, 16 nodes in the middle of its
corridors and the 20 straight ways between them, and an episode walks it: from a point on
one way along others, never back the way it came, to a goal that lies
from 10 cm before its head to 5.0 m on, the longest way the robot finds on these ways. That
includes U-turns round the end of a tape, between corridors 30 cm apart: for a quarter of
the places of snake and disc there is no way without one; see
[Turns in the maze](#turns-in-the-maze). `slant`, six pieces of slanted tape after a sketch by
Aaron that were trained on for an afternoon, and the course that lay on the floor before,
without its corridor along the top, stay as maps in simulation. The rest draw one of the
five maps from [envs/config.py](envs/config.py), flip it, run a route forward or backward and end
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
| 6 | Full course | from the start of the route | 50 s a metre |

From stage 2 the time limits are twice the median time successful episodes took on the
real course plus 15 s. On the open floor the limit follows the distance, so that wandering
to the goal fails; on the slowest floor the model draws, the fastest gait needs 25 s a metre.
Maps other than the real course exist in simulation only.

All stages share one SAC model
and replay buffer. From stage 2, 10% of training resets sample an earlier
stage uniformly. Evaluation and video always use the current stage.

For stages 2–6, 25% of training starts practise recovery. Half shift the straight
body 5–8 cm to either side of the route, and half turn it 20–30° either way about
its centre. We choose the exercise before checking clearance and retry the same
exercise if the pose fails. These are initial training choices. Evaluation and
video keep the usual head offset of up to 3 cm and yaw error of up to 10°.

Promotion: when an evaluation scores at least 95% of the best mean reward of the stage's
last ten epochs and at least 24 goals out of 30, the policy runs 30 fresh episodes and advances only if it
reaches the goal in all of them. Two evaluations of 80 % in a row used to be enough, and
promoted policies that then reached 61 %. Stage 5 is the exception: 15 goals out of 30 in one
evaluation promote it, without the fresh episodes, as the full course practises its routes too.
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

- The [V3 observation](envs/policy_io.py) is a flat float32 vector of 80 values. It holds
  only what the real robot has, the video recognition's eight servo axis points, the
  controller's own CPG and the map, and tells all of it from the snake's own place and
  heading. Nothing is in arena coordinates, so one policy serves every map.

  | Slice | Values |
  | --- | --- |
  | 0:60 | Ten looks back, 0.3 s apart, newest first, six values each: the heading then against the heading in the newest picture (cos, sin); metres from the snake's centre to the nearest tape or border / 0.3; the unit vector towards it as the snake saw it then; the age of the picture / 3 s |
  | 60:72 | The last three actions, one a second, the newest still running; zero after reset |
  | 72:76 | The waypoint ahead and the one after it, in metres ahead and to the left; twice the goal at the end |
  | 76:78 | Sine, then cosine of the first joint's CPG phase paired with the newest recognized picture |
  | 78:80 | Displacement of the mean of the eight recognized axes over about one second, in metres forward and left along the newest heading |
  | 80:87 (optional) | Distance from the tracked centre to the first tape edge or arena border, from right to left at −90°, −60°, −30°, 0°, 30°, 60°, 90° relative to heading, capped at 60 cm and divided by 60 cm |

  For displacement, look back one second from the newest picture's read time.
  Use the last valid picture at or before that point, or the first picture if
  there is less history. One picture gives zero displacement. A missed picture
  leaves the phase and displacement unchanged until the next recognition.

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
  straight legs between the waypoints after it. Each step earns
  `10 * (route_distance_before - route_distance_after) - 0.50 * elapsed_seconds`.
  Only consecutive bias targets more than 20° apart incur a penalty of
  `0.10 * (change_in_degrees / 15)²`. The first action is free of steering cost.
  Going from −10° to +10° costs nothing. Going from +15° to −15° costs 0.40, equal to 4 cm of progress.
  Without the time cost the policy wriggled in place. Every second in which a part of the
  body lies on tape or over the border costs 2 (assumed, four times the cost of time). Success
  adds 100, collision or leaving the arena costs 50, a timeout adds nothing. Physical arrival
  still uses the straight-line distance from the head to the goal center.
- [envs/config.py](envs/config.py) sets the action ranges and episode limits.
  The full 5 cm radius goal must clear tape and fit inside the arena.
- [Arena](envs/arena.py) spans 213 cm right and 120 cm up from the bottom
  left origin. A four-neighbour grid (spacing up to 2 cm) checks head-to-goal
  connectivity with a 3.4 cm body radius and 2 cm extra tape clearance.
  This conservative check may reject narrow passages. It does not verify
  turning limits or whether the policy can finish within the time limit.
- [sim/config.py](sim/config.py) sets friction, motor delay, angle error and
  wheel axle friction ranges. In stages 2–6 the hand-held cable pulls the tail
  with 0.35–0.45 N along the cable, but only while the tail moves away from it: the cable resists, it never drags the snake backward. The cable lies up to 30° to either side of straight back along the tail module, and that angle drifts from one drawn value to the next in 15 s. Before 2026-12-28 it pulled straight back; on the floor the same straight gait then ended 9–16 cm to the side on which the cable lay ([scripts/sysid](../scripts/sysid/README.md)).
  The cable force range comes from fitting two recordings. With
  `STEERING_RESPONSE` enabled, each randomized episode draws a uniform multiplier
  of 1.0–1.6 for the filtered steering offset at the simulated servos. The nominal
  CPG used for heading estimation stays unchanged. The 2026-12-28 stage 6 run
  used the drifting cable with this multiplier disabled.
  Servo joint damping models back-EMF, so a servo
  turns at most about 600°/s (`SERVO_VELOCITY` in
  [make_description.py](../hardware/description/make_description.py)). Stages 2–6
  scale each servo's torque, and with it its top speed, by 0.8–1.0. Each servo receives its own CPG target
  with per-servo gain, offset, noise and delay. Mechanical interactions occur
  in MuJoCo. See [the replay comparison](../scripts/sysid/README.md)
  for calibration limits. The nominal XML and the Arduino commands are unchanged.

## Why it is this way

What was tried and dropped from 2026-12-26 to 12-28, so that nobody tries it again without
a new reason. "Model" means the simulation; nothing here was measured on the real robot
unless it says so.

### Reward

Until 2026-12-26 the reward had three terms on the route distance `d` of the head: progress,
a cost that grew with `d` and a cost per second. They say one thing three ways.

| Tried | What happened |
| --- | --- |
| `-0.13 * d * seconds` | Dropped before training. Its size depends on where the snake is, and 10 cm of progress changed it by 0.013 a second, next to 100 for the goal |
| `10 * (d_before - d_after)` alone | The same size anywhere on the route. But standing still scored 0 and a collision -50: the policy wriggled in place, and 6 of 8 episodes of stage 3 as it was then ran out of time |
| The same, less 0.5 a second | Used now. Standing still is now worse than trying |
| A penalty at the time limit instead | Not built. The policy does not see the clock, so it can only learn the mean of that penalty, which is the same cost per second with more noise |

`d` is taken at the centre of the snake, as the head swings with the gait. The grid steps
diagonally as well: with four neighbours a diagonal metre counted as 1.41 m.

### Observation from the snake's own view

Until 2026-12-27 the observation had 224 values: the joint points of eleven moments in
arena coordinates (176), the head's direction (2), the CPG's state (24), the last action
(4), the goal (2) and the four tape lines (16). A policy could learn "turn left at
x = 13 cm", and the tape lines were the same numbers at every step. It served one map.

| Tried | What happened |
| --- | --- |
| Distances to the tape in eight fixed directions around the body | Proposed, not built |
| The nearest tape or border: how far, and in which direction from the snake | Used now. That direction against the body is the angle between the snake and its corridor. In the middle of a corridor the nearest wall jumps from left to right, and crawling along a wall does not show the speed |
| The CPG's state of now (24 values) | V3 keeps the first joint's phase and the last three actions |

### Heading

One picture cannot say which way the snake is going: the body holds less than one wave, 0.29
of it at 15° phase lag, 0.58 at 30° and 0.88 at 45°. How much each direction swings within
a gait cycle while a gait is held (standard deviation, degrees):

| Data | Phase lag | Tail to head | Line plus sine through the points | Shape from the CPG, phase part removed |
| --- | --- | --- | --- | --- |
| Real recordings | 30° | 17–21 | 10–12 | 0.6–1.2 |
| Real recordings | 39° | 5–8 | 5–7 | 0.4–0.6 |
| Model | 15° | 13 | 81 | 0.3–0.5 |
| Model | 30° | 11 | 19 | 0.3–0.4 |
| Model | 39–45° | 7–9 | 7–11 | 0.2–0.3 |

The sine column comes from the nominal model with 3 mm noise, the other model columns from
the randomized one with 5 mm. There are real recordings at 30° and 39° phase lag only.

- **Tail to head** swings with the body. Averaging it over a gait cycle was proposed and
  not built: it answers half a cycle late in a turn.
- **A line plus a sine**, its wavelength from the phase lag: it lies 2–3 mm from the
  points of 12 real recordings and explains 97–99% of the sideways shape, and still the
  direction is useless below 25°. A wave that short looks like a line, so 1 mm of error in
  the points turns the line by 4.3° at 15°, against 0.26° for tail to head.
- **The shape from the commanded joint angles and the 4.9 cm between axes**, laid on the
  points, then turned into the wave's middle line by a formula that assumes no side slip:
  68° of swing at 15°. The formula was wrong. The snake slips sideways.
- **Used now:** the same shape laid on the points, and its direction taken as it is. It
  still swings with the cycle, by an amount that friction sets: 18–20° on the real robot
  at 30°, 7° in the nominal model. A pattern recorded from the model therefore left
  10–14° on the real robot. So the part that follows the CPG phase is fitted over the last
  seconds and taken away, whatever its size.

The phase lag range went from 15–45° to 25–35° with it. At 15° the body is a C that flips
from side to side, not a wave, and no real recording exists below 30°. In the randomized
model at 1 Hz and 50° the snake crawls 6.4, 10.7, 11.0, 10.5 and 8.1 cm/s at 15, 25, 30,
35 and 45°, so the new range is the fast part.

### Ten looks back

The first observation of this kind had 166 values: thirty looks at an even 0.1 s. It was
trained on 2026-12-27 and reached stage 5 in 70 minutes. The real pictures do not come
evenly, and the two routes to the robot, through the computer and through the FPGA, run at
different rates.

| Tried | What happened |
| --- | --- |
| Thirty looks at 0.1 s | Needs ten recognized pictures a second, steadily. The computer gave 8.5 on 2026-12-27 and 13 on 12-17 |
| The last N pictures, counted | Dropped: the same count covers a different time on each route |
| Keep a picture when 0.3 s have passed since the last kept one | Dropped: the newest look could be 0.3 s old, and how near the tape is now matters most |
| Twenty or thirty looks | Dropped: the heading is smoothed over 2 s already, and the centre moves 1–2 cm in 0.1 s |
| Ten moments 0.3 s apart, each the newest picture there by then, with its age | Used now. It holds from 3.3 pictures a second up |

How far the heading is off in the model under the camera's conditions (rms, degrees,
10 episodes of 60 s):

| Pictures a second, delay | Gait held | A random action every 2 s |
| --- | --- | --- |
| 10, none | 1.8 | 2.7 |
| 5–30, none | 1.7–1.9 | 2.6–3.0 |
| 0.35 s late | 1.7 | 3.3 |
| 0.35 s late, compensated | 1.7 | 2.8 |
| 5, 0.6 s late | 1.7 | 2.7 |
| Every picture late by its own 0.15–0.84 s | 3.5 | 3.8 |

Compensating the delay gains 0.5°, so a late picture is fitted with the CPG's commands of
now. The last row is why the robot must read the newest picture and ask the board for its
state at that moment; see [inference](../inference/README.md#where-it-stands).

The camera's delay: one value an episode at first. Drawing one for every picture, with
no picture older than the one before, gave a median of 0.26 s where the LED run measured
0.44 s, and jumps the run did not show. It drifts now; see [sim/config.py](sim/config.py).

### Turns in the maze

On 2026-12-28 the policy decided every 2 s and steered by up to 15°. After three hours on
the walks of the real maze it reached the goal in 65 % of its evaluations and no longer
improved. Its best model, run on fresh episodes on 2026-12-29 (simulation only):

- **It is the turns, and they add up.** No episode ran out of time. On the four maps with
  one route each 89 % reached the goal, on the real maze 46 %: 88 % of the walks under 1 m
  and 21 % of those of 4 to 5 m. Of the turns the snake came to, a quarter turn ended 11 %
  of the episodes, the first turn of a U-turn 9 % and the second 26 % (800 episodes).
- **It was no better before.** The four fixed routes it had learned had one to three turns,
  each 60 cm or more after the last, and stage 6 stood at 82–90 % in every run. The five
  turns of those routes still cost 9 % each; a turn within 45 cm of the one before, 18 %.
- **The cable.** When it lay more than 10° to the side that widens the turn, 27 % of the
  turns ended the episode, otherwise 12 %; at the second turn of a U-turn 51 % against
  15–23 % (400 walks). That is a quarter of all the ends at turns. With full steering the
  model turns on a radius of 21 cm (median of 40 draws, both sides) but 29–61 cm in one of
  seven, and a U-turn leaves 12–15 cm inside and 23–30 cm outside.
- **One decision between fine and lost.** In an action of 2 s the centre moved 12 cm
  (median), and at a decision it had 11 cm of room to the tape or the border. Two decisions
  before an end on tape or outside it had 11 cm as in any other episode, at the last one
  4 cm, and the end came 0.9 s later.
- **Not the waypoint radius.** On the same 400 starts, 5 cm instead of 10 cm gave 39 %
  against 41 %, and 15 cm gave 36 % with more ends on tape.

So the policy decided every second and steered by up to 25° from that night on. Trained
that way, its model of 02:29 reached the goal in 80 % of 400 walks of the real maze in
simulation, and stage 5 was never passed in 490 epochs.

**On the floor, 2026-12-29 noon, that model thrashed.** Five recorded runs on the computer
route, none reached the disc: 42 % of the decisions asked for more than 22° of steering,
17 % went from hard one way to hard the other, the body bent into a hook, and the bearing
to the waypoint that the policy was told jumped by 38° from one decision to the next
(median) where it is 13° in the model. On the FPGA route it reached the disc but lay on the
tape on the way (seen, not recorded). With the steering offset 1.6 times stronger at the
servos, as fitted on 2026-12-28, the same model lost 11 points in simulation (69 %) and the
bearing jumped by 17°: a part of it, not all. Why the heading is that unsteady on the floor
is not known; `inference/run.py` now writes the joints and the board's gait with every
picture to find out.

So the steering is back at 15° and the stronger steering response is drawn in training
(1–1.6, once per episode). Whether that helps on the floor is not known. What the cable
does on the real floor during a walk is not measured.

### Known and not in the model

- **The snake was lost near the edge of the camera's top view.** On 2026-12-28, in 61
  recordings (40,719 pictures), it was not found in 1.80 %: 0.17 % with no hand near it,
  7.5 % with one. With the edge of the picture 6 cm beyond the snake it was found in 84 %,
  at 4 cm in 53 %. The model misses 5 % anywhere. The top view now shows 20 cm around the
  border: see [inference](../inference/README.md#recognition). (14 % and 41 % near the
  border stood here before; they came from how the pictures were picked.)
- **Some pictures take longer to recognize.** In the LED run of 2026-12-27 a picture took
  113 ms (median) and one in eleven 313 ms. The slow one is the picture in which the
  border's corners are fitted again, once a second. The corners are now held while the
  snake runs; the delay was not measured again.
- **The delay starts at 0.10 s.** Through the Pi into the FPGA a picture is decoded after
  0.05–0.08 s, before the snake is found in it. Finding it is to be built on the FPGA.
  Measure again then and lower the range if needed.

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
