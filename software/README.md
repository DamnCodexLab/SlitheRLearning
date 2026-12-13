# SlitheRLearning

A MuJoCo snake learns to reach a goal without touching tape lines. A
Stable-Baselines3 SAC policy sets the frequency, amplitude, phase lag and
steering offset of a yaw [CPG](https://arxiv.org/abs/2312.03223v1).

## Quick start

From the repository root, create the Conda environment once.

```sh
cd software
conda env create -f environment.yaml
conda activate slitherbot-sw
```

Run these commands from `software/` with the environment active.

```sh
python demo.py       # Watch the gait. On macOS use mjpython demo.py
python train.py      # Train with randomized friction and motor response
python eval.py       # Evaluate the best checkpoint over 20 episodes
python -m unittest -v test_snake
```

The default uses one CPU environment. On a GPU node with CUDA-enabled
PyTorch, run `python train.py --n-envs 32 --device cuda`. MuJoCo still
runs in CPU workers. Omit `--device cuda` for CPU-only parallel training.
Evaluation starts on the first batch crossing each 5,000-transition mark.
Training pauses while up to 30 separate workers evaluate 30 episodes.
SAC uses batches of 512 and one gradient update per collected transition
after warm-up (`gradient_steps=-1`).

Training writes `best_model.zip` and `final.zip` to `models/sac/`.
It also saves the best checkpoint for each evaluated stage as
`best_model_stage_1.zip`, `best_model_stage_2.zip`, and so on.
Every 5,000 steps, it also records the current policy in
`models/sac/videos/epoch_001.mp4`, `epoch_002.mp4`, and so on.
Each video uses seed 123 and deterministic actions in a separate episode
that does not count toward the 30 evaluation episodes.
Another run in the same directory can replace these files.

## Curriculum

Stage 0 reports five nominal straight trials before SAC starts. It uses
1 Hz, 18.75° amplitude, 75° phase lag and zero bias. It does not train the policy.

All six stages use the same four tape segments, with S1 extending to
the right boundary at (175, 120) cm. Each episode starts straight, facing
up in stages 1–2, right in stages 3–4, down in stage 5 and left in stage 6.
Stage 1 uses nominal physics. Stages 2–6 randomize friction and motor response.
Review episodes use the physics of the sampled stage.
Tail and goal positions are randomized within the boxes below. At reset,
the body must clear the boundary and tape by an extra 4 cm for lateral motion.
Coordinates are X × Y in cm. Each observation includes all 234 values.

| Stage | Task | Tail | Goal center |
| --- | --- | --- | --- |
| 1 | Up the right corridor | 155–175 × 5–25 | 155–175 × 100–120 |
| 2 | Same straight with randomized physics | 155–175 × 5–25 | 155–175 × 100–120 |
| 3 | Bottom-right turn | 90–110 × 5–25 | 155–175 × 100–120 |
| 4 | Across the bottom | 0–25 × 0–25 | 155–175 × 100–120 |
| 5 | Two turns | 5–15 × 110–140 | 155–175 × 100–120 |
| 6 | Full course | 155–175 × 125–150 | 155–175 × 100–120 |

Stage 6 starts above S1 and ends below it. The only route goes left across
the top, down the left corridor, right along the bottom and up the right side.

All stages share one SAC model
and replay buffer. From stage 2, 10% of training resets sample an earlier
stage uniformly. Evaluation and video always use the current stage.

Two consecutive evaluations with at least 24 successes out of 30 advance
the task on the next reset. The default 500,000 steps (100 epochs) cover all six stages.
The best mean reward resets on promotion. The first evaluation of the new
stage updates `best_model.zip`. Each earlier stage keeps its own checkpoint.
`eval.py` reads the stage from
the saved model. Use `evaluate(stage=6)` to test the full map explicitly.

## Control the snake

```python
from gait import CPG, Sinusoidal
from sim import Simulation

sim = Simulation("snake_10")
gait = CPG(sim)  # Use Sinusoidal(sim) for the baseline
gait.set_params(freq=0.5, amp=30, phase=45, bias=0)
gait.run(2)
gait.set_params(bias=10)
gait.run(1)
print(sim.get_positions())
sim.close()
```

Models load from [hardware/description](../hardware/description). Joint 1
is closest to the head. Frequency is in Hz, angles in degrees and time in seconds.

## Change the task

- [Observation](envs/observation.py) returns a flat float32 vector of length
  `27 * n_joints + 4 * n_lines + 2`. Keep the line count fixed per model.
  For the default eight joints and four lines this gives 234 values.

  | Slice | Values |
  | --- | --- |
  | 0:176 | Eleven XY frames from t−10 through t, each with eight joints head first (world metres) |
  | 176:216 | Eight rows of joint angle (deg), angular velocity (deg/s), CPG phase (rad), amplitude (deg), amplitude rate (deg/s) |
  | 216:218 | Goal XY (world metres) |
  | 218: | Tape endpoints x1, y1, x2, y2 per line (world metres) |

  History advances once per RL step (default 0.5 s). Reset fills missing
  frames with the initial pose. Retrain policies after changing input size.
- [Arena.reward](envs/arena.py) uses the BFS route distance in all stages. For
  `g = max(0, route_distance - goal_radius)` in metres, the step
  reward is `0.30 * elapsed_seconds * (exp(-g / 2.0) - 1)`. Inside the
  circle the gap is zero. Success adds 100, collision or leaving the arena
  costs 50, and timeout costs 30. Physical arrival uses the straight-line distance to the goal center.
- [SnakeEnv](envs/snake_env.py) defines the action ranges and episode limits.
  Outside the curriculum, plain `SnakeEnv` by default samples tail XY in [0, 25] × [0, 25] cm, yaw, joint angles
  within their limits and goal XY in [155, 175] × [100, 120] cm.
  The full 5 cm radius goal must clear tape and fit inside the arena. Pass `options={"goal": (x, y)}` to fix the goal in metres.
- [Arena](envs/arena.py) spans 175 cm right and 150 cm up from the bottom
  left origin. Supply `obstacle_lines` in metres. The default uses S1–S4 in order. Pass `obstacle_lines=()` for an empty arena.
  With tape, a four-neighbour grid (spacing up to 2 cm) checks head-to-goal
  connectivity with a 3.4 cm body radius and 2 cm extra tape clearance.
  This conservative check may reject narrow passages. It does not verify
  turning limits or whether the policy can finish within 60 seconds.
- [Randomization](sim/randomization.py) sets friction, motor delay and angle error ranges.
