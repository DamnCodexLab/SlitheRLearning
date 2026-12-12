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

Training writes `best_model.zip` and `final.zip` to `models/sac/`.
Another run in the same directory can replace them.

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

- [Observation](envs/observation.py) flattens `snake_positions`, `obstacle_lines`
  and `goal` in that order. All coordinates are world XY in metres. Ten joints,
  one line and one goal give 26 floats. Keep the line count fixed per model.
- [SnakeEnv](envs/snake_env.py) defines the action ranges and reward.
- [Arena](envs/arena.py) checks the whole body for tape contact and the head for goal arrival.
- [Randomization](sim/randomization.py) sets friction, motor delay and angle error ranges.
