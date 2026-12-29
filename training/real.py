"""Fine-tune 76- or 83-input SAC between batches of real walks.

What: reconstruct transitions from inference/run.py's logs on the Mac.
Why: learn from floor motion, including failed walks, with the robot stopped.
Goal: a separate candidate .zip. Only the operator chooses what runs next.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.logger import configure

from envs.arena import Arena
from envs.config import ACTION_RANGES, ARENA_SIZE, MAPS, REAL_MAP, REAL_TAPE_COST
from envs.policy_io import RAY_ANGLES, SAMPLE_SECONDS, ray_distances
from envs.reward import step_reward
from rl.sac import with_rays

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'inference' / 'runs_real'
MODELS = HERE / 'models' / 'real76'
LOW, HIGH = np.array(list(ACTION_RANGES.values())).T
# Conservative starting choices for small real batches. The drift check only covers
# logged observations. A change of 0.1 in normalized steering means 1.5 degrees.
LEARNING_RATE, BATCH_SIZE, MAX_CHANGE = 5e-6, 32, 0.1


def walk(arena, route, pictures, decisions, stop, rays=False):
    """One GO/STOP pair. Keep only actions with a known end in this walk."""
    time = pictures[:, 1]  # recognition time, when the policy first knows this pose
    centre = pictures[:, 2:18].reshape(-1, 8, 2).mean(axis=1)
    # A gap longer than one observation interval can hide a reset or a head swap.
    # Truncate before it. Neither a gap nor a manual stop deserves a crash reward.
    gaps = np.flatnonzero(np.diff(time) > SAMPLE_SECONDS)
    end = int(gaps[0]) if gaps.size else len(time) - 1
    reason = 'gap' if gaps.size else stop
    outside = ((centre[:end + 1] < 0.) | (centre[:end + 1] > ARENA_SIZE)).any(axis=1)
    if outside.any():  # old recordings kept walking after leaving the arena
        end, reason = int(outside.argmax()), 'out_of_bounds'
    if reason == 'GOAL REACHED':
        reason = 'success'
    terminal = reason in ('success', 'out_of_bounds')
    # Old pictures.csv timestamps are rounded to 0.1 ms. Match the picture used
    # by each decision, even when recognition missed the latest camera frame.
    cutoff = time[end] + (-0.00005 if terminal else 0.00005)
    decisions = decisions[decisions[:, 0] <= cutoff]
    seen = decisions[:, 0] - decisions[:, 1]
    at = np.searchsorted(time, seen + 0.00005, side='right') - 1
    actions = (2 * decisions[:, 4:8] - LOW - HIGH) / (HIGH - LOW)
    obs = decisions[:, 8:]
    if rays and obs.shape[1] == 76 and len(obs):
        # Use only the picture available at the decision, never the next one.
        distances = [ray_distances(centre[i], pictures[i, -1], arena.lines) for i in at]
        obs = np.column_stack((obs, distances))
    legs = np.linalg.norm(np.diff(route, axis=0), axis=1)
    remaining = np.r_[np.cumsum(legs[::-1])[::-1], 0.]

    def distance(frame, left):
        arena.goal = route[-left]
        return arena.route_distance(centre[frame]) + remaining[-left]

    steps = []
    contacts = 0
    count = len(decisions) if terminal else len(decisions) - 1
    for i in range(count):
        last = i == len(decisions) - 1
        start = at[i]
        finish = end if last else at[i + 1]
        elapsed = (time[end] if last else decisions[i + 1, 0]) - decisions[i, 0]
        left = int(decisions[i, 3])
        next_left = left if last else int(decisions[i + 1, 3])
        progress = distance(start, left) - distance(finish, next_left)
        change = actions[i, -1] - actions[i - 1, -1] if i else 0.
        reward = step_reward(progress, elapsed, reason if last else None, change)
        if finish > start and arena.touches_line(centre[start + 1:finish + 1], 0.):
            reward -= REAL_TAPE_COST
            contacts += 1
        # No bootstrap on a terminal action. Never use the next reset as its next state.
        after = np.zeros_like(obs[i]) if last else obs[i + 1]
        steps.append((obs[i], after, actions[i], reward, last))
    print(f'  {reason:16s} {len(steps):3d} actions, {contacts} on tape, reward {sum(s[3] for s in steps):+.2f}')
    return steps


def read_session(folder, rays=False):
    """Read completed walks, using GO/STOP times to keep resets separate."""
    lines = (folder / 'log.txt').read_text().splitlines()
    if 'sha256=' in lines[0] and not lines[-1].endswith(' CLOSED'):
        raise ValueError(f'{folder}: press q to finish recording before training')
    decisions, pictures = [np.loadtxt(folder / name, delimiter=',', skiprows=1, ndmin=2)
                           for name in ('decisions.csv', 'pictures.csv')]
    if not decisions.size or decisions.shape[1] - 8 not in ((76, 83) if rays else (76,)):
        raise ValueError(f'{folder}: missing or incompatible observations')
    arena = Arena(MAPS[REAL_MAP][0])
    steps = []
    route = None
    for line in lines:
        stamp, message = line.split(' ', 1)
        if message.startswith('GO to '):
            start = float(stamp)
            route = np.array(json.loads(message.removeprefix('GO to ')))
        elif message.startswith('STOP: '):
            end = float(stamp) + 0.0005  # older log.txt times have millisecond precision
            p = pictures[(pictures[:, 1] >= start) & (pictures[:, 1] <= end)]
            d = decisions[(decisions[:, 0] >= start) & (decisions[:, 0] <= end)]
            if len(p) and len(d):
                steps.extend(walk(arena, route, p, d, message.removeprefix('STOP: '), rays))
            route = None
    if route is not None:
        raise ValueError(f'{folder}: unfinished walk. Stop and close inference first.')
    return steps


def add_rays(model):
    """Transfer the full actor and both pairs of critics. The last four critic columns are actions."""
    state = with_rays(model.policy.state_dict())
    temperature = model.log_ent_coef.detach().clone()
    model.observation_space = Box(-np.inf, np.inf, (76 + len(RAY_ANGLES),), np.float32)
    # Rebuild SB3's networks and optimizers before loading the expanded matrices.
    model.replay_buffer = None
    model._setup_model()
    model.policy.load_state_dict(state)
    with torch.no_grad():
        model.log_ent_coef.copy_(temperature)


def train(source, sessions, rays=False):
    """Rebuild replay from real recordings and update once per four new actions."""
    model = SAC.load(source, device='cpu', n_envs=1, buffer_size=1,
                     learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    previous = getattr(model, 'real_sessions', [])
    if rays and model.observation_space.shape == (76,):
        add_rays(model)
    rays = model.observation_space.shape == (83,)
    sessions = [Path(name).name for name in sessions]
    names = previous + sessions
    if len(set(names)) != len(names):
        raise ValueError('Session already used. Pass only new sessions with the selected parent.')
    steps = []
    fresh = 0
    for name in names:
        print(name)
        batch = read_session(RUNS / name, rays)
        if name in sessions:
            fresh += len(batch)
        steps.extend(batch)
    if not fresh:
        raise ValueError('No complete new transitions')
    model.buffer_size = len(steps)
    model.replay_buffer = ReplayBuffer(len(steps), model.observation_space, model.action_space, device='cpu')
    model.set_logger(configure(format_strings=[]))
    obs = np.stack([s[0] for s in steps])
    actions = np.stack([s[2] for s in steps[-fresh:]])
    before = model.predict(obs, deterministic=True)[0]
    if not np.allclose(before[-fresh:], actions, atol=1e-4):
        raise ValueError('New actions do not match --model. Select the checkpoint that drove these walks.')
    if not previous:
        # Keep the learned actor, both critics, targets and temperature. Discard
        # optimizer momentum from simulation on the first switch to the floor.
        for optimizer in (model.actor.optimizer, model.critic.optimizer, model.ent_coef_optimizer):
            optimizer.state.clear()
    for old, new, action, reward, ended in steps:
        model.replay_buffer.add(old, new, action, reward, ended, [{}])
    updates = max(1, fresh // 4)
    model.train(gradient_steps=updates, batch_size=min(BATCH_SIZE, len(steps)))
    delta = np.abs(model.predict(obs, deterministic=True)[0] - before)
    print(f'{fresh} new, {len(steps)} in replay, {updates} SAC updates')
    print('Max action change (Hz, deg, deg, deg):', (delta.max(axis=0) * (HIGH - LOW) / 2).round(4))
    if not np.isfinite(delta).all() or delta.max() > MAX_CHANGE:
        raise ValueError('Policy changed too much on replay. No candidate saved.')
    model.num_timesteps += fresh
    model.real_sessions = names
    model.real_parent = hashlib.sha256(source.read_bytes()).hexdigest()
    folder = MODELS.with_name('real83') if rays else MODELS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{sessions[-1]}_{model.real_parent[:8]}.zip'
    with path.open('xb') as stream:
        model.save(stream)
    print(f'Candidate only. To test, pass --model {path} to inference.run')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', nargs='+', help='New session names under inference/runs_real, after quitting')
    parser.add_argument('--model', type=Path, default=MODELS / 'original.zip',
                        help='Trusted SAC checkpoint used to collect these sessions')
    parser.add_argument('--rays', action='store_true', help='Expand a 76-input checkpoint with seven distances')
    args = parser.parse_args()
    train(args.model, args.sessions, args.rays)
