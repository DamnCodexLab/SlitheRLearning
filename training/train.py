import argparse
import pickle
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
from io import BufferedReader
from math import ceil
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback

from envs import SnakeEnv
from envs.curriculum import CurriculumEnv, STAGES
from trajectory import record_epoch

EVAL_EPISODES = 30


def make_envs(count, seed, review=False, sim=None):
    return make_vec_env(CurriculumEnv, n_envs=count, seed=seed,
                        env_kwargs=dict(dict(randomize=True), **(sim or {}), review=review),
                        vec_env_cls=SubprocVecEnv if count > 1 else None)


class StraightCheckEnv(SnakeEnv):
    def _sample_scene(self, goal):
        tail = self.np_random.uniform((1.60, 0.16), (1.65, 0.23))
        self.sim.set_pose(tail, np.pi / 2, np.zeros(self.sim.n_joints))
        xy = self.sim.get_positions()
        self.arena.goal = xy[0] + [0., 0.50]
        if self._check_end() or not self.arena.valid_goal(self.arena.goal):
            raise ValueError('Invalid straight check scene')
        return xy


def check_straight(sim=None):
    """Stage 0 checks the nominal robot without learning or motor noise."""
    # 2 Hz, 45° amplitude, 45° phase lag: the gait that moves the real robot.
    action = np.array([0.2, 1., -1 / 3, 0.])
    successes = 0
    model = (sim or {}).get('model')
    with StraightCheckEnv(**({'model': model} if model else {})) as env:
        for seed in range(5):
            env.reset(seed=seed)
            while True:
                _, _, done, timeout, info = env.step(action)
                if done or timeout:
                    break
            successes += info['is_success']
    print(f'Stage 0: fixed CPG reached the target in {successes}/5 trials', flush=True)


class EpochReport(EvalCallback):
    stage = 1
    streak = 0

    def __init__(self, evaluation, eval_steps=5000, checkpoint_freq=50000, sim=None, **kwargs):
        # We gate by total transitions, so SB3 evaluates on every forwarded call.
        super().__init__(evaluation, eval_freq=1, **kwargs)
        self.eval_steps = eval_steps
        self.checkpoint_freq = checkpoint_freq
        self.sim = sim

    def save_checkpoint(self, name):
        # Publish model and buffer together so interrupted writes leave the last save intact.
        target = Path(self.best_model_save_path) / name
        with NamedTemporaryFile(dir=target.parent, suffix='.zip', delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            self.model.save(temp)
            with ZipFile(temp, 'a') as archive:
                with archive.open('replay.pkl', 'w', force_zip64=True) as stream:
                    pickle.dump(self.model.replay_buffer, stream, protocol=pickle.HIGHEST_PROTOCOL)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
        print(f'Saved {target} at {self.model.num_timesteps:,} steps', flush=True)

    def _on_rollout_start(self):
        # SAC has stored the previous transition and finished its gradient updates.
        if self.checkpoint_freq and self.model.num_timesteps >= self.next_save:
            self.save_checkpoint('latest.zip')
            self.next_save += self.checkpoint_freq

    def sync_progress(self):
        self.model.curriculum_stage = self.stage
        self.model.curriculum_streak = self.streak
        self.model.stage_best_reward = float(self.best_mean_reward)

    def _advance(self, rate):
        if self.stage == len(STAGES):
            return
        self.streak = self.streak + 1 if rate >= 0.8 else 0
        print(f'   - Promotion: {self.streak}/2 consecutive passes')
        if self.streak == 2:
            self.stage += 1
            self.streak = 0
            self.best_mean_reward = -np.inf
            self.training_env.env_method('set_stage', self.stage)
            self.eval_env.env_method('set_stage', self.stage)
            print(f'Next stage: {self.stage} - {STAGES[self.stage]}')

    def _on_training_start(self):
        super()._on_training_start()
        self.sync_progress()
        if self.checkpoint_freq:
            self.next_save = (self.model.num_timesteps // self.checkpoint_freq + 1) * self.checkpoint_freq
        self.start = self.epoch_start = perf_counter()

    def _on_step(self):
        if self.eval_steps <= 0:
            return True
        epoch, over = divmod(self.num_timesteps, self.eval_steps)
        if over >= self.training_env.num_envs:
            return True

        self.model.curriculum_stage = self.stage
        previous = self.best_mean_reward
        eval_start = perf_counter()
        keep_training = super()._on_step()
        if self.best_mean_reward > previous:
            model_dir = Path(self.best_model_save_path)
            stage_checkpoint = model_dir / f'best_model_stage_{self.stage}.zip'
            copyfile(model_dir / 'best_model.zip', stage_checkpoint)
        video_start = perf_counter()
        video = record_epoch(self.model, self.best_model_save_path, epoch, stage=self.stage,
                             env_kwargs=self.sim)
        now = perf_counter()
        epochs = ceil(self.locals['total_timesteps'] / self.eval_steps)
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}/{epochs} completed ({self.num_timesteps:,} steps)")
        print('=' * 60)
        print(f'Stage {self.stage}/{len(STAGES)} - {STAGES[self.stage]}')
        print('Training Speed:')
        print(f'   - Epoch time: {eval_start - self.epoch_start:.1f}s')
        print(f'   - Eval time: {video_start - eval_start:.1f}s')
        print(f"   - Video time: {now - video_start:.1f}s")
        print(f'   - Total time: {(now - self.start) / 60:.1f} min')
        print(f"Video: {video}")
        print('Performance:')
        print(f'   - Avg Reward: {self.last_mean_reward:.2f}')
        rate = np.mean(self.evaluations_successes[-1])
        print(f'   - Success Rate: {rate:.1%}')
        print(f'   - Avg Episode Length: {np.mean(self.evaluations_length[-1]):.1f} steps')
        if self.best_mean_reward > previous:
            print(f'New best model saved to {stage_checkpoint}')
            if np.isfinite(previous):
                print(f'   - Previous best reward: {previous:.2f} → {self.best_mean_reward:.2f}')
        else:
            print('No Improvement')
            print(f'   - Best reward: {self.best_mean_reward:.2f}')
        self._advance(rate)
        self.sync_progress()
        print('-' * 60, flush=True)
        self.epoch_start = now
        return keep_training

    def _on_training_end(self):
        super()._on_training_end()
        print(f"\n{'=' * 60}\nTraining Complete\n{'=' * 60}")
        print(f'Total time: {perf_counter() - self.start:.1f} seconds', flush=True)


# Checkpoints in models/sac use the old 234-value observation and cannot be loaded here.
def train(steps=2_000_000, path='models/sac_v2', eval_freq=5000, learning_starts=10_000,
          n_envs=1, device='cpu', resume=None, checkpoint_freq=50000, sim_config=None):
    if steps <= 0 or checkpoint_freq < 0:
        raise ValueError('Expected steps > 0 and checkpoint_freq >= 0')
    if n_envs < 1 or 0 < eval_freq < n_envs:
        raise ValueError('Expected 1 <= n_envs <= evaluation interval')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check GPU allocation and PyTorch build or use --device cpu.')
    n_eval = min(n_envs, EVAL_EPISODES)
    print(f'SAC device: {device} | Training envs: {n_envs} | Eval envs: {n_eval}', flush=True)
    sim = None
    if sim_config:
        from sim.config import load_sim_config
        sim = load_sim_config(sim_config)
        print(f"Calibrated simulation: {sim['model']} | randomization {sim['randomize']}", flush=True)
    check_straight(sim)
    env = make_envs(n_envs, seed=42, review=True, sim=sim)
    evaluation = None
    try:
        evaluation = make_envs(n_eval, seed=123, sim=sim)
        callback = EpochReport(evaluation, best_model_save_path=path, log_path=path, sim=sim,
                               checkpoint_freq=checkpoint_freq,
                               eval_steps=eval_freq, n_eval_episodes=EVAL_EPISODES,
                               deterministic=True, verbose=0)
        if resume:
            model = SAC.load(resume, env=env, device=device)
            callback.stage = getattr(model, 'curriculum_stage', 1)
            callback.streak = getattr(model, 'curriculum_streak', 0)
            callback.best_mean_reward = getattr(model, 'stage_best_reward', -np.inf)
            history = Path(path) / 'evaluations.npz'
            if history.exists():
                with np.load(history) as data:
                    keep = data['timesteps'] <= model.num_timesteps
                    callback.evaluations_timesteps = data['timesteps'][keep].tolist()
                    callback.evaluations_results = data['results'][keep].tolist()
                    callback.evaluations_length = data['ep_lengths'][keep].tolist()
                    if 'successes' in data:
                        callback.evaluations_successes = data['successes'][keep].tolist()
            env.env_method('set_stage', callback.stage)
            evaluation.env_method('set_stage', callback.stage)
            with ZipFile(resume) as archive:
                if 'replay.pkl' in archive.namelist():
                    with BufferedReader(archive.open('replay.pkl')) as stream:
                        model.load_replay_buffer(stream)
                    if model.replay_buffer.n_envs != n_envs:
                        raise ValueError(f'Replay buffer requires --n-envs {model.replay_buffer.n_envs}')
                    print(f'Restored replay buffer ({model.replay_buffer.size()} batches)')
                else:
                    print('No replay buffer saved. Starting with an empty buffer.')
            print(f'Resuming {resume} at {model.num_timesteps:,} steps, stage {callback.stage}')
        else:
            model = SAC('MlpPolicy', env, policy_kwargs=dict(net_arch=[256, 256]),
                        learning_starts=learning_starts, seed=42, device=device,
                        batch_size=512, gradient_steps=-1, verbose=0)
        model.learn(steps, callback=callback, reset_num_timesteps=not resume)
        callback.save_checkpoint('final.zip')
        if checkpoint_freq and model.num_timesteps >= callback.next_save:
            callback.save_checkpoint('latest.zip')
    finally:
        if evaluation is not None:
            evaluation.close()
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-envs', type=int, default=1)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--resume', type=Path, help='Trusted SAC .zip to continue training')
    parser.add_argument('--steps', type=int, default=2_000_000, help='Additional training steps')
    parser.add_argument('--path', default='models/sac_v2', help='Output directory')
    parser.add_argument('--checkpoint-freq', type=int, default=50_000,
                        help='Steps between latest.zip saves (0 disables periodic saves)')
    parser.add_argument('--sim-config', help='calibrated model and randomization from sysid (default: none)')
    train(**vars(parser.parse_args()))
