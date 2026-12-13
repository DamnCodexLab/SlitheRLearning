import argparse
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


def make_envs(count, seed, review=False):
    return make_vec_env(CurriculumEnv, n_envs=count, seed=seed,
                        env_kwargs=dict(randomize=True, review=review),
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


def check_straight():
    """Stage 0 checks the nominal robot without learning or motor noise."""
    successes = 0
    with StraightCheckEnv() as env:
        for seed in range(5):
            env.reset(seed=seed)
            while True:
                _, _, done, timeout, info = env.step(np.array([1., -0.5, 1., 0.]))
                if done or timeout:
                    break
            successes += info['is_success']
    print(f'Stage 0: fixed CPG reached the target in {successes}/5 trials', flush=True)


class EpochReport(EvalCallback):
    stage = 1
    streak = 0

    def __init__(self, evaluation, eval_steps=5000, **kwargs):
        # We gate by total transitions, so SB3 evaluates on every forwarded call.
        super().__init__(evaluation, eval_freq=1, **kwargs)
        self.eval_steps = eval_steps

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
        self.model.curriculum_stage = self.stage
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
        video = record_epoch(self.model, self.best_model_save_path, epoch, stage=self.stage)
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
        print('-' * 60, flush=True)
        self.epoch_start = now
        return keep_training

    def _on_training_end(self):
        super()._on_training_end()
        print(f"\n{'=' * 60}\nTraining Complete\n{'=' * 60}")
        print(f'Total time: {perf_counter() - self.start:.1f} seconds', flush=True)


def train(steps=2_000_000, path='models/sac', eval_freq=5000, learning_starts=100,
          n_envs=1, device='cpu'):
    if n_envs < 1 or 0 < eval_freq < n_envs:
        raise ValueError('Expected 1 <= n_envs <= evaluation interval')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check GPU allocation and PyTorch build or use --device cpu.')
    n_eval = min(n_envs, EVAL_EPISODES)
    print(f'SAC device: {device} | Training envs: {n_envs} | Eval envs: {n_eval}', flush=True)
    check_straight()
    env = make_envs(n_envs, seed=42, review=True)
    evaluation = None
    try:
        evaluation = make_envs(n_eval, seed=123)
        callback = EpochReport(evaluation, best_model_save_path=path, log_path=path,
                               eval_steps=eval_freq, n_eval_episodes=EVAL_EPISODES,
                               deterministic=True, verbose=0)
        model = SAC('MlpPolicy', env, policy_kwargs=dict(net_arch=[256, 256]),
                    learning_starts=learning_starts, seed=42, device=device,
                    batch_size=512, gradient_steps=-1, verbose=0)
        model.learn(steps, callback=callback)
        model.save(f'{path}/final')
    finally:
        if evaluation is not None:
            evaluation.close()
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-envs', type=int, default=1)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    train(**vars(parser.parse_args()))
