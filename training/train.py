import argparse
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from envs.curriculum import CurriculumEnv
from rl.callbacks import EpochReport
from rl.check import check_straight
from rl.checkpoint import load_checkpoint

EVAL_EPISODES = 30


def make_envs(count, seed, review=False):
    return make_vec_env(CurriculumEnv, n_envs=count, seed=seed,
                        env_kwargs=dict(randomize=True, review=review),
                        vec_env_cls=SubprocVecEnv if count > 1 else None)


# Checkpoints in models/sac use the old 234-value observation and cannot be loaded here.
def train(steps=2_000_000, path='models/sac_v2', eval_freq=5000, learning_starts=10_000,
          n_envs=1, device='cpu', resume=None, checkpoint_freq=50000):
    if steps <= 0 or checkpoint_freq < 0:
        raise ValueError('Expected steps > 0 and checkpoint_freq >= 0')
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
                               checkpoint_freq=checkpoint_freq,
                               eval_steps=eval_freq, n_eval_episodes=EVAL_EPISODES,
                               deterministic=True, verbose=0)
        if resume:
            model = load_checkpoint(resume, env, device)
            callback.restore(model, env)
            print(f'Resuming {resume} at {model.num_timesteps:,} steps, stage {callback.stage}')
        else:
            model = SAC('MlpPolicy', env, policy_kwargs=dict(net_arch=[256, 256]),
                        learning_starts=learning_starts, seed=42, device=device,
                        batch_size=512, gradient_steps=-1, verbose=0)
        model.learn(steps, callback=callback, reset_num_timesteps=not resume)
        callback.save('final.zip')
        if checkpoint_freq and model.num_timesteps >= callback.next_save:
            callback.save('latest.zip')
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
    train(**vars(parser.parse_args()))
