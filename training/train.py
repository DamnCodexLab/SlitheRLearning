import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.utils import check_for_correct_spaces
from stable_baselines3.common.vec_env import SubprocVecEnv

from envs import SnakeEnv
from gait import CPG
from rl.callbacks import EpochReport
from rl.checkpoint import load_checkpoint
from rl.sac import GaitSAC
from sim import Simulation

EVAL_EPISODES = 30


def cpu_count():
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


def make_envs(count, seed, review=False):
    return make_vec_env(SnakeEnv, n_envs=count, seed=seed, env_kwargs=dict(review=review),
                        vec_env_cls=SubprocVecEnv if count > 1 else None)


def check_gait():
    """Report how fast the nominal robot crawls with the gait that moves the real one."""
    sim = Simulation()
    start = sim.get_positions().mean(axis=0)
    CPG(sim, freq=2., amp=45., phase=45.).run(5.)
    distance = np.linalg.norm(sim.get_positions().mean(axis=0) - start)
    print(f'Stage 0: the fixed gait crawls at {distance / 5 * 100:.0f} cm/s', flush=True)


def train(steps=4_000_000, path=None, eval_freq=5000, learning_starts=10_000,
          n_envs=1, device='cpu', resume=None, checkpoint_freq=50000, fine_tune=None, warp=False):
    """Without a path, a new run gets its own folder and a resumed one keeps its folder."""
    # SB3 would silently train on the CPU.
    if warp and device != 'cuda':
        raise ValueError('--warp requires --device cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check GPU allocation and PyTorch build or use --device cpu.')
    path = path or (Path(resume).parent if resume else f'models/sac_{time.strftime("%Y%m%d_%H%M%S")}')
    n_eval = min(cpu_count(), EVAL_EPISODES) if warp else min(n_envs, EVAL_EPISODES)
    print(f'Saving to {path}')
    print(f'SAC device: {device} | Training envs: {n_envs} | Eval envs: {n_eval}', flush=True)
    check_gait()
    algorithm = GaitSAC
    env = evaluation = None
    try:
        # Spawn CPU eval workers before Warp initializes CUDA.
        evaluation = make_envs(n_eval, seed=123)
        if warp:
            from rl.warp_env import WarpEnv, WarpSAC
            algorithm = WarpSAC
            print('Training: MuJoCo Warp on CUDA | Evaluation: CPU', flush=True)
            env = WarpEnv(n_envs)
        else:
            env = make_envs(n_envs, seed=42, review=True)
        callback = EpochReport(evaluation, best_model_save_path=path, log_path=path,
                               checkpoint_freq=checkpoint_freq,
                               eval_steps=eval_freq, n_eval_episodes=EVAL_EPISODES,
                               deterministic=True, verbose=0)
        if resume:
            model = load_checkpoint(resume, env, device, algorithm)
            callback.restore(model, env)
            print(f'Resuming {resume} at {model.num_timesteps:,} steps, stage {callback.stage}')
        else:
            # One update of 2048 per four transitions: a quarter of the updates that
            # batch 512 on every transition needed, drawing as many samples. Not yet timed.
            # Twice the SB3 learning rate, as the gradient noise halves; a guess, not tuned.
            model = algorithm('MlpPolicy', env, policy_kwargs=dict(net_arch=[256, 256]),
                              learning_starts=learning_starts, seed=42, device=device,
                              batch_size=2048, train_freq=4, gradient_steps=n_envs,
                              learning_rate=6e-4, verbose=0)
            if fine_tune:
                data, params, variables = load_from_zip_file(fine_tune, device=device)
                check_for_correct_spaces(env, data['observation_space'], data['action_space'])
                model.policy.load_state_dict(params['policy'])
                with torch.no_grad():
                    model.log_ent_coef.copy_(variables['log_ent_coef'])
                print(f'Fine-tuning {fine_tune} from stage 1 with an empty replay buffer', flush=True)
        model.learn(steps, callback=callback, reset_num_timesteps=not resume)
        callback.save('final.zip')
        if checkpoint_freq and model.num_timesteps >= callback.next_save:
            callback.save('latest.zip')
    finally:
        if evaluation is not None:
            evaluation.close()
        if env is not None:
            env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-envs', type=int, default=1)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--warp', action='store_true', help='Run training rollouts and replay on CUDA with MuJoCo Warp')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--fine-tune', type=Path, help='Start stage 1 with weights from a trusted SAC .zip')
    source.add_argument('--resume', type=Path, help='Trusted SAC .zip to continue training')
    parser.add_argument('--steps', type=int, default=4_000_000, help='Additional training steps')
    parser.add_argument('--path',
                        help='Output directory (default: models/sac_<date>_<time>, or the folder of --resume)')
    parser.add_argument('--checkpoint-freq', type=int, default=50_000,
                        help='Steps between latest.zip saves (0 disables periodic saves)')
    train(**vars(parser.parse_args()))
