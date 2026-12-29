import argparse
from pathlib import Path

from stable_baselines3 import SAC

from envs import SnakeEnv


def evaluate(path=None, episodes=20, render_mode=None, stage=None):
    path = path or max(Path('models').glob('*/best_model.zip'), key=lambda file: file.stat().st_mtime)
    print(f'Evaluating {path}')
    model = SAC.load(path, device='cpu')
    successes = 0
    if stage is None:
        stage = getattr(model, 'curriculum_stage', 6)
    print(f'Stage {stage}')
    with SnakeEnv(stage, render_mode=render_mode, rays=model.observation_space.shape == (83,)) as env:
        for seed in range(episodes):
            obs, _ = env.reset(seed=seed)
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    successes += info['is_success']
                    print(seed, info['reason'] or 'timeout', round(info['time'], 3))
                    break
    print(f'Success: {successes}/{episodes}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', nargs='?', help='a model .zip (default: the newest best_model.zip in models/)')
    evaluate(parser.parse_args().path)
