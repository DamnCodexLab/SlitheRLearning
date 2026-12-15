from stable_baselines3 import SAC

from envs.curriculum import CurriculumEnv


def evaluate(path='models/sac_213/best_model', episodes=20, render_mode=None, stage=None):
    model = SAC.load(path, device='cpu')
    successes = 0
    if stage is None:
        stage = getattr(model, 'curriculum_stage', 6)
    print(f'Stage {stage}')
    with CurriculumEnv(stage=stage, randomize=True, render_mode=render_mode) as env:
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
    evaluate()
