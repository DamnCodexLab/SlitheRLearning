from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from envs import SnakeEnv


def train(steps=150_000, path='models/sac', eval_freq=5000, learning_starts=100):
    env = Monitor(SnakeEnv(randomize=True))
    evaluation = Monitor(SnakeEnv(randomize=True))
    evaluation.reset(seed=123)
    callback = EvalCallback(evaluation, best_model_save_path=path, log_path=path,
                            eval_freq=eval_freq, n_eval_episodes=5, deterministic=True)
    try:
        model = SAC('MlpPolicy', env, policy_kwargs=dict(net_arch=[64, 64]),
                    learning_starts=learning_starts, seed=42, device='cpu', verbose=1)
        model.learn(steps, callback=callback)
        model.save(f'{path}/final')
    finally:
        evaluation.close()
        env.close()


if __name__ == '__main__':
    train()
