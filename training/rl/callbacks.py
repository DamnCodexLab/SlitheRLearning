from math import ceil
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
from stable_baselines3.common.callbacks import EvalCallback

from envs.config import STAGES
from .checkpoint import save_checkpoint
from .trajectory import record_epoch


class EpochReport(EvalCallback):
    """Evaluate, save, record a video, report and promote to the next stage."""
    stage = 1
    streak = 0

    def __init__(self, evaluation, eval_steps=5000, checkpoint_freq=50000, **kwargs):
        # We gate by total transitions, so SB3 evaluates on every forwarded call.
        super().__init__(evaluation, eval_freq=1, **kwargs)
        self.eval_steps = eval_steps
        self.checkpoint_freq = checkpoint_freq

    def save(self, name):
        save_checkpoint(self.model, Path(self.best_model_save_path) / name)

    def restore(self, model, env):
        """Continue the curriculum and the evaluation history of a loaded model."""
        self.stage = getattr(model, 'curriculum_stage', 1)
        self.streak = getattr(model, 'curriculum_streak', 0)
        self.best_mean_reward = getattr(model, 'stage_best_reward', -np.inf)
        history = Path(self.best_model_save_path) / 'evaluations.npz'
        if history.exists():
            with np.load(history) as data:
                keep = data['timesteps'] <= model.num_timesteps
                self.evaluations_timesteps = data['timesteps'][keep].tolist()
                self.evaluations_results = data['results'][keep].tolist()
                self.evaluations_length = data['ep_lengths'][keep].tolist()
                if 'successes' in data:
                    self.evaluations_successes = data['successes'][keep].tolist()
        env.env_method('set_stage', self.stage)
        self.eval_env.env_method('set_stage', self.stage)

    def _on_rollout_start(self):
        # SAC has stored the previous transition and finished its gradient updates.
        if self.checkpoint_freq and self.model.num_timesteps >= self.next_save:
            self.save('latest.zip')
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
            print(f'Next stage: {self.stage} - {STAGES[self.stage].name}')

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
        if hasattr(self.eval_env, 'evaluate'):
            rewards, lengths, successes = self.eval_env.evaluate(self.model)
            self.evaluations_timesteps.append(self.num_timesteps)
            self.evaluations_results.append(rewards)
            self.evaluations_length.append(lengths)
            self.evaluations_successes.append(successes)
            np.savez(self.log_path, timesteps=self.evaluations_timesteps, results=self.evaluations_results,
                     ep_lengths=self.evaluations_length, successes=self.evaluations_successes)
            self.last_mean_reward = float(np.mean(rewards))
            if self.last_mean_reward > previous:
                self.best_mean_reward = self.last_mean_reward
                self.model.save(Path(self.best_model_save_path) / 'best_model')
            keep_training = True
        else:
            keep_training = super()._on_step()
        if self.best_mean_reward > previous:
            model_dir = Path(self.best_model_save_path)
            stage_checkpoint = model_dir / f'best_model_stage_{self.stage}.zip'
            copyfile(model_dir / 'best_model.zip', stage_checkpoint)
        video_start = perf_counter()
        batch = self.eval_env if hasattr(self.eval_env, 'trajectory') else None
        video = record_epoch(self.model, self.best_model_save_path, epoch, stage=self.stage, batch=batch)
        now = perf_counter()
        epochs = ceil(self.locals['total_timesteps'] / self.eval_steps)
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}/{epochs} completed ({self.num_timesteps:,} steps)")
        print('=' * 60)
        print(f'Stage {self.stage}/{len(STAGES)} - {STAGES[self.stage].name}')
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
