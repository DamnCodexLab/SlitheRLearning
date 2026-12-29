from collections import deque
from math import ceil
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy

from envs.config import EASY_PROMOTION, STAGES
from .checkpoint import save_checkpoint
from .trajectory import record_epoch


class EpochReport(EvalCallback):
    """Evaluate, save, record a video, report and promote to the next stage."""
    stage = 1
    # A success rate of 80 % in two evaluations in a row promoted policies that then reached
    # the goal in 61 % of 120 episodes: with 30 episodes an evaluation and hundreds of epochs,
    # luck gets there. Now an epoch must first come within NEAR of the best reward of the last
    # RECENT epochs of its stage and score at least 80 % (below that a clean sheet is out of
    # reach), and then reach the goal in every one of as many fresh episodes again. It had to
    # be the best itself: on 2026-12-27 three epochs of stage 4 with 30 goals out of 30 then
    # went untested behind one record. Decisions, not tuned.
    RECENT = 10
    NEAR = 0.05

    def __init__(self, evaluation, eval_steps=5000, checkpoint_freq=50000, **kwargs):
        # We gate by total transitions, so SB3 evaluates on every forwarded call.
        super().__init__(evaluation, eval_freq=1, **kwargs)
        self.eval_steps = eval_steps
        self.checkpoint_freq = checkpoint_freq
        self.recent = deque(maxlen=self.RECENT)  # mean rewards of this stage's last epochs

    def save(self, name):
        save_checkpoint(self.model, Path(self.best_model_save_path) / name)

    def restore(self, model, env):
        """Continue the curriculum and the evaluation history of a loaded model."""
        self.stage = getattr(model, 'curriculum_stage', 1)
        history = Path(self.best_model_save_path) / 'evaluations.npz'
        # In a new folder the best is judged anew: the run is continued there because the task
        # or the physics changed, and the old best reward may be out of reach.
        if history.exists():
            self.best_mean_reward = getattr(model, 'stage_best_reward', -np.inf)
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
        self.model.stage_best_reward = float(self.best_mean_reward)

    def _advance(self, rate):
        if self.stage == len(STAGES):
            return
        if self.stage == len(STAGES) - 1:
            if rate < EASY_PROMOTION:
                print(f'   - Promotion: needs {EASY_PROMOTION:.0%} success')
                return
            return self._promote()
        self.recent.append(self.last_mean_reward)
        best = max(self.recent)
        if self.last_mean_reward < best - self.NEAR * abs(best) or rate < 0.8:
            print(f'   - Promotion: no test (best reward of the last {len(self.recent)} epochs:'
                  f' {best:.2f}; needs {1 - self.NEAR:.0%} of that and 80 % success)')
            return
        self._is_success_buffer = []
        evaluate_policy(self.model, self.eval_env, n_eval_episodes=self.n_eval_episodes,
                        deterministic=True, callback=self._log_success_callback)
        passed = sum(self._is_success_buffer)
        print(f'   - Promotion test: {passed}/{len(self._is_success_buffer)} fresh episodes reached the goal')
        if passed == len(self._is_success_buffer):
            self._promote()

    def _log_success_callback(self, locals_, globals_):
        super()._log_success_callback(locals_, globals_)
        if locals_['done']:
            self.touched.append(locals_['info']['touched'])

    def _promote(self):
        self.stage += 1
        self.recent.clear()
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
        self.touched = []
        keep_training = super()._on_step()
        touched = np.mean(self.touched)  # before the promotion test adds its episodes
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
        print(f'   - Body on tape or over the border: {touched:.1f} s an episode')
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
