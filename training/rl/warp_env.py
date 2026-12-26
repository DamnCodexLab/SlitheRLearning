"""Connect device-resident snake rollouts to SAC after CPU warm-up sampling.
Keep ordinary SB3 policy files and CPU-readable replay checkpoints.
"""
import torch
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples, RolloutReturn
from stable_baselines3.common.vec_env import VecEnv

from envs import SnakeEnv
from envs.tensor_snake import TensorSnake
from .sac import GaitSAC


class WarpEnv(VecEnv):
    def __init__(self, count, review=True, seed=42):
        self.template = SnakeEnv()
        super().__init__(count, self.template.observation_space, self.template.action_space)
        self.snakes = TensorSnake(self.template, count, review, seed)

    def reset(self):
        return self.snakes.reset(self.snakes.row >= 0)

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        return self.snakes.step(self.actions)

    def close(self):
        self.template.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.template, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError('Use set_stage for the entire batch')

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name != 'set_stage' or indices is not None:
            raise NotImplementedError(method_name)
        self.template.set_stage(*args, **kwargs)
        self.snakes.stage = self.template.stage
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    @torch.no_grad()
    def trajectory(self, model, seed):
        # Reuse the evaluation graph without advancing its random number stream.
        snakes = self.snakes
        rng = snakes.rng
        snakes.rng = torch.Generator(device=snakes.device).manual_seed(seed)
        try:
            obs = self.reset()
            goal = snakes.goal[0].clone()
            frames = [snakes.frames[0, -1:, :-1].clone()]
            while True:
                obs, *_ = snakes.step(model.actor(obs, deterministic=True), frames)
                if snakes.video_reason.any():
                    break
            reason = ('out_of_bounds', 'collision', 'success', 'timeout')[snakes.video_reason.int().argmax().item()]
            return goal.cpu().numpy(), torch.cat(frames)[:snakes.video_ticks.item()+1].cpu().numpy(), reason
        finally:
            snakes.rng = rng

    @torch.no_grad()
    def evaluate(self, model):
        # One episode per world. Only completed aggregate metrics go to the logger.
        obs = self.reset()
        running = self.snakes.row >= 0
        totals = torch.zeros_like(self.snakes.remaining)
        lengths = torch.zeros_like(self.snakes.row)
        successes = ~running
        while running.any():
            actions = model.actor(obs, deterministic=True)
            obs, _, reward, ended, timeout, success = self.snakes.step(actions)
            totals += reward * running
            lengths += running
            successes |= success & running
            running &= ~(ended | timeout)
        return totals.tolist(), lengths.tolist(), successes.tolist()


class TensorReplay(ReplayBuffer):
    fields = ('observations', 'next_observations', 'actions', 'rewards', 'dones', 'timeouts')

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key in self.fields:
            setattr(self, key, torch.zeros(getattr(self, key).shape, device=self.device))

    def add_batch(self, obs, terminal, action, reward, ended, timeout):
        values = obs, terminal, action, reward, ended | timeout, timeout
        for key, value in zip(self.fields, values):
            getattr(self, key)[self.pos].copy_(value)
        self.pos = (self.pos + 1) % self.buffer_size
        self.full |= self.pos == 0

    def sample(self, batch_size, env=None):
        idx = torch.randint(self.size()*self.n_envs, (batch_size,), device=self.device)
        rows = idx // self.n_envs, idx % self.n_envs
        dones = self.dones[rows] * (1 - self.timeouts[rows])
        return ReplayBufferSamples(self.observations[rows], self.actions[rows],
                                   self.next_observations[rows], dones[:, None], self.rewards[rows][:, None])

    def portable(self):
        buffer = ReplayBuffer.__new__(ReplayBuffer)
        buffer.__dict__.update(vars(self))
        for key in self.fields:
            setattr(buffer, key, getattr(self, key).cpu().numpy())
        buffer.device = torch.device('cpu')
        return buffer


class WarpSAC(GaitSAC):
    def _setup_model(self):
        self.replay_buffer_class = TensorReplay
        super()._setup_model()

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ['replay_buffer_class', '_last_obs']

    def load_replay_buffer(self, *args, **kwargs):
        target = self.replay_buffer
        super().load_replay_buffer(*args, **kwargs)
        source = self.replay_buffer
        if source.n_envs != target.n_envs:
            raise ValueError(f'Replay buffer requires --n-envs {source.n_envs}')
        for key in target.fields:
            getattr(target, key).copy_(torch.from_numpy(getattr(source, key)))
        target.pos, target.full = source.pos, source.full
        self.replay_buffer = target

    @torch.no_grad()
    def collect_rollouts(self, env, train_freq, replay_buffer, callback, learning_starts, **kwargs):
        self.policy.set_training_mode(False)
        callback.on_rollout_start()
        for step in range(train_freq.frequency):
            obs = self._last_obs
            if self.num_timesteps < learning_starts:
                actions, _ = self._sample_action(learning_starts, n_envs=env.num_envs)
                action = torch.as_tensor(actions, device=self.device)
            else:
                action = self.actor(obs)
            self._last_obs, terminal, reward, ended, timeout, _ = env.snakes.step(action)
            replay_buffer.add_batch(obs, terminal, action, reward, ended, timeout)
            self.num_timesteps += env.num_envs
            self._update_current_progress_remaining(self.num_timesteps, self._total_timesteps)
            if not callback.on_step():
                return RolloutReturn((step+1)*env.num_envs, 0, False)
        callback.on_rollout_end()
        return RolloutReturn(train_freq.frequency*env.num_envs, 0, True)
