"""Seed SAC's replay buffer with sustained forward gaits during warm-up."""
import numpy as np
from stable_baselines3 import SAC

from envs.config import ACTION_RANGES, ACTION_SECONDS, FORWARD_GAITS


class GaitSAC(SAC):
    warmup_actions = None

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.num_timesteps >= learning_starts:
            return super()._sample_action(learning_starts, action_noise, n_envs)

        # Try a known gait for two seconds (one cycle even at 0.5 Hz)
        # or explore uniformly for the same interval. Both are training choices.
        rng = self.action_space.np_random
        block_steps = round(2. / ACTION_SECONDS)
        if self.warmup_actions is None or self.num_timesteps // n_envs % block_steps == 0:
            low, high = np.array(list(ACTION_RANGES.values())).T
            gaits = rng.choice(FORWARD_GAITS, size=n_envs)
            actions = 2 * (gaits - low) / (high - low) - 1
            # Small perturbations in normalized units, including steering.
            actions += rng.normal(0., 0.1, actions.shape)
            self.warmup_actions = np.clip(actions, -1., 1.).astype(np.float32)
            self.guided = rng.random(n_envs) < 0.5

        # All four controls already use SB3's normalized replay coordinates.
        actions = self.warmup_actions.copy()
        for i in np.flatnonzero(~self.guided):
            actions[i] = self.action_space.sample()
        return actions, actions.copy()
