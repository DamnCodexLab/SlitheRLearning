"""Seed SAC's replay buffer with sustained forward gaits during warm-up."""
import numpy as np
import torch
from stable_baselines3 import SAC

from envs.config import ACTION_RANGES, ACTION_SECONDS, FORWARD_GAITS
from envs.policy_io import OBS_DIM, RAY_ANGLES


def with_rays(weights):
    """Keep V3 outputs unchanged. Each Q network has four action columns after the observation."""
    expanded = weights.copy()
    for name, weight in weights.items():
        if name == 'actor.latent_pi.0.weight' or name.endswith(('qf0.0.weight', 'qf1.0.weight')):
            zeros = weight.new_zeros((weight.shape[0], len(RAY_ANGLES)))
            expanded[name] = torch.cat((weight[:, :OBS_DIM], zeros, weight[:, OBS_DIM:]), dim=1)
    return expanded


class GaitSAC(SAC):
    warmup_actions = None
    policy_warmup = False

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.policy_warmup:
            # Collect fresh replay with the transferred actor while gradients are paused.
            return super()._sample_action(0, action_noise, n_envs)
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
