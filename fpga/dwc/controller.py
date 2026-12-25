"""NumPy inference of a DWC checkpoint: the reference for every circuit.

Kept apart from model.py so that the computer at the robot does not need PyTorch.
"""
from pathlib import Path

import numpy as np


INPUT_MAX = 32767
ACTION_MAX = 32767


def quantize(obs, scale):
    obs = np.asarray(obs, dtype=np.float64)
    if obs.shape[-1] != len(scale) or not np.isfinite(obs).all():
        raise ValueError('Observation dimension mismatch or non-finite input')
    return np.clip(np.rint(obs / scale), -INPUT_MAX, INPUT_MAX).astype(np.int16)


class DiscreteController:
    """Only integer comparisons, bit addressing, popcount and ROM after quantize."""
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as data:
            if data['format_version'].item() != 1:
                raise ValueError('Unsupported DWC format')
            self.scale = data['scale'].copy()
            self.thresholds = data['thresholds'].copy()
            self.rom = data['action_rom'].copy()
            self.mapping = [data[f'mapping_{i}'].copy() for i in range(2)]
            self.tables = [data[f'tables_{i}'].copy() for i in range(2)]
        self.actions, self.obs_dim = len(self.rom), len(self.scale)

    def predict_quantized(self, q):
        q = np.asarray(q)
        if (q.shape[-1] != len(self.scale) or not np.issubdtype(q.dtype, np.integer)
                or np.any(q < -INPUT_MAX) or np.any(q > INPUT_MAX)):
            raise ValueError('Expected signed integer observations in [-32767, 32767]')
        single = q.ndim == 1
        q = np.atleast_2d(q)
        x = (q[..., None] >= self.thresholds).reshape(len(q), -1)
        for mapping, tables in zip(self.mapping, self.tables):
            addr = (x[:, mapping].astype(np.int64) * (1 << np.arange(6))).sum(-1)
            x = tables[np.arange(len(tables)), addr]
        counts = x.reshape(len(q), self.actions, -1).sum(-1, dtype=np.int64)
        out = self.rom[np.arange(self.actions), counts]
        return out[0] if single else out

    def predict(self, obs):
        return self.predict_quantized(quantize(obs, self.scale)).astype(np.float32) / ACTION_MAX

    __call__ = predict
