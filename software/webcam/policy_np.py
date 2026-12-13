"""Run the SAC actor of a Stable-Baselines3 .zip with numpy only (no torch).

The deterministic action is tanh(mu(relu(W2 relu(W1 obs)))), as SB3's
model.predict(obs, deterministic=True) gives it. Only the tensors are read:
the pickles are opened with an unpickler that allows nothing but the few
torch / numpy names a state_dict needs.
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
       "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_}


def _load_state_dict(raw: bytes) -> dict:
    z = zipfile.ZipFile(io.BytesIO(raw))
    root = z.namelist()[0].split("/")[0]

    def rebuild(storage, offset, size, stride, *_):
        n = int(np.prod(size)) if size else 1
        a = np.lib.stride_tricks.as_strided(
            storage[offset:], shape=tuple(size),
            strides=tuple(s * storage.itemsize for s in stride)) if size else storage[offset:offset + 1]
        return np.array(a[:n] if not size else a)

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "collections" and name == "OrderedDict":
                return OrderedDict
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if mod == "torch" and name in _DT:
                return name
            raise pickle.UnpicklingError(f"not allowed: {mod}.{name}")

        def persistent_load(self, pid):
            _, stype, key, _loc, _n = pid
            dt = _DT[stype if isinstance(stype, str) else stype]
            return np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dt)

    return U(io.BytesIO(z.read(f"{root}/data.pkl"))).load()


class SacActor:
    def __init__(self, path: str | Path):
        with zipfile.ZipFile(path) as z:
            sd = _load_state_dict(z.read("policy.pth"))
            self.meta = json.loads(z.read("data"))
        self.layers = []
        i = 0
        while f"actor.latent_pi.{i}.weight" in sd:
            self.layers.append((sd[f"actor.latent_pi.{i}.weight"], sd[f"actor.latent_pi.{i}.bias"]))
            i += 2
        self.mu = (sd["actor.mu.weight"], sd["actor.mu.bias"])
        self.obs_dim = self.layers[0][0].shape[1]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, np.float32).reshape(-1)
        if x.size != self.obs_dim:
            raise ValueError(f"observation has {x.size} values, the model wants {self.obs_dim}")
        for w, b in self.layers:
            x = np.maximum(w @ x + b, 0.0)
        return np.tanh(self.mu[0] @ x + self.mu[1])

    def last_training_obs(self) -> np.ndarray | None:
        """The last observation SB3 stored in the zip (from the simulator)."""
        v = self.meta.get("_last_original_obs")
        if not isinstance(v, dict):
            return None

        class U(pickle.Unpickler):
            def find_class(self, mod, name):
                if mod.startswith("numpy") and name in ("_frombuffer", "dtype", "ndarray", "_reconstruct"):
                    return getattr(__import__(mod, fromlist=[name]), name)
                raise pickle.UnpicklingError(f"not allowed: {mod}.{name}")
        return np.asarray(U(io.BytesIO(base64.b64decode(v[":serialized:"]))).load()).reshape(-1)
