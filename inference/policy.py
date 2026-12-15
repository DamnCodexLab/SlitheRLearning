"""Where the snake is -> which gait it should use next, with a trained model.

This repeats training/envs/policy_io.py and training/gait/cpg.py, because the
computer at the robot has no training environment. test_policy.py compares them:
run it after every change on either side.
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import zipfile
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np

# The task the model was trained on: training/envs/config.py
ARENA_SIZE = np.array([2.13, 1.50])  # m
LINES = np.array([
    ((0.269, 1.212), (2.130, 1.215)),
    ((1.811, 0.309), (1.821, 1.215)),
    ((0.271, 0.302), (0.269, 1.212)),
    ((0.271, 0.302), (1.811, 0.309)),
])
GOAL_RADIUS = 0.05
ACTION_SECONDS = 0.5
ACTION_RANGES = dict(freq=(0.5, 3.), amp=(10., 45.), phase=(30., 75.), bias=(-15., 15.))

HISTORY = 10
AMPLITUDE = ACTION_RANGES['amp'][1]  # deg
AMPLITUDE_RATE = 50.                 # deg/s
N_JOINTS = 8


def action_to_params(action):
    """CPG settings for an action, clipped to [-1, 1]."""
    return {name: (high + low) / 2 + (high - low) / 2 * a
            for (name, (low, high)), a in zip(ACTION_RANGES.items(), np.clip(action, -1, 1))}


def scale_position(xy):
    """Arena metres to about [-1, 1], with one scale for both axes."""
    return (np.asarray(xy) - ARENA_SIZE / 2) / (ARENA_SIZE.max() / 2)


class CPG:
    """Turns gait settings into servo angles, like training/gait/cpg.py."""
    DT, MU, A = 0.001, 10., 10.

    def __init__(self):
        couple = -np.diff(np.eye(N_JOINTS), axis=1)
        self.couple, self.pull = couple, -self.MU * (couple @ couple.T)
        self.reset()

    def reset(self):
        self.set_params(freq=0.5, amp=30., phase=45., bias=0.)
        self.phi = -np.arange(N_JOINTS) * np.deg2rad(self.phase)
        self.r, self.r_dot = np.zeros(N_JOINTS), np.zeros(N_JOINTS)
        self.offset = self.offset_dot = 0.

    def set_params(self, freq, amp, phase, bias):
        self.amp, self.phase, self.bias = float(amp), float(phase), float(bias)
        lag = np.full(N_JOINTS - 1, self.MU * np.deg2rad(self.phase))
        self.drive = 2 * np.pi * float(freq) + self.couple @ lag

    def angles(self):
        """Servo angles in degrees, head first."""
        return np.clip(self.r * np.sin(self.phi) + self.offset, -55., 55.)

    def advance(self, seconds):
        for _ in range(round(seconds / self.DT)):
            self.phi = self.phi + self.DT * (self.drive + self.pull @ self.phi)
            acc = self.A * (self.A / 4 * (self.amp - self.r) - self.r_dot)
            self.r = self.r + self.DT * self.r_dot
            self.r_dot = self.r_dot + self.DT * acc
            acc = self.A * (self.A / 4 * (self.bias - self.offset) - self.offset_dot)
            self.offset += self.DT * self.offset_dot
            self.offset_dot += self.DT * acc


class Policy:
    """A trained model with the memory it needs. Call reset before every run."""

    def __init__(self, path):
        self.model = SacActor(path)
        check_map(self.model)
        self.reset()

    def reset(self):
        self.points = None
        self.action = np.zeros(len(ACTION_RANGES))

    def observe(self, snake, cpg, goal):
        """What the model sees now. Remembers the position for the next observations."""
        if self.points is None:
            self.points = deque([snake.points] * (HISTORY + 1), maxlen=HISTORY + 1)
        else:
            self.points.append(snake.points)
        phase = np.mod(cpg.phi + np.pi, 2 * np.pi) - np.pi
        parts = (
            scale_position(self.points),
            snake.head,
            np.column_stack((phase / np.pi, cpg.r / AMPLITUDE, cpg.r_dot / AMPLITUDE_RATE)),
            self.action,
            scale_position(goal),
            scale_position(LINES),
        )
        return np.concatenate([np.ravel(part) for part in parts]).astype(np.float32)

    def decide(self, observation):
        """The next CPG settings."""
        self.action = np.clip(self.model(observation).astype(float), -1, 1)
        return action_to_params(self.action)


def check_map(model):
    """Refuse a model of another map: its positions would be scaled wrongly."""
    size = scale_position(LINES).size
    stored = model.last_training_obs()
    if stored is not None and not np.allclose(stored.reshape(-1, model.obs_dim)[:, -size:],
                                              scale_position(LINES).ravel(), atol=0.005):
        raise SystemExit('This model was trained on another map than LINES and ARENA_SIZE in inference/policy.py')


# ---------------------------------------------------------------- reading the .zip without torch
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
    """The deterministic actor of a Stable-Baselines3 .zip: tanh(mu(relu(W2 relu(W1 obs)))).

    Only the tensors are read: the unpickler allows nothing but the few names a state_dict needs."""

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
