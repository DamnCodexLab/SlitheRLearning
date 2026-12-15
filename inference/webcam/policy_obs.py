"""Build the observation of the SAC policy from the camera track, exactly as the
simulator does (training/envs/policy_io.py, snake_env.py), and print what the
policy would command.

Observation (224 values for 4 lines), every value scaled like training:
    11 frames x 8 joints (x, y), oldest first, J1 (j01_V, head) first,
        one frame per 0.5 s action step                       -> scale_position
    head direction (cos, sin)                                  unit vector
    8 x (CPG phase wrapped to [-pi, pi) / pi, r / 45, r_dot / 50)
    last action (4 values in [-1, 1]; zeros before the first step)
    goal (x, y)                                                -> scale_position
    lines (x1, y1, x2, y2) each                                -> scale_position
scale_position(xy) = (xy - centre) / (largest half-size), with the simulated
arena: 0..2.13 m x 0..1.50 m.

The simulated arena is the real one (training/envs/config.py), with the same
origin: x_sim = x_cm / 100, y_sim = y_cm / 100.

The lines given to the policy are the ones it was trained with (read from the zip;
else DEFAULT_LINES), not the tape as the camera sees it. A model trained on another
map is refused: its positions would be scaled wrongly.

What comes from where:
    positions, head    camera (joint pivots J1..J8, head direction)
    CPG state          our own copy of the CPG (training/gait/cpg.py), run with the
                       actions the policy gave. On the robot this is the CPG that
                       drives the servos, so it is the same one.
    last action        what the policy returned the step before

    python -m inference.webcam.policy_obs --csv track.csv             replay a log (dry run)
"""
from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np

from inference.webcam.policy_np import SacActor

HISTORY = 10
N_ACTIONS = 4
ACTION_DT = 0.5
N_JOINTS = 8
JOINT_LIMIT = 55.0          # deg, snake_8.xml range +-0.959931 rad
AMPLITUDE = 45.0            # deg, training/envs/policy_io.py
AMPLITUDE_RATE = 50.0       # deg/s
SIM_LOW = np.array([0.0, 0.0])
SIM_HIGH = np.array([2.13, 1.50])          # training/envs/config.py ARENA_SIZE
SIM_OFFSET_CM = np.array([0.0, 0.0])       # real cm - this = sim cm
# training/envs/config.py LINES (sim metres)
DEFAULT_LINES = np.array([
    ((0.269, 1.212), (2.130, 1.215)),
    ((1.811, 0.309), (1.821, 1.215)),
    ((0.271, 0.302), (0.269, 1.212)),
    ((0.271, 0.302), (1.811, 0.309)),
])
# Training goals (GOAL_BOX): x 193-213, y 100-120 cm.
DEFAULT_GOAL_CM = (203.0, 110.0)
INFERENCE_DIR = Path(__file__).resolve().parents[1]


def default_model() -> Path:
    """inference/best_model.zip, else the last best_model*.zip there (by name)."""
    p = INFERENCE_DIR / "best_model.zip"
    if p.exists():
        return p
    found = sorted(INFERENCE_DIR.glob("best_model*.zip"))
    return found[-1] if found else p


DEFAULT_MODEL = default_model()


def obs_size(n_lines: int) -> int:
    return (2 * (HISTORY + 1) + 3) * N_JOINTS + 2 + N_ACTIONS + 2 + 4 * n_lines


def scale_position(xy):
    """Simulator metres to about [-1, 1], one scale for both axes (as in training)."""
    return (np.asarray(xy, float) - (SIM_LOW + SIM_HIGH) / 2) / (np.max(SIM_HIGH - SIM_LOW) / 2)


def unscale_position(v):
    return np.asarray(v, float) * (np.max(SIM_HIGH - SIM_LOW) / 2) + (SIM_LOW + SIM_HIGH) / 2


def real_to_sim(cm, offset_cm=SIM_OFFSET_CM):
    """Real arena cm (origin bottom-left, y up) -> simulator metres."""
    return (np.asarray(cm, float) - offset_cm) / 100.0


def sim_to_real(m, offset_cm=SIM_OFFSET_CM):
    return np.asarray(m, float) * 100.0 + offset_cm


def model_lines(model) -> np.ndarray:
    """The lines (n, 2, 2) in sim metres the model saw in training (all stored envs
    agree), else DEFAULT_LINES. Raises ValueError for a model of another map."""
    n = (model.obs_dim - obs_size(0)) // 4
    if n != len(DEFAULT_LINES):
        raise ValueError(f"model wants {n} lines; DEFAULT_LINES has {len(DEFAULT_LINES)}")
    try:
        o = model.last_training_obs().reshape(-1, model.obs_dim)[:, obs_size(0):]
    except Exception:
        return DEFAULT_LINES.copy()
    if not np.allclose(o, o[0]):
        return DEFAULT_LINES.copy()
    lines = unscale_position(o[0].reshape(-1, 2)).reshape(n, 2, 2)
    if not np.allclose(lines, DEFAULT_LINES, atol=0.005):
        raise ValueError("this model was trained on another map than DEFAULT_LINES / SIM_HIGH "
                         "(training/envs/config.py); its positions would be scaled wrongly")
    return lines


def action_to_params(action) -> dict:
    """training/envs/policy_io.py action_to_params."""
    f, a, p, b = np.clip(action, -1, 1)
    return dict(freq=1.75 + 1.25 * f, amp=27.5 + 17.5 * a, phase=52.5 + 22.5 * p, bias=15 * b)


class CPG:
    """Same equations, defaults and Euler steps as training/gait/cpg.py."""

    def __init__(self, n=N_JOINTS, freq=0.5, amp=30., phase=45., bias=0.,
                 control_dt=0.02, dt=0.001, mu=10., a=10.):
        self.n, self.dt, self.mu, self.a, self.control_dt = n, dt, mu, a, control_dt
        self.B = -np.diff(np.eye(n), axis=1)
        self.A = -mu * (self.B @ self.B.T)
        self.idx = np.arange(n)
        self.defaults = dict(freq=freq, amp=amp, phase=phase, bias=bias)
        self.reset()

    def reset(self):
        self.set_params(**self.defaults)
        self.phi = -self.idx * np.deg2rad(self.phase)
        self.r = np.zeros(self.n)
        self.r_dot = np.zeros(self.n)
        self.offset = self.offset_dot = 0.0    # steering, follows bias as r follows amp

    def set_params(self, freq, amp, phase, bias):
        self.freq, self.amp, self.phase, self.bias = map(float, (freq, amp, phase, bias))
        theta = np.full(self.n - 1, self.mu * np.deg2rad(self.phase))
        self.drive = 2 * np.pi * self.freq + self.B @ theta

    def angles(self) -> np.ndarray:
        """Servo commands in deg, J1 first."""
        return np.clip(self.r * np.sin(self.phi) + self.offset, -JOINT_LIMIT, JOINT_LIMIT)

    def advance(self, seconds: float):
        for _ in range(round(seconds / self.dt)):
            self.phi = self.phi + self.dt * (self.drive + self.A @ self.phi)
            acc = self.a * (self.a / 4 * (self.amp - self.r) - self.r_dot)
            self.r = self.r + self.dt * self.r_dot
            self.r_dot = self.r_dot + self.dt * acc
            acc = self.a * (self.a / 4 * (self.bias - self.offset) - self.offset_dot)
            self.offset = self.offset + self.dt * self.offset_dot
            self.offset_dot = self.offset_dot + self.dt * acc


def _hdg(v) -> float:
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def joint_angles(points_cm: np.ndarray, head_dir_deg: float, tail_cm=None) -> np.ndarray:
    """Yaw angles j01..j08 (deg) from the joint pivots J1..J8 (arena cm, y up).
    Not part of the observation any more; logged to compare with the commands."""
    P = np.asarray(points_cm, float)
    mod = [_hdg(P[k - 1] - P[k]) for k in range(1, N_JOINTS)]
    out = np.zeros(N_JOINTS)
    out[0] = head_dir_deg - mod[0]
    for k in range(2, N_JOINTS):
        out[k - 1] = mod[k - 2] - mod[k - 1]
    if tail_cm is not None and 1.5 < np.linalg.norm(P[-1] - tail_cm) < 4.0:
        out[-1] = mod[-1] - _hdg(P[-1] - np.asarray(tail_cm, float))
    return np.clip(_wrap(out), -JOINT_LIMIT, JOINT_LIMIT)


class ObsBuilder:
    def __init__(self, goal_m, lines=DEFAULT_LINES, offset_cm=SIM_OFFSET_CM):
        self.goal = np.asarray(goal_m, float)          # sim metres
        self.lines = np.asarray(lines, float).reshape(-1, 2, 2)
        self.offset_cm = np.asarray(offset_cm, float)
        self.cpg = CPG()
        self.reset()

    def reset(self):
        """Like env.reset: CPG to its defaults, no action yet, history from the next frame."""
        self.cpg.reset()
        self.action = np.zeros(N_ACTIONS)
        self.positions: deque | None = None
        self._last = None

    def add_frame(self, t, points_cm, head_dir_deg, tail_cm=None):
        """Every camera frame (arena cm, head direction in deg CCW from +x)."""
        h = np.radians(head_dir_deg)
        self._last = (real_to_sim(points_cm, self.offset_cm), np.array([np.cos(h), np.sin(h)]),
                      joint_angles(points_cm, head_dir_deg, tail_cm))

    @property
    def last_angles(self):
        return None if self._last is None else self._last[2]

    def observation(self) -> np.ndarray:
        """Call once per action step (every 0.5 s), after the latest add_frame."""
        xy, head, _ = self._last
        if self.positions is None:
            self.positions = deque([xy] * (HISTORY + 1), maxlen=HISTORY + 1)
        else:
            self.positions.append(xy)
        c = self.cpg
        phase = np.mod(c.phi + np.pi, 2 * np.pi) - np.pi
        state = np.column_stack((phase / np.pi, c.r / AMPLITUDE, c.r_dot / AMPLITUDE_RATE))
        return np.concatenate((
            scale_position(np.asarray(self.positions)).ravel(), head, state.ravel(), self.action,
            scale_position(self.goal), scale_position(self.lines.reshape(-1, 2)).ravel(),
        )).astype(np.float32)

    def set_action(self, action) -> dict:
        """The policy's action: new CPG settings; it is also the next observation's 'last action'."""
        self.action = np.clip(np.asarray(action, float), -1.0, 1.0)
        p = action_to_params(self.action)
        self.cpg.set_params(**p)
        return p

    def apply(self, action) -> dict:
        """set_action, then run the CPG for one action step (offline replay)."""
        p = self.set_action(action)
        self.cpg.advance(ACTION_DT)
        return p


def describe(obs: np.ndarray) -> str:
    np.set_printoptions(precision=2, suppress=True, linewidth=140)
    k = 2 * (HISTORY + 1) * N_JOINTS
    xy = unscale_position(np.asarray(obs[k - 16:k], float).reshape(8, 2))
    st = obs[k + 2:k + 26].reshape(8, 3)
    return (f"  J1..J8 now (sim m): {xy.round(3).tolist()}\n"
            f"  head (cos, sin): {obs[k:k + 2]}\n"
            f"  phase/pi  : {st[:, 0]}\n  r/45      : {st[:, 1]}\n  r_dot/50  : {st[:, 2]}\n"
            f"  last action: {obs[k + 26:k + 30]}\n"
            f"  goal (sim m): {unscale_position(obs[k + 30:k + 32]).round(3)}")


def replay(csv_path, model, goal_cm, start=None, verbose=1):
    rows = list(csv.DictReader(open(csv_path, newline="")))
    rows = [r for r in rows if r.get("j1_x") not in (None, "")]
    if start is not None:
        rows = [r for r in rows if float(r["t_s"]) >= start]
    if not rows:
        raise SystemExit("no rows with joints in the log")
    lines = model_lines(model)
    print("lines (sim m):", np.round(lines.reshape(-1, 4), 3).tolist())
    b = ObsBuilder(real_to_sim(goal_cm), lines)
    t_next = float(rows[0]["t_s"])
    print(f"{'t (s)':>7} {'state':>7} {'dist to goal':>12} | {'action':^31} | freq Hz  amp deg  phase deg  bias deg")
    for r in rows:
        t = float(r["t_s"])
        pts = np.array([[float(r[f"j{i}_x"]), float(r[f"j{i}_y"])] for i in range(1, 9)])
        b.add_frame(t, pts, float(r["head_dir_deg"]), (float(r["tail_x"]), float(r["tail_y"])))
        if t + 1e-9 < t_next:
            continue
        t_next += ACTION_DT
        obs = b.observation()
        act = model(obs)
        if verbose > 1:
            print(describe(obs))
        p = b.apply(act)
        dist = np.linalg.norm(pts[0] - np.asarray(goal_cm)) / 100
        print(f"{t:7.2f} {r['state']:>7} {dist:10.2f} m | {' '.join(f'{v:+.2f}' for v in act):31} |"
              f" {p['freq']:6.2f} {p['amp']:8.1f} {p['phase']:9.1f} {p['bias']:9.1f}")
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="track.csv")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--goal", nargs=2, type=float, default=DEFAULT_GOAL_CM, metavar=("X_CM", "Y_CM"),
                    help="goal in real arena cm (training goals: x 193-213, y 100-120)")
    ap.add_argument("--start", type=float, help="first log time (s) to use")
    ap.add_argument("-v", "--verbose", action="count", default=1, help="-vv also prints every observation")
    args = ap.parse_args()
    model = SacActor(args.model)
    replay(args.csv, model, np.array(args.goal), args.start, args.verbose)


if __name__ == "__main__":
    main()
