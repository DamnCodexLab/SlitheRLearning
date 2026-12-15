"""Build the 234-value observation of the SAC policy (best_model.zip) from the
camera track, and print what the policy would command.

Observation (setup branch, training/envs/observation.py, HISTORY = 10):
    11 frames x 8 joints (x, y) in metres, oldest first, J1 (j01_V, head) first,
        one frame per 0.5 s action step
    8 x (angle deg, velocity deg/s, CPG phi rad, CPG r deg, CPG r_dot)
    goal (x, y) m
    4 lines (x1, y1, x2, y2) m          = the lines the model was trained with
                                          (read from the zip; else DEFAULT_LINES)
Arena cm / 100 = simulator metres (origin bottom-left, y up).

What comes from where:
    positions      camera (joint pivots J1..J8)
    joint angles   camera: angle between neighbouring modules, the sim's sign
                   (j_k = heading of the module ahead of it - heading of the one
                   behind, CCW positive). j01 uses the head direction; j08 the
                   tail tip and is the least reliable (very little green behind J8).
    velocities     camera: change of those angles over ~0.2 s
    phi, r, r_dot  our own copy of the CPG (training/gait/cpg.py), run with the
                   actions the policy gave. On the robot this is the CPG that
                   drives the servos, so it must be the same one.

    python -m inference.webcam.policy_obs --csv track.csv --goal 165 110        replay a log (dry run)
"""
from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np

from inference.webcam.policy_np import SacActor

HISTORY = 10
ACTION_DT = 0.5
N_JOINTS = 8
JOINT_LIMIT = 55.0          # deg, snake_8.xml range +-0.959931 rad
# setup branch af32e89+: idealised S5..S8 (the calibrated tape is a few cm off).
DEFAULT_LINES = np.array([
    ((0.300, 1.200), (1.750, 1.200)),
    ((1.400, 0.300), (1.400, 1.200)),
    ((0.300, 0.300), (0.300, 1.200)),
    ((0.300, 0.300), (1.400, 0.300)),
]).reshape(-1)


def model_lines(model) -> np.ndarray:
    """The 16 line values the model saw in training (all stored envs agree), else DEFAULT_LINES."""
    try:
        o = model.last_training_obs()
        o = o.reshape(-1, 234)[:, 218:]
        if np.allclose(o, o[0]):
            return o[0].astype(float)
    except Exception:
        pass
    return DEFAULT_LINES


def action_to_params(action) -> dict:
    f, a, p, b = np.clip(action, -1, 1)
    return dict(freq=0.65 + 0.35 * f, amp=27.5 + 17.5 * a, phase=52.5 + 22.5 * p, bias=15 * b)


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

    def set_params(self, freq, amp, phase, bias):
        self.freq, self.amp, self.phase, self.bias = map(float, (freq, amp, phase, bias))
        theta = np.full(self.n - 1, self.mu * np.deg2rad(self.phase))
        self.drive = 2 * np.pi * self.freq + self.B @ theta

    def angles(self) -> np.ndarray:
        """Servo commands in deg, J1 first."""
        return np.clip(self.r * np.sin(self.phi) + self.bias, -JOINT_LIMIT, JOINT_LIMIT)

    def advance(self, seconds: float):
        for _ in range(round(seconds / self.dt)):
            self.phi = self.phi + self.dt * (self.drive + self.A @ self.phi)
            acc = self.a * (self.a / 4 * (self.amp - self.r) - self.r_dot)
            self.r = self.r + self.dt * self.r_dot
            self.r_dot = self.r_dot + self.dt * acc


def _hdg(v) -> float:
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def joint_angles(points_cm: np.ndarray, head_dir_deg: float, tail_cm=None) -> np.ndarray:
    """Yaw angles j01..j08 (deg) from the joint pivots J1..J8 (arena cm, y up)."""
    P = np.asarray(points_cm, float)
    # heading of the module between J(k+1) and J(k), k = 1..7 (pointing to the head)
    mod = [_hdg(P[k - 1] - P[k]) for k in range(1, N_JOINTS)]
    out = np.zeros(N_JOINTS)
    out[0] = head_dir_deg - mod[0]                       # j01: head module vs module behind
    for k in range(2, N_JOINTS):                         # j02..j07
        out[k - 1] = mod[k - 2] - mod[k - 1]
    # Only a tail tip just behind J8 is the tail cap; farther out it is cable: then j08 = 0.
    if tail_cm is not None and 1.5 < np.linalg.norm(P[-1] - tail_cm) < 4.0:
        out[-1] = mod[-1] - _hdg(P[-1] - np.asarray(tail_cm, float))  # j08: vs the tail cap
    return np.clip(_wrap(out), -JOINT_LIMIT, JOINT_LIMIT)


class ObsBuilder:
    def __init__(self, goal_m, lines=DEFAULT_LINES, vel_window=0.2):
        self.goal = np.asarray(goal_m, float)
        self.lines = np.asarray(lines, float).reshape(-1)
        self.vel_window = vel_window
        self.cpg = CPG()
        self.positions: deque | None = None
        self._ang: deque = deque()              # (t, angles) for velocities

    def add_frame(self, t, points_cm, head_dir_deg, tail_cm=None):
        """Every camera frame: keeps angle history for the velocities."""
        ang = joint_angles(points_cm, head_dir_deg, tail_cm)
        self._ang.append((t, ang))
        while len(self._ang) > 2 and self._ang[1][0] <= t - self.vel_window:
            self._ang.popleft()
        self._last = (np.asarray(points_cm, float) / 100.0, ang)

    def velocities(self):
        (t0, a0), (t1, a1) = self._ang[0], self._ang[-1]
        return _wrap(a1 - a0) / (t1 - t0) if t1 > t0 else np.zeros(N_JOINTS)

    def observation(self) -> np.ndarray:
        """Call once per action step (every 0.5 s), after the latest add_frame."""
        xy, ang = self._last
        if self.positions is None:              # like env.reset: history = first frame
            self.positions = deque([xy] * (HISTORY + 1), maxlen=HISTORY + 1)
        else:
            self.positions.append(xy)
        state = np.column_stack((ang, self.velocities(), self.cpg.phi, self.cpg.r, self.cpg.r_dot))
        return np.concatenate((np.asarray(self.positions).ravel(), state.ravel(),
                               self.goal, self.lines)).astype(np.float32)

    def apply(self, action):
        """Set the CPG to the action and run it for one action step."""
        p = action_to_params(action)
        self.cpg.set_params(**p)
        self.cpg.advance(ACTION_DT)
        return p


def describe(obs: np.ndarray) -> str:
    st = obs[176:216].reshape(8, 5)
    np.set_printoptions(precision=2, suppress=True, linewidth=140)
    xy = np.asarray(obs[160:176], np.float64).reshape(8, 2).round(3)
    return (f"  J1..J8 now (m): {xy.tolist()}\n"
            f"  angle deg : {st[:, 0]}\n  vel deg/s : {st[:, 1]}\n"
            f"  phi rad   : {st[:, 2]}\n  r deg     : {st[:, 3]}\n  r_dot     : {st[:, 4]}\n"
            f"  goal (m)  : {obs[216:218]}")


def replay(csv_path, model, goal_m, start=None, verbose=1):
    rows = list(csv.DictReader(open(csv_path, newline="")))
    rows = [r for r in rows if r.get("j1_x") not in (None, "")]
    if start is not None:
        rows = [r for r in rows if float(r["t_s"]) >= start]
    if not rows:
        raise SystemExit("no rows with joints in the log")
    lines = model_lines(model)
    print("lines (m):", np.round(lines.reshape(4, 4), 3).tolist())
    b = ObsBuilder(goal_m, lines)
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
        dist = np.linalg.norm(pts[0] / 100 - b.goal)
        print(f"{t:7.2f} {r['state']:>7} {dist:10.2f} m | {' '.join(f'{v:+.2f}' for v in act):31} |"
              f" {p['freq']:6.2f} {p['amp']:8.1f} {p['phase']:9.1f} {p['bias']:9.1f}")
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="track.csv")
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "best_model.zip"))
    ap.add_argument("--goal", nargs=2, type=float, default=(165.0, 110.0), metavar=("X_CM", "Y_CM"),
                    help="goal in arena cm (training goals: x 155-175, y 100-120)")
    ap.add_argument("--start", type=float, help="first log time (s) to use")
    ap.add_argument("-v", "--verbose", action="count", default=1, help="-vv also prints every observation")
    args = ap.parse_args()
    model = SacActor(args.model)
    replay(args.csv, model, np.array(args.goal) / 100.0, args.start, args.verbose)


if __name__ == "__main__":
    main()
