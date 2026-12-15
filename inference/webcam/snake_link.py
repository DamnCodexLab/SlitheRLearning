"""Closed loop on the real snake: camera track -> policy -> CPG -> servos.

arena_warp.py --policy uses this; on its own it checks the wiring:

    python -m inference.webcam.snake_link COM3 --test        one joint at a time to +20 deg, then -20
    python -m inference.webcam.snake_link COM3 --wave        the CPG with fixed settings, no camera/policy

Timing, as in the simulator (training/envs/snake_env.py):
  * every ACTION_DT (0.5 s): observation from the latest camera frame and the CPG state
    -> policy action -> new CPG settings
  * a thread runs the CPG in real time and sends the 8 angles at 50 Hz
    (inference/arduino/policy_servo receives them).

Every run writes a folder runs_real/<time>/ for debugging:
    config.json      model, goal, lines, port, settings
    decisions.csv    one row per policy step: what the camera saw, the joint angles it
                     measured (for comparison only), the action and the CPG settings
    obs.npy          the exact observations given to the policy (one per step, policy_obs.py)
    commands.csv     every frame sent to the Arduino (50 Hz): angles and CPG phase/amplitude
    arduino.log      everything the Arduino printed, with PC time
    events.log       start / stop and why, serial errors, timing warnings
    arena.mp4        the arena window as shown (written by arena_warp)
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
import threading
import time
from pathlib import Path

import numpy as np

from inference.webcam.policy_np import SacActor
from inference.webcam.policy_obs import (ACTION_DT, CPG, DEFAULT_GOAL_CM, DEFAULT_MODEL, SIM_HIGH, SIM_LOW,
                                         SIM_OFFSET_CM, ObsBuilder, model_lines, real_to_sim)

SEND_HZ = 50
RUNS_DIR = Path(__file__).with_name("runs_real")


# ---------------------------------------------------------------- serial
def angle_frame(deg, seq: int | None = None) -> bytes:
    """policy_servo.ino frame for j01..j08 (deg). With seq the board acknowledges it
    ("K <seq> <micros> <clamped>"), which sysid uses to time the commands."""
    v = np.clip(np.round(np.asarray(deg, float) * 100), -32768, 32767).astype("<i2")
    if seq is None:
        head, body = b"\xA5\x5A", v.tobytes()
    else:
        head, body = b"\xA5\x5B", struct.pack("<H", seq & 0xFFFF) + v.tobytes()
    return head + body + bytes([sum(body) & 0xFF])


def ping_frame(seq: int) -> bytes:
    """policy_servo.ino ping; the board replies "Q <seq> <micros>"."""
    body = struct.pack("<H", seq & 0xFFFF)
    return b"\xA5\x50" + body + bytes([sum(body) & 0xFF])


class SerialLink:
    """Sends j01..j08 (deg, simulation order and sign) to policy_servo.ino."""

    def __init__(self, port, baud: int = 115200, on_line=None):
        """port: a port name, or an open serial-like object (sysid's fake board)."""
        self.on_line = on_line or (lambda t, s: None)
        self._buf = b""
        if isinstance(port, str):
            import serial                  # pyserial
            self.ser = serial.Serial(port, baud, timeout=0)
            time.sleep(2.0)                # the Mega resets when the port opens
        else:
            self.ser = port
        self.poll()

    def send(self, deg, seq: int | None = None) -> None:
        self.ser.write(angle_frame(deg, seq))

    def ping(self, seq: int) -> None:
        self.ser.write(ping_frame(seq))

    def poll(self) -> None:
        """Read what the Arduino printed (ok/bad counters) and hand over each line."""
        data = self.ser.read(self.ser.in_waiting or 0)
        if not data:
            return
        self._buf += data
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            self.on_line(time.perf_counter(), line.decode(errors="replace").strip())

    def close(self) -> None:
        try:
            self.send(np.zeros(8))
            self.ser.close()
        except Exception:
            pass


# ---------------------------------------------------------------- run log
class RunLog:
    def __init__(self, config: dict, root: Path = RUNS_DIR):
        self.dir = root / time.strftime("%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        self.t0 = time.perf_counter()
        self._lock = threading.Lock()
        j = [f"j{i}" for i in range(1, 9)]
        self.dec = self._csv("decisions.csv",
                             ["t", "step", "track_state", "track_age_s", "dist_goal_m", "center_x", "center_y",
                              "head_dir_deg"] + [f"{a}_{c}" for a in j for c in "xy"]
                             + [f"ang_{a}" for a in j]
                             + ["phi_j1", "r_j1", "rdot_j1",
                                "a_freq", "a_amp", "a_phase", "a_bias",
                                "freq_hz", "amp_deg", "phase_deg", "bias_deg", "policy_ms", "late_ms"])
        self.cmd = self._csv("commands.csv", ["t"] + [f"cmd_{a}" for a in j] + ["phi_j1", "r_j1", "running"])
        self.ard = open(self.dir / "arduino.log", "w", buffering=1)
        self.ev = open(self.dir / "events.log", "w", buffering=1)
        self.obs: list[np.ndarray] = []

    def _csv(self, name, header):
        f = open(self.dir / name, "w", newline="", buffering=1)
        w = csv.writer(f)
        w.writerow(header)
        return f, w

    def t(self, at=None) -> float:
        return (at if at is not None else time.perf_counter()) - self.t0

    def event(self, msg: str) -> None:
        line = f"{self.t():9.3f}  {msg}"
        print("[snake]", msg)
        with self._lock:
            self.ev.write(line + "\n")

    def arduino(self, at: float, line: str) -> None:
        with self._lock:
            self.ard.write(f"{self.t(at):9.3f}  {line}\n")

    def decision(self, row: list, obs: np.ndarray) -> None:
        with self._lock:
            self.dec[1].writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])
            self.obs.append(np.asarray(obs, np.float32))

    def command(self, at: float, angles, phi, r, running: bool) -> None:
        with self._lock:
            self.cmd[1].writerow([f"{self.t(at):.4f}"] + [f"{a:.2f}" for a in angles]
                                 + [f"{phi:.4f}", f"{r:.3f}", int(running)])

    def close(self) -> None:
        with self._lock:
            if self.obs:
                np.save(self.dir / "obs.npy", np.stack(self.obs))
            for f in (self.dec[0], self.cmd[0], self.ard, self.ev):
                f.close()
        print(f"[snake] run log: {self.dir}")


# ---------------------------------------------------------------- controller
class PolicyController:
    """Feed it every tracker frame with on_frame(); toggle with start() / stop()."""

    def __init__(self, model_path=DEFAULT_MODEL, goal_cm=DEFAULT_GOAL_CM, port: str | None = None,
                 arena_cm=(213.0, 150.0), goal_radius_cm=5.0, lost_s=1.0, margin_cm=2.0,
                 sim_offset_cm=SIM_OFFSET_CM):
        self.actor = SacActor(model_path)
        self.lines = model_lines(self.actor)
        self.sim_offset_cm = np.asarray(sim_offset_cm, float)
        self.goal_cm = np.asarray(goal_cm, float)
        self.arena_cm = np.asarray(arena_cm, float)
        self.goal_radius_cm, self.lost_s, self.margin_cm = goal_radius_cm, lost_s, margin_cm
        self.log = RunLog(dict(model=str(model_path), goal_cm=list(goal_cm), lines_m=self.lines.tolist(),
                               port=port, action_dt=ACTION_DT, send_hz=SEND_HZ,
                               goal_radius_cm=goal_radius_cm, lost_s=lost_s, margin_cm=margin_cm,
                               sim_offset_cm=self.sim_offset_cm.tolist(), obs_dim=self.actor.obs_dim,
                               net=[w.shape for w, _ in self.actor.layers]))
        self.link = SerialLink(port, on_line=self.log.arduino) if port else None
        if not port:
            self.log.event("no serial port: dry run (angles are computed and logged, not sent)")
        self.b = ObsBuilder(real_to_sim(self.goal_cm, self.sim_offset_cm), self.lines, self.sim_offset_cm)
        self.lock = threading.Lock()
        self.running = False
        self.params = None
        self.action = None
        self.status = "stopped"
        self.step = 0
        self._t_next = 0.0
        self._t_seen = -1e9
        self._have_frame = False
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # -- control
    def start(self) -> None:
        if not self._have_frame:
            self.log.event("start refused: no snake seen yet")
            return
        with self.lock:
            self.b.reset()                 # CPG defaults, no last action, history from the current pose
            self.running, self.step = True, 0
            self._t_next = time.perf_counter()
            self._t_cpg = time.perf_counter()
            self.status = "running"
        self.log.event(f"START  goal {self.goal_cm.tolist()} cm")

    def stop(self, why: str = "key") -> None:
        if self.running:
            self.log.event(f"STOP ({why}) after {self.step} steps")
        with self.lock:
            self.running = False
            self.status = f"stopped: {why}"

    def toggle(self) -> None:
        self.stop() if self.running else self.start()

    def set_goal(self, goal_cm) -> None:
        self.goal_cm = np.asarray(goal_cm, float)
        self.b.goal = real_to_sim(self.goal_cm, self.sim_offset_cm)
        self.log.event(f"goal set to {self.goal_cm.round(1).tolist()} cm")

    # -- camera side (main thread)
    def on_frame(self, now: float, state: str | None, points_cm=None, head_dir_deg=None,
                 tail_cm=None, center_cm=None) -> None:
        """state: 'ok' / 'partial' / 'hidden' / None (not found). Points in arena cm."""
        if state in ("ok", "partial") and points_cm is not None:
            with self.lock:
                self.b.add_frame(now, points_cm, head_dir_deg, tail_cm)
            self._t_seen, self._have_frame = now, True
            self._last = (state, np.asarray(points_cm, float), float(head_dir_deg),
                          None if center_cm is None else np.asarray(center_cm, float))
        if not self.running:
            return
        if now - self._t_seen > self.lost_s:
            self.stop(f"snake not seen for {now - self._t_seen:.1f} s")
            return
        pts = self._last[1]
        d_goal = float(np.linalg.norm(pts[0] - self.goal_cm))
        if d_goal <= self.goal_radius_cm:
            self.stop(f"goal reached ({d_goal:.1f} cm)")
            return
        lo, hi = self.margin_cm, self.arena_cm - self.margin_cm
        if np.any(pts < lo) or np.any(pts > hi):
            self.stop("snake at the arena border")
            return
        sim = real_to_sim(pts, self.sim_offset_cm)
        if np.any(sim < SIM_LOW) or np.any(sim > SIM_HIGH):
            self.stop(f"snake outside the simulated arena (real x < {self.sim_offset_cm[0]:.0f} cm)")
            return
        if now < self._t_next:
            return
        late = (now - self._t_next) * 1000
        self._t_next += ACTION_DT
        if now > self._t_next:                        # fell behind (slow frame): resync
            self.log.event(f"policy step {self.step} late by {late:.0f} ms")
            self._t_next = now + ACTION_DT
        self._decide(now, d_goal, late)

    def _decide(self, now: float, d_goal: float, late_ms: float) -> None:
        state, pts, hd, center = self._last
        with self.lock:
            obs = self.b.observation()
            t1 = time.perf_counter()
            act = self.actor(obs)
            pms = (time.perf_counter() - t1) * 1000
            p = self.b.set_action(act)
            ang = self.b.last_angles
            if self.step == 0:              # as in the simulator, the CPG starts with the first action
                self._t_cpg = time.perf_counter()
            phi, r, rd = self.b.cpg.phi[0], self.b.cpg.r[0], self.b.cpg.r_dot[0]
        self.action, self.params = act, p
        c = center if center is not None else pts.mean(axis=0)
        self.log.decision([self.log.t(now), self.step, state, round(now - self._t_seen, 3), d_goal / 100,
                           float(c[0]), float(c[1]), hd] + [float(v) for v in pts.ravel()]
                          + [float(v) for v in ang]
                          + [float(phi), float(r), float(rd)] + [float(v) for v in act]
                          + [p["freq"], p["amp"], p["phase"], p["bias"], pms, late_ms], obs)
        self.step += 1

    # -- CPG + serial thread
    def _loop(self) -> None:
        period = 1.0 / SEND_HZ
        t_next = time.perf_counter()
        sent_zero = False
        while not self._stop_evt.is_set():
            t_next += period
            now = time.perf_counter()
            with self.lock:
                if self.running and self.step > 0:
                    steps = round((now - self._t_cpg) / self.b.cpg.dt)
                    if steps > 0:
                        self.b.cpg.advance(steps * self.b.cpg.dt)
                        self._t_cpg += steps * self.b.cpg.dt
                    ang = self.b.cpg.angles()
                    phi, r = self.b.cpg.phi[0], self.b.cpg.r[0]
                else:
                    ang, phi, r = np.zeros(8), 0.0, 0.0
                running = self.running
            if running or not sent_zero:
                try:
                    if self.link:
                        self.link.send(ang)
                except Exception as e:             # unplugged cable etc.
                    self.log.event(f"serial error: {e}")
                    self.stop("serial error")
                self.log.command(now, ang, phi, r, running)
                sent_zero = not running            # stopped: send straight once, then let the
                                                   # Arduino timeout keep it there
            if self.link:
                try:
                    self.link.poll()
                except Exception:
                    pass
            dt = t_next - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            elif dt < -0.2:
                t_next = time.perf_counter()       # way behind (PC busy): do not burst

    def draw(self, img, conv) -> None:
        """Goal circle and status text on the arena view (conv = PxToReal)."""
        import cv2
        g = conv.to_px(self.goal_cm[None])[0].astype(int)
        rad = max(3, int(self.goal_radius_cm / conv.scale))
        col = (0, 200, 0) if self.running else (0, 0, 255)
        cv2.circle(img, tuple(g), rad, col, 2, cv2.LINE_AA)
        cv2.drawMarker(img, tuple(g), col, cv2.MARKER_CROSS, 12, 2)
        # left edge of the simulated arena (the policy knows nothing left of it)
        x0 = float(self.sim_offset_cm[0])
        a, b = conv.to_px(np.array([[x0, 0.0], [x0, float(self.arena_cm[1])]])).astype(int)
        cv2.line(img, tuple(a), tuple(b), (0, 140, 255), 1, cv2.LINE_AA)
        txt = f"policy {'RUN' if self.running else 'STOP'}  step {self.step}"
        if self.params and self.running:
            p = self.params
            txt += f"  f {p['freq']:.2f}Hz A {p['amp']:.0f} ph {p['phase']:.0f} b {p['bias']:+.0f}"
        elif not self.running:
            txt += f"  ({self.status}; g = go)"
        h = img.shape[0]
        cv2.putText(img, txt, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)

    def close(self) -> None:
        self.stop("quit")
        self._stop_evt.set()
        self._thread.join(timeout=1.0)
        if self.link:
            self.link.close()
        self.log.close()


# ---------------------------------------------------------------- wiring checks
def _test_joints(port: str) -> None:
    link = SerialLink(port, on_line=lambda t, s: print("  arduino:", s))
    print("Each joint goes to +20 deg for 1.5 s, then -20. Expected for +20: the module on the\n"
          "HEAD side of that joint turns LEFT (counter-clockwise seen from above).\n"
          "If one turns right, set SIGN[...] = -1 for that servo in policy_servo.ino.")
    try:
        for j in range(8):
            for a in (20.0, -20.0, 0.0):
                print(f"j{j + 1:02d} (pin {2 + j}) -> {a:+.0f} deg")
                t_end = time.perf_counter() + 1.5
                while time.perf_counter() < t_end:
                    v = np.zeros(8); v[j] = a
                    link.send(v); link.poll(); time.sleep(0.02)
    finally:
        link.close()


def _wave(port: str, secs: float, freq: float, amp: float, phase: float, bias: float) -> None:
    link = SerialLink(port, on_line=lambda t, s: print("  arduino:", s))
    cpg = CPG()
    cpg.set_params(freq=freq, amp=amp, phase=phase, bias=bias)
    print(f"CPG wave {secs:.0f} s: freq {freq} Hz, amp {amp} deg, phase {phase} deg, bias {bias} deg")
    try:
        t0 = time.perf_counter(); t = t0
        while t - t0 < secs:
            time.sleep(0.02)
            now = time.perf_counter(); cpg.advance(now - t); t = now
            link.send(cpg.angles()); link.poll()
    finally:
        link.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", help="serial port of the Mega, e.g. COM3")
    ap.add_argument("--test", action="store_true", help="move one joint at a time (sign check)")
    ap.add_argument("--wave", action="store_true", help="run the CPG with fixed settings")
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--freq", type=float, default=0.5)
    ap.add_argument("--amp", type=float, default=20.0)
    ap.add_argument("--phase", type=float, default=45.0)
    ap.add_argument("--bias", type=float, default=0.0)
    a = ap.parse_args()
    if a.test:
        _test_joints(a.port)
    elif a.wave:
        _wave(a.port, a.secs, a.freq, a.amp, a.phase, a.bias)
    else:
        ap.error("choose --test or --wave (the closed loop runs from arena_warp.py --policy)")


if __name__ == "__main__":
    main()
