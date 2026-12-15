"""Recorded runs: logs of one experiment folder -> arrays on a common clock.

Timing (all on the PC perf_counter clock of the run):
  command time   board receive time from acks.csv mapped through sync.csv,
                 or t_send + half the ping round trip when acks are missing.
  frame time     t_grab. The camera latency is not measured, so frames show the robot slightly
                 earlier than their time stamp (see README, limitations).
Positions are arena homography coordinates (floor plane, no parallax correction).
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .common import load_yaml, read_csv
from .hardware.serial_bridge import fit_clock


@dataclass
class Run:
    name: str
    t_cmd: np.ndarray            # (K,) s, effective command times at the board
    cmd: np.ndarray              # (K, 8) deg, logical commands, MuJoCo order
    t: np.ndarray                # (F,) s, frame exposure times of valid frames
    points: np.ndarray           # (F, 8, 2) m, tracker joint pivots J1 = head, floor-plane XY
    init: dict                   # t0, xy, yaw, q (rad)
    gait: dict = field(default_factory=dict)
    split: str = 'calibration'
    meta: dict = field(default_factory=dict)
    t_go: float = 0.             # first non-zero command


def command_times(run_dir):
    """Board receive time of every command on the PC clock, and how it was obtained."""
    run_dir = Path(run_dir)
    cmds = read_csv(run_dir / 'commands.csv')
    t_send = cmds['t_send']
    acks = read_csv(run_dir / 'acks.csv') if (run_dir / 'acks.csv').exists() else {}
    sync = read_csv(run_dir / 'sync.csv') if (run_dir / 'sync.csv').exists() else {}
    if sync and len(sync.get('seq', [])) >= 3:
        to_pc, info = fit_clock(sync)
        one_way = info['rtt_min_s'] / 2
        if acks and len(acks['seq']):
            rx = dict(zip(acks['seq'].astype(int), to_pc(acks['arduino_rx_us'])))
            t = np.array([rx.get(int(s), np.nan) for s in cmds['seq']])
            missing = ~np.isfinite(t)
            t[missing] = t_send[missing] + one_way
            # A board time before the PC sent the command means the clock map is off.
            if np.nanmedian(t - t_send) < -0.002:
                return t_send + one_way, cmds, dict(info, method='send+rtt/2 (ack clock inconsistent)')
            return t, cmds, dict(info, method='ack', acks_missing=int(missing.sum()))
        return t_send + one_way, cmds, dict(info, method='send+rtt/2')
    return t_send.copy(), cmds, {'method': 'send (no sync)'}


def load_track(run_dir, states=('ok',)):
    """Valid frames: times and tracker points in metres."""
    tr = read_csv(Path(run_dir) / 'track.csv')
    state = tr['state']
    pts = np.stack([np.column_stack([tr[f'j{i}_x'], tr[f'j{i}_y']]) for i in range(1, 9)], axis=1)
    good = np.isin(state, states) & np.all(np.isfinite(pts.reshape(len(pts), -1)), axis=1)
    return tr['t'][good], pts[good] / 100., {'frames': len(state), 'valid': int(good.sum())}


def fix_flips(points):
    """Keep J1 on the same end as in the previous frame (tracker head/tail swaps)."""
    pts = points.copy()
    flips = 0
    for i in range(1, len(pts)):
        keep = np.linalg.norm(pts[i] - pts[i - 1], axis=1).sum()
        swap = np.linalg.norm(pts[i][::-1] - pts[i - 1], axis=1).sum()
        if swap < keep:
            pts[i] = pts[i][::-1]
            flips += 1
    return pts, flips


def load_run(run_dir, replayer, static_s=None):
    """A recorded CPG run, ready for simulation.

    The root pose is fitted to the mean tracker points of the static window,
    with the joint angles the replayer's current command parameters give."""
    run_dir = Path(run_dir)
    meta = load_yaml(run_dir / 'meta.yaml')
    t_cmd, cmds, clock = command_times(run_dir)
    cmd = np.column_stack([cmds[f'cmd_j{i:02d}'] for i in range(1, 9)])
    t, pts, track = load_track(run_dir)
    pts, flips = fix_flips(pts)
    moving = np.flatnonzero(np.any(np.abs(cmd) > 1e-9, axis=1))
    t_go = float(t_cmd[moving[0]]) if len(moving) else float(t_cmd[0])
    static_s = static_s or meta.get('static_s', 2.)
    window = (t > t_go - static_s + 0.3) & (t < t_go - 0.05)
    if window.sum() < 3:
        raise ValueError(f'{run_dir.name}: fewer than 3 tracked frames before the gait starts')
    t0 = t_go - 0.2
    # The servos hold their start targets during the static window.
    q0 = replayer.targets(t_cmd, cmd, [t0])[0]
    xy, yaw, rms = replayer.fit_pose(pts[window].mean(0), q0)
    keep = t >= t0
    end = meta.get('t_end')
    if end is not None:
        keep &= t <= end
    meta.update(clock=clock, track=dict(track, flips_fixed=flips), init_fit_rms_m=rms)
    return Run(run_dir.name, t_cmd, cmd, t[keep], pts[keep],
               {'t0': t0, 'xy': xy, 'yaw': yaw},
               meta.get('gait', {}), meta.get('split', 'calibration'), meta, t_go)


def heading_of(points):
    d = points[..., 0, :] - points[..., -1, :]
    return np.unwrap(np.arctan2(d[..., 1], d[..., 0]))
