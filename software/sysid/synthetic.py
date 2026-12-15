"""Synthetic recordings in the same format as real runs, for rehearsing the pipeline and tests.

    python -m sysid.synthetic session --out /tmp/syn --ids C00,C05,C18 --params wheel_mu=0.6,wheel_crr=0.03
    python -m sysid.synthetic static --out /tmp/syn

The video is drawn from a MuJoCo rollout (green ribs, grey couplers, a thin tether at the
tail) on a taped floor, so the real SnakeTracker runs on it. Every meta.yaml says
synthetic: true. Never write these into sysid/data next to real experiments.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .common import CsvLog, N_JOINTS, save_yaml

W, H = 640, 480
CORNERS = [[40., 30.], [600., 30.], [600., 450.], [40., 450.]]   # TL, TR, BR, BL camera pixels
REAL = (213., 150.)                  # arena size (cm), as webcam/arena_warp.py REAL_SIZE
RIB = (-0.005, 0.0225, 0.0246)       # x from, x to, half width (m), make_description rib box
COUPLER = (0.0172, 0.0487, 0.0059)


def to_px(xy_m):
    xy = np.asarray(xy_m) * 100
    return np.column_stack([40 + xy[..., 0] / REAL[0] * 560, 450 - xy[..., 1] / REAL[1] * 420]).reshape(np.shape(xy))


def background(rng):
    import cv2
    img = np.full((H, W, 3), 205, np.uint8)
    q = np.array(CORNERS, np.int32)
    cv2.polylines(img, [q], True, (25, 25, 25), 5)
    return img


def draw(img, poly, axes, rng, noise=3.):
    """poly: head tip, m08..m01 origins, tail tip (m). axes: module x axes m01..m08."""
    import cv2
    origins = poly[1:N_JOINTS + 1][::-1]            # m01..m08
    out = img.copy()
    for o, a in zip(origins, axes):
        n = np.array([-a[1], a[0]])
        for (x0, x1, hw), color in ((COUPLER, (70, 70, 70)), (RIB, (60, 170, 60))):
            box = np.array([o + a * x0 + n * hw, o + a * x1 + n * hw, o + a * x1 - n * hw, o + a * x0 - n * hw])
            cv2.fillPoly(out, [np.rint(to_px(box)).astype(np.int32)], color, cv2.LINE_AA)
    tail, d = poly[-1], poly[-1] - poly[-2]
    d = d / max(np.linalg.norm(d), 1e-9)
    # Dark bare wire at the tail, then the green sheath (what SnakeTracker._cable_side expects).
    cable = np.array([tail + d * s + np.array([-d[1], d[0]]) * 0.03 * np.sin(s * 12) for s in np.linspace(0, 0.3, 30)])
    px = np.rint(to_px(cable)).astype(np.int32)
    cv2.polylines(out, [px[:6]], False, (40, 40, 40), 1)
    cv2.polylines(out, [px[5:]], False, (50, 150, 50), 2)
    out = out.astype(float) + rng.normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def write_calibration(run):
    (Path(run) / 'arena_calib.json').write_text(json.dumps(
        {'saved': 'synthetic', 'corners': CORNERS, 'real': list(REAL), 'segments': []}), encoding='utf-8')


class FakeClock:
    """Arduino micros(): offset and drift relative to the PC clock."""

    def __init__(self, offset=5.0, drift_ppm=40.):
        self.offset, self.k = offset, 1 + drift_ppm * 1e-6

    def __call__(self, t):
        return np.rint((np.asarray(t) * self.k + self.offset) * 1e6).astype(np.int64) % 2 ** 32


def record(run, t_cmd, cmd, replayer, init, duration, rng, fps=30., latency=0., meta=None):
    import cv2
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    write_calibration(run)
    clock = FakeClock()
    log = CsvLog(run / 'commands.csv', ['seq', 't_send'] + [f'cmd_j{i:02d}' for i in range(1, 9)]
                 + [f'us_s{k}' for k in range(N_JOINTS)])
    acks = CsvLog(run / 'acks.csv', ['seq', 't_recv', 'arduino_rx_us', 'arduino_wr_us', 'clamped'])
    t_send = t_cmd + rng.uniform(0, 0.001, len(t_cmd))
    one_way = 0.0012
    for k, (t, c) in enumerate(zip(t_send, cmd)):
        log.write([k + 100, float(t)] + [float(v) for v in c] + [int(1500 + 10 * v) for v in c[::-1]])
        rx = clock(t + one_way)
        acks.write([k + 100, float(t + 2 * one_way + 0.0002), int(rx), int(rx + 150), 0])
    log.close()
    acks.close()
    sync = CsvLog(run / 'sync.csv', ['seq', 't_send', 't_recv', 'arduino_us'])
    for k, t in enumerate(np.concatenate([np.linspace(-0.4, -0.1, 10), np.linspace(duration + 0.1, duration + 0.4, 10)])):
        rtt = 2 * one_way + rng.exponential(0.0005)
        sync.write([k + 1, float(t), float(t + rtt), int(clock(t + rtt / 2))])
    sync.close()
    n = int(duration * fps)
    t_grab = np.sort(np.arange(n) / fps + rng.uniform(0, 0.004, n))
    shown = t_grab - latency
    sel = shown >= init['t0']
    out = replayer.rollout(t_cmd + one_way, cmd, shown[sel], init)
    frames = CsvLog(run / 'frames.csv', ['frame', 't_grab', 't_request', 'cap_msec'])
    video = cv2.VideoWriter(str(run / 'video.avi'), cv2.VideoWriter_fourcc(*'MJPG'), fps, (W, H))
    bg = background(rng)
    j = 0
    first = None
    for i, t in enumerate(t_grab):
        if sel[i]:
            img = draw(bg, out['polyline'][j], out['module_axes'][j], rng)
            first = img if first is None else first
            j += 1
        else:   # before the simulated start the robot sits in its initial pose
            replayer.place(init['xy'], init['yaw'], replayer.targets(t_cmd, cmd, [init['t0']])[0])
            img = draw(bg, replayer.polyline(), replayer.d.xmat[replayer.bodies].reshape(-1, 3, 3)[:, :2, 0], rng)
        video.write(img)
        frames.write([i, float(t), float(t - 0.01), float(t * 1000)])
    video.release()
    frames.close()
    # Ground truth for checks: frame index, head tip, j01..j08 (m08..m01 origins), tail tip (m).
    np.savez(run / 'truth.npz', frame=np.flatnonzero(sel), t=shown[sel], polyline=out['polyline'],
             points=out['points'])
    save_yaml(run / 'meta.yaml', dict(meta or {}, synthetic=True, status='completed', reason='completed',
                                      t_end=float(duration)))
    return out


def cmd_session(args):
    from .cpg_suite import SUITE, commands_for, load_suite
    from .model.replay import Replayer
    exps, _ = load_suite(args.suite or SUITE)
    params = {}
    for item in filter(None, (args.params or '').split(',')):
        k, v = item.split('=')
        params[k] = float(v)
    rp = Replayer()
    rp.set_params(params)
    rng = np.random.default_rng(args.seed)
    wanted = set(args.ids.split(',')) if args.ids else None
    root = Path(args.out)
    for e in exps:
        if wanted and e['id'] not in wanted:
            continue
        for r in range(1, args.repeats + 1):
            t_cmd, cmd = commands_for(e)
            gait = {k: e[k] for k in ('freq', 'amp', 'phase', 'bias')}
            # Start mid-left, facing +x, so the run stays inside the drawn arena.
            init = {'t0': e['static_s'] - 0.2, 'xy': np.array([0.25, 0.75]) + rng.normal(0, 0.02, 2),
                    'yaw': float(rng.normal(0, 0.1))}
            meta = {'kind': 'cpg', 'experiment': e['id'], 'repeat': r, 'split': e['split'], 'gait': gait,
                    'static_s': e['static_s'], 'gait_s': e['gait_s'], 'stop_s': e['stop_s'],
                    'control_dt': 0.02, 'true_params': params, 'true_init': init,
                    'hardware': {'note': 'synthetic'}}
            dur = float(t_cmd[-1] + 0.3)
            run = root / f"{e['id']}_r{r}"
            record(run, t_cmd, cmd, rp, init, dur, rng, latency=0., meta=meta)
            print(f'wrote {run}')


def cmd_static(args):
    from .model.replay import Replayer
    rp = Replayer()
    rng = np.random.default_rng(args.seed)
    t_cmd = np.arange(0, args.seconds, 0.02)
    cmd = np.zeros((len(t_cmd), N_JOINTS))
    init = {'t0': 0., 'xy': np.array([0.7, 0.6]), 'yaw': 0.4}
    run = Path(args.out) / 'static'
    record(run, t_cmd, cmd, rp, init, args.seconds, rng, meta={'kind': 'camera', 'name': 'static'})
    print(f'wrote {run}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('session')
    p.add_argument('--out', required=True)
    p.add_argument('--suite')
    p.add_argument('--ids')
    p.add_argument('--params', help='true parameters, e.g. wheel_mu=0.6,wheel_crr=0.03')
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.set_defaults(fn=cmd_session)
    p = sub.add_parser('static')
    p.add_argument('--out', required=True)
    p.add_argument('--seconds', type=float, default=5.)
    p.add_argument('--seed', type=int, default=0)
    p.set_defaults(fn=cmd_static)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    main()
