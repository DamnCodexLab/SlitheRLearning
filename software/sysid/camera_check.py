"""Camera and tracker validation: is the tracked robot position good enough for calibration?
No motors are used. The arena homography comes from webcam/arena_warp.py.

    python -m sysid.camera_check record --name positions --seconds 60   # hold the robot on each mark
    python -m sysid.camera_check record --name static --seconds 10      # robot still
    python -m sysid.camera_check record --name push --seconds 20        # push the robot by hand
    python -m sysid.track sysid/data/camera                             # tracker -> track.csv
    python -m sysid.camera_check positions <positions run>   # error at measured positions (RMSE)
    python -m sysid.camera_check static <static run>         # position standard deviation
    python -m sysid.camera_check analyze <push run>          # FPS, missing frames, failures, jumps, flips
    python -m sysid.camera_check summary                     # -> results/camera/camera_validation.yaml

Results go to sysid/results/camera/<run name>/. identify reads camera_validation.yaml.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .common import CONFIG, DATA, RESULTS, git_state, load_yaml, local_poly, new_run_dir, read_csv, robust_std, save_yaml, wrap_deg
from .runs import fix_flips

OUT = RESULTS / 'camera'


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def result_dir(run):
    p = OUT / Path(run).name
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- record
def cmd_record(args):
    import cv2

    from .hardware.camera import Arena, CameraRecorder, copy_calibration
    run = new_run_dir('camera', args.name, Path(args.root))
    t0 = time.perf_counter()
    cam = CameraRecorder(args.camera, run, t0, args.width, args.height)
    meta = {'kind': 'camera', 'name': args.name, 'note': args.note, 'camera': cam.info(),
            'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'git': git_state(), 'seconds': args.seconds}
    arena = None
    if args.calib != 'none':
        meta['arena_calibration'] = str(copy_calibration(args.calib, run))
        arena = Arena(run / 'arena_calib.json')
    cam.start()
    print(f'recording {args.seconds} s to {run} (q/Esc stops early)')
    last = -1
    try:
        while time.perf_counter() - t0 < args.seconds and not cam.error:
            f = cam.frame()
            if f is not None and f[0] != last:
                last = f[0]
                view = arena.warp(f[2]) if arena is not None else f[2]
                cv2.putText(view, f'{time.perf_counter() - t0:5.1f} s', (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)
                cv2.imshow('record', view)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()
    meta.update(frames=cam.count, camera_error=cam.error, duration_s=time.perf_counter() - t0)
    save_yaml(run / 'meta.yaml', meta)
    print(f'{cam.count} frames; next: python -m sysid.track {run}')


# ---------------------------------------------------------------- shared measures
def load_track_cm(run):
    tr = read_csv(Path(run) / 'track.csv')
    pts = np.stack([np.column_stack([tr[f'j{i}_x'], tr[f'j{i}_y']]) for i in range(1, 9)], axis=1)
    return tr, pts


def frame_timing(run):
    f = read_csv(Path(run) / 'frames.csv')
    t = f['t_grab']
    dt = np.diff(t)
    med = float(np.median(dt)) if len(dt) else np.nan
    gaps = dt > 1.5 * med
    return {'frames': int(len(t)), 'fps_mean': float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 1 else np.nan,
            'frame_period_median_s': med, 'frame_period_p95_s': float(np.percentile(dt, 95)) if len(dt) else np.nan,
            'gaps': int(gaps.sum()), 'missing_frames_est': int(np.sum(np.rint(dt[gaps] / med) - 1)) if gaps.any() else 0,
            'longest_gap_s': float(dt.max()) if len(dt) else np.nan}


def track_quality(tr, pts, max_speed_cm_s=60.):
    state = tr['state']
    ok = state == 'ok'
    n = len(state)
    res = {'frames': int(n), 'ok_fraction': float(ok.mean()) if n else 0.,
           'partial_fraction': float((state == 'partial').mean()) if n else 0.,
           'held_fraction': float((state == 'held').mean()) if n else 0.,
           'missing_fraction': float((state == 'missing').mean()) if n else 0.}
    t = tr['t'][ok]
    p = pts[ok]
    if len(p) > 2:
        _, flips = fix_flips(p)
        res['head_tail_flips'] = int(flips)
        h = np.degrees(np.arctan2(*(p[:, 0] - p[:, -1]).T[::-1]))
        jumps_h = np.abs(wrap_deg(np.diff(h))) > 120
        res['heading_jumps_over_120deg'] = int(jumps_h.sum())
        c = p.mean(1)
        speed = np.linalg.norm(np.diff(c, axis=0), axis=1) / np.maximum(np.diff(t), 1e-6)
        res['position_jumps'] = int((speed > max_speed_cm_s).sum())
        res['max_center_speed_cm_s'] = float(speed.max())
        L = tr['length'][ok]
        res['length_cm'] = {'median': float(np.median(L)), 'robust_std': float(robust_std(L))}
        res['length_outliers'] = int((np.abs(L - np.median(L)) > 0.15 * np.median(L)).sum())
        res['failure_rate'] = float(1 - ok.mean() + (res['position_jumps'] + res['heading_jumps_over_120deg']) / n)
    return res


# ---------------------------------------------------------------- static jitter
def cmd_static(args):
    tr, pts = load_track_cm(args.run)
    ok = tr['state'] == 'ok'
    p, _ = fix_flips(pts[ok])
    if len(p) < 10:
        sys.exit('fewer than 10 tracked frames')
    c = p.mean(1)
    h = np.unwrap(np.arctan2(*(p[:, 0] - p[:, -1]).T[::-1]))
    res = {'run': str(args.run), 'timing': frame_timing(args.run), 'quality': track_quality(tr, pts),
           'center_std_cm': float(np.sqrt((np.var(c[:, 0]) + np.var(c[:, 1])) / 2)),
           'heading_std_deg': float(np.degrees(np.std(h))),
           'drift_cm': float(np.linalg.norm(c[-1] - c[0]))}
    out = result_dir(args.run)
    save_yaml(out / 'static.yaml', res)
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    t = tr['t'][ok]
    ax[0].plot(t, (c - c.mean(0)) * 10)
    ax[0].set_ylabel('centre - mean (mm)')
    ax[1].plot(t, np.degrees(h - h.mean()))
    ax[1].set_ylabel('heading - mean (deg)')
    fig.tight_layout()
    fig.savefig(out / 'static.png', dpi=110)
    plt.close(fig)
    print(f"position std {res['center_std_cm'] * 10:.2f} mm, heading std {res['heading_std_deg']:.2f} deg, "
          f"drift {res['drift_cm'] * 10:.1f} mm, {res['timing']['fps_mean']:.1f} FPS, "
          f"ok {res['quality']['ok_fraction'] * 100:.0f} %; wrote {out / 'static.yaml'}")


# ---------------------------------------------------------------- generic analysis
def cmd_analyze(args):
    tr, pts = load_track_cm(args.run)
    res = {'run': str(args.run), 'timing': frame_timing(args.run),
           'quality': track_quality(tr, pts, args.max_speed)}
    out = result_dir(args.run)
    save_yaml(out / 'analyze.yaml', res)
    plt = _plt()
    fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    ok = tr['state'] == 'ok'
    c = np.nanmean(pts, 1)
    ax[0].plot(tr['t'], c[:, 0], label='x')
    ax[0].plot(tr['t'], c[:, 1], label='y')
    ax[0].set_ylabel('centre (cm)')
    ax[0].legend(fontsize=7)
    ax[1].plot(tr['t'], tr['heading_deg'], '.', ms=2)
    ax[1].set_ylabel('heading (deg)')
    ax[2].plot(tr['t'], tr['length'], '.', ms=2)
    ax[2].plot(tr['t'][~ok], np.full((~ok).sum(), np.nanmedian(tr['length'])), 'rx', label='not ok')
    ax[2].set_ylabel('length (cm)')
    ax[2].legend(fontsize=7)
    ax[2].set_xlabel('t (s)')
    fig.tight_layout()
    fig.savefig(out / 'analyze.png', dpi=110)
    plt.close(fig)
    q = res['quality']
    print(f"{res['timing']['fps_mean']:.1f} FPS, {res['timing']['missing_frames_est']} missing frames, "
          f"ok {q['ok_fraction'] * 100:.0f} %, flips {q.get('head_tail_flips')}, jumps {q.get('position_jumps')}; "
          f"wrote {out / 'analyze.yaml'}")


# ---------------------------------------------------------------- known positions
def stationary_spans(t, c, max_speed_cm_s=2.0, min_hold_s=2.0, trim_s=0.2, max_gap_s=0.3, half_window_s=0.5):
    """(start, end) times where the tracked centre stays still for at least min_hold_s, minus trim_s
    at each end. Speed comes from a local line fit over +-half_window_s, so tracker jitter
    (a few mm along the body) does not break a hold; it also drops ~half_window_s next to motion."""
    speed = np.linalg.norm(local_poly(t, c, t, half_window_s, order=1, deriv=1), axis=1)
    still = np.isfinite(speed) & (speed < max_speed_cm_s)
    spans, start, last = [], None, None
    for ti, s in zip(t, still):
        if s and start is not None and ti - last <= max_gap_s:
            last = ti
            continue
        if start is not None:
            spans.append((start, last))
        start, last = (ti, ti) if s else (None, None)
    if start is not None:
        spans.append((start, last))
    return [(a + trim_s, b - trim_s) for a, b in spans if b - a >= min_hold_s]


def match_positions(t, c, truth, ids, match_cm=10., **kw):
    """Median centre of each still span, assigned to the nearest measured position.
    A position held more than once keeps its longest hold."""
    best = {}
    for a, b in stationary_spans(t, c, **kw):
        sel = (t >= a) & (t <= b)
        pos = np.median(c[sel], 0)
        d = np.linalg.norm(truth - pos, axis=1)
        k = int(np.argmin(d))
        if d[k] > match_cm:
            print(f'  still at ({pos[0]:.1f}, {pos[1]:.1f}) cm for {b - a:.1f} s: no measured position within '
                  f'{match_cm:g} cm (ignored)')
            continue
        if ids[k] not in best or b - a > best[ids[k]]['hold_s']:
            best[ids[k]] = {'measured_cm': truth[k].tolist(), 'tracked_cm': pos.tolist(),
                            'error_cm': (pos - truth[k]).tolist(), 'error_norm_cm': float(d[k]),
                            'hold_s': float(b - a), 'std_cm': float(np.sqrt(np.mean(np.var(c[sel], 0))))}
    return best


def cmd_positions(args):
    tg = read_csv(args.positions)
    ids = [str(i) for i in tg['id']]
    truth = np.column_stack([tg['x_cm'], tg['y_cm']])
    tr, pts = load_track_cm(args.run)
    ok = tr['state'] == 'ok'
    t, c = tr['t'][ok], pts[ok].mean(1)
    found = match_positions(t, c, truth, ids, args.match_cm, max_speed_cm_s=args.max_speed, min_hold_s=args.min_hold)
    if not found:
        sys.exit('no still hold near any measured position: check the positions file and the recording')
    err = np.array([found[i]['error_norm_cm'] for i in ids if i in found])
    res = {'run': str(args.run), 'positions_file': str(args.positions), 'measured': len(ids), 'matched': len(found),
           'missing': [i for i in ids if i not in found],
           'rmse_cm': float(np.sqrt(np.mean(err ** 2))), 'max_cm': float(err.max()),
           'per_position': found,
           'note': 'robot centre = mean of the 8 tracker points; includes calibration and parallax error'}
    out = result_dir(args.run)
    save_yaml(out / 'positions.yaml', res)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(c[:, 0], c[:, 1], '-', color='0.8', lw=0.8, label='tracked centre')
    ax.plot(truth[:, 0], truth[:, 1], 'k+', ms=10, label='measured')
    for i, f in found.items():
        ax.annotate(f"{i}: {f['error_norm_cm']:.1f} cm", f['measured_cm'], textcoords='offset points', xytext=(5, 5),
                    fontsize=8)
        ax.plot(*f['tracked_cm'], 'C0o', ms=4)
    ax.set_aspect('equal')
    ax.set_xlabel('x (cm)')
    ax.set_ylabel('y (cm)')
    ax.legend(fontsize=7)
    ax.set_title(f"position RMSE {res['rmse_cm']:.2f} cm ({len(found)}/{len(ids)} positions)")
    fig.savefig(out / 'positions.png', dpi=110)
    plt.close(fig)
    for i in ids:
        if i in found:
            f = found[i]
            print(f"  {i}: error {f['error_norm_cm']:.2f} cm  (dx {f['error_cm'][0]:+.2f}, dy {f['error_cm'][1]:+.2f}), "
                  f"held {f['hold_s']:.1f} s")
        else:
            print(f'  {i}: not found (no still hold within {args.match_cm:g} cm)')
    print(f"position RMSE {res['rmse_cm']:.2f} cm, max {res['max_cm']:.2f} cm; wrote {out / 'positions.yaml'}")
    if len(found) < 4:
        print('WARNING: fewer than 4 positions matched; record again with longer holds')


# ---------------------------------------------------------------- summary
def check(value, op, limit):
    ok = value <= limit if op == '<=' else value >= limit
    return {'value': value, 'limit': f'{op} {limit}', 'pass': bool(ok)}


def cmd_summary(args):
    found = {k: [load_yaml(p) for p in sorted(OUT.glob(f'*/{k}.yaml'))] for k in ('positions', 'static', 'analyze')}
    missing = [k for k, v in found.items() if not v]
    if missing:
        sys.exit(f'no results in {OUT} for: ' + ', '.join(f'camera_check {k}' for k in missing))
    pos, sta, ana = found['positions'], found['static'], found['analyze']
    rmse = max(p['rmse_cm'] for p in pos)
    jitter = max(s['center_std_cm'] for s in sta)
    heading = max(s['heading_std_deg'] for s in sta)
    timing = [a['timing'] for a in ana]
    quality = [a['quality'] for a in ana]
    missing_frac = max(t['missing_frames_est'] / max(t['frames'] + t['missing_frames_est'], 1) for t in timing)
    checks = {
        'position_rmse_cm': check(rmse, '<=', args.max_position_rmse_cm),
        'positions_matched': check(min(p['matched'] for p in pos), '>=', 4),
        'static_std_cm': check(jitter, '<=', args.max_static_std_cm),
        'fps': check(min(t['fps_mean'] for t in timing), '>=', args.min_fps),
        'missing_frame_fraction': check(missing_frac, '<=', args.max_missing_fraction),
        'failure_rate': check(max(q.get('failure_rate', 1.) for q in quality), '<=', args.max_failure_rate),
        'position_jumps': check(sum(q.get('position_jumps', 0) for q in quality), '<=', 0),
        'head_tail_flips': check(sum(q.get('head_tail_flips', 0) for q in quality), '<=', 0),
    }
    passed = all(c['pass'] for c in checks.values())
    res = {'passed': passed, 'checks': checks,
           'sigma': {'position_m': max(rmse, jitter) / 100, 'heading_rad': float(np.radians(heading))},
           'sigma_source': {'position_m': 'larger of the position RMSE and the static std (worst run)',
                            'heading_rad': 'static heading std only (a lower bound: heading accuracy is not '
                                           'measured; identify uses the larger of this and sysid.yaml)'},
           'runs': {k: [r['run'] for r in v] for k, v in found.items()}}
    save_yaml(OUT / 'camera_validation.yaml', res)
    for k, c in checks.items():
        v = c['value']
        print(f"{'ok  ' if c['pass'] else 'FAIL'} {k:<24} {v:.4g} ({c['limit']})" if isinstance(v, float)
              else f"{'ok  ' if c['pass'] else 'FAIL'} {k:<24} {v} ({c['limit']})")
    print(f"sigma: position {res['sigma']['position_m'] * 100:.2f} cm, heading {heading:.2f} deg")
    print(('PASSED' if passed else 'FAILED: fix the failed checks (recalibrate the arena, light, camera) and repeat')
          + f"; wrote {OUT / 'camera_validation.yaml'} (read by identify)")


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(OUT), help='results folder (default sysid/results/camera)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('record', help='record video with frame times (no motors)')
    p.add_argument('--camera', default='0')
    p.add_argument('--width', type=int, default=0)
    p.add_argument('--height', type=int, default=0)
    p.add_argument('--calib', default='latest', help="arena calibration to store with the run, or 'none'")
    p.add_argument('--seconds', type=float, default=20.)
    p.add_argument('--name', required=True, help='positions, static or push')
    p.add_argument('--note', default='')
    p.add_argument('--root', default=str(DATA / 'camera'))
    p.set_defaults(fn=cmd_record)
    p = sub.add_parser('positions', help='tracked vs measured robot positions (RMSE)')
    p.add_argument('run', help='a recording that holds the robot still on each measured position')
    p.add_argument('--positions', default=str(CONFIG / 'camera_positions.csv'))
    p.add_argument('--match-cm', type=float, default=10., help='largest distance from a hold to its position')
    p.add_argument('--min-hold', type=float, default=2., help='seconds the robot must stay still')
    p.add_argument('--max-speed', type=float, default=2., help='cm/s below which the robot counts as still')
    p.set_defaults(fn=cmd_positions)
    for name, fn, h in (('static', cmd_static, 'position std of a motionless robot'),
                        ('analyze', cmd_analyze, 'FPS, missing frames, failures, jumps, head/tail flips')):
        p = sub.add_parser(name, help=h)
        p.add_argument('run')
        if name == 'analyze':
            p.add_argument('--max-speed', type=float, default=60., help='cm/s above which a step counts as a jump')
        p.set_defaults(fn=fn)
    p = sub.add_parser('summary', help='checks and measurement sigmas -> camera_validation.yaml')
    p.add_argument('--max-position-rmse-cm', type=float, default=2.0)
    p.add_argument('--max-static-std-cm', type=float, default=0.3)
    p.add_argument('--min-fps', type=float, default=25.)
    p.add_argument('--max-missing-fraction', type=float, default=0.02)
    p.add_argument('--max-failure-rate', type=float, default=0.05)
    p.set_defaults(fn=cmd_summary)
    args = ap.parse_args(argv)
    OUT = Path(args.out)
    args.fn(args)


if __name__ == '__main__':
    main()
