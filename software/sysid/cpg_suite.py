"""Open-loop CPG experiments on the real robot (no SAC policy).

    python -m sysid.cpg_suite make                       # write config/cpg_suite.yaml
    python -m sysid.cpg_suite show                       # list combinations, splits, limits
    python -m sysid.cpg_suite run --port COM3 --camera C170 --calib latest --session day1 --arm
    python -m sysid.cpg_suite run --port fake --camera none --session dry   # no hardware

Every run: `static_s` seconds holding all joints at 0 (initial pose), then the CPG
from gait.CPG with the combination's parameters (the same code the simulation uses),
then `stop_s` seconds with amplitude and bias 0. Commands go out every 20 ms.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .common import CONFIG, DATA, CsvLog, load_yaml, save_yaml

SUITE = CONFIG / 'cpg_suite.yaml'
CENTER = dict(freq=0.65, amp=27.5, phase=52.5, bias=0.)   # SnakeEnv action 0
CONTROL_DT = 0.02


def build_suite():
    """One-factor-at-a-time around the action-space centre plus mixed combinations.

    Validation combinations are interior to the calibration ranges of every factor, so
    checking them tests interpolation and interactions, never extrapolation. All repeats
    of a combination share its split, so no validation run shares a gait with fitting."""
    combos = [('C00', CENTER)]
    sweeps = {'freq': [0.3, 0.5, 0.8, 1.0], 'amp': [10., 20., 35., 45.],
              'phase': [30., 40., 65., 75.], 'bias': [-15., -7.5, 7.5, 15.]}
    for key, values in sweeps.items():
        for v in values:
            combos.append((f'C{len(combos):02d}', dict(CENTER, **{key: v})))
    mixed = [(0.45, 35., 45., 0.), (0.9, 20., 65., 0.), (0.65, 35., 52.5, 10.),
             (0.4, 40., 70., -10.), (1.0, 30., 40., 5.), (0.8, 25., 60., -5.)]
    for f, a, p, b in mixed:
        combos.append((f'C{len(combos):02d}', dict(freq=f, amp=a, phase=p, bias=b)))
    held_out = [dict(CENTER, amp=20.), dict(CENTER, phase=40.), dict(CENTER, freq=0.8),
                dict(CENTER, bias=-7.5), dict(freq=0.9, amp=20., phase=65., bias=0.),
                dict(freq=0.65, amp=35., phase=52.5, bias=10.)]
    out = []
    for cid, g in combos:
        g = {k: float(v) for k, v in g.items()}
        gait_s = float(np.clip(6. / g['freq'], 6., 15.))
        out.append({'id': cid, **g, 'split': 'validation' if g in held_out else 'calibration',
                    'repeats': 3, 'static_s': 3.0, 'gait_s': round(gait_s, 2), 'stop_s': 1.5,
                    'needs_limit_deg': g['amp'] + abs(g['bias'])})
    return out


def load_suite(path=SUITE):
    data = load_yaml(path)
    return data['experiments'], data.get('defaults', {})


def commands_for(exp, limit=55.):
    """The exact command sequence a run sends (for checks and synthetic data)."""
    from gait import CPG

    class Recorder:
        n_joints = 8

        def __init__(self):
            self.joint_limits = np.tile([-limit, limit], (8, 1)).astype(float)
            self.target = np.zeros(8)
            self.out = []

        def set_joints(self, a):
            self.target = np.array(a, float)

        def step(self, dt):
            self.out.append(self.target.copy())
            return dt

    rec = Recorder()
    gait = {k: exp[k] for k in ('freq', 'amp', 'phase', 'bias')}
    for _ in range(round(exp['static_s'] / CONTROL_DT)):
        rec.step(CONTROL_DT)
    cpg = CPG(rec, **gait)
    cpg.run(round(exp['gait_s'] / CONTROL_DT) * CONTROL_DT)
    cpg.set_params(amp=0., bias=0.)
    cpg.run(round(exp['stop_s'] / CONTROL_DT) * CONTROL_DT)
    cmd = np.array(rec.out)
    return CONTROL_DT * np.arange(len(cmd)), cmd


def cmd_make(args):
    path = Path(args.out)
    if path.exists() and not args.force:
        sys.exit(f'{path} exists; pass --force to replace it (it may hold your edits)')
    save_yaml(path, {'experiments': build_suite()}, header=(
        'CPG experiment suite. Edit repeats or durations freely; keep ids and splits fixed once\n'
        'data exist. split: calibration runs are fitted, validation runs are only evaluated.\n'
        'needs_limit_deg: amp + |bias|; runs above soft_limit_deg in hardware.yaml are refused.'))
    print(f'wrote {path}')


def cmd_show(args):
    exps, _ = load_suite(args.suite)
    from .hardware.serial_bridge import HardwareConfig
    limit = HardwareConfig.load(args.hardware).limit
    print(f'soft limit {limit} deg')
    for e in exps:
        ok = 'ok' if e['needs_limit_deg'] <= limit else f'needs limit {e["needs_limit_deg"]:.1f}'
        total = e['static_s'] + e['gait_s'] + e['stop_s']
        print(f"{e['id']} {e['split']:<11} f={e['freq']:.2f} A={e['amp']:5.1f} "
              f"phi={e['phase']:5.1f} b={e['bias']:+5.1f}  {total:4.1f} s x{e['repeats']}  {ok}")
    n = sum(e['repeats'] for e in exps)
    print(f'{len(exps)} combinations, {n} runs, '
          f"{sum(e['repeats'] * (e['static_s'] + e['gait_s'] + e['stop_s']) for e in exps) / 60:.0f} min of motion")


def done_runs(session_dir):
    done = {}
    for meta_path in Path(session_dir).glob('*/meta.yaml'):
        m = load_yaml(meta_path)
        if m.get('status') == 'completed':
            key = (m.get('experiment'), m.get('repeat'))
            done[key] = meta_path.parent
    return done


def cmd_run(args):
    from .hardware.rig import hold, run_experiment
    from .hardware.serial_bridge import HardwareConfig
    from gait import CPG

    exps, _ = load_suite(args.suite)
    hw = HardwareConfig.load(args.hardware)
    if args.ids:
        wanted = set(args.ids.split(','))
        exps = [e for e in exps if e['id'] in wanted]
    if args.split:
        exps = [e for e in exps if e['split'] == args.split]
    if not exps:
        sys.exit('no experiments selected')
    session = Path(args.root) / args.session
    session.mkdir(parents=True, exist_ok=True)
    done = done_runs(session)
    if args.port != 'fake' and args.camera in (None, 'none'):
        print('WARNING: no camera; the runs cannot be used for identification')

    queue = []
    for e in exps:
        if e['needs_limit_deg'] > hw.limit + 1e-9:
            print(f"skip {e['id']}: amp + |bias| = {e['needs_limit_deg']} deg > soft_limit_deg {hw.limit}")
            continue
        for r in range(1, (args.repeats or e['repeats']) + 1):
            if (e['id'], r) in done:
                continue
            queue.append((e, r))
    print(f'{len(queue)} runs to do in {session}')
    for i, (e, r) in enumerate(queue, 1):
        label = f"{e['id']} repeat {r} ({i}/{len(queue)}): f={e['freq']} A={e['amp']} phi={e['phase']} b={e['bias']}"
        if not args.yes:
            answer = input(f'\n{label}\nPlace the robot straight at the start mark, clear the arena. '
                           'Enter = start, s = skip, q = quit: ').strip().lower()
            if answer == 'q':
                break
            if answer == 's':
                continue
        run_dir = session / f"{e['id']}_r{r}_{time.strftime('%H%M%S')}"
        run_dir.mkdir()
        gait = {k: e[k] for k in ('freq', 'amp', 'phase', 'bias')}
        cpg_log = CsvLog(run_dir / 'cpg.csv', ['seq', 't', 'stage', 'freq', 'amp', 'phase', 'bias']
                         + [f'{v}_{j}' for v in ('phi', 'r', 'rdot') for j in range(1, 9)])

        def control(bridge, robot, stop, event, e=e, gait=gait, cpg_log=cpg_log):
            stage = {'name': 'static'}
            hold(robot, np.zeros(8), e['static_s'])
            cpg = CPG(robot, **gait)

            def log(seq):
                cpg_log.write([seq, bridge.now(), stage['name'], cpg.freq, cpg.amp, cpg.phase, cpg.bias]
                              + [float(v) for v in np.concatenate([cpg.phi, cpg.r, cpg.r_dot])])
            robot.on_send = log
            stage['name'] = 'gait'
            event('stage', 'gait')
            cpg.run(round(e['gait_s'] / CONTROL_DT) * CONTROL_DT)
            stage['name'] = 'stop'
            event('stage', 'stop')
            cpg.set_params(amp=0., bias=0.)
            cpg.run(round(e['stop_s'] / CONTROL_DT) * CONTROL_DT)
            robot.on_send = None

        meta = {'kind': 'cpg', 'experiment': e['id'], 'repeat': r, 'split': e['split'], 'gait': gait,
                'static_s': e['static_s'], 'gait_s': e['gait_s'], 'stop_s': e['stop_s'],
                'control_dt': CONTROL_DT, 'suite': str(args.suite)}
        total = e['static_s'] + e['gait_s'] + e['stop_s']
        reason = run_experiment(run_dir, args, control, max_s=total + 5., meta=meta,
                                calib=args.calib if args.camera not in (None, 'none') else None,
                                geofence_cm=args.margin_cm if args.calib else None)
        cpg_log.close()
        if reason == 'completed' and args.track and args.camera not in (None, 'none'):
            from .hardware.camera import track_run
            track_run(run_dir)
        if reason.startswith('estop') or reason.startswith('error'):
            if args.yes or input('Stopped. Continue with the next run? [y/N] ').strip().lower() != 'y':
                break


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('make', help='write the default suite')
    p.add_argument('--out', default=str(SUITE))
    p.add_argument('--force', action='store_true')
    p.set_defaults(fn=cmd_make)
    p = sub.add_parser('show', help='list the suite')
    p.add_argument('--suite', default=str(SUITE))
    p.add_argument('--hardware', default=str(CONFIG / 'hardware.yaml'))
    p.set_defaults(fn=cmd_show)
    p = sub.add_parser('run', help='run experiments on the robot')
    from .hardware.rig import add_hardware_args
    add_hardware_args(p)
    p.add_argument('--suite', default=str(SUITE))
    p.add_argument('--session', required=True, help='folder name under sysid/data/cpg')
    p.add_argument('--root', default=str(DATA / 'cpg'))
    p.add_argument('--ids', help='comma-separated experiment ids (default: all)')
    p.add_argument('--split', choices=['calibration', 'validation'])
    p.add_argument('--repeats', type=int, help='override the number of repeats')
    p.add_argument('--calib', default='latest', help="arena calibration for tracking and the geofence ('none' to skip)")
    p.add_argument('--margin-cm', type=float, default=10., help='stop when a tracked point is this close to the arena edge')
    p.add_argument('--track', action='store_true', help='run the tracker on each video right after recording')
    p.add_argument('--yes', action='store_true', help='do not prompt between runs')
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    if getattr(args, 'calib', None) == 'none':
        args.calib = None
    args.fn(args)


if __name__ == '__main__':
    main()
