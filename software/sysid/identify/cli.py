"""Sensitivity analysis, parameter recovery, fitting, validation and export.

    python -m sysid.identify sensitivity --synthetic            # before any real data
    python -m sysid.identify sensitivity --data sysid/data/cpg/day1
    python -m sysid.identify recovery --synthetic
    python -m sysid.identify fit --data sysid/data/cpg/day1 --out sysid/results/sysid/fit1
    python -m sysid.identify validate --fit sysid/results/sysid/fit1 --data sysid/data/cpg/day1
    python -m sysid.identify export --fit sysid/results/sysid/fit1

The simulation never uses domain randomization here: the same parameters and
inputs give the same trajectory (checked by `selfcheck`).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from ..common import CONFIG, RESULTS, SOFTWARE, CsvLog, load_yaml, save_yaml
from ..model.params import UNITS
from ..model.replay import Replayer
from .config import Space, load_config, resolve, start_values
from .data import load_runs, resimulate, synthetic_runs
from .export import cmd_export
from .objective import Evaluator, Objective
from .optimize import analyse_jacobian, covariance, fit, jacobian
from .report import (plot_history, plot_sensitivity, plot_validation, print_fit, print_table, run_metrics,
                     write_report)


def setup(args, params_override=None, need_data=True):
    cfg = load_config(args.config)
    for note in cfg['_notes']:
        print('note:', note)
    if getattr(args, 'workers', None):
        cfg['workers'] = args.workers
    model = cfg['model']
    if str(model).endswith('.xml') and not Path(model).is_absolute():
        model = str((SOFTWARE / model) if (SOFTWARE / model).exists() else resolve(model))
    tips = cfg.get('tracker_tips')
    replayer = Replayer(model, tips)
    start, origin = start_values(cfg, replayer)
    if params_override:
        start.update(params_override)
    space = Space(cfg, start)
    # Never start on or near a bound: scipy's trf barely moves such variables. Without a
    # prior (model value outside the bounds) start at the centre of the bounds.
    u0 = space.u0()
    for name, a in zip(space.names, u0):
        b = 0.5 if 'clipped' in origin[name] else float(np.clip(a, 0.1, 0.9))
        if b != a:
            start[name] = space._x(name, b)
            origin[name] += f'; start moved to {start[name]:.3g} (position {b:.2f} in bounds)'
    space.start = dict(start)
    replayer.set_params(start)
    if need_data and getattr(args, 'synthetic', False):
        runs = synthetic_runs(cfg, replayer, start, split=args.split, seed=args.seed)
        source = f'synthetic ({args.split} split of the CPG suite, start parameters)'
    elif need_data:
        if not args.data:
            sys.exit('give --data DIR (recorded CPG runs) or --synthetic')
        runs = load_runs(args.data, cfg, replayer, getattr(args, 'include_stopped', False))
        if args.split != 'all':
            runs = [r for r in runs if r.split == args.split]
        source = ', '.join(map(str, args.data))
        if not runs:
            sys.exit('no usable runs')
    else:
        runs, source = [], None
    return cfg, model, tips, replayer, start, origin, space, runs, source


def out_dir(args, kind):
    if getattr(args, 'out', None):
        p = Path(args.out)
    else:
        p = RESULTS / 'sysid' / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cmd_sensitivity(args):
    cfg, model, tips, replayer, start, origin, space, runs, source = setup(args)
    if not space.names:
        sys.exit('no enabled parameters in the config')
    out = out_dir(args, 'sensitivity')
    ev = Evaluator(model, tips, runs, cfg['workers'], cfg)
    try:
        obj = Objective(cfg, runs, ev, space)
        u0 = space.u0()
        step = cfg['sensitivity']['step']
        print(f'{len(runs)} runs, {len(space.names)} parameters: Jacobian ({2 * len(space.names) + 1} rollouts per run)')
        base, J, per_group, groups0 = jacobian(obj, u0, step)
        info_scale = obj.n_cycles / max(obj.weight_sum, 1e-9)
        result, corr, eigval, eigvec = analyse_jacobian(J, space.names, space, start, cfg['sensitivity'],
                                                        info_scale)
        profiles = {}
        if args.profiles:
            grid = np.linspace(0, 1, cfg['sensitivity']['profile_points'])
            for i, n in enumerate(space.names):
                sets = []
                for g in grid:
                    v = u0.copy()
                    v[i] = g
                    sets.append(space.params(v))
                sims = obj.simulate(sets)
                profiles[n] = {'x': [space.params(np.where(np.arange(len(u0)) == i, g, u0))[n] for g in grid],
                               'cost': [float(sum(obj.costs(obj.group_residuals(s)).values())) for s in sims]}
    finally:
        ev.close()
    report = {'data': source, 'runs': len(runs), 'start': {n: start[n] for n in space.names},
              'start_origin': {n: origin[n] for n in space.names}, 'step_cube': step,
              'effective_samples_gait_cycles': obj.n_cycles,
              'uncertainty_note': 'CRLB with one independent sample per observed gait cycle (heuristic). '
                                  'relative_std: log parameters factor-1, linear parameters fraction of range.',
              'cost_at_start': {g: c for g, c in obj.costs(groups0).items()},
              'parameters': result,
              'per_group_sensitivity': {g: dict(zip(space.names, v.tolist())) for g, v in per_group.items()},
              'correlation': {n: dict(zip(space.names, corr[i].round(3).tolist())) for i, n in enumerate(space.names)},
              'fim_eigenvalues': eigval.tolist(),
              'weakest_direction': dict(zip(space.names, eigvec[:, 0].round(3).tolist())),
              'condition_number': float(eigval[-1] / max(eigval[0], 1e-300)),
              'recommend_enable': [n for n in space.names if result[n]['identifiable']],
              'recommend_fix': [n for n in space.names if not result[n]['identifiable']],
              'notes': cfg['_notes'], 'profiles': profiles}
    save_yaml(out / 'sensitivity.yaml', report)
    plot_sensitivity(out, space.names, result, corr, per_group, profiles)
    print_table(result)
    print(f"recommend fitting: {report['recommend_enable']}  fixing: {report['recommend_fix']}")
    print(f'condition number {report["condition_number"]:.3g}; wrote {out}')


def cmd_fit(args):
    args.split = 'calibration' if args.split == 'all' and not args.synthetic else args.split
    cfg, model, tips, replayer, start, origin, space, runs, source = setup(args)
    out = out_dir(args, 'fit')
    print(f'{len(runs)} runs ({source}); fitting {space.names}')
    ev = Evaluator(model, tips, runs, cfg['workers'], cfg)
    log = CsvLog(out / 'loss_history.csv', ['start', 'seconds', 'cost'] + [f'u_{n}' for n in space.names])
    try:
        obj = Objective(cfg, runs, ev, space)
        u0 = space.u0()
        g0 = obj.group_residuals(obj.simulate([space.params(u0)])[0])
        res = fit(obj, u0, cfg, args.starts or cfg['optimizer'].get('starts', 1), args.seed, log)
        g1 = obj.group_residuals(obj.simulate([space.params(res.x)])[0])
    finally:
        log.close()
        ev.close()
    cov, std_u, corr = covariance(res, obj)
    fitted = space.params(res.x)
    table = {}
    for i, n in enumerate(space.names):
        lo, hi = space.std_physical(n, fitted[n], std_u[i])
        table[n] = {'value': fitted[n], 'start': start[n], 'start_origin': origin[n], 'unit': UNITS[n],
                    'lower_bound': space.specs[n]['lower'], 'upper_bound': space.specs[n]['upper'],
                    'one_sigma_interval': [lo, hi], 'std_cube': float(std_u[i]),
                    'at_bound': bool(res.x[i] < 0.01 or res.x[i] > 0.99)}
    result = {'data': source, 'runs': [r.name for r in runs], 'config': cfg['_path'],
              'model': str(model), 'fitted': table,
              'fixed': {k: v for k, v in fitted.items() if k not in space.names},
              'fixed_origin': {k: origin[k] for k in fitted if k not in space.names},
              'correlation': {n: dict(zip(space.names, corr[i].round(3).tolist())) for i, n in enumerate(space.names)},
              'cost_start': obj.costs(g0), 'cost_fit': obj.costs(g1),
              'optimizer': {'status': int(res.status), 'message': res.message, 'nfev': int(res.nfev),
                            'cost': float(res.cost)},
              'measurement_sigma': cfg['_measurement'], 'loss_weights': {g: w['weight'] for g, w in cfg['_weights'].items()},
              'cycle_sigma_source': obj.cycle_sigma_source, 'notes': cfg['_notes'],
              'window_sigma_floor_from_data': obj.window_floor,
              'effective_samples_gait_cycles': obj.n_cycles,
              'uncertainty_note': 'Gauss-Newton covariance with one independent sample per observed gait '
                                  'cycle, scaled by the fit quality. Heuristic: check it against '
                                  '`identify recovery` (median |z| near 0.7 means it is calibrated).'}
    save_yaml(out / 'fit_result.yaml', result)
    save_yaml(out / 'calibrated_params.yaml', {'params': fitted, 'source': str(out)})
    plot_history(out, space.names)
    print_fit(table)
    print(f'wrote {out}')


def cmd_recovery(args):
    cfg, model, tips, replayer, start, origin, space, _, _ = setup(args, need_data=False)
    rc = cfg['recovery']
    trials = args.trials or rc['trials']
    rng = np.random.default_rng(rc['seed'] if args.seed is None else args.seed)
    out = out_dir(args, 'recovery')
    rows = []
    for k in range(trials):
        lo = 0.5 - rc['inner_fraction'] / 2
        u_true = rng.uniform(lo, 1 - lo, len(space.names))
        truth = space.params(u_true)
        if args.data:
            base = load_runs(args.data, cfg, replayer)
            base = [r for r in base if args.split == 'all' or r.split == args.split]
            runs = resimulate(base, replayer, truth, cfg, rng, rc['noise_scale'])
        else:
            runs = synthetic_runs(cfg, replayer, truth, split=args.split, seed=int(rng.integers(1 << 30)),
                                  noise=rc['noise_scale'])
        ev = Evaluator(model, tips, runs, cfg['workers'], cfg)
        try:
            obj = Objective(cfg, runs, ev, space)
            res = fit(obj, space.u0(), cfg, starts=cfg['optimizer'].get('starts', 1))   # same search as `fit`
        finally:
            ev.close()
        _, std_u, _ = covariance(res, obj)
        est = space.params(res.x)
        for i, n in enumerate(space.names):
            err_u = res.x[i] - u_true[i]
            rows.append({'trial': k, 'parameter': n, 'true': truth[n], 'estimate': est[n],
                         'start': start[n], 'error_cube': float(err_u), 'std_cube': float(std_u[i]),
                         'z': float(err_u / max(std_u[i], 1e-9)),
                         'recovered': bool(abs(err_u) < max(3 * std_u[i], 0.02))})
        print(f'trial {k}: ' + ', '.join(f"{n} {truth[n]:.4g}->{est[n]:.4g}" for n in space.names))
    summary = {}
    for n in space.names:
        r = [row for row in rows if row['parameter'] == n]
        summary[n] = {'recovered': sum(x['recovered'] for x in r), 'trials': len(r),
                      'rms_error_cube': float(np.sqrt(np.mean([x['error_cube'] ** 2 for x in r]))),
                      'median_abs_z': float(np.median([abs(x['z']) for x in r]))}
    save_yaml(out / 'recovery.yaml', {'trials': rows, 'summary': summary, 'split': args.split,
                                      'data': [str(d) for d in args.data] if args.data else 'synthetic suite',
                                      'noise_sigma': cfg['_measurement'], 'notes': cfg['_notes']})
    for n, s in summary.items():
        print(f"{n:<16} recovered {s['recovered']}/{s['trials']}  rms error {s['rms_error_cube']:.3f} of range")
    print(f'wrote {out}')


def cmd_validate(args):
    fit_dir = Path(args.fit)
    fitted = load_yaml(fit_dir / 'calibrated_params.yaml')['params']
    args.split = 'all'
    cfg, model, tips, replayer, start, origin, space, runs, source = setup(args)
    ev = Evaluator(model, tips, runs, cfg['workers'], cfg)
    try:
        obj = Objective(cfg, runs, ev, space)
        sims_nom, sims_fit = obj.simulate([start, fitted])
    finally:
        ev.close()
    table = {}
    for split in ('calibration', 'validation'):
        idx = [i for i, r in enumerate(runs) if r.split == split]
        if not idx:
            continue
        g_nom = obj.group_residuals([sims_nom[i] for i in idx], idx)
        g_fit = obj.group_residuals([sims_fit[i] for i in idx], idx)
        per_run = {}
        for i in idx:
            per_run[runs[i].name] = {'nominal': run_metrics(runs[i], sims_nom[i], cfg),
                                     'calibrated': run_metrics(runs[i], sims_fit[i], cfg)}
        table[split] = {'runs': len(idx), 'cost_nominal': obj.costs(g_nom), 'cost_calibrated': obj.costs(g_fit),
                        'total_nominal': float(sum(obj.costs(g_nom).values())),
                        'total_calibrated': float(sum(obj.costs(g_fit).values())),
                        'median_rms_center_error_m': {
                            k: float(np.median([v[k]['rms_center_error_m'] for v in per_run.values()]))
                            for k in ('nominal', 'calibrated')},
                        'per_run': per_run}
    save_yaml(fit_dir / 'validation.yaml', {'data': source, 'splits': table, 'start_params': start,
                                            'calibrated_params': fitted})
    plot_validation(fit_dir, runs, sims_nom, sims_fit)
    write_report(fit_dir, args.sensitivity)
    for split, t in table.items():
        print(f"{split}: {t['runs']} runs, cost {t['total_nominal']:.3g} -> {t['total_calibrated']:.3g}, "
              f"median RMS centre error {t['median_rms_center_error_m']['nominal'] * 100:.1f} -> "
              f"{t['median_rms_center_error_m']['calibrated'] * 100:.1f} cm")
    print(f"wrote {fit_dir / 'report_sysid.md'}")


def cmd_selfcheck(args):
    """Determinism and replay sanity on synthetic data (no hardware, a few seconds)."""
    args.synthetic, args.split = True, 'validation'
    cfg, model, tips, replayer, start, origin, space, runs, _ = setup(args)
    run = runs[0]
    a = replayer.rollout(run.t_cmd, run.cmd, run.t, run.init)['points']
    b = replayer.rollout(run.t_cmd, run.cmd, run.t, run.init)['points']
    assert np.array_equal(a, b), 'rollout is not deterministic'
    print(f'deterministic rollout: ok ({run.name}, {len(run.t)} frames)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, data=True):
        p.add_argument('--config', default=str(CONFIG / 'sysid.yaml'))
        p.add_argument('--workers', type=int, help='parallel simulation processes')
        p.add_argument('--out', help='output directory (default: sysid/results/sysid/<kind>_<time>)')
        if data:
            p.add_argument('--data', nargs='+', help='run directories or session folders')
            p.add_argument('--synthetic', action='store_true', help='simulate the CPG suite instead of data')
            p.add_argument('--split', default='calibration', choices=['calibration', 'validation', 'all'])
            p.add_argument('--include-stopped', action='store_true', help='also use runs stopped early')
            p.add_argument('--seed', type=int, default=0)

    p = sub.add_parser('sensitivity', help='Jacobian sensitivity, correlation and identifiability')
    common(p)
    p.add_argument('--profiles', action='store_true', help='also scan the cost along each parameter')
    p.set_defaults(fn=cmd_sensitivity)
    p = sub.add_parser('recovery', help='fit synthetic data generated with known parameters')
    common(p)
    p.add_argument('--trials', type=int)
    p.set_defaults(fn=cmd_recovery)
    p = sub.add_parser('fit', help='fit the enabled parameters to calibration runs')
    common(p)
    p.add_argument('--starts', type=int)
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser('validate', help='compare start and fitted parameters on all runs, write the report')
    common(p)
    p.add_argument('--fit', required=True)
    p.add_argument('--sensitivity', help='sensitivity.yaml to quote (default: newest next to the fit)')
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser('export', help='write a calibrated model and a training sim config')
    p.add_argument('--fit', required=True)
    p.add_argument('--name')
    p.add_argument('--force', action='store_true')
    p.add_argument('--min-spread', type=float, default=0.15, help='smallest relative randomization half-width')
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser('selfcheck', help='quick determinism check')
    common(p)
    p.set_defaults(fn=cmd_selfcheck)
    args = ap.parse_args(argv)
    if getattr(args, 'seed', 0) is None:
        args.seed = 0
    args.fn(args)

