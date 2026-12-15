"""Runs to fit: recorded CPG runs, or synthetic ones simulated with known parameters."""
from pathlib import Path

import numpy as np

from ..common import load_yaml
from ..runs import Run, load_run


def find_runs(paths, include_stopped=False):
    out = []
    for p in paths:
        p = Path(p)
        cands = [p] if (p / 'commands.csv').exists() else sorted(q.parent for q in p.rglob('commands.csv'))
        for c in cands:
            meta = load_yaml(c / 'meta.yaml') if (c / 'meta.yaml').exists() else {}
            if meta.get('kind') != 'cpg':
                continue
            if not (c / 'track.csv').exists():
                print(f'skip {c.name}: no track.csv (run python -m sysid.track {c})')
                continue
            if meta.get('status') != 'completed' and not include_stopped:
                print(f"skip {c.name}: status {meta.get('status')} ({meta.get('reason')})")
                continue
            out.append(c)
    return out


def load_runs(paths, cfg, replayer, include_stopped=False):
    runs = []
    hw_ref = (cfg['_sources'].get('actuator') or {}).get('hardware')
    for d in find_runs(paths, include_stopped):
        try:
            run = load_run(d, replayer)
        except (ValueError, KeyError) as error:
            print(f'skip {d.name}: {error}')
            continue
        hw = run.meta.get('hardware', {})
        if hw_ref and any(hw.get(k) != hw_ref.get(k) for k in ('sign', 'trim_deg', 'us_per_deg', 'center_us', 'servo_index')):
            print(f'WARNING {d.name}: hardware mapping differs from the actuator tests; '
                  'their offsets and gains do not apply')
        runs.append(run)
    return runs


def synthetic_runs(cfg, replayer, params, split='calibration', seed=0, noise=1.0, suite=None):
    """Runs built from the CPG suite in simulation: real command sequences and camera-like
    sampling, tracker noise from the measurement sigmas. For design before experiments
    and for parameter-recovery tests."""
    from ..cpg_suite import SUITE, commands_for, load_suite
    exps, _ = load_suite(suite or SUITE)
    rng = np.random.default_rng(seed)
    syn = cfg['synthetic']
    sig = cfg['_measurement']['position_m'] * noise
    replayer.set_params(params)
    runs = []
    for e in exps:
        if split != 'all' and e['split'] != split:
            continue
        for rep in range(syn.get('repeats', 1)):
            t_cmd, cmd = commands_for(e)
            n = int((t_cmd[-1] + 0.5) * syn['fps'])
            t = np.arange(n) / syn['fps'] + rng.uniform(0, syn['frame_jitter_s'], n)
            t = t[rng.random(n) >= syn['dropout']]
            t_go = e['static_s']
            init = {'t0': t_go - 0.2, 'xy': np.array([0.5, 0.75]) + rng.normal(0, 0.02, 2),
                    'yaw': float(rng.uniform(-np.pi, np.pi))}
            keep = t >= init['t0']
            out = replayer.rollout(t_cmd, cmd, t[keep], init)
            pts = out['points'] + rng.normal(0, sig, out['points'].shape)
            meta = {'gait_s': e['gait_s'], 'static_s': e['static_s'], 'synthetic': True}
            gait = {k: e[k] for k in ('freq', 'amp', 'phase', 'bias')}
            # The replay starts from a pose fitted to noisy static frames, never the exact truth.
            n_static = max(int(e['static_s'] * syn['fps']), 1)
            fitted = dict(init, xy=init['xy'] + rng.normal(0, sig / np.sqrt(n_static), 2),
                          yaw=init['yaw'] + rng.normal(0, cfg['_measurement']['heading_rad'] * noise / np.sqrt(n_static)))
            runs.append(Run(f"{e['id']}_syn{rep}", t_cmd, cmd, t[keep], pts, fitted, gait,
                            e['split'], meta, t_go))
    return runs


def resimulate(base, replayer, params, cfg, rng, noise):
    """Synthetic copies of real runs: same commands, frame times and start pose."""
    replayer.set_params(params)
    sig = cfg['_measurement']['position_m'] * noise
    out = []
    for r in base:
        sim = replayer.rollout(r.t_cmd, r.cmd, r.t, r.init)['points']
        fitted = dict(r.init, xy=np.asarray(r.init['xy']) + rng.normal(0, sig / 8, 2),
                      yaw=r.init['yaw'] + rng.normal(0, cfg['_measurement']['heading_rad'] * noise / 8))
        out.append(Run(r.name + '_syn', r.t_cmd, r.cmd, r.t, sim + rng.normal(0, sig, sim.shape),
                       fitted, r.gait, r.split, dict(r.meta, synthetic=True), r.t_go))
    return out

