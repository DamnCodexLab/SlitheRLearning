"""Wheel-floor resistance from manual pull tests, and the same pulls in MuJoCo.

    python -m sysid.contact analyze --csv sysid/config/pull_tests.csv     # -> results/contact/
    python -m sysid.contact simulate --params results/contact/contact_model.yaml

Model mapping (see model/params.py):
  lateral steady pull / weight      -> wheel_mu (sliding friction; MuJoCo has one coefficient, so
                                       the static/breakaway value is reported but not used)
  longitudinal steady pull / weight -> wheel_crr (Coulomb axle friction) at the lowest speed, and
  its slope against speed           -> wheel_damping (viscous axle damping), if speeds vary.
The rolling-resistance ratio is never used as a sliding friction coefficient.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from .common import CONFIG, RESULTS, load_yaml, read_csv, save_yaml

G = 9.81


def load_pulls(path):
    d = read_csv(path)
    if not d or 'test_id' not in d:
        sys.exit(f'{path}: no rows')
    keep = np.array([str(t) != 'EXAMPLE' for t in d['test_id']])
    rows = []
    for i in np.flatnonzero(keep):
        mass = d['mass_kg'][i]
        if not np.isfinite(mass):
            print(f"skip {d['test_id'][i]}: mass_kg missing")
            continue
        load = d['added_load_kg'][i] if np.isfinite(d['added_load_kg'][i]) else 0.
        rows.append({'id': str(d['test_id'][i]), 'config': str(d['config'][i]).strip(),
                     'direction': str(d['direction'][i]).strip(), 'normal_N': (mass + load) * G,
                     'speed': d['speed_mm_s'][i] / 1000. if np.isfinite(d['speed_mm_s'][i]) else np.nan,
                     'breakaway': d['breakaway_N'][i], 'steady': d['steady_N'][i], 'mass': mass + load})
    return rows


def stats(values):
    v = np.asarray([x for x in values if np.isfinite(x)])
    if len(v) == 0:
        return None
    return {'mean': float(v.mean()), 'std': float(v.std(ddof=1)) if len(v) > 1 else None, 'n': int(len(v))}


def cmd_analyze(args):
    rows = load_pulls(args.csv)
    if not rows:
        sys.exit('no usable pull tests: fill sysid/config/pull_tests.csv (or skip this stage, see README)')
    from .model.params import ModelParams
    from .model.replay import Replayer
    mp = ModelParams(Replayer().m)
    out = {'csv': str(args.csv), 'groups': {}, 'mujoco': {}, 'notes': []}
    for key in sorted({(r['config'], r['direction']) for r in rows}):
        g = [r for r in rows if (r['config'], r['direction']) == key]
        entry = {'breakaway_ratio': stats([r['breakaway'] / r['normal_N'] for r in g]),
                 'steady_ratio': stats([r['steady'] / r['normal_N'] for r in g]), 'trials': len(g)}
        N = np.array([r['normal_N'] for r in g])
        F = np.array([r['steady'] for r in g])
        ok = np.isfinite(F)
        if len(np.unique(np.round(N[ok], 3))) >= 2:
            b, a = np.polyfit(N[ok], F[ok], 1)
            entry['load_fit'] = {'force_at_zero_load_N': float(a), 'force_per_newton_load': float(b),
                                 'note': 'a clearly non-zero intercept means a load-independent part'}
        v = np.array([r['speed'] for r in g])
        okv = ok & np.isfinite(v)
        if len(np.unique(np.round(v[okv], 4))) >= 2:
            s, c = np.polyfit(v[okv], F[okv] / N[okv], 1)
            entry['speed_fit'] = {'ratio_at_zero_speed': float(c), 'ratio_per_m_s': float(s)}
        out['groups'][f'{key[0]}/{key[1]}'] = entry
    lat = [r for r in rows if r['direction'] == 'lateral' and np.isfinite(r['steady'])]
    lon = [r for r in rows if r['direction'] == 'longitudinal' and np.isfinite(r['steady'])]
    if lat:
        ratios = [r['steady'] / r['normal_N'] for r in lat]
        out['mujoco']['wheel_mu'] = float(np.mean(ratios))
        out['mujoco_std'] = {'wheel_mu': float(np.std(ratios, ddof=1)) if len(ratios) > 1 else None}
    else:
        out['notes'].append('no lateral pulls: wheel_mu stays unconstrained by bench data')
    if lon:
        v = np.array([r['speed'] for r in lon])
        ratio = np.array([r['steady'] / r['normal_N'] for r in lon])
        fit = None
        if np.isfinite(v).sum() >= 3 and np.ptp(v[np.isfinite(v)]) > 0:
            okv = np.isfinite(v)
            s, c = np.polyfit(v[okv], ratio[okv], 1)
            fit = (c, s)
        if fit and fit[0] > 0 and fit[1] > 0:
            crr = fit[0]
            # ratio = crr + damping * v / (r^2 * load per wheel); the robot's mean wheel load is used.
            out['mujoco']['wheel_damping'] = float(fit[1] * mp.radius ** 2 * mp.wheel_load)
            out['notes'].append('wheel_damping from the slope of longitudinal force against speed')
        else:
            crr = float(np.mean(ratio))
            if fit:
                out['notes'].append('speed slope not positive: wheel_damping left unchanged')
        out['mujoco']['wheel_crr'] = float(crr)
        out.setdefault('mujoco_std', {})['wheel_crr'] = float(np.std(ratio, ddof=1)) if len(ratio) > 1 else None
    else:
        out['notes'].append('no longitudinal pulls: wheel_crr stays unconstrained by bench data')
    if any(r['config'] == 'module' for r in rows):
        out['notes'].append('module tests: MuJoCo axle friction is a constant torque, set for the mean '
                            'wheel load of the whole robot; check load_fit if module loads differ')
    if lat and any(np.isfinite(r['breakaway']) for r in lat):
        out['notes'].append('MuJoCo has no separate static friction: breakaway ratios are for reference')
    dst = Path(args.out or RESULTS / 'contact' / 'contact_model.yaml')
    save_yaml(dst, out)
    for k, g in out['groups'].items():
        s = g['steady_ratio']
        b = g['breakaway_ratio']
        print(f"{k:<24} steady F/N {s['mean']:.3f}" + (f" +- {s['std']:.3f}" if s and s['std'] else '')
              + (f", breakaway {b['mean']:.3f}" if b else '') + f" ({g['trials']} trials)")
    print('MuJoCo:', out['mujoco'])
    for n in out['notes']:
        print('note:', n)
    print(f'wrote {dst}')


# ---------------------------------------------------------------- MuJoCo reproduction
def sim_pull(params, direction, speeds, model='snake_8', ramp_rate=0.5, duration=3.):
    """Pull the straight robot (servos holding 0) with a force spread over all bodies in proportion
    to their mass, along the body (longitudinal) or across it (lateral).

    Returns the breakaway ratio (slow force ramp until 2 mm of motion) and the steady force
    ratio at each speed (PI force control of the centre-of-mass velocity)."""
    import mujoco

    from .model.replay import Replayer
    rp = Replayer(model)
    rp.set_params(params)
    m, d = rp.m, rp.d
    axis = np.array([1., 0.]) if direction == 'longitudinal' else np.array([0., 1.])
    w = m.body_mass / m.body_mass[1:].sum()
    weight = m.body_subtreemass[1] * G
    dt = m.opt.timestep

    def settle():
        rp.place((0., 0.), 0., np.zeros(m.nu))
        d.ctrl[:] = 0.
        for _ in range(int(0.3 / dt)):
            mujoco.mj_step(m, d)

    def com():
        return d.subtree_com[1, :2] @ axis

    settle()
    x0, F, breakaway = com(), 0., np.nan
    while F < 3 * weight:
        F += ramp_rate * weight * dt
        d.xfrc_applied[:, :2] = np.outer(w, axis) * F
        mujoco.mj_step(m, d)
        if com() - x0 > 0.002:
            breakaway = F / weight
            break
    steady = []
    for v in speeds:
        settle()
        integ, hist = 0., []
        for k in range(int(duration / dt)):
            mujoco.mj_subtreeVel(m, d)
            vel = d.subtree_linvel[1, :2] @ axis
            err = v - vel
            integ += err * dt
            F = float(np.clip(20. * weight * err + 200. * weight * integ, 0., 3 * weight))
            d.xfrc_applied[:, :2] = np.outer(w, axis) * F
            mujoco.mj_step(m, d)
            if k * dt > duration / 2:
                hist.append((F, vel))
        hist = np.array(hist)
        steady.append({'speed_m_s': float(v), 'ratio': float(hist[:, 0].mean() / weight),
                       'achieved_speed_m_s': float(hist[:, 1].mean())})
    return {'breakaway_ratio': float(breakaway), 'steady': steady}


def cmd_simulate(args):
    params = {}
    if args.params:
        params = load_yaml(args.params).get('mujoco', load_yaml(args.params).get('params', {}))
        params = {k: v for k, v in params.items() if k in ('wheel_mu', 'wheel_crr', 'wheel_damping')}
    speeds = [float(s) / 1000 for s in args.speeds]
    out = {'params': params}
    for direction in ('longitudinal', 'lateral'):
        out[direction] = sim_pull(params, direction, speeds)
        s = ', '.join(f"{r['speed_m_s'] * 1000:.0f} mm/s: {r['ratio']:.3f}" for r in out[direction]['steady'])
        print(f"{direction:<13} breakaway {out[direction]['breakaway_ratio']:.3f}; steady F/N {s}")
    dst = Path(args.out or RESULTS / 'contact' / 'contact_sim.yaml')
    save_yaml(dst, out)
    if args.csv and Path(args.csv).exists():
        plot_compare(dst.with_suffix('.png'), load_pulls(args.csv), out)
    print(f'wrote {dst}')


def plot_compare(path, rows, sim):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, direction in zip(ax, ('longitudinal', 'lateral')):
        r = [x for x in rows if x['direction'] == direction]
        v = [x['speed'] * 1000 if np.isfinite(x['speed']) else 0. for x in r]
        a.plot(v, [x['steady'] / x['normal_N'] for x in r], 'ko', label='measured steady')
        a.plot(v, [x['breakaway'] / x['normal_N'] for x in r], 'k^', mfc='none', label='measured breakaway')
        s = sim[direction]['steady']
        a.plot([x['speed_m_s'] * 1000 for x in s], [x['ratio'] for x in s], 'C0-', label='MuJoCo steady')
        a.axhline(sim[direction]['breakaway_ratio'], color='C0', ls='--', label='MuJoCo breakaway')
        a.set_xlabel('pull speed (mm/s)')
        a.set_ylabel('force / weight')
        a.set_title(direction)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('analyze')
    p.add_argument('--csv', default=str(CONFIG / 'pull_tests.csv'))
    p.add_argument('--out')
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser('simulate')
    p.add_argument('--params', help='contact_model.yaml or calibrated_params.yaml (default: model values)')
    p.add_argument('--speeds', nargs='+', default=['10', '30', '60'], help='mm/s')
    p.add_argument('--csv', default=str(CONFIG / 'pull_tests.csv'), help='measurements to plot against')
    p.add_argument('--out')
    p.set_defaults(fn=cmd_simulate)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    main()
