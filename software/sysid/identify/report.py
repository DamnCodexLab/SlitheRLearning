"""Tables, plots and report_sysid.md."""
from pathlib import Path

import numpy as np

from ..common import load_yaml
from .objective import features


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def print_table(result):
    print(f"{'parameter':<20}{'sensitivity':>12}{'rel. std':>10}{'max |corr|':>11}  identifiable")
    for n, r in result.items():
        print(f"{n:<20}{r['sensitivity']:12.3g}{r['relative_std']:10.2f}{r['max_abs_correlation']:11.2f}  "
              f"{r['identifiable']} {r.get('reason', '')}")


def plot_sensitivity(out, names, result, corr, per_group, profiles):
    plt = _plt()
    fig, ax = plt.subplots(1, 2 + bool(profiles), figsize=(5 * (2 + bool(profiles)), 4))
    groups = [g for g in per_group if np.any(per_group[g])]
    x = np.arange(len(names))
    for k, g in enumerate(groups):
        ax[0].bar(x + k * 0.8 / max(len(groups), 1), per_group[g], 0.8 / max(len(groups), 1), label=g)
    ax[0].set_xticks(x + 0.4 - 0.4 / max(len(groups), 1), names, rotation=30, ha='right')
    ax[0].set_yscale('log')
    ax[0].set_title('RMS normalized residual change per unit')
    ax[0].legend(fontsize=7)
    im = ax[1].imshow(np.abs(corr), vmin=0, vmax=1, cmap='viridis')
    ax[1].set_xticks(x, names, rotation=30, ha='right')
    ax[1].set_yticks(x, names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax[1].text(j, i, f'{corr[i, j]:.2f}', ha='center', va='center', fontsize=7, color='w')
    ax[1].set_title('|correlation| of Jacobian columns')
    fig.colorbar(im, ax=ax[1])
    if profiles:
        for n, p in profiles.items():
            xs = np.array(p['x'])
            ax[2].plot((xs - xs.min()) / max(np.ptp(xs), 1e-12), p['cost'], 'o-', label=n)
        ax[2].set_xlabel('parameter position in its bounds (0 = lower)')
        ax[2].set_ylabel('cost')
        ax[2].set_yscale('log')
        ax[2].legend(fontsize=7)
        ax[2].set_title('1-D cost profiles')
    fig.tight_layout()
    fig.savefig(out / 'sensitivity.png', dpi=110)
    plt.close(fig)


def print_fit(table):
    for n, r in table.items():
        lo, hi = r['one_sigma_interval']
        flag = '  AT BOUND' if r['at_bound'] else ''
        print(f"{n:<16} {r['start']:.4g} -> {r['value']:.4g} {r['unit']}  (1 sigma {lo:.3g} .. {hi:.3g}){flag}")


def plot_history(out, names):
    from ..common import read_csv
    h = read_csv(out / 'loss_history.csv')
    if not len(h.get('cost', [])):
        return
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for k in np.unique(h['start']):
        sel = h['start'] == k
        ax[0].plot(np.arange(sel.sum()), np.minimum.accumulate(h['cost'][sel]), label=f'start {int(k)}')
        for n in names:
            ax[1].plot(np.arange(sel.sum()), h[f'u_{n}'][sel], label=n if k == 0 else None)
    ax[0].set_yscale('log')
    ax[0].set_xlabel('evaluation')
    ax[0].set_ylabel('best cost')
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel('evaluation')
    ax[1].set_ylabel('position in bounds')
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'loss_history.png', dpi=110)
    plt.close(fig)


def run_metrics(run, sim, cfg):
    sim = sim['points'] if isinstance(sim, dict) else sim
    fr = features(run, run.t, run.points, cfg)
    fs = features(run, run.t, sim, cfg)
    end = run.t <= run.t_go + float(run.meta.get('gait_s', run.t[-1]))
    c_err = np.linalg.norm(fs['position'] - fr['position'], axis=1)
    out = {'final_center_error_m': float(c_err[end][-1]) if end.any() else None,
           'rms_center_error_m': float(np.sqrt(np.mean(c_err ** 2)))}
    if 'cycle' in fr and 'cycle' in fs:
        out.update(real_speed_m_s=float(fr['cycle'][0]), sim_speed_m_s=float(fs['cycle'][0]),
                   real_yaw_rate_deg_s=float(np.degrees(fr['cycle'][2])),
                   sim_yaw_rate_deg_s=float(np.degrees(fs['cycle'][2])))
    return out


def plot_validation(fit_dir, runs, sims_nom, sims_fit, max_runs=12):
    plt = _plt()
    idx = [i for i, r in enumerate(runs) if r.split == 'validation'][:max_runs] or list(range(min(len(runs), max_runs)))
    cols = min(4, len(idx))
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for ax, i in zip(axes.ravel(), idx):
        r = runs[i]
        for pts, style, label in ((r.points, 'k-', 'real'), (sims_nom[i]['points'], 'C1--', 'start'),
                                  (sims_fit[i]['points'], 'C0-', 'calibrated')):
            c = pts.mean(1) * 100
            ax.plot(c[:, 0], c[:, 1], style, lw=1.2, label=label)
        ax.plot(*(r.points[0].mean(0) * 100), 'ko', ms=4)
        ax.set_aspect('equal')
        ax.set_title(f"{r.name} ({r.split})", fontsize=8)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(idx):]:
        ax.axis('off')
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('Body centre path (cm)')
    fig.tight_layout()
    fig.savefig(fit_dir / 'validation_paths.png', dpi=110)
    plt.close(fig)


def write_report(fit_dir, sensitivity=None):
    fit_dir = Path(fit_dir)
    fr = load_yaml(fit_dir / 'fit_result.yaml')
    val = load_yaml(fit_dir / 'validation.yaml') if (fit_dir / 'validation.yaml').exists() else None
    found = sorted(fit_dir.parent.glob('sensitivity_*/sensitivity.yaml'))
    sens_path = Path(sensitivity) if sensitivity else (found[-1] if found else None)
    lines = ['# System identification report', '',
             f"Data: {fr['data']}  ", f"Model: `{fr['model']}`  ", f"Config: `{fr['config']}`", '']
    lines += ['## Fitted parameters', '', '| Parameter | Start (origin) | Fitted | 1σ interval | Bounds | Note |',
              '|---|---|---|---|---|---|']
    for n, r in fr['fitted'].items():
        lo, hi = r['one_sigma_interval']
        note = 'at bound: not determined by the data' if r['at_bound'] else ''
        lines.append(f"| {n} ({r['unit']}) | {r['start']:.4g} ({r['start_origin']}) | {r['value']:.4g} | "
                     f"{lo:.3g} – {hi:.3g} | {r['lower_bound']:.3g} – {r['upper_bound']:.3g} | {note} |")
    lines += ['', 'Correlation between fitted parameters:', '']
    for n, row in fr['correlation'].items():
        lines.append(f"- {n}: " + ', '.join(f'{m} {v:+.2f}' for m, v in row.items() if m != n))
    lines += ['', f"{fr['uncertainty_note']}", '', '## Not identified (held fixed)', '',
              '| Parameter | Value | Origin |', '|---|---|---|']
    for n, v in fr['fixed'].items():
        val_s = ', '.join(f'{x:.3g}' for x in np.ravel(v)) if v is not None else 'none'
        lines.append(f"| {n} | {val_s} | {fr['fixed_origin'].get(n, '')} |")
    if sens_path:
        s = load_yaml(sens_path)
        lines += ['', f'## Sensitivity ({sens_path.parent.name})', '',
                  f"Condition number {s['condition_number']:.3g}. Recommended to fit: {s['recommend_enable']}; "
                  f"to fix: {s['recommend_fix']}."]
    lines += ['', '## Cost by loss group (calibration data)', '', '| Group | Start | Fitted |', '|---|---|---|']
    for g in fr['cost_start']:
        lines.append(f"| {g} | {fr['cost_start'][g]:.4g} | {fr['cost_fit'][g]:.4g} |")
    if val:
        lines += ['', '## Held-out validation', '',
                  '| Split | Runs | Cost start → calibrated | Median RMS centre error start → calibrated (cm) |',
                  '|---|---|---|---|']
        for split, t in val['splits'].items():
            m = t['median_rms_center_error_m']
            lines.append(f"| {split} | {t['runs']} | {t['total_nominal']:.4g} → {t['total_calibrated']:.4g} | "
                         f"{m['nominal'] * 100:.1f} → {m['calibrated'] * 100:.1f} |")
        v = val['splits'].get('validation')
        if v:
            better = v['total_calibrated'] < v['total_nominal']
            lines += ['', ('Calibration improved the held-out runs.' if better else
                           '**Calibration did not improve the held-out runs.** Treat the fitted values as unconfirmed.'),
                      '', '| Run | Real speed (cm/s) | Start | Calibrated | Real turn (deg/s) | Start | Calibrated |',
                      '|---|---|---|---|---|---|---|']
            for name, r in v['per_run'].items():
                a, b = r['nominal'], r['calibrated']
                if 'real_speed_m_s' in a:
                    lines.append(f"| {name} | {a['real_speed_m_s'] * 100:.1f} | {a['sim_speed_m_s'] * 100:.1f} | "
                                 f"{b['sim_speed_m_s'] * 100:.1f} | {a['real_yaw_rate_deg_s']:.1f} | "
                                 f"{a['sim_yaw_rate_deg_s']:.1f} | {b['sim_yaw_rate_deg_s']:.1f} |")
        lines += ['', '![paths](validation_paths.png)']
    else:
        lines += ['', 'No validation yet: run `python -m sysid.identify validate`.']
    lines += ['', '## Caveats', ''] + [f'- {n}' for n in fr.get('notes', [])]
    lines += [f"- Cycle-statistic sigma from: {fr.get('cycle_sigma_source')}.",
              '- Optimizer: ' + fr['optimizer']['message'], '']
    (fit_dir / 'report_sysid.md').write_text('\n'.join(lines), encoding='utf-8')

