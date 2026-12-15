"""Features, residuals and the objective; parallel simulation of all runs."""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..common import local_poly, wrap_rad
from ..model.replay import Replayer
from ..runs import heading_of
from .config import GROUPS


def features(run, t, pts, cfg):
    """Observable summaries computed identically for measured and simulated points."""
    freq = float(run.gait.get('freq', 0.5))
    T = 1. / freq
    t_a = run.t_go + cfg['transient_cycles'] * T
    gait_end = run.t_go + float(run.meta.get('gait_s', t[-1] - run.t_go))
    c = pts.mean(1)
    psi = heading_of(pts)
    f = {'position': c}
    # Window displacement over one cycle, in the frame of the mean heading of the window.
    tau = np.arange(t_a, min(t[-1], gait_end) - T + 1e-9, T / 2)
    if len(tau):
        ends = np.concatenate([tau, tau + T])
        cs = local_poly(t, c, ends, T / 4, order=1)
        ps = local_poly(t, psi, ends, T / 4, order=1)
        n = len(tau)
        d = cs[n:] - cs[:n]
        mid = (ps[n:] + ps[:n]) / 2
        fwd = d[:, 0] * np.cos(mid) + d[:, 1] * np.sin(mid)
        lat = -d[:, 0] * np.sin(mid) + d[:, 1] * np.cos(mid)
        f['window'] = np.column_stack([fwd, lat, ps[n:] - ps[:n]])
    # Velocity from a local quadratic fit over several frames (no frame differencing).
    hw = cfg['losses']['velocity'].get('half_window_cycles', 0.25) * T
    tv = np.arange(t_a, min(t[-1], gait_end) - hw, hw)
    if len(tv):
        v = local_poly(t, c, tv, hw, order=2, deriv=1)
        h = local_poly(t, psi, tv, T / 2, order=1)
        w = local_poly(t, psi, tv, hw, order=2, deriv=1)
        f['velocity'] = np.column_stack([v[:, 0] * np.cos(h) + v[:, 1] * np.sin(h),
                                         -v[:, 0] * np.sin(h) + v[:, 1] * np.cos(h), w])
    # Whole-gait statistics.
    active = (t >= t_a) & (t <= gait_end)
    if active.sum() > 5 and gait_end - t_a > T:
        ends = np.array([t_a, min(gait_end, t[active][-1])])
        cs = local_poly(t, c, ends, T / 2, order=1)
        ps = local_poly(t, psi, ends, T / 2, order=1)
        dur = ends[1] - ends[0]
        d = cs[1] - cs[0]
        h = ps.mean()
        body = body_frame(pts[active], psi[active])
        f['cycle'] = np.array([(d[0] * np.cos(h) + d[1] * np.sin(h)) / dur,
                               (-d[0] * np.sin(h) + d[1] * np.cos(h)) / dur,
                               (ps[1] - ps[0]) / dur,
                               np.sqrt(np.mean(body[..., 1] ** 2))])
    sel = t >= run.t_go
    f['shape'] = body_frame(pts[sel], psi[sel])
    return f


def body_frame(pts, psi):
    rel = pts - pts.mean(1, keepdims=True)
    c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]
    return np.stack([rel[..., 0] * c + rel[..., 1] * s, -rel[..., 0] * s + rel[..., 1] * c], -1)


def sigmas(cfg, run, fps):
    m = cfg['_measurement']
    T = 1. / float(run.gait.get('freq', 0.5))
    hw = cfg['losses']['velocity'].get('half_window_cycles', 0.25) * T
    n_w = max(2 * T / 4 * fps, 2)            # frames averaged at each window end
    n_v = max(2 * hw * fps, 3)               # frames in each velocity fit
    pos_end = m['position_m'] * np.sqrt(2 / n_w) * 2   # x2: tracker errors are correlated in time
    psi_end = m['heading_rad'] * np.sqrt(2 / n_w) * 2
    sv = m['position_m'] * np.sqrt(3 / n_v) / hw * 2
    sw = m['heading_rad'] * np.sqrt(3 / n_v) / hw * 2
    cs = cfg['cycle_sigma']
    return {'position': m['position_m'], 'segment': np.array([m['position_m'], m['heading_rad']]),
            'window': np.array([pos_end, pos_end, psi_end]),
            'velocity': np.array([sv, sv, sw]),
            'cycle': np.array([cs['speed_m_s'], cs['speed_m_s'], cs['yaw_rate_rad_s'], cs['amplitude_m']]),
            'shape': m['shape_m']}


def robust(r, f_scale):
    """Soft-L1 applied per residual, so outliers (tracker glitches) count less."""
    if not f_scale:
        return r
    return np.sign(r) * f_scale * np.sqrt(2 * (np.sqrt(1 + (r / f_scale) ** 2) - 1))


def segment_plan(run, cfg):
    """Short-horizon segments: (start time, frame indices) covering the active gait."""
    seg = cfg['losses'].get('segment', {})
    f = float(run.gait.get('freq', 0.5))
    H = seg.get('horizon_cycles', 1.0) / f
    t_a = run.t_go + cfg['transient_cycles'] / f
    end = min(run.t[-1], run.t_go + float(run.meta.get('gait_s', run.t[-1] - run.t_go)))
    plan = []
    for tau in np.arange(t_a, end - H + 1e-9, H):
        idx = np.flatnonzero((run.t > tau) & (run.t <= tau + H))
        if len(idx) >= 5:
            plan.append((float(tau), idx))
    return plan


def simulate_segments(replayer, run, plan):
    """Restart the simulation from the measured pose at each segment start.

    Root pose: fitted to the tracker points of the frames within 1.5 frame periods of the start,
    joint angles: the servo targets at that time (so delay and offsets enter), velocities 0."""
    out = []
    dt_frame = np.median(np.diff(run.t))
    for tau, idx in plan:
        near = np.abs(run.t - tau) <= 1.5 * dt_frame
        if not near.any():
            near = np.zeros(len(run.t), bool)
            near[np.argmin(np.abs(run.t - tau))] = True
        q = replayer.targets(run.t_cmd, run.cmd, [tau])[0]
        xy, yaw, _ = replayer.fit_pose(run.points[near].mean(0), q)
        sim = replayer.rollout(run.t_cmd, run.cmd, run.t[idx], {'t0': tau, 'xy': xy, 'yaw': yaw, 'q': q},
                               settle=0.05)
        out.append(sim['points'])
    return out


def n_cycles(runs, cfg):
    """Gait cycles observed after the transient: the effective number of independent
    samples used to turn the weighted loss into a (heuristic) Fisher information."""
    total = 0.
    for r in runs:
        f = float(r.gait.get('freq', 0.5))
        t_a = r.t_go + cfg['transient_cycles'] / f
        end = min(r.t[-1], r.t_go + float(r.meta.get('gait_s', r.t[-1] - r.t_go)))
        total += max(0., end - t_a) * f
    return max(total, 1.)


class Objective:
    def __init__(self, cfg, runs, evaluator, space):
        self.cfg, self.runs, self.evaluator, self.space = cfg, runs, evaluator, space
        self.real = [features(r, r.t, r.points, cfg) for r in runs]
        self.sig = []
        for r in runs:
            fps = (len(r.t) - 1) / max(r.t[-1] - r.t[0], 1e-6)
            self.sig.append(sigmas(cfg, r, fps))
        self._repeatability()
        self._within_run_floor()
        self.plans = [segment_plan(r, cfg) for r in runs]
        self.history = []
        self.size = None
        self.n_cycles = n_cycles(runs, cfg)
        self.weight_sum = sum(w['weight'] for g, w in cfg['_weights'].items()
                              if w['weight'] > 0 and any(g in f for f in self.real))

    def _repeatability(self):
        """Replace the assumed cycle sigma by the spread between repeats, if there are any."""
        groups = {}
        for r, f in zip(self.runs, self.real):
            if 'cycle' in f and not r.meta.get('synthetic'):
                groups.setdefault(r.meta.get('experiment', r.name), []).append(f['cycle'])
        devs = [np.array(v) - np.mean(v, 0) for v in groups.values() if len(v) >= 2]
        n = sum(len(d) for d in devs) - len(devs)
        self.cycle_sigma_source = 'config'
        if devs and n >= 4:
            pooled = np.sqrt(np.sum([np.sum(d ** 2, 0) for d in devs], 0) / n)
            floor = np.array([self.cfg['cycle_sigma'][k] for k in ('speed_m_s', 'speed_m_s',
                                                                   'yaw_rate_rad_s', 'amplitude_m')]) * 0.25
            pooled = np.maximum(pooled, floor)
            for s in self.sig:
                s['cycle'] = pooled
            self.cycle_sigma_source = f'repeat spread ({n} degrees of freedom)'
            self.cycle_sigma = pooled

    def _within_run_floor(self):
        """Cycle-to-cycle spread of the window features inside each run (measurement noise plus
        the robot's own variability, which the chaotic contact dynamics make unavoidable) sets
        a lower bound on the window and velocity sigmas."""
        devs = []
        for f in self.real:
            w = f.get('window')
            if w is not None and len(w) >= 4:
                devs.append(w[::2] - w[::2].mean(0))     # non-overlapping windows
        self.window_floor = None
        if sum(len(d) for d in devs) - len(devs) >= 4:
            n = sum(len(d) for d in devs) - len(devs)
            floor = np.sqrt(np.sum([np.sum(d ** 2, 0) for d in devs], 0) / n)
            self.window_floor = floor
            for r, s in zip(self.runs, self.sig):
                T = 1. / float(r.gait.get('freq', 0.5))
                hw = self.cfg['losses']['velocity'].get('half_window_cycles', 0.25) * T
                s['window'] = np.maximum(s['window'], floor)
                # mean-velocity spread per cycle, larger for the shorter velocity windows
                s['velocity'] = np.maximum(s['velocity'], floor / T * np.sqrt(T / (2 * hw)))

    def group_residuals(self, sims, runs=None):
        idx = range(len(self.runs)) if runs is None else runs
        out = {g: [] for g in GROUPS}
        for i, sim in zip(idx, sims):
            run = self.runs[i]
            pts, segs = (sim['points'], sim.get('segments')) if isinstance(sim, dict) else (sim, None)
            if segs is not None and self.cfg['_weights']['segment']['weight'] > 0:
                s_pos, s_psi = self.sig[i]['segment']
                for (tau, fr), sp in zip(self.plans[i], segs):
                    # Robot-level only: centre position and body heading, not individual points.
                    dc = (sp.mean(1) - run.points[fr].mean(1)) / s_pos
                    dpsi = wrap_rad(heading_of(sp) - heading_of(run.points[fr])) / s_psi
                    out['segment'].append(np.column_stack([dc, dpsi]).ravel())
            fs = features(run, run.t, pts, self.cfg)
            for g in GROUPS:
                if self.cfg['_weights'][g]['weight'] <= 0 or g not in fs or g not in self.real[i]:
                    continue
                r = (fs[g] - self.real[i][g]) / self.sig[i][g]
                out[g].append(np.ravel(r)[np.isfinite(np.ravel(r))])
        return {g: np.concatenate(v) if v else np.zeros(0) for g, v in out.items()}

    def vector(self, groups):
        f_scale = self.cfg['optimizer'].get('robust_f_scale')
        parts = []
        for g, r in groups.items():
            w = self.cfg['_weights'][g]['weight']
            if w > 0 and len(r):
                parts.append(robust(r, f_scale) * np.sqrt(w / len(r)))
        return np.concatenate(parts)

    def costs(self, groups):
        return {g: float(self.cfg['_weights'][g]['weight'] * np.mean(r ** 2)) if len(r) else 0.
                for g, r in groups.items()}

    def simulate(self, params_list):
        return self.evaluator(params_list)

    def __call__(self, u):
        params = self.space.params(u)
        try:
            sims = self.simulate([params])[0]
        except FloatingPointError:
            if self.size is None:
                raise
            return np.full(self.size, 1e3)
        v = self.vector(self.group_residuals(sims))
        self.size = len(v)
        self.history.append((time.perf_counter(), 0.5 * float(v @ v), np.array(u, float)))
        return v


_W = {}


def _init_worker(model, tips, runs, plans):
    _W['replayer'] = Replayer(model, tips)
    _W['runs'] = runs
    _W['plans'] = plans


def _simulate_one(job):
    params, i = job
    rp = _W['replayer']
    rp.set_params(params)
    run = _W['runs'][i]
    out = {'points': rp.rollout(run.t_cmd, run.cmd, run.t, run.init)['points']}
    if _W['plans'] is not None:
        out['segments'] = simulate_segments(rp, run, _W['plans'][i])
    return out


class Evaluator:
    """Simulates every run for a list of parameter sets, optionally in worker processes.

    cfg: when the segment loss is on, each run is also simulated in short segments."""

    def __init__(self, model, tips, runs, workers=1, cfg=None):
        self.n = len(runs)
        self.pool = None
        plans = None
        if cfg is not None and cfg['_weights']['segment']['weight'] > 0:
            plans = [segment_plan(r, cfg) for r in runs]
        if workers > 1:
            self.pool = ProcessPoolExecutor(workers, initializer=_init_worker,
                                            initargs=(model, tips, runs, plans))
        else:
            _init_worker(model, tips, runs, plans)

    def __call__(self, params_list):
        jobs = [(p, i) for p in params_list for i in range(self.n)]
        flat = list(self.pool.map(_simulate_one, jobs, chunksize=1)) if self.pool else [_simulate_one(j) for j in jobs]
        return [flat[k * self.n:(k + 1) * self.n] for k in range(len(params_list))]

    def close(self):
        if self.pool:
            self.pool.shutdown()

