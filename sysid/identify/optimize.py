"""Jacobian, identifiability, global + local fitting and the covariance."""
import numpy as np

from .config import GROUPS


def jacobian(obj, u, step):
    """Central differences in cube units, all perturbed parameter sets simulated in one batch."""
    n = len(u)
    sets = [obj.space.params(u)]
    for i in range(n):
        for s in (+1, -1):
            v = u.copy()
            v[i] = np.clip(v[i] + s * step, 0, 1)
            sets.append(obj.space.params(v))
    sims = obj.simulate(sets)
    base = obj.vector(obj.group_residuals(sims[0]))
    J = np.empty((len(base), n))
    per_group = {}
    for i in range(n):
        hp = min(step, 1 - u[i])
        hm = min(step, u[i])
        gp = obj.group_residuals(sims[1 + 2 * i])
        gm = obj.group_residuals(sims[2 + 2 * i])
        J[:, i] = (obj.vector(gp) - obj.vector(gm)) / (hp + hm)
        for g in GROUPS:
            if len(gp[g]):
                per_group.setdefault(g, np.zeros(n))[i] = np.linalg.norm(gp[g] - gm[g]) / (hp + hm) / np.sqrt(len(gp[g]))
    return base, J, per_group, obj.group_residuals(sims[0])


def safe_inverse(M):
    """Inverse of a symmetric information matrix; directions the data do not determine get
    a huge variance instead of the zero a pseudo-inverse would report."""
    w, V = np.linalg.eigh(M)
    tol = max(w.max(), 1e-300) * 1e-10
    return (V / np.maximum(w, tol)) @ V.T


def relative_std(space, name, std_u):
    """log parameters: relative one-sigma (factor - 1); linear: sigma as a fraction of the range."""
    spec = space.specs[name]
    if spec['scale'] == 'log':
        return float(10 ** (std_u * (np.log10(spec['upper']) - np.log10(spec['lower']))) - 1)
    return float(std_u)


def identifiable(space, name, rel, cfg_s):
    limit = cfg_s['rel_std_threshold'] if space.specs[name]['scale'] == 'log' else cfg_s['range_std_threshold']
    return rel < limit


def analyse_jacobian(J, names, space, start, cfg_s, info_scale=1.):
    """info_scale: n_cycles / weight_sum turns J^T J of the weighted loss into a Fisher matrix."""
    norms = np.linalg.norm(J, axis=0)
    Jn = J / np.where(norms > 0, norms, 1)
    corr = Jn.T @ Jn
    fim = info_scale * (J.T @ J)
    eigval, eigvec = np.linalg.eigh(fim)
    cov = safe_inverse(fim)
    std_u = np.sqrt(np.clip(np.diag(cov), 0, None))
    out = {}
    for i, n in enumerate(names):
        lo, hi = space.std_physical(n, start[n], std_u[i])
        others = [(abs(corr[i, j]), names[j]) for j in range(len(names)) if j != i]
        worst = max(others) if others else (0., None)
        rel = relative_std(space, n, std_u[i])
        ok = identifiable(space, n, rel, cfg_s) and worst[0] < cfg_s['corr_threshold']
        out[n] = {'sensitivity': float(norms[i]), 'crlb_std_cube': float(std_u[i]),
                  'relative_std': rel, 'one_sigma_interval': [float(lo), float(hi)],
                  'max_abs_correlation': float(worst[0]), 'most_correlated_with': worst[1],
                  'identifiable': bool(ok)}
        if not ok:
            out[n]['reason'] = ('uncertain' if not identifiable(space, n, rel, cfg_s)
                                else f'correlated with {worst[1]}')
    # When two parameters are strongly correlated, keep only the more sensitive one.
    for i, n in enumerate(names):
        for j, m in enumerate(names):
            if i != j and abs(corr[i, j]) >= cfg_s['corr_threshold'] and norms[j] > norms[i]:
                out[n]['identifiable'] = False
                out[n]['reason'] = f'correlated with the more sensitive {m}'
    return out, corr, eigval, eigvec


def global_starts(obj, u0, n_samples, starts, seed):
    """Evaluate u0 and a Latin hypercube in one parallel batch; return the best `starts` points.
    The cost surface is rough (contact, 2 ms delay steps), so a local method alone stalls."""
    if n_samples <= 0:
        return [u0]
    from scipy.stats import qmc
    U = np.vstack([u0, 0.05 + 0.9 * qmc.LatinHypercube(d=len(u0), seed=seed).random(n_samples)])
    sims = obj.simulate([obj.space.params(u) for u in U])
    cost = np.array([0.5 * float(np.sum(obj.vector(obj.group_residuals(s)) ** 2)) for s in sims])
    order = []
    for i in np.argsort(cost):      # best points, at least 0.15 apart (cube units)
        if all(np.linalg.norm(U[i] - U[j]) >= 0.15 for j in order):
            order.append(i)
        if len(order) == starts:
            break
    print(f'{len(U)} initial samples: best cost ' + ', '.join(f'{cost[i]:.3g}' for i in order)
          + f' (start point {cost[0]:.3g})')
    return [U[i] for i in order]


def fit(obj, u0, cfg, starts=1, seed=0, log=None):
    """Latin-hypercube starts, then a local search from the best ones.

    method nelder-mead (default): derivative-free on the robust cost, then one central-difference
    Jacobian at the optimum for the covariance. Finite-difference trf stalled on synthetic
    recovery (xtol stop with a large gradient, fitted cost above the cost at the true values)
    because contact makes the residuals slightly non-smooth. method trf: scipy least_squares."""
    import types
    from scipy.optimize import least_squares, minimize
    opt = cfg['optimizer']
    method = opt.get('method', 'nelder-mead')
    best = None
    inits = global_starts(obj, u0, opt.get('init_samples', 0), max(starts, 1), seed)
    for k, u_init in enumerate(inits):
        n_hist = len(obj.history)
        if method == 'trf':
            res = least_squares(obj, u_init, bounds=(0., 1.), method='trf', diff_step=opt['diff_step'],
                                x_scale=1., max_nfev=opt['max_nfev'], verbose=1)
        elif method == 'nelder-mead':
            n = len(u_init)
            step = opt.get('simplex_step', 0.15)
            simplex = np.vstack([u_init] + [np.clip(u_init + step * (1 if u_init[i] < 0.5 else -1) * np.eye(n)[i], 0, 1)
                                            for i in range(n)])
            r = minimize(lambda u: 0.5 * float(np.sum(obj(np.clip(u, 0, 1)) ** 2)), u_init, method='Nelder-Mead',
                         bounds=[(0., 1.)] * n,
                         options={'initial_simplex': simplex, 'maxfev': opt['max_nfev'],
                                  'xatol': opt.get('xatol', 0.005), 'fatol': opt.get('fatol', 1e-3)})
            x = np.clip(r.x, 0, 1)
            _, J, _, _ = jacobian(obj, x, cfg['sensitivity']['step'])
            res = types.SimpleNamespace(x=x, cost=float(r.fun), jac=J, status=int(r.status), message=r.message,
                                        nfev=int(r.nfev))
        else:
            raise ValueError(f"optimizer.method must be nelder-mead or trf, not {method!r}")
        if log is not None:
            for t, c, u in obj.history[n_hist:]:
                log.write([k, t - obj.history[0][0], c] + [float(v) for v in u])
        print(f'start {k}: cost {res.cost:.4g} after {res.nfev} evaluations ({res.message})')
        if best is None or res.cost < best.cost:
            best = res
    return best


def covariance(res, obj):
    """Gauss-Newton covariance with one independent sample per gait cycle, scaled by the fit
    quality (2 cost / weight_sum is 1 when residuals match the measurement sigmas)."""
    J = res.jac
    s2 = 2 * res.cost / max(obj.weight_sum, 1e-9)
    cov = safe_inverse(J.T @ J) * s2 * obj.weight_sum / obj.n_cycles
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    corr = cov / np.outer(np.where(std > 0, std, 1), np.where(std > 0, std, 1))
    return cov, std, corr

