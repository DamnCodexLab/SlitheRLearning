"""sysid.yaml: loading, start values and the parameter space (unit cube <-> parameters)."""
from pathlib import Path

import numpy as np

from ..common import SYSID, load_yaml
from ..model.params import COMMAND_KEYS, MODEL_KEYS


GROUPS = ('position', 'segment', 'window', 'velocity', 'cycle', 'shape')


def resolve(path):
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    return SYSID / path


def load_config(path):
    cfg = load_yaml(path)
    cfg['_path'] = str(path)
    sources = {}
    for key, rel in cfg.get('sources', {}).items():
        p = resolve(rel)
        sources[key] = load_yaml(p) if p.exists() else None
        sources[key + '_path'] = str(p)
    cfg['_sources'] = sources
    meas = dict(cfg['measurement'])
    weights = {g: dict(cfg['losses'].get(g, {'weight': 0.})) for g in GROUPS}
    notes = []
    cv = sources.get('camera_validation')
    if cv:
        sig = cv.get('sigma', {})
        if sig.get('position_m') is not None:
            meas['position_m'] = float(sig['position_m'])
        if sig.get('heading_rad') is not None:
            # The camera check measures heading jitter only, not heading accuracy: keep the larger.
            meas['heading_rad'] = max(float(meas['heading_rad']), float(sig['heading_rad']))
        if not cv.get('passed', False):
            failed = [k for k, c in cv.get('checks', {}).items() if not c.get('pass')]
            notes.append('WARNING: camera validation failed (' + ', '.join(failed or ['unknown format'])
                         + '): position measurements may be unreliable')
    else:
        notes.append('no camera validation results: measurement sigmas are the assumed defaults')
    cfg['_measurement'], cfg['_weights'], cfg['_notes'] = meas, weights, notes
    return cfg


def start_values(cfg, replayer):
    """Value of every parameter before fitting, and where it came from."""
    nominal = dict(replayer.mp.nominal, motor_delay=0., motor_gain=1., motor_offset=0.)
    act = cfg['_sources'].get('actuator') or {}
    con = cfg['_sources'].get('contact') or {}
    values, origin = {}, {}
    for name in list(MODEL_KEYS) + list(COMMAND_KEYS):
        spec = cfg['parameters'].get(name, {})
        start = spec.get('start', 'auto')
        if start != 'auto' and start is not None:
            values[name], origin[name] = start, 'config'
        elif act.get('mujoco', {}).get(name) is not None:
            values[name], origin[name] = act['mujoco'][name], 'actuator tests'
        elif con.get('mujoco', {}).get(name) is not None:
            values[name], origin[name] = con['mujoco'][name], 'pull tests'
        else:
            values[name], origin[name] = nominal[name], 'model'
        if spec and np.isscalar(values[name]):
            clipped = float(np.clip(values[name], spec['lower'], spec['upper']))
            if spec.get('scale') == 'log' and values[name] <= 0:
                clipped = float(spec['lower'])
            if clipped != values[name]:
                origin[name] += f' ({values[name]:.3g} clipped to bounds)'
                values[name] = clipped
    return values, origin


class Space:
    """Enabled parameters <-> unit cube coordinates u in [0, 1]."""

    def __init__(self, cfg, start):
        self.specs = {k: v for k, v in cfg['parameters'].items() if v.get('enabled')}
        self.names = list(self.specs)
        self.start = dict(start)

    def _t(self, name, x):
        s = self.specs[name]
        if s['scale'] == 'log':
            lo, hi = np.log10(s['lower']), np.log10(s['upper'])
            return (np.log10(x) - lo) / (hi - lo)
        return (x - s['lower']) / (s['upper'] - s['lower'])

    def _x(self, name, u):
        s = self.specs[name]
        if s['scale'] == 'log':
            lo, hi = np.log10(s['lower']), np.log10(s['upper'])
            return float(10 ** (lo + u * (hi - lo)))
        return float(s['lower'] + u * (s['upper'] - s['lower']))

    def u0(self):
        return np.array([self._t(n, self.start[n]) for n in self.names])

    def params(self, u):
        p = dict(self.start)
        for name, ui in zip(self.names, u):
            p[name] = self._x(name, float(np.clip(ui, 0., 1.)))
        return p

    def u_of(self, params):
        return np.array([self._t(n, params[n]) for n in self.names])

    def std_physical(self, name, x, std_u):
        """(minus, plus) one-sigma interval in physical units for std_u in cube units."""
        s = self.specs[name]
        if s['scale'] == 'log':
            span = np.log10(s['upper']) - np.log10(s['lower'])
            f = 10 ** (std_u * span)
            return x / f, x * f
        span = s['upper'] - s['lower']
        return x - std_u * span, x + std_u * span

