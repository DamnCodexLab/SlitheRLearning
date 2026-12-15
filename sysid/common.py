"""Paths, file formats and small numeric helpers shared by the sysid tools."""
import csv
import hashlib
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SYSID = REPO / 'sysid'
CONFIG = SYSID / 'config'
DATA = SYSID / 'data'
RESULTS = SYSID / 'results'
MODELS = SYSID / 'models'
TRAINING = REPO / 'training'           # sim, gait, envs (put on sys.path by sysid/__init__.py)
WEBCAM = REPO / 'inference' / 'webcam'

N_JOINTS = 8
JOINTS = [f'j{i:02d}' for i in range(1, N_JOINTS + 1)]  # MuJoCo order, j01 = head


def model_path(model):
    """A model name in hardware/description, or a path to an .xml file (sim.simulation.model_path)."""
    from sim.simulation import model_path as path   # needs mujoco: not imported by the hardware tools
    return path(model)


def import_webcam(name):
    """A module of inference/webcam (arena_warp, lens, snake_tracker, snake_link, ...)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    return importlib.import_module(f'inference.webcam.{name}')


def _yaml():
    try:
        import yaml
    except ImportError:
        sys.exit('PyYAML is missing: conda env update -f training/environment.yaml '
                 '(or pip install pyyaml)')
    return yaml


def load_yaml(path):
    with open(path, encoding='utf-8') as f:
        return _yaml().safe_load(f) or {}


def to_builtin(value):
    """numpy values -> plain Python, so YAML and JSON stay readable."""
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_builtin(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_yaml(path, data, header=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _yaml().safe_dump(to_builtin(data), sort_keys=False, allow_unicode=True)
    if header:
        text = ''.join(f'# {line}\n' for line in header.splitlines()) + text
    path.write_text(text, encoding='utf-8')
    return path


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_builtin(data), indent=2), encoding='utf-8')
    return path


def new_run_dir(kind, name, root=DATA):
    """A fresh directory data/<kind>/<time>_<name>; never reuses an existing one."""
    stamp = time.strftime('%Y%m%d_%H%M%S')
    base = Path(root) / kind / f'{stamp}_{name}'
    path, k = base, 1
    while path.exists():
        path = base.with_name(f'{base.name}_{k}')
        k += 1
    path.mkdir(parents=True)
    return path


def git_state():
    try:
        rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=REPO, capture_output=True,
                               text=True, check=True).stdout.strip() != ''
        return {'commit': rev, 'dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}


def file_sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


class CsvLog:
    """Append rows and flush each one, so a crash keeps everything written so far."""

    def __init__(self, path, header):
        self.path = Path(path)
        self.file = open(self.path, 'w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow(header)
        self.width = len(header)

    def write(self, row):
        if len(row) != self.width:
            raise ValueError(f'{self.path.name}: expected {self.width} values, got {len(row)}')
        self.writer.writerow([f'{v:.6f}' if isinstance(v, float) else v for v in row])
        self.file.flush()

    def close(self):
        self.file.close()


def read_csv(path):
    """Columns as numpy arrays: numeric where every value parses, otherwise strings."""
    with open(path, newline='', encoding='utf-8') as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith('#')]
    if not rows:
        return {}
    header, body = rows[0], rows[1:]
    out = {}
    for i, name in enumerate(header):
        column = [r[i] if i < len(r) else '' for r in body]
        try:
            out[name] = np.array([float(v) if v not in ('', 'nan', 'NaN') else np.nan
                                  for v in column])
        except ValueError:
            out[name] = np.array(column, dtype=object)
    return out


def wrap_deg(a):
    return (np.asarray(a) + 180.) % 360. - 180.


def wrap_rad(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def local_poly(t, y, t_eval, half_window, order=2, deriv=0, min_points=None):
    """Local polynomial regression (Savitzky-Golay for uneven, gappy samples).

    Each output fits a polynomial to the finite samples within +-half_window of
    t_eval. Use deriv=1 for a velocity that averages over several frames instead
    of differencing neighbours. Returns NaN where too few samples are found."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    y2 = y.reshape(len(t), -1)
    good = np.isfinite(t) & np.all(np.isfinite(y2), axis=1)
    t, y2 = t[good], y2[good]
    t_eval = np.atleast_1d(np.asarray(t_eval, float))
    need = min_points or order + 2
    out = np.full((len(t_eval), y2.shape[1]), np.nan)
    lo = np.searchsorted(t, t_eval - half_window)
    hi = np.searchsorted(t, t_eval + half_window, side='right')
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b - a < need:
            continue
        dt = t[a:b] - t_eval[i]
        V = np.vander(dt / half_window, order + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(V, y2[a:b], rcond=None)
        out[i] = coef[deriv] * (1. if deriv == 0 else np.prod(range(1, deriv + 1)) / half_window ** deriv)
    return out.reshape((len(t_eval),) + y.shape[1:])


def zoh(t_knots, values, t_query):
    """Zero-order hold: the last value at or before each query time (first value before)."""
    idx = np.searchsorted(t_knots, t_query, side='right') - 1
    return np.asarray(values)[np.clip(idx, 0, len(t_knots) - 1)]


def robust_std(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))
