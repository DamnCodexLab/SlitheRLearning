"""Calibrated model XML and a training sim config (python train.py --sim-config)."""
import sys
from pathlib import Path

from ..common import MODELS, SOFTWARE, load_yaml, save_yaml
from ..model.params import COMMAND_KEYS


def cmd_export(args):
    import mujoco

    from ..model.params import apply_to_spec
    from ..common import model_path
    fit_dir = Path(args.fit)
    fr = load_yaml(fit_dir / 'fit_result.yaml')
    params = load_yaml(fit_dir / 'calibrated_params.yaml')['params']
    src = model_path(fr['model'])
    spec = mujoco.MjSpec.from_file(str(src))
    apply_to_spec(spec, params)
    name = args.name or f"{src.stem}_calibrated"
    MODELS.mkdir(parents=True, exist_ok=True)
    xml = MODELS / f'{name}.xml'
    if xml.exists() and not args.force:
        sys.exit(f'{xml} exists; choose --name or pass --force')
    from ..model.params import xml_for
    spec.compile()
    xml.write_text(xml_for(spec, xml), encoding='utf-8')   # meshes stay in hardware/description
    rnd = randomization_ranges(fr, params, args.min_spread, src)
    cfg_path = MODELS / f'{name}_sim.yaml'
    save_yaml(cfg_path, {'model': str(xml.relative_to(SOFTWARE)), 'randomize': rnd,
                         'command': {k: params.get(k) for k in COMMAND_KEYS},
                         'source': str(fit_dir)}, header=(
        'Calibrated simulation for training: python train.py --sim-config ' + str(cfg_path.relative_to(SOFTWARE))
        + '\nrandomize: ranges centred on fitted or measured values (+-2 sigma, at least +-min_spread).'
        + '\nKeys not listed (e.g. wheel_scale, kp_scale, motor_offset) keep sim/randomization.py DEFAULTS.'
        + '\ncommand: motor_gain/offset are not applied by the training simulation. Put -offset/gain into'
        + '\ntrim_deg of config/hardware.yaml (then re-run the actuator sweep) so the real offsets are ~0.'))
    print(f'wrote {xml}\nwrote {cfg_path}')


def randomization_ranges(fr, params, min_spread, model_file):
    """Ranges for sim.randomization centred on the fitted values (only keys it knows)."""
    from ..model.params import ModelParams
    import mujoco
    mp = ModelParams(mujoco.MjModel.from_xml_path(str(model_file)))
    out = {}

    def span(name, value):
        """Two-sigma range (log-normal, the optimizer works in log units), at least +-min_spread."""
        lo, hi = value * (1 - min_spread), value * (1 + min_spread)
        r = fr['fitted'].get(name)
        if r is not None and value > 0:
            s_lo, s_hi = r['one_sigma_interval']
            if s_lo and s_lo > 0:
                lo = min(lo, value * (s_lo / value) ** 2)
            if s_hi:
                hi = max(hi, value * (s_hi / value) ** 2)
        return [float(lo), float(hi)]

    def known(name):
        """Fitted, or measured on the bench / in pull tests. Anything else (a model default) keeps
        the wide training range instead of being narrowed around an unverified value."""
        if params.get(name) is None:
            return False
        origin = str((fr.get('fixed_origin') or {}).get(name, ''))
        return name in fr['fitted'] or origin.startswith(('actuator tests', 'pull tests'))

    if known('wheel_mu'):
        out['friction'] = span('wheel_mu', params['wheel_mu'])
    if known('wheel_crr'):
        lo, hi = span('wheel_crr', params['wheel_crr'])
        k = mp.radius * mp.wheel_load
        out['wheel_frictionloss'] = [lo * k, hi * k]
    if known('wheel_damping'):
        out['wheel_damping'] = span('wheel_damping', params['wheel_damping'])
    if known('motor_delay'):
        d = params['motor_delay']
        r = fr['fitted'].get('motor_delay')
        sd = (r['one_sigma_interval'][1] - d) if r else 0.
        out['motor_delay'] = [max(0., d - max(2 * sd, 0.02)), d + max(2 * sd, 0.02)]
    return out

