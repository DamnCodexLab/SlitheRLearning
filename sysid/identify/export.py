"""Calibrated model XML, and the values to copy into the training model and randomization."""
import sys
from pathlib import Path

from ..common import MODELS, REPO, load_yaml, save_yaml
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
    save_yaml(cfg_path, {'model': xml.relative_to(REPO).as_posix(), 'randomize': rnd,
                         'command': {k: params.get(k) for k in COMMAND_KEYS},
                         'source': str(fit_dir)}, header=(
        'Training does not read this file. Copy the values by hand (sysid/README.md step 7).'
        + '\nrandomize: for RANDOMIZATION in training/sim/config.py; ranges centred on fitted'
        + '\nor measured values (+-2 sigma, at least +-min_spread).'
        + '\nKeys not listed (e.g. wheel_scale, kp_scale, motor_offset) keep their values there.'
        + '\ncommand: motor_gain/offset are not applied by the training simulation. Put -offset/gain into'
        + '\nTRIM_DEG of arduino/policy_servo (then re-run the actuator sweep) so the real offsets are ~0.'))
    print(f'wrote {xml}\nwrote {cfg_path}')


def randomization_ranges(fr, params, min_spread, model_file):
    """Ranges for sim.randomization centred on the fitted values (only keys it knows: friction,
    axle_friction, motor_delay). A fitted wheel_damping stays in the exported model, unrandomized."""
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
        """Fitted, or measured on the bench. Anything else (a model value) keeps the training
        range of sim/config.py instead of being narrowed around it."""
        if params.get(name) is None:
            return False
        origin = str((fr.get('fixed_origin') or {}).get(name, ''))
        return name in fr['fitted'] or origin.startswith('actuator tests')

    if known('wheel_mu'):
        out['friction'] = span('wheel_mu', params['wheel_mu'])
    if known('wheel_crr'):
        lo, hi = span('wheel_crr', params['wheel_crr'])
        k = mp.radius * mp.wheel_load
        out['axle_friction'] = [lo * k, hi * k]
    if known('motor_delay'):
        d = params['motor_delay']
        r = fr['fitted'].get('motor_delay')
        sd = (r['one_sigma_interval'][1] - d) if r else 0.
        out['motor_delay'] = [max(0., d - max(2 * sd, 0.02)), d + max(2 * sd, 0.02)]
    return out

