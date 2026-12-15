"""Step 2: physical parameters -> a copy of the MuJoCo model. The original is never changed.

    python -m sysid.physical show     # every value with its source
    python -m sysid.physical apply    # -> sysid/models/snake_8_measured.xml

Sources:
  cad        hardware/mechanical exports, via hardware/description/make_description.py
  datasheet  TowerPro MG90S
  spec       design values in config/physical_params.yaml (joint range, control limit)
  estimate   model assumptions (solid-PLA printed parts, guessed wiring), not measurements
  measured   config/physical_params.yaml `measured` (only the total mass)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from .common import CONFIG, MODELS, load_yaml, model_path
from .model.params import xml_for
from .model.servo import DATASHEET

PARAMS = CONFIG / 'physical_params.yaml'


def model_values(model='snake_8'):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(model_path(model)))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    wheel = next(g for g in range(m.ngeom) if m.geom_contype[g] and '_wheel_' in m.body(m.geom_bodyid[g]).name)
    boxes = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    joints = m.actuator_trnid[:, 0]
    return {
        'total_mass_kg': float(m.body_subtreemass[1]),
        # each servo sits in the body on the tail side of its joint (base .. m07)
        'servo_bodies': [m.body(m.body_parentid[m.jnt_bodyid[j]]).name for j in joints],
        'joint_pitch_m': float(m.body('m02').pos[0]),
        'wheel_radius_m': float(m.geom_size[wheel, 0]),
        'wheel_width_m': float(2 * m.geom_size[wheel, 1]),
        'wheel_track_m': float(2 * abs(m.body('m01_wheel_L').pos[1])),
        'top_height_m': float(max(d.geom_xpos[g, 2] + m.geom_size[g, 2] for g in boxes)),
        'joint_range_deg': float(np.degrees(m.jnt_range[joints[0], 1])),
        'ctrl_range_deg': float(np.degrees(m.actuator_ctrlrange[0, 1])),
        'servo_force_Nm': float(m.actuator_forcerange[0, 1]),
    }


def load_params(path):
    p = load_yaml(path)
    rng, ctrl = float(p['spec']['joint_range_deg']), float(p['spec']['control_limit_deg'])
    if not 0 < ctrl < rng <= 90:
        sys.exit(f'{path}: need 0 < control_limit_deg < joint_range_deg <= 90')
    return rng, ctrl, p['measured']['total_mass_kg']


def cmd_show(args):
    v = model_values(args.model)
    rng, ctrl, total = load_params(args.params)
    soft = float(load_yaml(CONFIG / 'hardware.yaml')['soft_limit_deg'])
    rows = [
        ('cad', 'joint pitch', f"{v['joint_pitch_m'] * 1e3:.2f} mm"),
        ('cad', 'wheel radius / width', f"{v['wheel_radius_m'] * 1e3:.2f} / {v['wheel_width_m'] * 1e3:.2f} mm"),
        ('cad', 'wheel track (L-R centres)', f"{v['wheel_track_m'] * 1e3:.2f} mm"),
        ('cad', 'floor to rib top', f"{v['top_height_m'] * 1e3:.1f} mm"),
        ('datasheet', 'servo mass', f"{DATASHEET['servo_mass_kg'] * 1e3:.1f} g x {len(v['servo_bodies'])}"),
        ('datasheet', 'servo stall torque', f"{DATASHEET['stall_torque_Nm']} N m (model {v['servo_force_Nm']}; "
                                            'measure in step 3 with --stall-torque)'),
        ('datasheet', 'servo no-load speed', f"{DATASHEET['no_load_speed_rad_s']} rad/s (step 3 measures it)"),
        ('spec', 'joint range', f"+-{rng:g} deg (model {v['joint_range_deg']:.1f})"),
        ('spec', 'control limit', f"+-{ctrl:g} deg (model ctrlrange {v['ctrl_range_deg']:.1f}, "
                                  f"hardware.yaml soft_limit_deg {soft:g})"),
        ('estimate', 'total mass (model)', f"{v['total_mass_kg'] * 1e3:.1f} g: solid-PLA parts + wiring guess"),
        ('measured', 'total mass', 'not measured' if total is None else f'{total * 1e3:.1f} g'),
    ]
    for source, name, value in rows:
        print(f'{source:<10} {name:<27} {value}')
    if soft > ctrl:
        print(f'WARNING: hardware.yaml soft_limit_deg {soft:g} is above control_limit_deg {ctrl:g}')
    if total is None:
        print('\nto measure: total mass (fill measured.total_mass_kg in config/physical_params.yaml)')


def cmd_apply(args):
    import mujoco
    v = model_values(args.model)
    rng, ctrl, total = load_params(args.params)
    src = model_path(args.model)
    spec = mujoco.MjSpec.from_file(str(src))
    for act in spec.actuators:
        spec.joint(act.target).range = np.radians([-rng, rng])
        act.ctrlrange = np.radians([-ctrl, ctrl])
    changes = [f"joint range +-{v['joint_range_deg']:.1f} -> +-{rng:g} deg, "
               f"ctrlrange +-{v['ctrl_range_deg']:.1f} -> +-{ctrl:g} deg (spec)"]
    if total is None:
        changes.append('masses: model estimate kept (measured.total_mass_kg is null)')
    else:
        # Servo masses are datasheet values; only the estimated rest (printed parts, wiring) is scaled.
        servo, bodies = DATASHEET['servo_mass_kg'], v['servo_bodies']
        fixed = servo * len(bodies)
        if total <= fixed:
            sys.exit(f'total_mass_kg {total} is not above the servo masses ({fixed:.4f} kg)')
        f = (total - fixed) / (v['total_mass_kg'] - fixed)
        for b in spec.bodies[1:]:                       # [0] is the world
            keep = servo if b.name in bodies else 0.
            new = keep + f * (b.mass - keep)
            b.fullinertia = np.asarray(b.fullinertia) * (new / b.mass)   # centre of mass unchanged
            b.mass = new
        changes.append(f"total mass {v['total_mass_kg']:.4f} -> {total:.4f} kg "
                       f'(non-servo mass x {f:.3f}, servos {servo * 1e3:.1f} g each kept)')
    out = Path(args.out or MODELS / f'{args.model}_measured.xml')
    if out.exists() and not args.force:
        sys.exit(f'{out} exists; pass --force or choose --out')
    m = spec.compile()                                  # check the edited model before writing it
    if total is not None and abs(m.body_subtreemass[1] - total) > 1e-6:
        sys.exit(f'internal error: compiled mass {m.body_subtreemass[1]:.6f} != {total}')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml_for(spec, out), encoding='utf-8')
    log = out.with_suffix('.changes.txt')
    log.write_text(f'source: {src}\nparams: {args.params}\n' + '\n'.join(changes) + '\n', encoding='utf-8')
    print('\n'.join(changes))
    print(f'wrote {out} (use it with `model:` in config/sysid.yaml)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name, fn in (('show', cmd_show), ('apply', cmd_apply)):
        p = sub.add_parser(name)
        p.add_argument('--params', default=str(PARAMS))
        p.add_argument('--model', default='snake_8')
        p.set_defaults(fn=fn)
        if name == 'apply':
            p.add_argument('--out')
            p.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    main()
