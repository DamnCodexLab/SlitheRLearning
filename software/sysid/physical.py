"""Measured physical parameters -> a copy of the MuJoCo model. The original is never changed.

    python -m sysid.physical init          # write config/physical_params.yaml from the model
    python -m sysid.physical show          # measured vs model, side by side
    python -m sysid.physical apply         # -> sysid/models/snake_8_measured.xml

Fill only `measured` fields you actually measured; leave the rest null (unknown).
Module k = rib m0k with the servo coupler in front of it, its wiring and its two wheels.
The base is the tail coupler with its servo (it has no wheels).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from .common import CONFIG, DESCRIPTION, MODELS, N_JOINTS, load_yaml, save_yaml
from .model.params import xml_for

TEMPLATE = CONFIG / 'physical_params.yaml'
DATASHEET_NOTE = 'TowerPro MG90S datasheet (not a measurement): 1.8 kg cm and 0.1 s/60 deg at 4.8 V'


def model_values(model='snake_8'):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(DESCRIPTION / f'{model}.xml'))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    wheel_bodies = [b for b in range(m.nbody) if '_wheel_' in m.body(b).name]
    wheel_geom = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] == wheel_bodies[0]][0]
    out = {'total_mass_kg': float(m.body_subtreemass[1]), 'wheel_mass_kg': float(m.body_mass[wheel_bodies[0]]),
           'base_kg': float(m.body_mass[m.body('base').id])}
    for i in range(1, m.nu + 1):
        b = m.body(f'm{i:02d}').id
        out[f'm{i:02d}_kg'] = float(m.body_mass[b] + 2 * m.body_mass[wheel_bodies[0]])
    out['joint_pitch_m'] = float(m.body('m02').pos[0])
    out['wheel_radius_m'] = float(m.geom_size[wheel_geom, 0])
    out['wheel_width_m'] = float(2 * m.geom_size[wheel_geom, 1])
    out['wheel_track_m'] = float(2 * abs(m.body('m01_wheel_L').pos[1]))
    zmax = max(d.geom_xpos[g, 2] + m.geom_size[g, 2]
               for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX)
    out['top_height_m'] = float(zmax)
    out['joint_limit_deg'] = float(np.degrees(m.jnt_range[m.joint('j01_V').id, 1]))
    out['stall_torque_Nm'] = float(m.actuator_forcerange[0, 1])
    return out


def field(model, unit, how, **extra):
    return dict({'measured': None, 'model': model, 'unit': unit, 'how': how}, **extra)


def cmd_init(args):
    path = Path(args.out)
    if path.exists() and not args.force:
        sys.exit(f'{path} exists; it may hold measurements. Use --force to replace it.')
    v = model_values()
    modules = {'base': field(v['base_kg'], 'kg', 'tail coupler with its servo, wires to the next rib')}
    for i in range(1, N_JOINTS + 1):
        modules[f'm{i:02d}'] = field(v[f'm{i:02d}_kg'], 'kg', ('m01 is the tail-most rib, m08 the head rib; '
                                                              'rib + coupler + servo + 2 wheels') if i == 1 else '')
    data = {
        'robot': {
            'total_mass_kg': field(v['total_mass_kg'], 'kg', 'whole robot on a scale, tether lifted off'),
            'wheel_mass_kg': field(v['wheel_mass_kg'], 'kg', 'one wheel with its axle screw'),
        },
        'modules': modules,
        'geometry': {
            'joint_pitch_m': field(v['joint_pitch_m'], 'm', 'distance between neighbouring servo axes'),
            'wheel_radius_m': field(v['wheel_radius_m'], 'm', 'half the outer diameter (caliper)'),
            'wheel_width_m': field(v['wheel_width_m'], 'm', 'tyre width'),
            'wheel_track_m': field(v['wheel_track_m'], 'm', 'centre of left wheel to centre of right wheel'),
            'top_height_m': field(v['top_height_m'], 'm', 'floor to the top of the green ribs'),
        },
        'joint_limits_deg': {f'j{i:02d}': {'measured_negative': None, 'measured_positive': None,
                                           'model': v['joint_limit_deg'], 'unit': 'deg',
                                           'how': 'servos limp: bend by hand to the mechanical stop, '
                                                  'measure the angle (j01 = head joint)'}
                             for i in range(1, N_JOINTS + 1)},
        'servo': {
            'type': {'value': 'MG90S', 'source': 'software/arduino/README.md'},
            'supply_voltage_V': field(None, 'V', 'multimeter at the servo connector while the gait runs'),
            'stall_torque_Nm': field(v['stall_torque_Nm'], 'N m', 'weight on a lever until the servo cannot hold',
                                     datasheet=0.176, datasheet_source=DATASHEET_NOTE),
            'no_load_speed_s_per_60deg': field(None, 's', 'from actuator_test step results',
                                               datasheet=0.1, datasheet_source=DATASHEET_NOTE),
            'pulse_mapping': {'value': 'see config/hardware.yaml (center_us, us_per_deg)'},
        },
        'camera': {
            'height_above_floor_m': field(None, 'm', 'tape measure from the floor to the lens'),
        },
        'floor': {'surface': {'value': None, 'how': 'material of the arena floor'}},
    }
    save_yaml(path, data, header=(
        'Measured physical parameters. Fill `measured` (or measured_negative/positive) only with values\n'
        'you measured; null means unknown and the model value is kept. `model` is the current value in\n'
        'hardware/description/snake_8.xml, for comparison only. Masses in kg, lengths in m.'))
    print(f'wrote {path}')


def measured(entry):
    return None if entry is None else entry.get('measured')


def cmd_show(args):
    data = load_yaml(args.params)
    for section, entries in data.items():
        for name, e in entries.items():
            if not isinstance(e, dict) or 'model' not in e:
                continue
            m = measured(e)
            extra = ''
            if 'measured_negative' in e:
                m = (e.get('measured_negative'), e.get('measured_positive'))
            if m is None or (isinstance(m, tuple) and None in m):
                extra = '  unknown'
            elif not isinstance(m, tuple) and e['model']:
                extra = f'  ({(m / e["model"] - 1) * 100:+.0f} %)'
            print(f"{section}.{name:<28} model {e['model']!s:<12} measured {m!s:<14}{extra}")


def cmd_apply(args):
    import mujoco
    data = load_yaml(args.params)
    src = DESCRIPTION / f'{args.model}.xml'
    spec = mujoco.MjSpec.from_file(str(src))
    v = model_values(args.model)
    changes = []

    def note(what, old, new):
        changes.append(f'{what}: {old:.6g} -> {new:.6g}')

    def scale_body(body, mass):
        old = body.mass
        body.fullinertia = np.asarray(body.fullinertia) * (mass / old)
        body.mass = mass
        note(f'{body.name} mass', old, mass)

    wheels = [b for b in spec.bodies if '_wheel_' in b.name]
    w_mass = measured(data['robot']['wheel_mass_kg'])
    if w_mass is not None:
        for b in wheels:
            scale_body(b, w_mass)
    w_mass = w_mass if w_mass is not None else v['wheel_mass_kg']
    mods = data['modules']
    if any(measured(mods[k]) is not None for k in mods):
        for k, e in mods.items():
            if measured(e) is None:
                continue
            body = spec.body(k)
            scale_body(body, measured(e) - (0 if k == 'base' else 2 * w_mass))
    elif measured(data['robot']['total_mass_kg']) is not None:
        total = measured(data['robot']['total_mass_kg'])
        rest = [spec.body(k) for k in mods]
        f = (total - w_mass * len(wheels)) / sum(b.mass for b in rest)
        for b in rest:
            scale_body(b, b.mass * f)
        changes.append(f'all module bodies scaled by {f:.4f} to match the total mass')
    geo = data['geometry']
    r = measured(geo['wheel_radius_m'])
    width = measured(geo['wheel_width_m'])
    for b in wheels:
        for g in b.geoms:
            if g.contype:
                if r is not None:
                    g.size[0] = r
                if width is not None:
                    g.size[1] = width / 2
    if r is not None:
        base = spec.body('base')
        axle = -spec.body('m01_wheel_L').pos[2]
        new_z = r + axle
        note('wheel radius', v['wheel_radius_m'], r)
        note('base height', base.pos[2], new_z)
        base.pos[2] = new_z
    if width is not None:
        note('wheel width', v['wheel_width_m'], width)
    track = measured(geo['wheel_track_m'])
    if track is not None:
        for b in wheels:
            b.pos[1] = np.sign(b.pos[1]) * track / 2
        note('wheel track', v['wheel_track_m'], track)
    pitch = measured(geo['joint_pitch_m'])
    if pitch is not None:
        for i in range(2, N_JOINTS + 1):
            spec.body(f'm{i:02d}').pos[0] = pitch
        note('joint pitch (visual meshes not moved)', v['joint_pitch_m'], pitch)
    for j, e in data['joint_limits_deg'].items():
        lo, hi = e.get('measured_negative'), e.get('measured_positive')
        if lo is None and hi is None:
            continue
        joint = spec.joint(f'{j}_V')
        act = spec.actuator(f'{j}_V')
        rng = np.array(joint.range)
        if lo is not None:
            rng[0] = -abs(np.radians(lo))
        if hi is not None:
            rng[1] = abs(np.radians(hi))
        changes.append(f'{j} range: {np.degrees(joint.range).round(1)} -> {np.degrees(rng).round(1)} deg')
        joint.range = rng
        act.ctrlrange = rng
    stall = measured(data['servo']['stall_torque_Nm'])
    if stall is not None:
        for act in spec.actuators:
            act.forcerange = [-stall, stall]
        note('servo torque limit', v['stall_torque_Nm'], stall)
    if not changes:
        sys.exit('no measured values: nothing to apply')
    out = Path(args.out or MODELS / f'{args.model}_measured.xml')
    if out.exists() and not args.force:
        sys.exit(f'{out} exists; pass --force or choose --out')
    out.parent.mkdir(parents=True, exist_ok=True)
    spec.compile()                      # check the edited model before writing it
    out.write_text(xml_for(spec, out), encoding='utf-8')
    log = out.with_suffix('.changes.txt')
    log.write_text(f'source: {src}\nparams: {args.params}\n' + '\n'.join(changes) + '\n', encoding='utf-8')
    print('\n'.join(changes))
    print(f'wrote {out} (use it with `model:` in config/sysid.yaml)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('init')
    p.add_argument('--out', default=str(TEMPLATE))
    p.add_argument('--force', action='store_true')
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser('show')
    p.add_argument('--params', default=str(TEMPLATE))
    p.set_defaults(fn=cmd_show)
    p = sub.add_parser('apply')
    p.add_argument('--params', default=str(TEMPLATE))
    p.add_argument('--model', default='snake_8')
    p.add_argument('--out')
    p.add_argument('--force', action='store_true')
    p.set_defaults(fn=cmd_apply)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    main()
