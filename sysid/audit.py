"""Print the dynamics-relevant values of a MuJoCo model (input to model_audit.md).

    python -m sysid.audit                 # hardware/description/snake_8.xml
    python -m sysid.audit --model sysid/models/snake_8_calibrated.xml
"""
import argparse

import mujoco
import numpy as np

from .model.params import ModelParams
from .common import model_path


def audit(model):
    m = mujoco.MjModel.from_xml_path(str(model_path(model)))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(int(1.0 / m.opt.timestep)):        # settle on the floor
        mujoco.mj_step(m, d)
    mp = ModelParams(m)
    g = -m.opt.gravity[2]
    print(f'model {model_path(model)}')
    print(f'timestep {m.opt.timestep} s, integrator {m.opt.integrator}, cone {m.opt.cone}, '
          f'impratio {m.opt.impratio}, noslip_iterations {m.opt.noslip_iterations}')
    print(f'total mass {m.body_subtreemass[1]:.4f} kg')
    mod = [b for b in range(1, m.nbody) if '_wheel_' not in m.body(b).name and m.body_mass[b] > 0]
    print('body masses (g):', ', '.join(f'{m.body(b).name} {1e3 * m.body_mass[b]:.1f}' for b in mod))
    wb = [b for b in range(1, m.nbody) if '_wheel_' in m.body(b).name]
    print(f'wheels: {len(wb)} bodies, mass {1e3 * m.body_mass[wb[0]]:.2f} g each, radius {1e3 * mp.radius:.2f} mm, '
          f'half width {1e3 * m.geom_size[mp.wheel_geoms[0], 1]:.2f} mm')
    print(f'floor friction {m.geom_friction[mp.floor]}, wheel geom friction {m.geom_friction[mp.wheel_geoms[0]]}')
    print(f'contact condim floor/wheel {m.geom_condim[mp.floor]}/{m.geom_condim[mp.wheel_geoms[0]]} '
          f'(3 = no rolling/torsional friction), solref {m.geom_solref[mp.wheel_geoms[0]]}, '
          f'solimp {m.geom_solimp[mp.wheel_geoms[0]]}')
    other = [i for i in range(m.ngeom) if m.geom_contype[i] and i not in mp.wheel_geoms and i != mp.floor]
    print(f'other colliding geoms: {len(other)}')
    # Normal force per geom from the settled contacts.
    load = {}
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        mujoco.mj_contactForce(m, d, i, f6)
        other_g = c.geom2 if c.geom1 == mp.floor else c.geom1
        name = m.body(m.geom_bodyid[other_g]).name
        load[name] = load.get(name, 0.) + f6[0]
    vals = np.array(list(load.values()))
    print(f'settled contacts: {d.ncon} on {len(load)} bodies, normal force {vals.min():.3f}-{vals.max():.3f} N '
          f'(sum {vals.sum():.3f} N vs weight {m.body_subtreemass[1] * g:.3f} N)')
    print(f'  non-wheel bodies touching the floor: {[n for n in load if "_wheel_" not in n] or "none"}')
    print(f'wheel axle: damping {m.dof_damping[mp.wheel_dof[0]]:.3g}, frictionloss {m.dof_frictionloss[mp.wheel_dof[0]]:.3g}, '
          f'armature {m.dof_armature[mp.wheel_dof[0]]:.3g}')
    print(f'servo joints: damping {m.dof_damping[mp.servo_dof[0]]:.3g}, frictionloss {m.dof_frictionloss[mp.servo_dof[0]]:.3g}, '
          f'armature {m.dof_armature[mp.servo_dof[0]]:.3g}, range (deg) '
          f'{np.degrees(m.jnt_range[m.dof_jntid[mp.servo_dof[0]]]).round(1)}')
    a = mp.act[0]
    print(f'actuators: {m.nu}, kp {m.actuator_gainprm[a, 0]:.3g}, biasprm {m.actuator_biasprm[a, :3]}, '
          f'forcerange {m.actuator_forcerange[a]}, ctrlrange (deg) {np.degrees(m.actuator_ctrlrange[a]).round(1)}, '
          f'forcelimited {m.actuator_forcelimited[a]}')
    kp, b = m.actuator_gainprm[a, 0], m.dof_damping[mp.servo_dof[0]]
    print(f'  implied: omega_max = force/damping = {m.actuator_forcerange[a, 1] / b:.1f} rad/s '
          f'(saturated), small-signal time constant damping/kp = {1e3 * b / kp:.1f} ms')
    print('parameter values (sysid units):', {k: float(f'{v:.4g}') for k, v in mp.nominal.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='snake_8')
    audit(ap.parse_args(argv).model)


if __name__ == '__main__':
    main()
