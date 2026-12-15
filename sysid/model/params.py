"""Physical parameters that system identification may change, and how they map onto MjModel.

Model parameters (applied to MjModel):
  wheel_mu            sliding friction of the wheels on the floor (lateral grip). The floor's own
                      coefficient is set to 0 because MuJoCo uses the larger of the two.
  wheel_crr           rolling-resistance ratio F/N of one wheel. condim=3 ignores the geom's
                      rolling coefficient, so it becomes Coulomb friction on the wheel axle:
                      frictionloss = wheel_crr * wheel_radius * mean static wheel load.
  wheel_damping       viscous axle damping (N m s/rad): force = damping * v / r^2.
  servo_kp            position gain (N m/rad) of every servo.
  servo_damping       joint damping of the servo joints (N m s/rad). With the torque limit it sets
                      the no-load speed: omega_max = servo_force / servo_damping.
  servo_force         servo torque limit (N m).
  servo_armature      reflected rotor inertia (kg m^2).
  servo_frictionloss  Coulomb friction of the servo joints (N m).
Command parameters (applied to the target before MuJoCo, see model/replay.py):
  motor_delay         seconds between the board receiving a command and the servo acting on it.
  motor_gain          joint angle per commanded degree, per joint (list) or shared.
  motor_offset        joint angle at command 0, degrees, per joint (list) or shared.
"""
import os
import re
from pathlib import Path

import numpy as np


MODEL_KEYS = ('wheel_mu', 'wheel_crr', 'wheel_damping', 'servo_kp', 'servo_damping',
              'servo_force', 'servo_armature', 'servo_frictionloss')
COMMAND_KEYS = ('motor_delay', 'motor_gain', 'motor_offset')
UNITS = {'wheel_mu': '-', 'wheel_crr': '-', 'wheel_damping': 'N m s/rad', 'servo_kp': 'N m/rad',
         'servo_damping': 'N m s/rad', 'servo_force': 'N m', 'servo_armature': 'kg m^2',
         'servo_frictionloss': 'N m', 'motor_delay': 's', 'motor_gain': '-', 'motor_offset': 'deg'}


class ModelParams:
    """Remembers the nominal model and applies parameter dictionaries on top of it."""

    def __init__(self, m):
        names = [f'j{i:02d}_V' for i in range(1, m.nu + 1)]
        self.act = np.array([m.actuator(n).id for n in names])
        servo_joints = [m.joint(n).id for n in names]
        self.servo_dof = m.jnt_dofadr[servo_joints]
        self.wheel_dof = np.array([m.jnt_dofadr[j] for j in range(m.njnt) if '_wheel_' in m.joint(j).name])
        self.wheel_geoms = np.array([g for g in range(m.ngeom) if m.geom_contype[g]
                                     and '_wheel_' in m.body(m.geom_bodyid[g]).name])
        self.floor = m.geom('floor').id
        self.radius = float(m.geom_size[self.wheel_geoms[0], 0])
        mass = float(m.body_subtreemass[1])
        self.wheel_load = mass * -m.opt.gravity[2] / len(self.wheel_geoms)
        self.saved = {
            'geom_friction': m.geom_friction.copy(),
            'dof_damping': m.dof_damping.copy(),
            'dof_frictionloss': m.dof_frictionloss.copy(),
            'dof_armature': m.dof_armature.copy(),
            'actuator_gainprm': m.actuator_gainprm.copy(),
            'actuator_biasprm': m.actuator_biasprm.copy(),
            'actuator_forcerange': m.actuator_forcerange.copy(),
        }
        self.nominal = self.read(m)

    def read(self, m):
        """Current values in the units of the parameter list (shared values: the mean)."""
        w, s = self.wheel_dof, self.servo_dof
        mu = m.geom_friction[self.wheel_geoms, 0]
        floor = m.geom_friction[self.floor, 0]
        return {
            'wheel_mu': float(np.mean(np.maximum(mu, floor))),
            'wheel_crr': float(np.mean(m.dof_frictionloss[w]) / (self.radius * self.wheel_load)),
            'wheel_damping': float(np.mean(m.dof_damping[w])),
            'servo_kp': float(np.mean(m.actuator_gainprm[self.act, 0])),
            'servo_damping': float(np.mean(m.dof_damping[s])),
            'servo_force': float(np.mean(m.actuator_forcerange[self.act, 1])),
            'servo_armature': float(np.mean(m.dof_armature[s])),
            'servo_frictionloss': float(np.mean(m.dof_frictionloss[s])),
        }

    def restore(self, m):
        for name, value in self.saved.items():
            getattr(m, name)[:] = value

    def apply(self, m, params):
        """Reset to nominal, then set every model parameter present in params."""
        self.restore(m)
        p = {k: v for k, v in params.items() if k in MODEL_KEYS and v is not None}
        unknown = set(params) - set(MODEL_KEYS) - set(COMMAND_KEYS)
        if unknown:
            raise KeyError(f'unknown parameters: {sorted(unknown)}')
        if 'wheel_mu' in p:
            m.geom_friction[self.wheel_geoms, 0] = p['wheel_mu']
            m.geom_friction[self.floor, 0] = 0.
        if 'wheel_crr' in p:
            m.dof_frictionloss[self.wheel_dof] = p['wheel_crr'] * self.radius * self.wheel_load
        if 'wheel_damping' in p:
            m.dof_damping[self.wheel_dof] = p['wheel_damping']
        if 'servo_kp' in p:
            m.actuator_gainprm[self.act, 0] = p['servo_kp']
            m.actuator_biasprm[self.act, 1] = -p['servo_kp']
        if 'servo_damping' in p:
            m.dof_damping[self.servo_dof] = p['servo_damping']
        if 'servo_force' in p:
            m.actuator_forcerange[self.act] = [-p['servo_force'], p['servo_force']]
        if 'servo_armature' in p:
            m.dof_armature[self.servo_dof] = p['servo_armature']
        if 'servo_frictionloss' in p:
            m.dof_frictionloss[self.servo_dof] = p['servo_frictionloss']


def command_transform(params, n):
    """(delay s, gain (n,), offset deg (n,)) from a parameter dictionary."""
    delay = float(params.get('motor_delay') or 0.)
    gain = np.broadcast_to(np.asarray(params.get('motor_gain', 1.), float), (n,)).copy()
    offset = np.broadcast_to(np.asarray(params.get('motor_offset', 0.), float), (n,)).copy()
    return delay, gain, offset


def set_damping(joint, value):
    """Linear joint damping; newer MuJoCo stores spec damping as a polynomial (array)."""
    if np.ndim(joint.damping):
        d = np.array(joint.damping, float)
        d[0] = value
        joint.damping = d
    else:
        joint.damping = value


def apply_to_spec(spec, params, model=None):
    """Write model parameters into an MjSpec (to save a calibrated XML)."""
    import mujoco
    m = model if model is not None else spec.compile()
    mp = ModelParams(m)
    p = {k: v for k, v in params.items() if k in MODEL_KEYS and v is not None}
    for geom in spec.geoms:
        if 'wheel_mu' in p and geom.contype and '_wheel_' in geom.parent.name:
            geom.friction[0] = p['wheel_mu']
        if 'wheel_mu' in p and geom.name == 'floor':
            geom.friction[0] = 0.
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if '_wheel_' in joint.name:
            if 'wheel_crr' in p:
                joint.frictionloss = p['wheel_crr'] * mp.radius * mp.wheel_load
            if 'wheel_damping' in p:
                set_damping(joint, p['wheel_damping'])
        else:
            if 'servo_damping' in p:
                set_damping(joint, p['servo_damping'])
            if 'servo_armature' in p:
                joint.armature = p['servo_armature']
            if 'servo_frictionloss' in p:
                joint.frictionloss = p['servo_frictionloss']
    for act in spec.actuators:
        if 'servo_kp' in p:
            act.gainprm[0] = p['servo_kp']
            act.biasprm[1] = -p['servo_kp']
        if 'servo_force' in p:
            act.forcerange = [-p['servo_force'], p['servo_force']]
    return spec


def xml_for(spec, out):
    """XML text for a model saved at `out`, with mesh paths pointing at hardware/description/meshes."""
    xml = spec.to_xml()
    from sim.simulation import DESCRIPTION
    rel = Path(os.path.relpath(DESCRIPTION / 'meshes', Path(out).parent)).as_posix()
    return re.sub(r'meshdir="[^"]*"', f'meshdir="{rel}"', xml, count=1)
