"""Effective servo model: one MuJoCo hinge with the snake's position actuator.

Only three numbers are identifiable from no-load bench tests: the delay, the saturated speed
omega_max = force / damping (motor torque-speed line) and the small-signal time constant
T = damping / kp. The force limit is the datasheet value unless measured, so kp and damping
are effective values, not the servo internals.
"""
import mujoco
import numpy as np

from ..common import model_path, zoh

# MG90S datasheet (TowerPro): 1.8 kg cm at 4.8 V = 0.176 N m, 0.1 s/60 deg = 10.5 rad/s, 13.4 g
# (the servo mass make_description.py uses).
DATASHEET = {'stall_torque_Nm': 0.176, 'no_load_speed_rad_s': 10.5, 'servo_mass_kg': 0.0134,
             'source': 'TowerPro MG90S datasheet, 4.8 V'}


def load_inertia(joint, moving):
    """Inertia (kg m^2) of the moving side about the joint axis, straight pose, from snake_8.xml."""
    m = mujoco.MjModel.from_xml_path(str(model_path('snake_8')))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    jid = m.joint(f'j{joint:02d}_V').id
    axis_pos = d.xanchor[jid]
    child = m.jnt_bodyid[jid]
    sub = set()
    for b in range(1, m.nbody):           # bodies in the child's subtree = head side
        p = b
        while p > 0:
            if p == child:
                sub.add(b)
                break
            p = m.body_parentid[p]
    side = sub if moving == 'head' else set(range(1, m.nbody)) - sub
    J = 0.
    for b in side:
        R = d.ximat[b].reshape(3, 3)
        I = R @ np.diag(m.body_inertia[b]) @ R.T
        r = d.xipos[b] - axis_pos
        J += I[2, 2] + m.body_mass[b] * (r[0] ** 2 + r[1] ** 2)
    return float(J), float(m.dof_armature[m.jnt_dofadr[jid]]), float(m.dof_frictionloss[m.jnt_dofadr[jid]])


def servo_response(p, t_cmd, cmd, t_eval, gain, offset, J, armature, frictionloss, force, theta0):
    """One hinge driven by a MuJoCo position actuator: the same actuator model as the snake.

    p = (delay s, omega_max rad/s, T s): damping = force / omega_max (motor torque-speed line),
    kp = damping / T (small-signal time constant)."""
    delay, omega, T = p
    b = force / omega
    kp = b / T
    xml = f"""<mujoco><option timestep="0.001" gravity="0 0 0" integrator="implicitfast"/>
      <worldbody><body><joint name="j" axis="0 0 1" damping="{b}" armature="{armature}"
        frictionloss="{frictionloss}"/>
        <inertial pos="0 0 0" mass="1" diaginertia="{J} {J} {J}"/></body></worldbody>
      <actuator><position joint="j" kp="{kp}" forcerange="{-force} {force}" ctrlrange="-3 3"/></actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[0] = np.radians(theta0)
    t = np.arange(t_eval[0] - 0.5, t_eval[-1] + 1e-9, 1e-3)
    u = np.radians(gain * zoh(np.asarray(t_cmd) + delay, cmd, t) + offset)
    q = np.empty(len(t))
    for k in range(len(t)):
        q[k] = d.qpos[0]
        d.ctrl[0] = u[k]
        mujoco.mj_step(m, d)
    return np.degrees(np.interp(t_eval, t, q))


def fit_servo(tests, gain, offset, J, armature, frictionloss, force, sigma_deg):
    from scipy.optimize import least_squares
    lo = np.array([0., np.log(1.), np.log(0.002)])
    hi = np.array([0.25, np.log(40.), np.log(0.3)])

    def unpack(z):
        return (z[0], np.exp(z[1]), np.exp(z[2]))

    def resid(z):
        p = unpack(z)
        out = []
        for d in tests:
            sim = servo_response(p, d['t_cmd'], d['cmd'], d['t'], gain, offset, J, armature, frictionloss,
                                 force, d['theta'][0])
            out.append((sim - d['theta']) / sigma_deg)
        return np.concatenate(out)

    best = None
    for z0 in ([0.03, np.log(8.), np.log(0.02)], [0.08, np.log(4.), np.log(0.05)], [0.01, np.log(15.), np.log(0.01)]):
        r = least_squares(resid, z0, bounds=(lo, hi), loss='soft_l1', f_scale=3., diff_step=1e-2)
        if best is None or r.cost < best.cost:
            best = r
    delay, omega, T = unpack(best.x)
    Jac = best.jac
    s2 = 2 * best.cost / max(len(best.fun) - 3, 1)
    cov = np.linalg.pinv(Jac.T @ Jac) * s2
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    rms = float(np.sqrt(np.mean((best.fun * sigma_deg) ** 2)))
    return {'delay_s': float(delay), 'delay_std_s': float(sd[0]),
            'omega_max_rad_s': float(omega), 'omega_rel_std': float(sd[1]),
            'small_signal_T_s': float(T), 'T_rel_std': float(sd[2]),
            'residual_rms_deg': rms, 'samples': int(len(best.fun)),
            'note': 'std from the Gauss-Newton covariance treating frames as independent (optimistic)'}
