import numpy as np

from .config import RANDOMIZATION


class Randomization:
    def __init__(self, model, changes={}):
        self.settings = RANDOMIZATION | changes
        self.friction = model.geom_friction[:, 0].copy()
        self.bias = model.actuator_biasprm[:, 1].copy()
        self.kp = model.actuator_gainprm[:, 0].copy()
        self.torque = model.actuator_forcerange.copy()
        self.wheels = [i for i, body in enumerate(model.geom_bodyid)
                       if model.geom_contype[i] and '_wheel_' in model.body(body).name]
        self.axles = [model.jnt_dofadr[j] for j in range(model.njnt) if '_wheel_' in model.joint(j).name]
        self.axle_friction = model.dof_frictionloss[self.axles].copy()

    def restore(self, model):
        model.geom_friction[:, 0] = self.friction
        model.actuator_gainprm[:, 0] = self.kp
        model.actuator_biasprm[:, 1] = self.bias
        model.actuator_forcerange[:] = self.torque
        model.dof_frictionloss[self.axles] = self.axle_friction

    def reset(self, model, rng):
        self.rng = rng
        p = self.settings
        n = model.nu
        friction = rng.uniform(*p['friction'])
        # MuJoCo defaults to max mixing. Set the effective coefficients on the robot.
        model.geom_friction[model.geom_contype != 0, 0] = friction
        model.geom('floor').friction[0] = 0.
        model.geom_friction[self.wheels, 0] *= rng.uniform(*p['wheel_scale'], len(self.wheels))
        kp = self.kp * rng.uniform(*p['kp_scale'], n)
        model.actuator_gainprm[:, 0] = kp
        model.actuator_biasprm[:, 1] = -kp
        model.actuator_forcerange[:] = self.torque * rng.uniform(*p['torque_scale'], (n, 1))
        self.gain = rng.uniform(*p['motor_gain'], n)
        self.offset = rng.uniform(*p['motor_offset'], n)
        self.delay = np.rint(rng.uniform(*p['motor_delay'], n) / model.opt.timestep).astype(int)
        self.history = np.zeros((self.delay.max() + 1, n))
        self.columns = np.arange(n)
        self.cursor = 0
        model.dof_frictionloss[self.axles] = rng.uniform(*p['axle_friction'], len(self.axles))
        # The cable drags on the tail with this many newtons all episode; Simulation aims it.
        self.tether = rng.uniform(*p['tether_force'])

    def command(self, angles):
        # Approximate the smaller swings seen at larger phase lags. Each
        # adjacent pair moves toward its mean, preserving uniform steering.
        delta = self.settings['neighbor_weight'] * np.diff(angles)
        target = angles.copy()
        target[:-1] += delta
        target[1:] -= delta
        noise = self.rng.normal(0., self.settings['motor_noise'], len(angles))
        return self.gain * target + self.offset + noise

    def delayed(self, command):
        self.history[self.cursor] = command
        result = self.history[self.cursor - self.delay, self.columns]
        self.cursor = (self.cursor + 1) % len(self.history)
        return result
