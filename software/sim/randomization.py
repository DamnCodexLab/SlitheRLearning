import numpy as np

DEFAULTS = dict(friction=(0.5, 1.3), wheel_scale=(0.8, 1.2),
                motor_delay=(0., 0.060), motor_offset=(-4., 4.),
                motor_gain=(0.9, 1.1), motor_noise=1.,
                kp_scale=(0.8, 1.2), torque_scale=(0.8, 1.),
                axle_friction=(1.4e-4, 2.8e-4),  # N m, 0.75-1.5x the measured 1.84e-4
                tether_force=(0., 0.1))  # N, assumed until the hand-held cable is measured


class Randomization:
    def __init__(self, model, settings):
        self.settings = DEFAULTS | ({} if settings is True else settings)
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
        # The hand-held cable pulls the tail horizontally, in a fixed direction per episode.
        angle = rng.uniform(-np.pi, np.pi)
        self.tether = rng.uniform(*p['tether_force']) * np.array([np.cos(angle), np.sin(angle)])

    def command(self, angles):
        noise = self.rng.normal(0., self.settings['motor_noise'], len(angles))
        return self.gain * angles + self.offset + noise

    def delayed(self, command):
        self.history[self.cursor] = command
        result = self.history[self.cursor - self.delay, self.columns]
        self.cursor = (self.cursor + 1) % len(self.history)
        return result
