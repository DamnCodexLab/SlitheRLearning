import math

import numpy as np

from .config import RANDOMIZATION, STEERING_RESPONSE, TETHER, TETHER_DRIFT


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
        # The cable drags on the tail with up to this many newtons; Simulation aims it.
        self.tether = rng.uniform(*p['tether_force']) * TETHER
        self.tether_axis = (1., 0.)
        self.steering_response = 1.
        self.cable = None  # the generator that draws the cable's angles, once sample_steering ran

    def sample_steering(self):
        """Draw once per SnakeEnv episode. Standalone calibration replays keep their own settings."""
        # Toggling steering response must leave the cable drift and other noise streams unchanged.
        self.cable, steering = self.rng.spawn(2)
        self.angle = self.next_angle = math.radians(self.cable.uniform(*self.settings['tether_angle']))
        self.angle_until = 0.  # the cable drifts towards next_angle until then
        self.steering_response = steering.uniform(*self.settings['steering_response']) if STEERING_RESPONSE else 1.
        self.drift(0.)

    def drift(self, time):
        """Turn the cable to where it lies `time` s into the episode."""
        if self.cable is None:
            return
        while time >= self.angle_until:
            self.angle = self.next_angle
            self.next_angle = math.radians(self.cable.uniform(*self.settings['tether_angle']))
            self.angle_until += TETHER_DRIFT
        angle = self.next_angle + (self.angle - self.next_angle) * (self.angle_until - time) / TETHER_DRIFT
        self.tether_axis = math.cos(angle), math.sin(angle)

    def command(self, angles):
        noise = self.rng.normal(0., self.settings['motor_noise'], len(angles))
        return self.gain * angles + self.offset + noise

    def delayed(self, command):
        self.history[self.cursor] = command
        result = self.history[self.cursor - self.delay, self.columns]
        self.cursor = (self.cursor + 1) % len(self.history)
        return result
