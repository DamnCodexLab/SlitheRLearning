"""Step independent snakes together on CUDA so training can sample many worlds.
Return every physics frame for the same tape and goal checks as CPU training.
"""
from contextlib import nullcontext

import mujoco_warp as mjw
from .config import RANDOMIZATION
import torch
import warp as wp


def _axis(q):
    # MJWarp stores MuJoCo quaternions (w,x,y,z). First rotation matrix column in XY.
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y*y + z*z), 2 * (x*y + w*z)), dim=-1)


class WarpBatch:
    fields = ('geom_friction', 'actuator_gainprm', 'actuator_biasprm',
              'actuator_forcerange', 'dof_frictionloss')

    def __init__(self, s, n, control_dt):
        self.sim = s
        self.steps = round(control_dt / s.dt)
        # Build shared constants from nominal XML, before the first episode draw.
        s.randomizer.restore(s.m)
        wp.init()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.stream = torch.cuda.Stream() if self.device == 'cuda' else None
        self.ws = wp.stream_from_torch(self.stream) if self.stream else None
        with torch.cuda.stream(self.stream), (wp.ScopedStream(self.ws) if self.ws else nullcontext()):
            self.m = mjw.put_model(s.m, batch_sizes=dict.fromkeys(self.fields, n))
            self.d = mjw.make_data(s.m, nworld=n, njmax=256)  # assumed capacity for wheel contacts and joint friction
            self.commands = torch.zeros((self.steps, n, s.n_joints), device=self.device)
            self.pull = torch.zeros((n, 1), device=self.device)
            self.frames = torch.empty((self.steps, n, s.n_joints + 1, 2), device=self.device)
            self.joints = torch.tensor(s.joints, device=self.device, dtype=torch.long)
            self.nominal = {k: wp.to_torch(getattr(self.m, k))[0].clone() for k in self.fields}
            self.wheels = torch.tensor(s.randomizer.wheels, device=self.device)
            self.axles = torch.tensor(s.randomizer.axles, device=self.device)
            self.contact = torch.tensor(s.m.geom_contype != 0, device=self.device)
            self.limits = torch.tensor(s.joint_limits.T, device=self.device, dtype=torch.float32)
            self.history = torch.zeros((round(RANDOMIZATION['motor_delay'][1] / s.dt), n, s.n_joints),
                                       device=self.device)
            self.gain = torch.ones_like(self.commands[0])
            self.offset = torch.zeros_like(self.gain)
            self.delay = torch.zeros_like(self.gain, dtype=torch.long)
            if not self.stream:
                return
            # Compile kernels before capturing one control interval. reset() discards warmup.
            self._interval()
            self.stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                wp.capture_begin(force_module_load=False, external=True)
                try:
                    self._interval()
                finally:
                    wp.capture_end()

    def _interval(self):
        s = self.sim
        ctrl = wp.to_torch(self.d.ctrl)
        force = wp.to_torch(self.d.xfrc_applied)[:, s.tail, :2]
        quat = wp.to_torch(self.d.xquat)
        anchors = wp.to_torch(self.d.xanchor)
        for cmd, frame in zip(self.commands, self.frames):
            ctrl.copy_(cmd)
            force.copy_(self.pull * _axis(quat[:, s.tail]))
            mjw.step(self.m, self.d)
            mjw.kinematics(self.m, self.d)
            frame[:, :-1] = anchors[:, self.joints, :2]
            frame[:, -1] = _axis(quat[:, s.head])

    def reset(self, mask, noisy, poses, uniform):
        """Update only finished worlds using the same ranges as Simulation."""
        s = self.sim

        def draw(name, width=1):
            return uniform((len(mask), width), *RANDOMIZATION[name])

        def update(dest, value):
            dest.copy_(torch.where(mask[:, None], value, dest))

        friction, gain, bias, torque, loss = [
            self.nominal[k].expand(len(mask), *self.nominal[k].shape).clone() for k in self.fields]
        friction[..., 0] = torch.where(self.contact, draw('friction'), friction[..., 0])
        friction[:, s.m.geom('floor').id, 0] = 0
        friction[:, self.wheels, 0] *= draw('wheel_scale', len(self.wheels))
        gain[..., 0] *= draw('kp_scale', s.n_joints)
        bias[..., 1] = -gain[..., 0]
        torque *= draw('torque_scale', s.n_joints).unsqueeze(-1)
        loss[:, self.axles] = draw('axle_friction', len(self.axles))
        for key, value in zip(self.fields, (friction, gain, bias, torque, loss)):
            dest = wp.to_torch(getattr(self.m, key))
            shape = (-1,) + (1,) * (dest.ndim - 1)
            value = torch.where(noisy.view(shape), value, self.nominal[key])
            dest.copy_(torch.where(mask.view(shape), value, dest))
        update(self.pull, -draw('tether_force') * noisy[:, None])
        update(self.gain, torch.where(noisy[:, None], draw('motor_gain', s.n_joints), 1.))
        update(self.offset, draw('motor_offset', s.n_joints) * noisy[:, None])
        update(self.delay, (draw('motor_delay', s.n_joints) / s.dt).round().long() * noisy[:, None])
        self.history.masked_fill_(mask[None, :, None], 0)
        stream = wp.stream_from_torch(torch.cuda.current_stream()) if self.stream else None
        with wp.ScopedStream(stream) if stream else nullcontext():
            mjw.reset_data(self.m, self.d, wp.from_torch(mask))
            update(wp.to_torch(self.d.qpos), poses)
            mjw.kinematics(self.m, self.d)

    def step(self, targets, noisy, generator):
        noise = torch.randn(targets.shape, device=self.device, generator=generator)
        angles = targets * self.gain + self.offset + noise * RANDOMIZATION['motor_noise'] * noisy[:, None]
        cmd = angles.clamp(*self.limits).deg2rad().repeat_interleave(self.steps, dim=0)
        history = torch.cat((self.history, cmd))
        ticks = torch.arange(len(cmd), device=self.device)[:, None, None]
        delayed = history.gather(0, ticks + len(self.history) - self.delay)
        self.history.copy_(history[-len(self.history):])
        frames = []
        for interval in delayed.split(self.steps):
            self.commands.copy_(interval)
            if self.stream:
                self.graph.replay()
            else:
                self._interval()
            frames.append(self.frames.clone())
        return torch.cat(frames)
