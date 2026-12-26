"""Keep concurrent snake episodes on the physics device to avoid host round trips.
Produce policy observations, rewards and terminal states directly for SAC.
"""
import numpy as np
import torch

from gait import CONTROL_DT
from gait.cpg import wave_transforms
from sim.config import RECOGNITION
from sim.warp_batch import WarpBatch
from . import config as cfg
from .policy_io import HISTORY, AMPLITUDE, AMPLITUDE_RATE


class TensorSnake:
    def __init__(self, env, count, review, seed):
        sim, arena = env.sim, env.arena
        self.physics = WarpBatch(sim, count, CONTROL_DT)
        self.device = device = self.physics.device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.n, self.j, self.dt = count, sim.n_joints, sim.dt
        self.stage, self.review = 1, review
        self.row = torch.arange(count, device=device)

        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)

        self.high = tensor(arena.high)
        self.scale = self.high.max() / 2
        self.lines = tensor(arena.lines)
        self.delta, self.projection = tensor(arena.delta), tensor(arena.projection)
        self.grid = tensor(arena.grid)
        self.axes = [tensor(a) for a in arena.axes]
        self.neighbors = torch.cartesian_prod(*(torch.arange(-1, 2, device=device) for _ in range(2)))
        self.goals = tensor(cfg.GOAL_BOX)
        # Only goal cells in the sampling box need a flood fill, shared across all worlds.
        lookup = np.zeros(arena.blocked.shape, dtype=int)
        routes = [np.full(arena.blocked.shape, np.inf)]
        lo, hi = map(arena._cell, cfg.GOAL_BOX)
        for i in range(lo[0], hi[0]+1):
            for j in range(lo[1], hi[1]+1):
                if not arena.blocked[i, j]:
                    lookup[i, j] = len(routes)
                    routes.append(arena._distances((i, j)))
        self.lookup, self.routes = tensor(lookup, torch.long), tensor(routes)
        self.boxes = tensor([stage.tail_box for stage in cfg.STAGES.values()])
        poses, offsets, axes = [], [], []
        for stage in cfg.STAGES.values():
            sim.set_pose((0., 0.), stage.yaw, np.zeros(self.j))
            poses.append(sim.d.qpos.copy())
            offsets.append(sim.get_positions())
            yaw = sim.get_head_yaw()
            axes.append([np.cos(yaw), np.sin(yaw)])
        self.poses, self.offsets, self.axes_xy = map(tensor, (poses, offsets, axes))
        self.transforms = tensor(wave_transforms(env.cpg, cfg.ACTION_SECONDS), torch.float64)
        self.initial = tensor(np.r_[env.cpg.phi, np.zeros(4)], torch.float64)
        self.ranges = tensor(list(cfg.ACTION_RANGES.values()), torch.float64)
        self.wave = self.initial.repeat(count, 1)
        self.action = torch.zeros((count, len(self.ranges)), device=device)
        self.goal = torch.zeros((count, 2), device=device)
        self.head = torch.zeros_like(self.goal)
        self.history = torch.zeros((count, HISTORY+1, self.j, 2), device=device)
        self.memory = round(RECOGNITION["delay"][1] / CONTROL_DT) + 1
        self.frames = torch.zeros((count, self.memory, self.j+1, 2), device=device)
        self.ticks = torch.zeros_like(self.row)
        self.route = torch.zeros_like(self.row)
        self.lag = torch.zeros_like(self.row)
        self.noisy = self.row < 0
        self.remaining = torch.zeros(count, device=device)

    def uniform(self, shape, low=0., high=1.):
        return low + (high-low) * torch.rand(shape, device=self.device, generator=self.rng)

    def cell(self, points):
        return tuple((points[..., k, None] - a).abs().argmin(-1) for k, a in enumerate(self.axes))

    def distance(self, head):
        routes = self.routes[self.route]
        local = (self.grid - head[:, None, None]).abs().amax(-1)
        nearest = local.masked_fill(~routes.isfinite(), torch.inf).flatten(1).argmin(1)
        nx, ny = self.grid.shape[:2]
        i = (nearest[:, None] // ny + self.neighbors[:, 0]).clamp(0, nx-1)
        j = (nearest[:, None] % ny + self.neighbors[:, 1]).clamp(0, ny-1)
        delta = self.grid[i, j] - head[:, None]
        return (routes[self.row[:, None], i, j] + delta.norm(dim=-1)).amin(1)

    def failure(self, xy, radius):
        outside = ((xy < radius) | (xy > self.high-radius)).any(dim=(-1, -2))
        offset = xy.unsqueeze(-2) - self.lines[:, 0]
        t = (offset*self.projection).sum(-1, keepdim=True).clamp(0, 1)
        gap = (offset - t*self.delta).square().sum(-1)
        return outside, (gap <= (radius + cfg.LINE_WIDTH/2)**2).any(dim=(-1, -2))

    def reset(self, mask):
        # Generate independent candidates in parallel. Select the first valid pair.
        stage = self.row.new_full((self.n,), self.stage-1)
        if self.review and self.stage > 1:
            earlier = (self.uniform((self.n,)) * (self.stage-1)).long()
            stage = torch.where(self.uniform((self.n,)) < cfg.REVIEW_RATE, earlier, stage)
        low, high = self.boxes[stage].unbind(1)
        shape = (self.n, 128, 2)  # assumed rejection budget for the configured boxes
        tails = self.uniform(shape, low[:, None], high[:, None])
        goals = self.uniform(shape, *self.goals)
        xy = tails[:, :, None] + self.offsets[stage, None]
        outside, tape = self.failure(xy, cfg.BODY_RADIUS + cfg.START_MARGIN)
        edge, line = self.failure(goals.unsqueeze(-2), cfg.GOAL_RADIUS)
        route = self.lookup[self.cell(goals)]
        valid = ~(outside | tape | edge | line)
        valid &= (xy[:, :, 0] - goals).norm(dim=-1) > cfg.GOAL_RADIUS
        valid &= self.routes[route, *self.cell(xy[:, :, 0])].isfinite()
        torch._assert_async((valid.any(1) | ~mask).all(), 'No valid stage start')
        pick = self.row, valid.int().argmax(1)
        poses = self.poses[stage]
        poses[:, :2] = tails[pick]
        self.noisy = torch.where(mask, stage > 0, self.noisy)
        self.physics.reset(mask, self.noisy, poses, self.uniform)
        self.goal = torch.where(mask[:, None], goals[pick], self.goal)
        self.route = torch.where(mask, route[pick], self.route)
        points = xy[pick]
        self.remaining = torch.where(mask, self.distance(points[:, 0]), self.remaining)
        lag = (self.uniform((self.n,), *RECOGNITION['delay']) / CONTROL_DT).round().long()
        self.lag = torch.where(mask, lag * self.noisy, self.lag)
        self.ticks.masked_fill_(mask, 0)
        self.action.masked_fill_(mask[:, None], 0)
        self.wave = torch.where(mask[:, None], self.initial, self.wave)
        initial = torch.cat((points, self.axes_xy[stage, None]), 1)
        self.frames = torch.where(mask[:, None, None, None], initial[:, None], self.frames)
        points, axis = self.track(points, self.axes_xy[stage])
        self.history = torch.where(mask[:, None, None, None], points[:, None], self.history)
        self.head = torch.where(mask[:, None], axis, self.head)
        return self.observation()

    def track(self, points, axis):
        noise = torch.randn(points.shape, device=self.device, generator=self.rng)
        points = points + noise * RECOGNITION['noise'] * self.noisy[:, None, None]
        yaw = torch.atan2(axis[:, 1], axis[:, 0])
        yaw += torch.randn(yaw.shape, device=self.device, generator=self.rng) * RECOGNITION['heading_noise'] * self.noisy
        return points, torch.stack((yaw.cos(), yaw.sin()), 1)

    def observation(self):
        def scale(x):
            return ((x - self.high/2) / self.scale).flatten(1)
        phase = (self.wave[:, :self.j] + torch.pi) % (2*torch.pi) - torch.pi
        amp, speed = self.wave[:, self.j:self.j+2].unbind(1)
        cpg = torch.stack((phase/torch.pi, amp[:, None].expand_as(phase)/AMPLITUDE,
                           speed[:, None].expand_as(phase)/AMPLITUDE_RATE), -1)
        return torch.cat((scale(self.history), self.head, cpg.float().flatten(1), self.action,
                          scale(self.goal), scale(self.lines[None]).expand(self.n, -1)), 1)

    def step(self, action, recording=None):
        self.action = action.clamp(-1, 1)
        low, high = self.ranges.unbind(1)
        params = (low+high)/2 + self.action*(high-low)/2
        state = torch.cat((self.wave, params), 1)
        stride = self.physics.steps
        wave = state @ self.transforms[:-1:stride]
        targets = wave[..., :self.j].sin() * wave[..., self.j:self.j+1] + wave[..., -2:-1]
        frames = self.physics.step(targets.float().clamp(*self.physics.limits), self.noisy, self.rng)
        torch._assert_async(frames.isfinite().all(), 'Non-finite Warp pose')
        xy = frames[:, :, :-1]
        outside, collision = self.failure(xy, cfg.BODY_RADIUS)
        reached = (xy[:, :, 0] - self.goal).norm(dim=-1) <= cfg.GOAL_RADIUS
        end = outside | collision | reached
        terminated = end.any(0)
        k = torch.where(terminated, end.int().argmax(0), len(frames)-1)
        self.ticks += k+1
        timeout = ~terminated & (self.ticks >= round(cfg.EPISODE_SECONDS/self.dt))
        self.wave = torch.bmm(state[:, None], self.transforms[k+1]).squeeze(1)
        # A terminal command may end between two camera samples.
        camera = frames[stride-1::stride].transpose(0, 1).contiguous()
        camera[self.row, k//stride] = frames[k, self.row]
        records = torch.cat((self.frames, camera), 1)
        seen = records[self.row, self.memory + k//stride - self.lag]
        self.frames = records[:, -self.memory:]
        points, axis = self.track(seen[:, :-1], seen[:, -1])
        drop = self.noisy & (self.uniform((self.n,)) < RECOGNITION['drop'])
        self.head = torch.where(drop[:, None], self.head, axis)
        points = torch.where(drop[:, None, None], self.history[:, -1], points)
        self.history = torch.cat((self.history[:, 1:], points[:, None]), 1)

        out = outside[k, self.row]
        hit = ~out & collision[k, self.row]
        success = terminated & ~out & ~hit
        previous = self.remaining
        self.remaining = self.distance(xy[k, self.row, 0])
        gap = (self.remaining - cfg.GOAL_RADIUS).clamp_min(0).masked_fill(success, 0)
        elapsed = (k+1)*self.dt
        reward = elapsed * (cfg.DISTANCE_COST * torch.expm1(-gap/cfg.DISTANCE_DECAY) - cfg.TIME_COST)
        reward += cfg.PROGRESS_REWARD * (previous-self.remaining)
        reward += (out * cfg.END_REWARD['out_of_bounds'] + hit * cfg.END_REWARD['collision']
                   + success * cfg.END_REWARD['success'])
        if recording is not None:
            recording.append(xy[:, 0].clone())
            self.video_ticks = self.ticks[0].clone()
            self.video_reason = torch.stack((out[0], hit[0], success[0], timeout[0]))
        terminal = self.observation()
        obs = self.reset(terminated | timeout)
        return obs, terminal, reward, terminated, timeout, success
