"""CPU-trainable binary LUT controller; controller.py runs what it exports.

Inference follows DWC: thermometer -> two LUT6 layers -> popcount -> ROM.
Training uses a local finite-difference surrogate and sparse candidate routing,
not the paper's CUDA EFD implementation. Forward passes are always discrete.
"""
import numpy as np
import torch
from torch import nn

from fpga.dwc.controller import ACTION_MAX, INPUT_MAX, DiscreteController


def calibrate(obs, bits):
    if bits < 3 or bits % 2 != 1:
        raise ValueError('Thermometer bits must be odd and >= 3')
    obs = np.asarray(obs, dtype=np.float64)
    if obs.ndim != 2 or len(obs) < 2 or not np.isfinite(obs).all():
        raise ValueError('Calibration requires at least two finite observations')
    scale = np.maximum(np.abs(obs).max(axis=0) * 1.2, 1e-6) / INPUT_MAX
    mean, std = obs.mean(axis=0), obs.std(axis=0)
    # Same stretched Gaussian placement as DWC, including a threshold at zero.
    p = torch.tensor(sorted([i / bits for i in range(1, bits)] + [0.5]),
                     dtype=torch.float64)
    z = torch.distributions.Normal(0., 1.).icdf(p).numpy()
    z *= 10 / abs(z[0])
    raw = mean[:, None] + np.maximum(std[:, None], 1e-8) * z
    # >= ceil(t / scale) implements the comparison on the integer lattice.
    # 32768 is an intentional always-false sentinel, stored in 17 bits in RTL.
    thresholds = np.clip(np.ceil(raw / scale[:, None]), -32768, 32768).astype(np.int32)
    # Clipping normalized values to [-10, 10] makes the -10 comparison always true.
    thresholds[:, 0] = -32768
    return scale, thresholds


class BinaryLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tables):
        powers = 1 << torch.arange(x.shape[-1], device=x.device)
        addr = ((x >= 0.5).long() * powers).sum(-1)
        rows = torch.arange(tables.shape[0], device=x.device)
        ctx.save_for_backward(addr, tables)
        return (tables[rows, addr] >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        addr, tables = ctx.saved_tensors
        rows = torch.arange(tables.shape[0], device=tables.device)
        grad_tables = torch.zeros_like(tables)
        grad_tables.scatter_add_(1, addr.T, grad.T)
        # Local Boolean derivative T(address with bit=1)-T(address with bit=0).
        # Continuous table values provide a surrogate before a truth bit flips.
        proxy = (tables.clamp(-1, 1) + 1) / 2
        derivatives = []
        for bit in range(6):
            zero = addr & ~(1 << bit)
            one = addr | (1 << bit)
            derivatives.append(proxy[rows, one] - proxy[rows, zero])
        grad_x = torch.stack(derivatives, dim=-1) * grad[..., None]
        return grad_x, grad_tables


class LogicLayer(nn.Module):
    def __init__(self, inputs, width, candidates, rng, eligible=None):
        super().__init__()
        eligible = np.arange(inputs) if eligible is None else eligible
        wires = rng.choice(eligible, size=(width, 6, candidates))
        self.register_buffer('candidates', torch.tensor(wires, dtype=torch.long))
        self.routing = nn.Parameter(torch.randn(width, 6, candidates) * 0.01)
        self.tables = nn.Parameter(torch.empty(width, 64).uniform_(-0.1, 0.1))

    def mapping(self):
        return self.candidates.gather(-1, self.routing.argmax(-1, keepdim=True)).squeeze(-1)

    def forward(self, x):
        hard = x[:, self.mapping()]
        if self.training:
            soft = (x[:, self.candidates] * self.routing.softmax(-1)).sum(-1)
            selected = hard + (soft - soft.detach())
        else:
            selected = hard
        return BinaryLookup.apply(selected, self.tables)


class Controller(nn.Module):
    def __init__(self, scale, thresholds, actions=4, width=256, candidates=8, seed=42,
                 eligible=None):
        super().__init__()
        if width < actions or width % actions or candidates < 1:
            raise ValueError('Width must be divisible by actions; candidates must be positive')
        self.register_buffer('scale', torch.tensor(scale, dtype=torch.float64))
        self.register_buffer('thresholds', torch.tensor(thresholds, dtype=torch.int32))
        self.actions, self.width = actions, width
        rng = np.random.default_rng(seed)
        # Constant thermometer bits cannot help routing. Keep real varying bits.
        self.layers = nn.ModuleList([
            LogicLayer(thresholds.size, width, candidates, rng, eligible),
            LogicLayer(width, width, candidates, rng),
        ])
        self.log_alpha = nn.Parameter(torch.full((actions,), np.log(4.), dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros(actions))

    def forward(self, obs):
        q = (obs.double() / self.scale).round().clamp(-INPUT_MAX, INPUT_MAX)
        x = (q[..., None] >= self.thresholds).float().flatten(1)
        for layer in self.layers:
            x = layer(x)
        z = x.reshape(-1, self.actions, self.width // self.actions).mean(-1) - 0.5
        return torch.tanh(self.log_alpha.exp() * z + self.beta)

    def export(self, path):
        group = self.width // self.actions
        z = torch.arange(group + 1, dtype=torch.float32) / group - 0.5
        with torch.no_grad():
            actions = torch.tanh(self.log_alpha.exp()[:, None] * z + self.beta[:, None])
            rom = torch.round(actions * ACTION_MAX).short().cpu().numpy()
        payload = dict(format_version=np.array(1), scale=self.scale.cpu().numpy(),
                       thresholds=self.thresholds.cpu().numpy(), action_rom=rom)
        for i, layer in enumerate(self.layers):
            payload[f'mapping_{i}'] = layer.mapping().cpu().numpy()
            payload[f'tables_{i}'] = (layer.tables.detach().cpu().numpy() >= 0).astype(np.uint8)
        np.savez_compressed(path, **payload)
        return DiscreteController(path)
