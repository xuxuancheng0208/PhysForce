import math

import torch
from torch import nn
import torch.nn.functional as F


def adapter_field(field, representation="factorized"):
    if field.ndim != 5 or field.shape[1] != 4:
        raise ValueError("LFIE ablations require [B,4,T,H,W] image-space fields")
    if representation == "factorized":
        return field
    if representation != "vector":
        raise ValueError(f"Unknown LFIE representation: {representation}")
    m, dx, dy, strength = field.split(1, dim=1)
    return torch.cat((m, m * strength * dx, m * strength * dy, torch.zeros_like(m)), dim=1)


def patch_force(force, patch_size):
    b, c, t, h, w = force.shape
    pt, ph, pw = patch_size
    if t % pt or h % ph or w % pw:
        raise ValueError("Force grid must be divisible by the DiT patch size")
    return (force.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw)
            .permute(0, 2, 4, 6, 1, 3, 5, 7)
            .reshape(b, (t // pt) * (h // ph) * (w // pw), c * pt * ph * pw))


def grid_positions(grid, width, device, time_offset=0):
    axes = torch.meshgrid(*(torch.arange(n, device=device, dtype=torch.float32) for n in grid), indexing="ij")
    bands = max(1, width // 6)
    omega = torch.exp(-math.log(10000.0) * torch.arange(bands, device=device) / max(1, bands - 1))
    parts = []
    for i, axis in enumerate(axes):
        if i == 0:
            axis = axis + time_offset
        phase = axis.reshape(-1, 1) * omega
        parts.extend((phase.sin(), phase.cos()))
    position = torch.cat(parts, dim=-1)
    return F.pad(position, (0, max(0, width - position.shape[-1])))[:, :width]


class ForceCrossAttention(nn.Module):
    def __init__(self, visual_dim, force_dim, hidden_dim=512, heads=8):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("Cross-attention width must be divisible by head count")
        self.heads = heads
        self.hidden_dim = hidden_dim
        self.visual_norm = nn.LayerNorm(visual_dim)
        self.force_norm = nn.LayerNorm(force_dim)
        self.q = nn.Linear(visual_dim, hidden_dim)
        self.k = nn.Linear(force_dim, hidden_dim)
        self.v = nn.Linear(force_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, visual_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, visual, force_tokens, query_positions, key_positions):
        if visual.shape[0] != force_tokens.shape[0]:
            raise ValueError("Visual and force batch sizes differ")
        force_tokens = self.force_norm(force_tokens.to(self.k.weight.dtype))
        q = self.q(self.visual_norm(visual)) + query_positions.to(dtype=visual.dtype).unsqueeze(0)
        k = self.k(force_tokens) + key_positions.to(dtype=visual.dtype).unsqueeze(0)
        v = self.v(force_tokens)
        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)
        result = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), dropout_p=0.0)
        result = result.transpose(1, 2).reshape(visual.shape[0], visual.shape[1], self.hidden_dim)
        return visual + self.out(result)


class ForceCrossInjection(nn.Module):
    def __init__(self, visual_dim, force_channels=48, patch_size=(1, 2, 2),
                 block_ids=(0, 5, 10, 15, 20, 25), hidden_dim=512, heads=8):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict({str(i): ForceCrossAttention(
            visual_dim, force_channels * math.prod(patch_size), hidden_dim, heads
        ) for i in block_ids})

    def prepare(self, force, grid):
        expected = tuple(n * p for n, p in zip(grid, self.patch_size))
        if tuple(force.shape[2:]) != expected:
            raise ValueError(f"Force grid {tuple(force.shape[2:])} != expected {expected}")
        return patch_force(force, self.patch_size), grid_positions(grid, self.hidden_dim, force.device)
