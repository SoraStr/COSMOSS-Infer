"""Symmetric per-64 quantization after channel standardization. Little nibble first."""

from __future__ import annotations

import torch


@torch.no_grad()
def pack(table, block=64, chunk=2048):
    n, d = table.shape
    if d % block or block % 2:
        raise ValueError("unsupported group size")
    sx = torch.zeros(d, dtype=torch.float64, device=table.device)
    sx2 = torch.zeros_like(sx)
    for sub in table.split(chunk):
        sx += sub.float().sum(0)
        sx2 += sub.float().square().sum(0)
    mean = (sx / n).float()
    std = (sx2 / n - (sx / n).square()).clamp_min(1e-8).sqrt().float()
    packed = []
    scales = []
    for sub in table.split(chunk):
        v = ((sub.float() - mean) / std).view(len(sub), d // block, block)
        peak = v.abs().amax(-1, keepdim=True)
        scale = (peak / 7.0).clamp_min(1e-6).half()
        q = (v / scale.float()).round().clamp(-7, 7).to(torch.int16) + 8
        packed.append((q[..., ::2] + (q[..., 1::2] << 4)).byte().flatten(1))
        scales.append(scale.squeeze(-1))
    out = dict(q=torch.cat(packed), scale=torch.cat(scales), mean=mean, std=std)
    if not all(v.isfinite().all() for v in out.values()):
        raise ValueError("invalid quantization")
    return out


def unpack(p, idx=None):
    bits, s = p["q"], p["scale"]
    if idx is not None:
        bits, s = bits[idx], s[idx]
    q = torch.stack((bits & 15, bits >> 4), dim=-1).float() - 8
    x = q.reshape(*s.shape, -1) * s.float().unsqueeze(-1)
    return (x.flatten(-2) * p["std"] + p["mean"]).bfloat16()
