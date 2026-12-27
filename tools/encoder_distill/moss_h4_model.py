"""Frozen lexical carrier + causal context decoder. No generator or teacher modules."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    variant: str = "hybrid"
    width: int = 512
    depth: int = 3
    heads: int = 8
    mlp: int = 1280
    taps: int = 6
    hidden: int = 1024
    output: int = 4096
    dropout: float = 0.05
    causal: bool = True


def role_ids(length, device="cpu"):
    if length < 10:
        raise ValueError("Invalid template")
    q = torch.zeros(length, dtype=torch.long, device=device)
    q[:3] = torch.arange(1, 4, device=device)
    q[-7:] = torch.arange(4, 11, device=device)
    return q


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        w = c.width
        self.norm = nn.LayerNorm(w)
        self.qkv = nn.Linear(w, 3 * w, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(w),
            nn.Linear(w, c.mlp, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(c.mlp, w, bias=False),
        )
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, sin, cos, valid):
        b, n, w = x.shape

        def rotate(t):
            a, z = t.chunk(2, -1)
            return (t * cos + torch.cat([-z, a], -1) * sin).to(t.dtype)

        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, n, 3, self.c.heads, w // self.c.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        # Right padding is never visible to a causal attention query on a real position.
        mask = None if self.c.causal or valid is None else valid[:, None, None, :]
        v = F.scaled_dot_product_attention(
            rotate(q), rotate(k), v, attn_mask=mask, is_causal=self.c.causal
        )
        x = x + self.drop(self.out(v.transpose(1, 2).reshape(b, n, w)))
        return x + self.drop(self.ff(x))


class Decoder(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        if c.variant not in ("liquid", "lex", "hybrid") or c.width % (2 * c.heads):
            raise ValueError("bad variant or dimension")
        self.register_buffer("mean", torch.zeros(11, c.output))
        self.register_buffer("carrier_mean", torch.zeros(c.output))
        self.register_buffer("slope", torch.zeros(c.output))
        self.register_buffer("magnitude", torch.ones(11, 1))
        self.register_buffer(
            "freq",
            10000.0
            ** (
                -torch.arange(c.width // c.heads // 2, dtype=torch.float32)
                * 2
                * c.heads
                / c.width
            ),
        )
        self.taps = nn.Parameter(torch.zeros(2, c.taps))
        with torch.no_grad():
            self.taps[0, 0] = 1.7
            self.taps[1, c.taps // 2] = 1.3
        self.student = nn.Linear(2 * c.hidden, c.width, bias=False)
        self.fixed = nn.Linear(c.output, c.width, bias=False)
        self.role = nn.Embedding(11, c.width)
        nn.init.normal_(self.role.weight, std=0.15)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))
        self.norm = nn.LayerNorm(c.width)
        self.pred = nn.Linear(c.width, c.output)
        self.gate = nn.Linear(c.width, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.normal_(self.pred.weight, std=0.0006)
        nn.init.zeros_(self.pred.bias)

    def sources(self, x, lex, role):
        c = self.c
        b, n = role.shape
        h = self.role(role)
        if c.variant != "lex":
            if x is None:
                raise ValueError("Missing Liquid hidden states")
            stack = F.layer_norm(x.reshape(b, n, c.taps, c.hidden).float(), (c.hidden,))
            pair = self.taps.softmax(-1) @ stack
            h = h + self.student(F.layer_norm(pair, (c.hidden,)).reshape(b, n, -1))
        residual = None
        if c.variant != "liquid":
            if lex is None:
                raise ValueError("Missing lexical vectors")
            center = lex.float() - self.carrier_mean
            residual = center * self.slope * (role == 0).unsqueeze(-1)
            h = h + self.fixed(F.layer_norm(center, (c.output,)))
        return h, residual

    def forward(self, x, lex, role, valid=None, *, return_prior=False):
        h, residual = self.sources(x, lex, role)
        theta = (
            torch.arange(h.size(1), device=h.device, dtype=torch.float32)[:, None]
            * self.freq[None, :]
        )
        theta = torch.cat([theta, theta], -1)
        sin, cos = theta.sin(), theta.cos()
        for block in self.blocks:
            h = block(h, sin, cos, valid)
        h = self.norm(h)
        base = self.mean[role]
        z = self.pred(h).float() * self.magnitude[role]
        if residual is not None:
            base = base + residual
            z = z + self.gate(h).float().tanh() * residual
        return (base + z, base) if return_prior else base + z


@torch.no_grad()
def fit_prior(model, teacher, role, token, table, train, chunk=4096):
    """Role means and regularized diagonal regression. Train tokens only."""
    idx = torch.where(train)[0]
    dim = model.c.output
    device = teacher.device
    counts = torch.bincount(role[idx], minlength=11)
    if len(counts) != 11 or not (counts > 0).all():
        raise ValueError("Missing template role")
    a = torch.zeros(11, dim, device=device, dtype=torch.float64)
    b = torch.zeros(11, 1, device=device, dtype=torch.float64)
    m = torch.zeros(3, dim, device=device, dtype=torch.float64)
    for sub in idx.split(chunk):
        y = teacher[sub].float()
        r = role[sub]
        weights = F.one_hot(r, 11).float().T
        a += weights @ y
        b += weights @ y.square().mean(-1, keepdim=True)
        if table is not None:
            v = table[token[sub]].float()
            w = weights[:1]
            m[0] += (w @ v)[0]
            m[1] += (w @ v.square())[0]
            m[2] += (w @ (v * y))[0]
    a /= counts[:, None]
    b /= counts[:, None]
    m /= counts[0]
    var = (m[1] - m[0].square()).clamp_min(0)
    cov = m[2] - m[0] * a[0]
    # Dampen near-constant carrier channels, especially the template outliers.
    coef = (cov / (var + 0.01 * var.mean() + 1e-8)).clamp(-2, 2)
    scale = (b - a.square().mean(1, keepdim=True)).clamp_min(b * 0.0025).sqrt()
    model.mean.copy_(a)
    model.magnitude.copy_(scale)
    model.carrier_mean.copy_(m[0])
    model.slope.copy_(coef)
    if not all(torch.isfinite(x).all() for x in model.buffers()):
        raise ValueError("Nonfinite prior")
    return dict(
        train_tokens=len(idx),
        body_tokens=int(counts[0]),
        rms=b.sqrt().flatten().tolist(),
        scale=scale.flatten().tolist(),
        slope_quantiles=torch.quantile(
            coef, torch.tensor([0.1, 0.5, 0.9], dtype=coef.dtype, device=device)
        ).tolist(),
    )


def statistics(p, y):
    p, y = p.float(), y.float()
    mse = (p - y).square().mean(-1) / y.square().mean(-1).clamp_min(1e-6)
    return mse, F.cosine_similarity(p, y, dim=-1, eps=1e-6)


def objective(p, y, valid, role, edit):
    mse, cos = statistics(p, y)
    weights = (
        (1.0 + 0.7 * edit.float()) * torch.where(role == 0, 1.0, 0.32) * valid.float()
    )
    return ((mse + 0.35 * (1 - cos)) * weights).sum() / weights.sum().clamp_min(1.0)


def nparams(net):
    return sum(p.numel() for p in net.parameters())
