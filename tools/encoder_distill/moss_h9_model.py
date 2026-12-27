"""Frozen H6 conditions + a small, zero-initialized controller. No generator changes."""

import torch
from torch import nn
from torch.nn import functional as F

TAGS = ["H9-A", "H9-B", "H9-C", "H9-D"]


class Controller(nn.Module):
    def __init__(self, tag, width=96, features=512, out=4096):
        super().__init__()
        if tag not in TAGS:
            raise ValueError(tag)
        self.tag = tag
        self.down = nn.Linear(features, width)
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.parser = nn.Linear(width, 7)
        self.code = nn.Linear(7, width, bias=False)
        self.mix = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.up = nn.Linear(width, out, bias=False)
        nn.init.zeros_(self.up.weight)
        self.register_buffer("pos", self.positions(width))

    @staticmethod
    def positions(width):
        phase = torch.arange(512)[:, None] * 10000.0 ** (
            -torch.arange(width // 2) * 2.0 / width
        )
        return torch.cat([phase.sin(), phase.cos()], -1)

    def forward(self, h, baseline, magnitude, oracle=None):
        if h.shape[1] > len(self.pos):
            raise ValueError("pilot length")
        if (oracle is not None) != (self.tag == "H9-B"):
            raise ValueError("oracle isolation")
        u = self.down(h.float()) + 0.25 * self.pos[: h.shape[1]]
        z = self.norm(u)
        mask = None
        if self.tag == "H9-D":
            mask = torch.ones(
                (z.shape[1], z.shape[1]), device=z.device, dtype=torch.bool
            ).triu(1)
        u = u + self.attn(z, z, z, attn_mask=mask, need_weights=False)[0]
        logits = self.parser(u)
        post = [v.softmax(-1) for v in logits.split((3, 2, 2), -1)]
        if oracle is not None:
            owner, noun, count = oracle.unbind(-1)
            post = [
                F.one_hot(owner, 3).float(),
                F.one_hot(noun, 2).float(),
                F.one_hot((count - 1).clamp_min(0), 2).float()
                * (owner > 0).unsqueeze(-1),
            ]
        w = post[0][..., 1:]
        features = u + self.code(torch.cat(post, -1))
        if self.tag in ("H9-B", "H9-C"):
            # Aggregate each phrase independently, write to tokens of its own group.
            pool = w.transpose(-1, -2)
            slots = (pool @ features) / pool.sum(-1, keepdim=True).clamp_min(1.0e-5)
            context = w @ slots
        else:
            context = features
        update = self.up(self.mix(torch.cat((u, context), -1)))
        return baseline.float() + update * magnitude, logits


def label_loss(logits, labels):
    owner, noun, count = labels.unbind(-1)
    u, v, w = logits.split((3, 2, 2), -1)
    return (
        F.cross_entropy(u.transpose(1, 2), owner)
        + F.cross_entropy(v.transpose(1, 2), noun)
        + F.cross_entropy(w.transpose(1, 2), count - 1, ignore_index=-1)
    ) / 3
