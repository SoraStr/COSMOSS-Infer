"""Standalone PyTorch inference for the Liquid-H6 baseline encoder (`Liquid_H6` eval arm).

Zero imports from frozen `tools/encoder_distill/`. Loads the exact pinned release assets
(from Google Drive `liquid-release-v1/b3650acdc942fd568547` + shared `lex4.safetensors`, or a
local `releases/Liquid-H6-MLX/assets` folder) and `LiquidAI/LFM2.5-Encoder-230M` weights so
`Liquid_H6` can be benchmarked head-to-head on our exact 64-prompt SEFT 12-13 factorial + 12 wild
evaluation suite!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

from .batched_render import MOSS_REPO, MOSS_REVISION
from .comb_encoder import build_role_ids, moss_format_prompt

LIQUID_REPO = "LiquidAI/LFM2.5-Encoder-230M"
LIQUID_REVISION = "0b649ad0c684378b03d4d8304f7577a662ab89bc"
LIQUID_H6_RELEASE_ID = "b3650acdc942fd568547"
LIQUID_H5_SHARED_ID = "d60488a447a3399759b5"


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    y = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return (x.float() * cos.float() + torch.cat([-b, a], dim=-1).float() * sin.float()).to(x.dtype)


def _lin(x: torch.Tensor, w: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    return F.linear(x, w[f"{prefix}.weight"], w.get(f"{prefix}.bias"))


class LFM25PyTorchBackbone:
    """Exact 14-layer LFM2.5-Encoder-230M 6-tap feature extractor in pure PyTorch."""

    def __init__(self, weights_path: Path, device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        raw = load_file(str(weights_path), device="cpu")
        self.w = {
            k.removeprefix("lfm2."): v.to(device=self.device, dtype=torch.bfloat16)
            for k, v in raw.items()
        }

    @torch.no_grad()
    def __call__(self, src_ids: list[int]) -> torch.Tensor:
        w = self.w
        n = len(src_ids)
        idx = torch.tensor(src_ids, dtype=torch.long, device=self.device)
        h = w["embed_tokens.weight"][idx].unsqueeze(0)  # [1, n, 1024]
        pieces = [h[0]]

        pos = torch.arange(n, device=self.device, dtype=torch.float32)[:, None]
        inv = 1000000.0 ** (-torch.arange(32, device=self.device, dtype=torch.float32) / 32.0)
        phase = torch.cat([pos * inv[None, :], pos * inv[None, :]], dim=-1)
        sin = phase.sin()[None, None, :, :].to(torch.bfloat16)
        cos = phase.cos()[None, None, :, :].to(torch.bfloat16)

        for b in range(14):
            base = f"layers.{b}."
            z = _rms_norm(h, w[base + "operator_norm.weight"])
            c = base + "conv."
            k_p = base + "self_attn."
            if c + "in_proj.weight" in w:
                u, v, x = _lin(z, w, c + "in_proj").chunk(3, dim=-1)
                # Exact bidirectional 3-tap short conv with 1-token zero padding on both sides
                inp = F.pad((u * x).float(), (0, 0, 1, 1))  # [1, n+2, D]
                cw = w[c + "conv.weight"][:, 0].float()     # [D, 3]
                out = (
                    inp[:, 0:n] * cw[:, 0]
                    + inp[:, 1 : n + 1] * cw[:, 1]
                    + inp[:, 2 : n + 2] * cw[:, 2]
                ).to(torch.bfloat16)
                update = _lin(v * out, w, c + "out_proj")
            else:
                q = _rms_norm(
                    _lin(z, w, k_p + "q_proj").view(1, n, 16, 64),
                    w[k_p + "q_layernorm.weight"],
                ).transpose(1, 2)
                key = _rms_norm(
                    _lin(z, w, k_p + "k_proj").view(1, n, 8, 64),
                    w[k_p + "k_layernorm.weight"],
                ).transpose(1, 2)
                val = _lin(z, w, k_p + "v_proj").view(1, n, 8, 64).transpose(1, 2)
                # GQA: 16 Q heads, 8 KV heads -> repeat KV 2x
                key = key.repeat_interleave(2, dim=1)
                val = val.repeat_interleave(2, dim=1)
                out = F.scaled_dot_product_attention(
                    _apply_rope(q, sin, cos),
                    _apply_rope(key, sin, cos),
                    val,
                    scale=0.125,
                    is_causal=False,
                )
                update = _lin(out.transpose(1, 2).reshape(1, n, 1024), w, k_p + "out_proj")
            h = h + update

            xf = _rms_norm(h, w[base + "ffn_norm.weight"])
            ff = base + "feed_forward."
            gate = F.silu(_lin(xf, w, ff + "w1").float()).to(torch.bfloat16)
            h = h + _lin(gate * _lin(xf, w, ff + "w3"), w, ff + "w2")
            if b + 1 in (2, 5, 8, 11):
                pieces.append(h[0])

        pieces.append(_rms_norm(h, w["embedding_norm.weight"])[0])
        return torch.cat(pieces, dim=-1)  # [n, 6144]


def character_overlap_resample(
    text: str,
    dst_offsets: list[tuple[int, int]],
    src_offsets: list[tuple[int, int]],
    src_feat: torch.Tensor,
) -> torch.Tensor:
    """Exact character-span overlap projection from Liquid tokens onto MOSS teacher token grid."""
    by_char: list[list[int]] = [[] for _ in text]
    valid: list[int] = []
    for i, (left, right) in enumerate(src_offsets):
        if right > left:
            valid.append(i)
            for k in range(left, right):
                by_char[k].append(i)
    if not valid:
        raise ValueError("Empty Liquid source sequence")

    rows: list[dict[int, float]] = []
    for a, b in dst_offsets:
        if not (0 <= a < b <= len(text)):
            raise ValueError(f"Invalid target offset ({a}, {b}) for len {len(text)}")
        w: dict[int, float] = {}
        for k in range(a, b):
            hits = by_char[k]
            if not hits and not text[k].isspace():
                raise ValueError(f"Unaligned char at {k}: {text[k]!r}")
            for i in hits:
                w[i] = w.get(i, 0.0) + 1.0 / len(hits)
        if not w:
            nearest = min(valid, key=lambda j: max(src_offsets[j][0] - b, a - src_offsets[j][1], 0))
            w[nearest] = 1.0
        rows.append(w)

    width = max(len(r) for r in rows)
    ix = torch.zeros(len(rows), width, dtype=torch.long, device=src_feat.device)
    wt = torch.zeros(len(rows), width, dtype=torch.float32, device=src_feat.device)
    for row_i, r in enumerate(rows):
        tot = sum(r.values())
        for j, (src_i, val) in enumerate(r.items()):
            ix[row_i, j] = src_i
            wt[row_i, j] = val / tot
    return (src_feat[ix].float() * wt.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)


def unpack_lex4(table: dict[str, torch.Tensor], ids: torch.Tensor) -> torch.Tensor:
    """Exact per-64 symmetric INT4 lexical carrier unpacker."""
    bits = table["q"][ids]
    scale = table["scale"][ids].float()
    pair = torch.stack([bits & 15, bits >> 4], dim=-1).float() - 8.0
    center = (pair.reshape(len(ids), -1, 64) * scale.unsqueeze(-1)).reshape(len(ids), 4096)
    return (center * table["std"].float() + table["mean"].float()).to(torch.bfloat16)


class _LiquidBlock(nn.Module):
    def __init__(self, width: int, heads: int, mlp: int, causal: bool):
        super().__init__()
        self.heads = heads
        self.causal = causal
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, mlp, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp, width, bias=False),
        )

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        b, n, w = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, n, 3, self.heads, w // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn = F.scaled_dot_product_attention(
            _apply_rope(q, sin, cos),
            _apply_rope(k, sin, cos),
            v,
            is_causal=self.causal,
        )
        x = x + self.out(attn.transpose(1, 2).reshape(b, n, w))
        return x + self.ff(x)


class LiquidH6Decoder(nn.Module):
    """Exact 3-layer causal hybrid decoder matching `Liquid-H6` `decoder.safetensors`."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        width, heads, depth, mlp = cfg["width"], cfg["heads"], cfg["depth"], cfg["mlp"]
        taps, hidden, out_dim = cfg["taps"], cfg["hidden"], cfg["output"]
        causal = bool(cfg.get("causal", True))
        self.register_buffer("mean", torch.zeros(11, out_dim))
        self.register_buffer("carrier_mean", torch.zeros(out_dim))
        self.register_buffer("slope", torch.zeros(out_dim))
        self.register_buffer("magnitude", torch.ones(11, 1))
        self.register_buffer("freq", torch.zeros(width // heads // 2))
        self.taps = nn.Parameter(torch.zeros(2, taps))
        self.student = nn.Linear(2 * hidden, width, bias=False)
        self.fixed = nn.Linear(out_dim, width, bias=False)
        self.role = nn.Embedding(11, width)
        self.blocks = nn.ModuleList([_LiquidBlock(width, heads, mlp, causal) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.pred = nn.Linear(width, out_dim)
        self.gate = nn.Linear(width, 1)

    @torch.no_grad()
    def forward(self, feat: torch.Tensor, lex: torch.Tensor, role_ids: torch.Tensor) -> torch.Tensor:
        # feat: [1, S, 6144], lex: [1, S, 4096], role_ids: [1, S]
        b, n = role_ids.shape
        taps, hidden, out_dim = self.cfg["taps"], self.cfg["hidden"], self.cfg["output"]
        stack = F.layer_norm(feat.float().view(b, n, taps, hidden), (hidden,))
        pair = F.layer_norm(self.taps.softmax(dim=-1) @ stack, (hidden,)).view(b, n, -1)
        center = lex.float() - self.carrier_mean
        direct = center * self.slope * (role_ids == 0).unsqueeze(-1)
        h = self.role(role_ids) + self.student(pair) + self.fixed(F.layer_norm(center, (out_dim,)))
        theta = torch.arange(n, device=h.device, dtype=torch.float32)[:, None] * self.freq[None, :]
        theta = torch.cat([theta, theta], dim=-1)
        sin, cos = theta.sin()[None, None, :, :], theta.cos()[None, None, :, :]
        for blk in self.blocks:
            h = blk(h, sin, cos)
        h = self.norm(h)
        base = self.mean[role_ids] + direct
        delta = self.pred(h).float() * self.magnitude[role_ids] + torch.tanh(self.gate(h).float()) * direct
        return (base + delta).to(torch.bfloat16)


def resolve_liquid_h6_assets(
    drive_root: Path,
    *,
    release_dir: Path | None = None,
    local_assets_dir: Path | None = None,
) -> dict[str, Path]:
    """Locate Liquid-H6 release weights (decoder, lex4, release.json) + backbone + tokenizers."""
    candidates: list[Path] = []
    if release_dir is not None:
        candidates.append(release_dir)
    candidates.append(drive_root / "liquid-release-v1" / LIQUID_H6_RELEASE_ID)
    if local_assets_dir is not None:
        candidates.append(local_assets_dir / "weights")
        candidates.append(local_assets_dir)

    found_rel: Path | None = None
    for cand in candidates:
        if (cand / "release.json").is_file() and (cand / "decoder.safetensors").is_file():
            found_rel = cand
            break
    if found_rel is None:
        rel_root = drive_root / "liquid-release-v1"
        if rel_root.is_dir():
            for sub in sorted(rel_root.iterdir()):
                rj = sub / "release.json"
                if rj.is_file() and (sub / "decoder.safetensors").is_file():
                    meta = json.loads(rj.read_text(encoding="utf-8"))
                    if meta.get("identity", {}).get("arm") == "H6-key":
                        found_rel = sub
                        break
    if found_rel is None:
        raise FileNotFoundError(
            f"Liquid-H6 release not found (expected H6-key release.json + decoder.safetensors). "
            f"Checked: {[str(c) for c in candidates]} and {drive_root / 'liquid-release-v1' / '*'}"
        )

    info = json.loads((found_rel / "release.json").read_text(encoding="utf-8"))
    shared_id = info.get("shared_from", LIQUID_H5_SHARED_ID)
    lex_path = found_rel / "lex4.safetensors"
    if not lex_path.is_file():
        lex_path = found_rel.parent / shared_id / "lex4.safetensors"
    if not lex_path.is_file():
        raise FileNotFoundError(f"Liquid-H6 lex4.safetensors not found near {found_rel}")

    # Resolve backbone & tokenizers (prefer local_assets_dir if present, else HF Hub)
    bb_path = None
    liq_tok_path = None
    tea_tok_path = None
    if local_assets_dir is not None:
        if (local_assets_dir / "liquid.safetensors").is_file():
            bb_path = local_assets_dir / "liquid.safetensors"
        if (local_assets_dir / "liquid-tokenizer.json").is_file():
            liq_tok_path = local_assets_dir / "liquid-tokenizer.json"
        if (local_assets_dir / "teacher-tokenizer.json").is_file():
            tea_tok_path = local_assets_dir / "teacher-tokenizer.json"

    if bb_path is None or liq_tok_path is None or tea_tok_path is None:
        from huggingface_hub import hf_hub_download

        if bb_path is None:
            bb_path = Path(hf_hub_download(LIQUID_REPO, "model.safetensors", revision=LIQUID_REVISION))
        if liq_tok_path is None:
            liq_tok_path = Path(hf_hub_download(LIQUID_REPO, "tokenizer.json", revision=LIQUID_REVISION))
        if tea_tok_path is None:
            tea_tok_path = Path(
                hf_hub_download(MOSS_REPO, "tokenizer/tokenizer.json", revision=MOSS_REVISION)
            )

    return {
        "release_dir": found_rel,
        "release_json": found_rel / "release.json",
        "decoder": found_rel / "decoder.safetensors",
        "lex4": lex_path,
        "backbone": bb_path,
        "liquid_tokenizer": liq_tok_path,
        "teacher_tokenizer": tea_tok_path,
    }


class LiquidH6Encoder:
    """End-to-end Liquid-H6 PyTorch encoder matching the released Apple Silicon / A100 weights."""

    def __init__(self, assets: dict[str, Path], device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        self.meta = json.loads(assets["release_json"].read_text(encoding="utf-8"))["identity"]
        self.teacher_tok = Tokenizer.from_file(str(assets["teacher_tokenizer"]))
        self.liquid_tok = Tokenizer.from_file(str(assets["liquid_tokenizer"]))
        self.backbone = LFM25PyTorchBackbone(assets["backbone"], device=self.device)
        self.table = load_file(str(assets["lex4"]), device=str(self.device))
        self.decoder = LiquidH6Decoder(self.meta["cfg"]).to(self.device)
        self.decoder.load_state_dict(load_file(str(assets["decoder"]), device=str(self.device)), strict=True)
        self.decoder.eval().requires_grad_(False)

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> torch.Tensor:
        text = moss_format_prompt(prompt)
        dst = self.teacher_tok.encode(text, add_special_tokens=False)
        src = self.liquid_tok.encode(text, add_special_tokens=True)
        raw = self.backbone(src.ids)
        feat = character_overlap_resample(text, dst.offsets, src.offsets, raw)
        ids_t = torch.tensor(dst.ids, dtype=torch.long, device=self.device)
        lex = unpack_lex4(self.table, ids_t)
        roles = build_role_ids(torch.tensor([len(dst.ids)], device=self.device), len(dst.ids))
        out = self.decoder(feat.unsqueeze(0), lex.unsqueeze(0), roles)[0]
        return out.to(device="cpu", dtype=torch.bfloat16).contiguous()


@torch.no_grad()
def encode_liquid_h6_for_rows(
    rows: list[dict[str, Any]],
    drive_root: Path,
    *,
    release_dir: Path | None = None,
    local_assets_dir: Path | None = None,
    device: str = "cuda",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Encode all evaluation rows using pinned Liquid-H6 weights on GPU/CPU."""
    assets = resolve_liquid_h6_assets(
        drive_root, release_dir=release_dir, local_assets_dir=local_assets_dir
    )
    enc = LiquidH6Encoder(assets, device=device)
    conds: dict[str, torch.Tensor] = {}
    for r in rows:
        conds[r["id"]] = enc.encode_prompt(r["prompt"])
    meta = {
        "arm": "Liquid_H6",
        "release": str(assets["release_dir"].name),
        "backbone": LIQUID_REPO,
        "disk_gb": 1.54,
    }
    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return conds, meta
