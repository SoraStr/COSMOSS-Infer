"""Native Apple Silicon MLX Runtime for MOSS-Image P2 DiT + 8-Step DataSpace Sampler + Flux2 VAE Decoder.

Zero PyTorch / diffusers / Pillow dependency:
  - `MOSSImageTransformerMLX`: exact 42-layer MOSS DiT supporting P2 mixed-precision (8-bit boundary/attention
    + Hadamard-256 rotated 4-bit FFN = ~3.86 GiB on Metal GPU) and FP32 DMD time embedding (`TimeEmbeddingFp32`).
  - `sample_dataspace_mlx`: exact 20-line MLX port of `src/pipeline/samplers/sampler_driver.cpp::kDataSpace`
    (`x0 = 0; x_in = z + Q @ x0; v = dit(x_in, t_code, cond); x0 = z - v`, CFG = 1.0, 8 steps).
  - `Flux2VaeDecoderMLX`: exact MLX port of `AutoencoderKLFlux2` decoder (`src/kernels/vae/vae_kernels.h`),
    directly loadable from `VisualInference/MOSS-Image-SFT-MLX-8bit/vae/decoder.safetensors` OR HF diffusers
    `OpenMOSS-Team/MOSS-Image-Base/vae/diffusion_pytorch_model.safetensors` (auto-transposes NCHW -> NHWC).
  - `save_rgb_png`: stdlib `zlib`+`struct` RGB PNG writer (works even without Pillow installed).
"""

from __future__ import annotations

import json
import os
import struct
import sys
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

if __package__:
    from .quant_mlx import HadamardQuantizedLinear, SEFTQuantizedLinear
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from quant_mlx import (  # type: ignore[import-not-found,no-redef]
        HadamardQuantizedLinear,
        SEFTQuantizedLinear,
    )


# ---------------------------------------------------------------------------
# Pure-Stdlib RGB PNG Writer (Zero Pillow Dependency)
# ---------------------------------------------------------------------------


def save_rgb_png(rgb_u8: np.ndarray, path: str | Path) -> Path:
    """Save a contiguous `[H, W, 3]` uint8 RGB array as a valid PNG using stdlib zlib (or PIL if installed)."""
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected [H, W, 3] uint8 RGB image, got {arr.shape}")
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = arr.shape

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    # Filter type 0 (None) prepended to each scanline
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    out_p.write_bytes(png)
    return out_p


# ---------------------------------------------------------------------------
# MOSS-Image DiT (MLX Native P2 Mixed-Precision + FP32 DMD Time Embedding)
# ---------------------------------------------------------------------------


class _MossRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (y.astype(x.dtype) * self.weight.astype(x.dtype)).astype(x.dtype)


def _situ_mlx(hidden: mx.array, gate: mx.array) -> mx.array:
    hf = hidden.astype(mx.float32)
    gf = gate.astype(mx.float32)
    out = (4.0 * mx.tanh(gf * 0.25) * mx.sigmoid(gf)) * (25.0 * mx.tanh(hf * 0.04))
    return out.astype(hidden.dtype)


def _build_4d_rope(height: int, width: int, text_length: int, head_dim: int, base: float = 10000.0) -> tuple[mx.array, mx.array]:
    """Exact 4D (r, f, h, w) RoPE matching `pipeline_moss_image.py::_RoPE` (computed in FP32)."""
    num_bands = head_dim // 8
    exponent = np.arange(num_bands, dtype=np.float32) / np.float32(num_bands)
    bands = (1.0 / (np.float32(base) ** exponent)).astype(np.float32)  # [num_bands]

    hh, ww = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    img = np.stack(
        [
            np.zeros_like(hh),
            np.full_like(hh, float(text_length), dtype=np.float32),
            hh - np.float32((height - 1) / 2.0),
            ww - np.float32((width - 1) / 2.0),
        ],
        axis=-1,
    ).reshape(-1, 4)
    txt = np.zeros((text_length, 4), dtype=np.float32)
    txt[:, 1] = np.arange(text_length, dtype=np.float32)
    coords = np.concatenate([img, txt], axis=0)  # [N, 4]
    phase = coords[:, :, None] * bands[None, None, :]  # [N, 4, num_bands]
    sin_half = np.sin(phase).reshape(-1, head_dim // 2)
    cos_half = np.cos(phase).reshape(-1, head_dim // 2)
    sin_full = np.concatenate([sin_half, sin_half], axis=-1)  # [N, head_dim]
    cos_full = np.concatenate([cos_half, cos_half], axis=-1)  # [N, head_dim]
    return mx.array(sin_full)[None, :, None, :], mx.array(cos_full)[None, :, None, :]


def _apply_rope(x: mx.array, sin: mx.array, cos: mx.array) -> mx.array:
    """Apply MOSS half-split RoPE to `[B, N, H, D]`."""
    a, b = mx.split(x, 2, axis=-1)
    rot = mx.concatenate([-b, a], axis=-1)
    return (x * cos + rot * sin).astype(x.dtype)


def _moss_attention(
    q: mx.array, k: mx.array, v: mx.array, sin: mx.array, cos: mx.array, heads: int
) -> mx.array:
    b, n, c = q.shape
    hd = c // heads
    q4 = _apply_rope(q.reshape(b, n, heads, hd), sin, cos).transpose(0, 2, 1, 3)
    k4 = _apply_rope(k.reshape(b, n, heads, hd), sin, cos).transpose(0, 2, 1, 3)
    v4 = v.reshape(b, n, heads, hd).transpose(0, 2, 1, 3)
    out = mx.fast.scaled_dot_product_attention(q4, k4, v4, scale=hd**-0.5)
    return out.transpose(0, 2, 1, 3).reshape(b, n, c)


def _make_dit_linear(
    mod_path: str,
    in_dims: int,
    out_dims: int,
    *,
    bias: bool,
    qinfo: dict[str, Any],
) -> nn.Module:
    mod_bits = qinfo.get("module_bits", {})
    bits = int(mod_bits.get(mod_path, 16))
    if bits in (4, 8):
        gs = int(qinfo.get("group_size", 64))
        had_set = set(qinfo.get("hadamard_modules", []))
        if mod_path in had_set and int(qinfo.get("hadamard_block", 0)) > 0:
            return HadamardQuantizedLinear(
                in_dims,
                out_dims,
                mod_path=mod_path,
                hadamard_block=int(qinfo["hadamard_block"]),
                hadamard_seed=int(qinfo.get("hadamard_seed", 202606)),
                bias=bias,
                group_size=gs,
                bits=bits,
                mode="affine",
            )
        return SEFTQuantizedLinear(in_dims, out_dims, bias=bias, group_size=gs, bits=bits, mode="affine")
    return nn.Linear(in_dims, out_dims, bias=bias)


class _TextBlockMLX(nn.Module):
    def __init__(self, idx: int, dim: int, ffn_dim: int, heads: int, qinfo: dict[str, Any]):
        super().__init__()
        p = f"text_embedder.blocks.{idx}"
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = _MossRMSNorm(dim)
        self.norm2 = _MossRMSNorm(dim)
        self.q_norm = _MossRMSNorm(self.head_dim)
        self.k_norm = _MossRMSNorm(self.head_dim)
        self.qkv = _make_dit_linear(f"{p}.qkv", dim, 3 * dim, bias=True, qinfo=qinfo)
        self.proj = _make_dit_linear(f"{p}.proj", dim, dim, bias=True, qinfo=qinfo)
        self.ffn_gate = _make_dit_linear(f"{p}.ffn_gate", dim, ffn_dim, bias=True, qinfo=qinfo)
        self.ffn_up = _make_dit_linear(f"{p}.ffn_up", dim, ffn_dim, bias=True, qinfo=qinfo)
        self.ffn_down = _make_dit_linear(f"{p}.ffn_down", ffn_dim, dim, bias=True, qinfo=qinfo)

    def __call__(self, x: mx.array, sin: mx.array, cos: mx.array) -> mx.array:
        b, s, d = x.shape
        q, k, v = mx.split(self.qkv(self.norm1(x)), 3, axis=-1)
        q = self.q_norm(q.reshape(b, s, self.heads, self.head_dim)).reshape(b, s, d)
        k = self.k_norm(k.reshape(b, s, self.heads, self.head_dim)).reshape(b, s, d)
        x = x + self.proj(_moss_attention(q, k, v, sin, cos, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(_situ_mlx(self.ffn_up(y), self.ffn_gate(y)))


class _TextProjectionMLX(nn.Module):
    def __init__(self, text_dim: int, dim: int, ffn_dim: int, heads: int, qinfo: dict[str, Any]):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim, bias=True)
        self.blocks = [_TextBlockMLX(i, dim, ffn_dim, heads, qinfo) for i in range(2)]

    def __call__(self, x: mx.array, sin: mx.array, cos: mx.array) -> mx.array:
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x, sin, cos)
        return x


class _MossBlockProjMLX(nn.Module):
    def __init__(self, idx: int, dim: int, ffn_dim: int, qinfo: dict[str, Any]):
        super().__init__()
        p = f"layers.{idx}.proj"
        self.q = _make_dit_linear(f"{p}.q", dim, dim, bias=False, qinfo=qinfo)
        self.k = _make_dit_linear(f"{p}.k", dim, dim, bias=False, qinfo=qinfo)
        self.v = _make_dit_linear(f"{p}.v", dim, dim, bias=False, qinfo=qinfo)
        self.o = _make_dit_linear(f"{p}.o", dim, dim, bias=False, qinfo=qinfo)
        self.ffn_up_gate = _make_dit_linear(f"{p}.ffn_up_gate", dim, 2 * ffn_dim, bias=False, qinfo=qinfo)
        self.ffn_down = _make_dit_linear(f"{p}.ffn_down", ffn_dim, dim, bias=False, qinfo=qinfo)


class _MossBlockMLX(nn.Module):
    def __init__(self, idx: int, dim: int, ffn_dim: int, heads: int, qinfo: dict[str, Any]):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = _MossRMSNorm(dim)
        self.norm2 = _MossRMSNorm(dim)
        self.q_norm = _MossRMSNorm(self.head_dim)
        self.k_norm = _MossRMSNorm(self.head_dim)
        self.proj = _MossBlockProjMLX(idx, dim, ffn_dim, qinfo)

    def __call__(self, x: mx.array, sin: mx.array, cos: mx.array, mod: mx.array) -> mx.array:
        b, n, d = x.shape
        shift_a = mod[:, 0:1, :]
        scale_a = mod[:, 1:2, :]
        gate_a = mod[:, 2:3, :]
        shift_f = mod[:, 3:4, :]
        scale_f = mod[:, 4:5, :]
        gate_f = mod[:, 5:6, :]

        y = (self.norm1(x) * (1.0 + scale_a) + shift_a).astype(x.dtype)
        q = self.q_norm(self.proj.q(y).reshape(b, n, self.heads, self.head_dim)).reshape(b, n, d)
        k = self.k_norm(self.proj.k(y).reshape(b, n, self.heads, self.head_dim)).reshape(b, n, d)
        v = self.proj.v(y)
        x = x + self.proj.o(_moss_attention(q, k, v, sin, cos, self.heads)) * gate_a

        y2 = (self.norm2(x) * (1.0 + scale_f) + shift_f).astype(x.dtype)
        hidden, gate = mx.split(self.proj.ffn_up_gate(y2), 2, axis=-1)
        return x + self.proj.ffn_down(_situ_mlx(hidden, gate)) * gate_f


class MOSSImageTransformerMLX(nn.Module):
    """Complete 42-layer MOSS-Image DiT on Apple Silicon MLX (P2 mixed-precision + FP32 DMD time embedder)."""

    def __init__(self, manifest: dict[str, Any]):
        super().__init__()
        cfg = manifest["dit_config"]
        qinfo = manifest.get("quantization", {})
        self.dim = int(cfg.get("dim", 3072))
        self.ffn_dim = int(cfg.get("ffn_dim", 8192))
        self.num_heads = int(cfg.get("num_heads", 24))
        self.num_layers = int(cfg.get("num_layers", 42))
        self.text_dim = int(cfg.get("text_dim", 4096))
        self.freq_dim = int(cfg.get("freq_dim", 256))
        self.latent_channels = int(cfg.get("latent_channels", 128))
        self.rope_base = float(cfg.get("rope_base", 10000.0))
        self.dmd_time_fp32 = bool(manifest.get("dmd_time_embedding_fp32", False))

        self.video_embedder = nn.Linear(self.latent_channels, self.dim, bias=True)
        self.text_embedder = _TextProjectionMLX(self.text_dim, self.dim, self.ffn_dim, self.num_heads, qinfo)
        # List with [Linear, SiLU, Linear] so MLX tree_unflatten maps time_embedding.0 and time_embedding.2 natively
        self.time_embedding = [
            nn.Linear(self.freq_dim, self.dim, bias=True),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim, bias=True),
        ]
        self.shared_block_modulation = nn.Linear(self.dim, 6 * self.dim, bias=True)
        self.layers = [_MossBlockMLX(i, self.dim, self.ffn_dim, self.num_heads, qinfo) for i in range(self.num_layers)]
        self.final_norm_video = _MossRMSNorm(self.dim)
        self.final_linear_video = nn.Linear(self.dim, self.latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(self.dim, 2 * self.dim, bias=True)

    @classmethod
    def from_bundle(cls, bundle_dir: str | Path) -> tuple[MOSSImageTransformerMLX, dict[str, Any]]:
        bdir = Path(bundle_dir).expanduser().resolve()
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        model = cls(manifest)
        weights = mx.load(str(bdir / "model.safetensors"), format="safetensors")
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        return model, manifest

    def _compute_modulations(self, timestep: float, act_dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        """Compute AdaLN `(mod [1,6,D], head [1,2,D])` matching `moss_dit::TimeEmbeddingFp32`."""
        half = self.freq_dim // 2
        freq = 10000.0 ** (-np.arange(half, dtype=np.float64) / float(half))
        phase = float(timestep) * freq
        emb = mx.array(np.concatenate([np.cos(phase), np.sin(phase)]).astype(np.float32))[None, :]

        if self.dmd_time_fp32:
            h = nn.silu(emb @ self.time_embedding[0].weight.astype(mx.float32).T + self.time_embedding[0].bias.astype(mx.float32))
            t_vec = h @ self.time_embedding[2].weight.astype(mx.float32).T + self.time_embedding[2].bias.astype(mx.float32)
            mod = (
                t_vec @ self.shared_block_modulation.weight.astype(mx.float32).T
                + self.shared_block_modulation.bias.astype(mx.float32)
            ).reshape(1, 6, self.dim).astype(act_dtype)
            head = (
                t_vec @ self.video_head_modulation.weight.astype(mx.float32).T
                + self.video_head_modulation.bias.astype(mx.float32)
            ).reshape(1, 2, self.dim).astype(act_dtype)
            return mod, head

        h = nn.silu(self.time_embedding[0](emb.astype(act_dtype)))
        t_vec = self.time_embedding[2](h).astype(mx.float32).astype(act_dtype)
        mod = self.shared_block_modulation(t_vec).reshape(1, 6, self.dim)
        head = self.video_head_modulation(t_vec).reshape(1, 2, self.dim)
        return mod, head

    def __call__(
        self,
        hidden_states: mx.array,
        timestep: float,
        encoder_hidden_states: mx.array,
        *,
        skip_layers: set[int] | frozenset[int] = frozenset(),
    ) -> mx.array:
        """Forward pass: `hidden_states [1, 128, H, W]` + `encoder_hidden_states [1, S, 4096]` -> `[1, 128, H, W]`."""
        b, c, h, w = hidden_states.shape
        if b != 1 or c != self.latent_channels:
            raise ValueError(f"Expected [1, {self.latent_channels}, H, W], got {hidden_states.shape}")
        act_dtype = self.video_embedder.weight.dtype
        mod, head = self._compute_modulations(timestep, act_dtype)

        hw = h * w
        text_len = int(encoder_hidden_states.shape[1])
        sin, cos = _build_4d_rope(h, w, text_len, self.dim // self.num_heads, self.rope_base)
        sin = sin.astype(act_dtype)
        cos = cos.astype(act_dtype)

        video = hidden_states.reshape(1, c, hw).transpose(0, 2, 1).astype(act_dtype)
        video = self.video_embedder(video)
        text = self.text_embedder(encoder_hidden_states.astype(act_dtype), sin[:, hw:, :, :], cos[:, hw:, :, :])
        x = mx.concatenate([video, text], axis=1)

        for i, layer in enumerate(self.layers):
            if i not in skip_layers:
                x = layer(x, sin, cos, mod)

        x_vid = self.final_norm_video(x[:, :hw, :])
        x_vid = (x_vid * (1.0 + head[:, 1:2, :]) + head[:, 0:1, :]).astype(act_dtype)
        out = self.final_linear_video(x_vid)
        return out.transpose(0, 2, 1).reshape(1, c, h, w)


# ---------------------------------------------------------------------------
# 20-Line MLX DataSpace 8-Step Sampler (Exact Mirror of sampler_driver.cpp)
# ---------------------------------------------------------------------------


def load_dataspace_mlx(path: str | Path) -> tuple[mx.array, list[float]]:
    sd = mx.load(str(path), format="safetensors")
    if "latent_mix.Q" not in sd or "step_codes" not in sd:
        raise ValueError(f"{path}: expected latent_mix.Q and step_codes, got {sorted(sd.keys())}")
    q_mat = sd["latent_mix.Q"].astype(mx.float32)
    step_codes = [float(v) for v in np.asarray(sd["step_codes"].astype(mx.float32)).reshape(-1).tolist()]
    mx.eval(q_mat)
    return q_mat, step_codes


def sample_dataspace_mlx(
    dit: MOSSImageTransformerMLX,
    text_embeds: mx.array,
    q_mat: mx.array,
    step_codes: list[float],
    *,
    height: int = 1024,
    width: int = 1024,
    seed: int = 42,
    steps: int | None = None,
    on_step: Callable[[int, int, float], None] | None = None,
) -> mx.array:
    """Exact MLX DataSpace few-step sampler (`CFG = 1.0`, matches `sampler_driver.cpp::kDataSpace`)."""
    lh, lw = height // 16, width // 16
    rng = np.random.default_rng(int(seed))
    z = mx.array(rng.standard_normal((1, dit.latent_channels, lh, lw), dtype=np.float32))
    x0 = mx.zeros_like(z)
    n_steps = len(step_codes) if steps is None else min(int(steps), len(step_codes))
    if text_embeds.ndim == 2:
        text_embeds = text_embeds[None, :, :]
    for i in range(n_steps):
        # Channel-wise linear mix per pixel: x_in[0, o, h, w] = z[0, o, h, w] + sum_c Q[o, c] * x0[0, c, h, w]
        x_in = z + (q_mat @ x0[0].reshape(dit.latent_channels, -1)).reshape(1, dit.latent_channels, lh, lw)
        v = dit(x_in, step_codes[i], text_embeds).astype(mx.float32)
        x0 = z - v
        mx.eval(x0)
        if on_step is not None:
            on_step(i + 1, n_steps, step_codes[i])
    return x0


# ---------------------------------------------------------------------------
# Flux2 VAE Decoder in Native MLX (`AutoencoderKLFlux2`, ~170 MB)
# ---------------------------------------------------------------------------


class _VaeGroupNorm(nn.Module):
    def __init__(self, channels: int, num_groups: int = 32, eps: float = 1e-6):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps
        self.weight = mx.ones((channels,), dtype=mx.float32)
        self.bias = mx.zeros((channels,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        # x is NHWC [B, H, W, C]
        b, h, w, c = x.shape
        g = self.num_groups
        xg = x.astype(mx.float32).reshape(b, h, w, g, c // g)
        mean = mx.mean(xg, axis=(1, 2, 4), keepdims=True)
        var = mx.mean((xg - mean) * (xg - mean), axis=(1, 2, 4), keepdims=True)
        y = ((xg - mean) * mx.rsqrt(var + self.eps)).reshape(b, h, w, c)
        return (y * self.weight.astype(mx.float32) + self.bias.astype(mx.float32)).astype(x.dtype)


class _VaeResnetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = _VaeGroupNorm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = _VaeGroupNorm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None

    def __call__(self, x: mx.array) -> mx.array:
        res = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        h = self.conv1(nn.silu(self.norm1(x)))
        h = self.conv2(nn.silu(self.norm2(h)))
        return res + h


class _VaeMidAttention(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.group_norm = _VaeGroupNorm(ch)
        self.to_q = nn.Linear(ch, ch, bias=True)
        self.to_k = nn.Linear(ch, ch, bias=True)
        self.to_v = nn.Linear(ch, ch, bias=True)
        self.to_out = [nn.Linear(ch, ch, bias=True)]
        self.scale = ch**-0.5

    def __call__(self, x: mx.array) -> mx.array:
        b, h, w, c = x.shape
        y = self.group_norm(x).reshape(b, h * w, c)
        q = self.to_q(y)[:, None, :, :]  # [B, 1, HW, C]
        k = self.to_k(y)[:, None, :, :]
        v = self.to_v(y)[:, None, :, :]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale).reshape(b, h * w, c)
        out = self.to_out[0](out).reshape(b, h, w, c)
        return x + out


class _VaeUpsampler(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        b, h, w, c = x.shape
        # Exact nearest-neighbor 2x upsample
        x = mx.broadcast_to(x[:, :, None, :, None, :], (b, h, 2, w, 2, c)).reshape(b, 2 * h, 2 * w, c)
        return self.conv(x)


class _VaeUpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, add_upsample: bool):
        super().__init__()
        self.resnets = [
            _VaeResnetBlock(in_ch, out_ch),
            _VaeResnetBlock(out_ch, out_ch),
            _VaeResnetBlock(out_ch, out_ch),
        ]
        self.upsamplers = [_VaeUpsampler(out_ch)] if add_upsample else []

    def __call__(self, x: mx.array) -> mx.array:
        for r in self.resnets:
            x = r(x)
        if self.upsamplers:
            x = self.upsamplers[0](x)
        return x


class _VaeMidBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.resnets = [_VaeResnetBlock(ch, ch), _VaeResnetBlock(ch, ch)]
        self.attentions = [_VaeMidAttention(ch)]

    def __call__(self, x: mx.array) -> mx.array:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        return self.resnets[1](x)


class _VaeDecoderInner(nn.Module):
    def __init__(self, base_ch: int = 96):
        super().__init__()
        c1, c2, c4 = base_ch, 2 * base_ch, 4 * base_ch
        self.conv_in = nn.Conv2d(32, c4, kernel_size=3, padding=1)
        self.mid_block = _VaeMidBlock(c4)
        self.up_blocks = [
            _VaeUpBlock(c4, c4, add_upsample=True),
            _VaeUpBlock(c4, c4, add_upsample=True),
            _VaeUpBlock(c4, c2, add_upsample=True),
            _VaeUpBlock(c2, c1, add_upsample=False),
        ]
        self.conv_norm_out = _VaeGroupNorm(c1)
        self.conv_out = nn.Conv2d(c1, 3, kernel_size=3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for blk in self.up_blocks:
            x = blk(x)
        return self.conv_out(nn.silu(self.conv_norm_out(x)))


class Flux2VaeDecoderMLX(nn.Module):
    """Exact MLX port of MOSS-Image's `AutoencoderKLFlux2` decoder (supports MLX & HF diffusers files)."""

    def __init__(self, base_ch: int = 96, bn_eps: float = 1e-4):
        super().__init__()
        self.bn_eps = float(bn_eps)
        self.running_mean = mx.zeros((128,), dtype=mx.float32)
        self.running_var = mx.ones((128,), dtype=mx.float32)
        self.post_quant_conv = nn.Conv2d(32, 32, kernel_size=1)
        self.decoder = _VaeDecoderInner(base_ch=base_ch)

    @staticmethod
    def auto_discover_vae_path() -> Path:
        """Auto-discover local Flux2 VAE (`VisualInference MLX` or `OpenMOSS-Team/MOSS-Image-Base/vae`)."""
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
        hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
        for repo, rel in (
            ("models--VisualInference--MOSS-Image-SFT-MLX-8bit", "vae/decoder.safetensors"),
            ("models--OpenMOSS-Team--MOSS-Image-Base", "vae/diffusion_pytorch_model.safetensors"),
        ):
            sroot = hub / repo / "snapshots"
            if sroot.is_dir():
                for snap in sorted(sroot.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                    cand = snap / rel
                    if cand.is_file():
                        return cand.resolve()
        raise FileNotFoundError(
            "No local Flux2 VAE decoder found in HF cache; pass --vae <decoder.safetensors>"
        )

    @classmethod
    def from_file(cls, path: str | Path) -> Flux2VaeDecoderMLX:
        p = Path(path).expanduser().resolve()
        if p.is_dir():
            for name in ("decoder.safetensors", "diffusion_pytorch_model.safetensors"):
                if (p / name).is_file():
                    p = p / name
                    break
                if (p / "vae" / name).is_file():
                    p = p / "vae" / name
                    break
        raw = mx.load(str(p), format="safetensors")
        # Determine base channels from conv_norm_out.weight (96 for MOSS small VAE, 128 for full)
        c1 = int(raw["decoder.conv_norm_out.weight"].shape[0])
        conv_in_w = raw["decoder.conv_in.weight"]
        is_nchw = int(conv_in_w.shape[1]) == 32 and int(conv_in_w.shape[3]) == 3
        model = cls(base_ch=c1)
        mapped: dict[str, mx.array] = {}
        for k, v in raw.items():
            if k.startswith(("encoder.", "quant_conv.")):
                continue
            nk = k.removeprefix("bn.")  # bn.running_mean -> running_mean
            if nk not in ("running_mean", "running_var") and not nk.startswith(("decoder.", "post_quant_conv.")):
                continue
            arr = v.astype(mx.float32)
            if arr.ndim == 4 and is_nchw:
                arr = arr.transpose(0, 2, 3, 1)
            mapped[nk] = arr
        model.load_weights(list(mapped.items()), strict=True)
        mx.eval(model.parameters())
        return model

    def decode_to_rgb8(self, latents: mx.array) -> np.ndarray:
        """Decode NCHW FP32 `[1, 128, H/16, W/16]` latents to contiguous `[H, W, 3]` uint8 RGB."""
        b, c, h, w = latents.shape
        if c != 128:
            raise ValueError(f"Expected 128-channel Flux2 latents, got {latents.shape}")
        z = latents.astype(mx.float32)
        std = mx.sqrt(self.running_var.reshape(1, 128, 1, 1) + self.bn_eps)
        z = z * std + self.running_mean.reshape(1, 128, 1, 1)
        # Unpatchify (B, 32, 2, 2, h, w) -> (B, 32, h, 2, w, 2) -> (B, 2*h, 2*w, 32) NHWC
        z = z.reshape(b, 32, 2, 2, h, w).transpose(0, 4, 2, 5, 3, 1).reshape(b, 2 * h, 2 * w, 32)
        x = self.post_quant_conv(z)
        out = self.decoder(x)
        mx.eval(out)
        img = np.asarray(out[0], dtype=np.float32)
        img = np.clip(img * 0.5 + 0.5, 0.0, 1.0)
        return np.rint(img * 255.0).astype(np.uint8)
