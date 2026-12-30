"""Native Apple Silicon MLX Runtime for SEFT-COMB MOSS-Image Text Encoders.

Supports:
  - Backbones: Qwen3.5-0.8B (dim=1024), Qwen3.5-2B (dim=2048), or any Qwen3_5TextModel
    configured via `text_config` with arbitrary `keep_layers` (20, 24, ...).
  - Exact `transformers` Qwen3.5 numerical parity (FP32 `1 + w` OffsetRMSNorm,
    FP32 GatedDeltaNet recurrence via `mlx_lm.models.gated_delta.gated_delta_kernel`,
    partial RoPE + sigmoid gate Full Attention, torch-rounded SiLU MLP).
  - All SEFT-COMB v1 & v2 heads:
      * `v2_keep24_base` / `arm0_full24` (ProjectionReadout)
      * `v2_keep24_bidir2` (2x ZeroInitResidualBidirBlock + ProjectionReadout)
      * `v2_keep24_comb_v2` (LoopedCombV2Block: Local Conv+FFN + Competitive Sink-Slot Read
        + Position-Aware Non-Commutative Slot Bank + Ownership Write-Back + Contraction Gate)
      * `arm1_bidir4`, `arm2_loop_bidir`, `arm3_loop_comb`, `arm4_loop_comb_seft`
  - Seamless FP/BF16 AND SEFT-Jacobian INT4 (4-bit, group_size=64) execution on Metal GPU.
  - Zero PyTorch dependency at runtime!
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models import gated_delta as gd
from mlx_lm.models.qwen3_5 import GatedDeltaNet, Qwen3_5TextModel, TextModelArgs
from tokenizers import Tokenizer

from .quant_mlx import RamWordTable, apply_quantized_modules

# Exact MOSS-Image chat template (identical across Qwen3.5-0.8B, 2B, and 9B teacher)
MOSS_PREFIX_STR = "<|im_start|>user\n"
MOSS_SUFFIX_STR = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
MOSS_SUFFIX_LEN = 7
MAX_TOKENS = 4096

CARTRIDGE_FORMAT = "cosmoss-cartridge-v1"
CARTRIDGE_KEYS = ("concept_tokens", "concept_mid", "concept_out")
CARTRIDGE_MAX_TOKENS = 256


def _read_safetensors_metadata(path: Path) -> dict[str, str]:
    """Read `__metadata__` directly from a `.safetensors` header with zero PyTorch dependency."""
    with path.open("rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len).decode("utf-8"))
    meta = header.get("__metadata__")
    return {str(k): str(v) for k, v in meta.items()} if isinstance(meta, dict) else {}


def load_cosmoss_cartridge_mlx(
    path: str | Path,
    *,
    expected_mid_dim: int = 2048,
    expected_out_dim: int = 4096,
    max_tokens: int = CARTRIDGE_MAX_TOKENS,
) -> dict[str, Any]:
    """Load and validate a `cosmoss-cartridge-v1` `.safetensors` file in pure MLX (zero PyTorch)."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"COSMOSS cartridge not found: {p}")

    try:
        raw_tensors, raw_meta = mx.load(str(p), return_metadata=True)
        meta = {str(k): str(v) for k, v in (raw_meta or {}).items()}
    except TypeError:
        raw_tensors = mx.load(str(p))
        meta = _read_safetensors_metadata(p)

    fmt = meta.get("format", "")
    if fmt != CARTRIDGE_FORMAT:
        raise ValueError(f"Invalid cartridge format in {p}: expected {CARTRIDGE_FORMAT!r}, got {fmt!r}")
    keys = sorted(raw_tensors.keys())
    unknown = [k for k in keys if k not in CARTRIDGE_KEYS]
    if unknown:
        raise ValueError(f"Unknown tensor key(s) in cartridge {p}: {unknown}")
    if not keys:
        raise ValueError(f"Cartridge {p} contains no tensors (expected at least one of {CARTRIDGE_KEYS})")

    tensors: dict[str, mx.array] = {}
    for k in keys:
        t = raw_tensors[k]
        if t.dtype not in (mx.bfloat16, mx.float32):
            raise ValueError(f"Cartridge {p} tensor {k!r} must be BF16 or F32, got {t.dtype}")
        if not bool(mx.isfinite(t).all().item()):
            raise ValueError(f"Cartridge {p} tensor {k!r} contains non-finite values")
        if k == "concept_tokens":
            if t.ndim == 3 and t.shape[0] == 1:
                t = t[0]
            if t.ndim != 2 or t.shape[1] != expected_out_dim or not (1 <= t.shape[0] <= max_tokens):
                raise ValueError(
                    f"Cartridge {p} concept_tokens must be [R, {expected_out_dim}] (1 <= R <= {max_tokens}), "
                    f"got {tuple(t.shape)}"
                )
        elif k == "concept_mid":
            if t.ndim == 1:
                t = t[None, :]
            if t.ndim != 2 or t.shape[1] != expected_mid_dim or t.shape[0] < 1:
                raise ValueError(
                    f"Cartridge {p} concept_mid must be [{expected_mid_dim}], [1, {expected_mid_dim}], "
                    f"or [S, {expected_mid_dim}], got {tuple(t.shape)}"
                )
        elif k == "concept_out":
            if t.ndim == 1:
                t = t[None, :]
            if t.ndim != 2 or t.shape[1] != expected_out_dim or t.shape[0] < 1:
                raise ValueError(
                    f"Cartridge {p} concept_out must be [{expected_out_dim}], [1, {expected_out_dim}], "
                    f"or [S, {expected_out_dim}], got {tuple(t.shape)}"
                )
        tensors[k] = t

    raw_scale = meta.get("default_scale")
    default_scale = 1.0
    if raw_scale is not None and raw_scale.strip() != "":
        default_scale = float(raw_scale)
        if not math.isfinite(default_scale):
            raise ValueError(f"Cartridge {p} has non-finite default_scale={raw_scale!r}")

    return {"path": str(p), "metadata": meta, "default_scale": default_scale, "tensors": tensors}


def _combine_cartridges_mlx(
    cartridges: list[Any] | None,
    *,
    seq_len: int,
    expected_mid_dim: int,
    expected_out_dim: int,
) -> tuple[mx.array | None, mx.array | None, mx.array | None]:
    if not cartridges:
        return None, None, None

    mid_acc: mx.array | None = None
    out_acc: mx.array | None = None
    tok_parts: list[mx.array] = []

    for item in cartridges:
        if isinstance(item, dict):
            if not item.get("enabled", True):
                continue
            loaded = item.get("loaded") or load_cosmoss_cartridge_mlx(
                item["path"], expected_mid_dim=expected_mid_dim, expected_out_dim=expected_out_dim
            )
            raw_scale = item.get("scale")
        elif isinstance(item, tuple) and len(item) == 2:
            cpath, raw_scale = item
            loaded = load_cosmoss_cartridge_mlx(
                cpath, expected_mid_dim=expected_mid_dim, expected_out_dim=expected_out_dim
            )
        else:
            loaded = load_cosmoss_cartridge_mlx(
                item, expected_mid_dim=expected_mid_dim, expected_out_dim=expected_out_dim
            )
            raw_scale = None

        scale = float(loaded["default_scale"] if raw_scale is None else raw_scale)
        if not math.isfinite(scale):
            raise ValueError(f"Non-finite cartridge scale: {raw_scale!r}")

        tdict = loaded["tensors"]
        if "concept_mid" in tdict:
            cm = tdict["concept_mid"].astype(mx.float32) * scale
            if cm.shape[0] not in (1, seq_len):
                raise ValueError(
                    f"Cartridge {loaded['path']} concept_mid shape {tuple(cm.shape)} incompatible with seq_len={seq_len}"
                )
            if mid_acc is None:
                mid_acc = cm
            else:
                target_s = max(mid_acc.shape[0], cm.shape[0])
                mid_acc = mx.broadcast_to(mid_acc, (target_s, expected_mid_dim)) + mx.broadcast_to(
                    cm, (target_s, expected_mid_dim)
                )
        if "concept_out" in tdict:
            co = tdict["concept_out"].astype(mx.float32) * scale
            if co.shape[0] not in (1, seq_len):
                raise ValueError(
                    f"Cartridge {loaded['path']} concept_out shape {tuple(co.shape)} incompatible with seq_len={seq_len}"
                )
            if out_acc is None:
                out_acc = co
            else:
                target_s = max(out_acc.shape[0], co.shape[0])
                out_acc = mx.broadcast_to(out_acc, (target_s, expected_out_dim)) + mx.broadcast_to(
                    co, (target_s, expected_out_dim)
                )
        if "concept_tokens" in tdict:
            tok_parts.append(tdict["concept_tokens"].astype(mx.float32) * scale)

    concept_tokens = mx.concatenate(tok_parts, axis=0)[None, :, :] if tok_parts else None
    concept_mid = mid_acc[None, :, :] if mid_acc is not None else None
    concept_out = out_acc[None, :, :] if out_acc is not None else None
    return concept_mid, concept_out, concept_tokens

VALID_ARMS = (
    "arm0_full24",
    "arm1_bidir4",
    "arm2_loop_bidir",
    "arm3_loop_comb",
    "arm4_loop_comb_seft",
    "v2_keep24_base",
    "v2_keep24_bidir2",
    "v2_keep24_comb_v2",
    "v3_pyramid_bidir2",
    "v3_pyramid_comb",
    "v4_pyramid_bidir4",
    "v6_interleaved_bidir4",
    "v7_moss_dit_bidir4",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def moss_format_prompt(prompt: str) -> str:
    text = prompt.strip()
    if text.startswith("<tool_response>") and text.endswith("</tool_response>"):
        raise ValueError("MOSS rejects a tool response as the only user prompt")
    return MOSS_PREFIX_STR + text + MOSS_SUFFIX_STR


def build_role_ids_np(lengths: list[int], max_len: int) -> np.ndarray:
    """Assign exact template role IDs:
    0 = body tokens, 1..3 = 3 prefix tokens, 4..10 = 7 chat suffix tokens, 0 on pad.
    """
    roles = np.zeros((len(lengths), max_len), dtype=np.int32)
    for b, n in enumerate(lengths):
        if n < 10:
            raise ValueError(f"MOSS prompt must have >= 10 tokens (3 prefix + 7 suffix), got {n}")
        roles[b, 0] = 1
        roles[b, 1] = 2
        roles[b, 2] = 3
        roles[b, n - 7 : n] = np.arange(4, 11, dtype=np.int32)
    return roles


def _silu_like_torch(x: mx.array) -> mx.array:
    x32 = x.astype(mx.float32)
    return (x32 * mx.sigmoid(x32)).astype(x.dtype)


# ---------------------------------------------------------------------------
# Transformers-Faithful Qwen3.5 Text Backbone (Matches moss_image_mlx & HF)
# ---------------------------------------------------------------------------


_ROPE_CACHE: dict[tuple[int, int, float, mx.Dtype], tuple[mx.array, mx.array]] = {}


def _qwen35_rope_cos_sin(length: int, rot_dim: int, theta: float, dtype: mx.Dtype):
    key = (length, rot_dim, theta, dtype)
    if key not in _ROPE_CACHE:
        inv_freq = 1.0 / (
            np.float32(theta) ** (np.arange(0, rot_dim, 2, dtype=np.float32) / np.float32(rot_dim))
        )
        freqs = np.arange(length, dtype=np.float32)[:, None] * inv_freq[None, :]
        emb = np.concatenate([freqs, freqs], axis=-1)
        if len(_ROPE_CACHE) > 32:
            _ROPE_CACHE.clear()
        _ROPE_CACHE[key] = (mx.array(np.cos(emb)).astype(dtype), mx.array(np.sin(emb)).astype(dtype))
    return _ROPE_CACHE[key]


def _apply_partial_rope(x: mx.array, cos: mx.array, sin: mx.array, rot_dim: int) -> mx.array:
    rot, rest = x[..., :rot_dim], x[..., rot_dim:]
    half = rot_dim // 2
    rotated = mx.concatenate([-rot[..., half:], rot[..., :half]], axis=-1)
    return mx.concatenate([rot * cos + rotated * sin, rest], axis=-1)


def _run_gated_delta(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    decay: mx.array,
    beta: mx.array,
    mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    b, _, _, dk = q.shape
    hv, dv = v.shape[-2:]
    state = mx.zeros((b, hv, dv, dk), dtype=mx.float32)
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and dk >= 32
        and dk % 32 == 0
    ):
        return gd.gated_delta_kernel(q, k, v, decay, beta, state, mask)
    return gd.gated_delta_ops(q, k, v, decay, beta, state, mask)


class ReferenceGatedDeltaNet(GatedDeltaNet):
    """Transformers-faithful Qwen3.5 GatedDeltaNet (FP32 QK-L2, decay, beta, recurrence)."""

    def __call__(self, inputs: mx.array, mask: mx.array | None = None, cache=None) -> mx.array:
        if cache is not None:
            raise NotImplementedError("Text encoder prefill does not use KV/SSM cache")
        f32 = mx.float32
        b, s, _ = inputs.shape
        x_in = mx.where(mask[..., None], inputs, 0) if mask is not None else inputs
        qkv = self.in_proj_qkv(x_in)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        z = self.in_proj_z(x_in).reshape(b, s, self.num_v_heads, self.head_v_dim)
        b_gate = self.in_proj_b(x_in)
        a_gate = self.in_proj_a(x_in)

        conv_in = mx.concatenate(
            [mx.zeros((b, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype), qkv],
            axis=1,
        )
        conv_out = _silu_like_torch(self.conv1d(conv_in))
        q, k, v = [
            t.reshape(b, s, h, d).astype(f32)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        if hasattr(gd, "normalize_qk"):
            q, k = gd.normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        else:
            inv_scale = self.head_k_dim**-0.5
            q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6) * inv_scale
            k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        beta = mx.sigmoid(b_gate).astype(f32)
        log_decay = -mx.exp(self.A_log.astype(f32)) * nn.softplus(
            a_gate.astype(f32) + self.dt_bias.astype(f32)
        )
        out, _ = _run_gated_delta(q, k, v, mx.exp(log_decay), beta, mask=mask)
        out = out.astype(inputs.dtype)
        # Qwen3_5RMSNormGated: RMSNorm in fp32 -> cast -> * weight -> * silu(z in fp32) -> cast
        h = (
            mx.fast.rms_norm(out.astype(f32), None, self.norm.eps).astype(inputs.dtype)
            * self.norm.weight
        )
        h = (h.astype(f32) * nn.silu(z.astype(f32))).astype(inputs.dtype)
        return self.out_proj(h.reshape(b, s, -1))


class ReferenceAttention(nn.Module):
    """Transformers-faithful Qwen3.5 Full Attention (partial RoPE + output sigmoid gate)."""

    def __call__(self, x: mx.array, mask: mx.array | None = None, cache=None) -> mx.array:
        if cache is not None:
            raise NotImplementedError("Text encoder prefill does not use KV cache")
        b, seq_len, _ = x.shape
        q, gate = mx.split(
            self.q_proj(x).reshape(b, seq_len, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(b, seq_len, -1)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(b, seq_len, self.num_key_value_heads, -1)).transpose(
            0, 2, 1, 3
        )
        v = self.v_proj(x).reshape(b, seq_len, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        cos, sin = _qwen35_rope_cos_sin(seq_len, self.rot_dim, self.rope_theta, x.dtype)
        q = _apply_partial_rope(q, cos, sin, self.rot_dim)
        k = _apply_partial_rope(k, cos, sin, self.rot_dim)
        sdpa_mask: Any = "causal" if mask is None else mask
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=sdpa_mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, seq_len, -1) * mx.sigmoid(gate)
        return self.o_proj(out)


class ReferenceMLP(nn.Module):
    """Transformers-faithful SwiGLU MLP with BF16 SiLU rounding point."""

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_silu_like_torch(self.gate_proj(x)) * self.up_proj(x))


class OffsetRMSNorm(nn.Module):
    """Qwen3.5 zero-centered RMSNorm storing `(1 + w)` in FP32."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x.astype(mx.float32), self.weight, self.eps).astype(x.dtype)


class Qwen3_5ReferenceBackbone(Qwen3_5TextModel):
    """Qwen3.5 text backbone supporting arbitrary `text_config` (0.8B / 2B) + `keep_layers`."""

    def __init__(self, text_config: dict[str, Any]):
        args = TextModelArgs.from_dict(dict(text_config))
        super().__init__(args)
        self.text_args = args
        # Upgrade mlx_lm layers to transformers-faithful reference precision
        for layer in self.layers:
            layer.mlp.__class__ = ReferenceMLP
            layer.input_layernorm = OffsetRMSNorm(args.hidden_size, args.rms_norm_eps)
            layer.post_attention_layernorm = OffsetRMSNorm(args.hidden_size, args.rms_norm_eps)
            if layer.is_linear:
                layer.linear_attn.__class__ = ReferenceGatedDeltaNet
            else:
                attn = layer.self_attn
                attn.__class__ = ReferenceAttention
                attn.rot_dim = int(attn.head_dim * args.partial_rotary_factor)
                attn.rope_theta = float(args.rope_theta)
                attn.q_norm = OffsetRMSNorm(attn.head_dim, args.rms_norm_eps)
                attn.k_norm = OffsetRMSNorm(attn.head_dim, args.rms_norm_eps)
        self.norm = OffsetRMSNorm(args.hidden_size, args.rms_norm_eps)

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
        tap_indices: tuple[int, ...] = (),
        interleaved_bridges: dict[str, Any] | None = None,
    ) -> mx.array | tuple[mx.array, list[mx.array]]:
        hidden_states = self.embed_tokens(input_ids)
        _b, seq_len, _ = hidden_states.shape
        ssm_mask: mx.array | None = None
        fa_mask: Any = None
        valid_opt: mx.array | None = None
        if attention_mask is not None:
            valid = attention_mask.astype(mx.bool_)
            # Fast path when unpadded (all True): skip mask overhead and use packed GDN kernel!
            if not bool(mx.all(valid).item()):
                valid_opt = valid
                ssm_mask = valid
                causal = mx.tril(mx.ones((seq_len, seq_len), dtype=mx.bool_))
                fa_mask = causal[None, None, :, :] & valid[:, None, None, :]
        tap_set = set(tap_indices)
        captured: list[mx.array] = []
        for idx, layer in enumerate(self.layers):
            mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(hidden_states, mask=mask, cache=None)
            if interleaved_bridges is not None:
                br = interleaved_bridges.get(f"l{idx}")
                if br is not None:
                    hidden_states = br(hidden_states, valid_mask=valid_opt)
            if idx in tap_set:
                captured.append(hidden_states)
        normed = self.norm(hidden_states)
        if tap_indices:
            return normed, captured
        return normed


# ---------------------------------------------------------------------------
# SEFT-COMB Head Blocks (1-to-1 Mirror of `tools/seft_comb/comb_encoder.py`)
# ---------------------------------------------------------------------------


class HeadRMSNorm(nn.Module):
    """Standard 1-centered RMSNorm matching `comb_encoder.RMSNorm`."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(
            x.astype(mx.float32), self.weight.astype(mx.float32), self.eps
        ).astype(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        g, u = mx.split(self.gate_up(x), 2, axis=-1)
        return self.down(_silu_like_torch(g) * u)


def compute_1d_rope(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[mx.array, mx.array]:
    half = head_dim // 2
    inv_freq = base ** (-mx.arange(half, dtype=mx.float32) / float(half))
    pos = mx.arange(seq_len, dtype=mx.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    freqs = mx.concatenate([freqs, freqs], axis=-1)
    return mx.sin(freqs)[None, None, :, :], mx.cos(freqs)[None, None, :, :]


def apply_1d_rope(x: mx.array, sin: mx.array, cos: mx.array) -> mx.array:
    a, b = mx.split(x, 2, axis=-1)
    rot = mx.concatenate([-b, a], axis=-1)
    return (x.astype(mx.float32) * cos + rot.astype(mx.float32) * sin).astype(x.dtype)


class BidirTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_dim: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = HeadRMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = HeadRMSNorm(self.head_dim)
        self.k_norm = HeadRMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = HeadRMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_dim)

    def __call__(
        self,
        x: mx.array,
        sin: mx.array,
        cos: mx.array,
        valid_mask: mx.array | None = None,
    ) -> mx.array:
        b, s, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, s, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        q = apply_1d_rope(self.q_norm(q), sin, cos)
        k = apply_1d_rope(self.k_norm(k), sin, cos)
        attn_mask = None if valid_mask is None else valid_mask[:, None, None, :]
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=attn_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, s, d)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class ZeroInitResidualBidirBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_dim: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = HeadRMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = HeadRMSNorm(self.head_dim)
        self.k_norm = HeadRMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.attn_gate = mx.zeros((dim,), dtype=mx.float32)
        self.norm2 = HeadRMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_dim)
        self.ffn_gate = mx.zeros((dim,), dtype=mx.float32)

    def __call__(
        self,
        x: mx.array,
        sin: mx.array,
        cos: mx.array,
        valid_mask: mx.array | None = None,
    ) -> mx.array:
        b, s, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, s, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        q = apply_1d_rope(self.q_norm(q), sin, cos)
        k = apply_1d_rope(self.k_norm(k), sin, cos)
        attn_mask = None if valid_mask is None else valid_mask[:, None, None, :]
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=attn_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, s, d)
        x = x + mx.tanh(self.attn_gate.astype(mx.float32)).astype(x.dtype) * self.o_proj(out)
        x = x + mx.tanh(self.ffn_gate.astype(mx.float32)).astype(x.dtype) * self.ffn(self.norm2(x))
        return x


class ZeroInitAntiCausalBridge(nn.Module):
    """Exact MLX mirror of `comb_encoder.ZeroInitAntiCausalBridge` (v6 Innovation 1)."""

    def __init__(self, dim: int, heads: int, bridge_dim: int = 0):
        super().__init__()
        bdim = int(bridge_dim) if bridge_dim > 0 else max(dim // 2, 2)
        bheads = max(1, heads // 2)
        while bheads > 1 and bdim % (2 * bheads) != 0:
            bheads -= 1
        self.dim = dim
        self.bridge_dim = bdim
        self.heads = bheads
        self.head_dim = bdim // bheads
        self.norm = HeadRMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * bdim, bias=False)
        self.q_norm = HeadRMSNorm(self.head_dim)
        self.k_norm = HeadRMSNorm(self.head_dim)
        self.o_proj = nn.Linear(bdim, dim, bias=False)
        self.o_proj.weight = mx.zeros((dim, bdim), dtype=mx.float32)

    def __call__(self, x: mx.array, valid_mask: mx.array | None = None) -> mx.array:
        b, s, _ = x.shape
        sin, cos = compute_1d_rope(s, self.head_dim)
        qkv = self.qkv(self.norm(x)).reshape(b, s, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        q = apply_1d_rope(self.q_norm(q), sin, cos)
        k = apply_1d_rope(self.k_norm(k), sin, cos)

        triu = mx.triu(mx.ones((s, s), dtype=mx.bool_))
        if valid_mask is not None:
            vm = valid_mask.astype(mx.bool_)
            diag = mx.eye(s, dtype=mx.bool_)
            allowed = (triu[None, :, :] & vm[:, None, :]) | diag[None, :, :]
            attn_mask = allowed[:, None, :, :]
        else:
            attn_mask = triu[None, None, :, :]

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=attn_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, s, self.bridge_dim)
        delta = self.o_proj(out)
        if valid_mask is not None:
            delta = delta * valid_mask.astype(mx.bool_)[..., None].astype(delta.dtype)
        return x + delta


class TimestepConditionAdapter(nn.Module):
    """Exact MLX mirror of `comb_encoder.TimestepConditionAdapter` (v7 MOSS-DiT Innovation #4b)."""

    def __init__(self, dim: int, out_dim: int = 4096, bottleneck: int = 256, freq_dim: int = 64):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.freq_dim = freq_dim
        self.norm = HeadRMSNorm(dim)
        self.down = nn.Linear(dim, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, out_dim, bias=False)
        self.up.weight = mx.zeros((out_dim, bottleneck), dtype=mx.float32)
        self.t_fc1 = nn.Linear(freq_dim, 128, bias=True)
        self.t_fc2 = nn.Linear(128, out_dim, bias=True)
        self.t_fc2.bias = mx.full((out_dim,), 0.5493, dtype=mx.float32)

    def compute_delta(self, h: mx.array) -> mx.array:
        return self.up(_silu_like_torch(self.down(self.norm(h)))).astype(mx.float32)

    def compute_gamma(self, t_val: float | mx.array) -> mx.array:
        t_arr = mx.array([float(t_val)], dtype=mx.float32) if not isinstance(t_val, mx.array) else t_val.astype(mx.float32).reshape(-1)
        half = self.freq_dim // 2
        freq = 10000.0 ** (-mx.arange(half, dtype=mx.float32) / float(half))
        phase = t_arr[:, None] * freq[None, :]
        emb = mx.concatenate([mx.cos(phase), mx.sin(phase)], axis=-1).astype(self.t_fc1.weight.dtype)
        g = mx.tanh(self.t_fc2(_silu_like_torch(self.t_fc1(emb))).astype(mx.float32))
        return g[0] if g.shape[0] == 1 else g

    def apply_timestep(
        self, pred_base: mx.array, delta_c: mx.array, t_val: float | mx.array
    ) -> mx.array:
        g = self.compute_gamma(t_val)
        if g.ndim == 1:
            g = g[None, None, :]
        elif g.ndim == 2:
            g = g[:, None, :]
        return pred_base.astype(mx.float32) + g * delta_c.astype(mx.float32)


class LoopedBidirBlock(nn.Module):
    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = int(cfg["dim"])
        self.anchor_weight = mx.full((d,), 0.5, dtype=mx.float32)
        self.block = BidirTransformerBlock(d, int(cfg["heads"]), int(cfg["mlp_dim"]))
        self.step_gate = mx.zeros((d,), dtype=mx.float32)

    def forward_step(
        self,
        h_t: mx.array,
        h_0: mx.array,
        sin: mx.array,
        cos: mx.array,
        valid_mask: mx.array | None,
    ) -> mx.array:
        inp = h_t + self.anchor_weight.astype(h_t.dtype) * h_0
        updated = self.block(inp, sin, cos, valid_mask)
        return h_t + mx.tanh(self.step_gate.astype(mx.float32)).astype(h_t.dtype) * (updated - inp)


class NonCommutativeSlotOperatorBank(nn.Module):
    def __init__(self, dim: int, num_ops: int = 4, op_hidden: int = 512):
        super().__init__()
        self.dim = dim
        self.num_ops = num_ops
        self.op_hidden = op_hidden
        self.norm = HeadRMSNorm(dim)
        self.q_a = nn.Linear(dim, dim, bias=False)
        self.q_b = nn.Linear(dim, dim, bias=False)
        self.k_slot = nn.Linear(dim, dim, bias=False)
        self.q_a_norm = HeadRMSNorm(dim)
        self.q_b_norm = HeadRMSNorm(dim)
        self.k_norm = HeadRMSNorm(dim)
        self.w_a = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_b = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_diff = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_out = mx.zeros((num_ops, op_hidden, dim), dtype=mx.float32)
        self.router = nn.Linear(3 * dim, num_ops, bias=True)

    def __call__(self, slots: mx.array) -> tuple[mx.array, dict[str, Any]]:
        b, k, d = slots.shape
        x = self.norm(slots)
        ks = self.k_norm(self.k_slot(x))
        qa = self.q_a_norm(self.q_a(x))
        qb = self.q_b_norm(self.q_b(x))
        scale = 1.0 / math.sqrt(d)
        pa = mx.softmax(
            (qa.astype(mx.float32) @ ks.astype(mx.float32).swapaxes(1, 2)) * scale, axis=-1
        ).astype(x.dtype)
        pb = mx.softmax(
            (qb.astype(mx.float32) @ ks.astype(mx.float32).swapaxes(1, 2)) * scale, axis=-1
        ).astype(x.dtype)
        u_a = pa @ x
        u_b = pb @ x
        ha = self.w_a(u_a).reshape(b, k, self.num_ops, self.op_hidden)
        hb = self.w_b(u_b).reshape(b, k, self.num_ops, self.op_hidden)
        hd = self.w_diff(u_a - u_b).reshape(b, k, self.num_ops, self.op_hidden)
        mid = _silu_like_torch(ha) * hb + hd
        op_out = mx.einsum("bkmh,mhd->bkmd", mid.astype(mx.float32), self.w_out.astype(mx.float32)).astype(
            x.dtype
        )
        op_weights = mx.softmax(
            self.router(mx.concatenate([x, u_a, u_b], axis=-1)).astype(mx.float32), axis=-1
        )
        delta = (op_out.astype(mx.float32) * op_weights[..., None]).sum(axis=2).astype(x.dtype)
        return delta, {"op_weights": op_weights}


class CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_q = HeadRMSNorm(dim)
        self.norm_kv = HeadRMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = HeadRMSNorm(self.head_dim)
        self.k_norm = HeadRMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def __call__(
        self,
        query: mx.array,
        kv: mx.array,
        kv_mask: mx.array | None = None,
        kv_salience: mx.array | None = None,
    ) -> mx.array:
        b, nq, d = query.shape
        nkv = kv.shape[1]
        q = self.q_proj(self.norm_q(query)).reshape(b, nq, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        kv_n = self.norm_kv(kv)
        k = self.k_proj(kv_n).reshape(b, nkv, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(kv_n).reshape(b, nkv, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if kv_salience is not None:
            g = kv_salience[:, None, :, None].astype(k.dtype)
            k = k * g
            v = v * g
        attn_mask = None if kv_mask is None else kv_mask[:, None, None, :]
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=attn_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, nq, d)
        return self.o_proj(out)


class LoopedDualTrackCombBlock(nn.Module):
    """v1 Arm 3 & 4 Looped Dual-Track COMB Block."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = int(cfg["dim"])
        heads = int(cfg["heads"])
        self.slot_init = mx.zeros((1, int(cfg["num_slots"]), d), dtype=mx.float32)
        self.anchor_weight = mx.full((d,), 0.5, dtype=mx.float32)
        self.token_block = BidirTransformerBlock(d, heads, int(cfg["mlp_dim"]))
        self.token_step_gate = mx.full((d,), 0.25, dtype=mx.float32)
        self.salience_norm = HeadRMSNorm(d)
        self.salience_head = nn.Linear(d, 1, bias=True)
        self.slot_read = CrossAttention(d, heads)
        self.read_gate = mx.full((d,), 0.25, dtype=mx.float32)
        self.slot_ops = NonCommutativeSlotOperatorBank(d, int(cfg["num_ops"]), int(cfg["op_hidden"]))
        self.op_gate = mx.zeros((d,), dtype=mx.float32)
        self.slot_norm = HeadRMSNorm(d)
        self.slot_ffn = SwiGLU(d, int(cfg["slot_mlp_dim"]))
        self.token_writeback = CrossAttention(d, heads)
        self.writeback_gate = mx.zeros((d,), dtype=mx.float32)

    def initial_slots(self, batch_size: int, dtype: mx.Dtype) -> mx.array:
        return mx.broadcast_to(self.slot_init.astype(dtype), (batch_size, self.slot_init.shape[1], self.slot_init.shape[2]))

    def forward_step(
        self,
        step_idx: int,
        h_t: mx.array,
        h_0: mx.array,
        m_t: mx.array,
        sin: mx.array,
        cos: mx.array,
        valid_mask: mx.array | None,
        intervene_slots: Callable[[int, mx.array, mx.array], mx.array] | None = None,
    ) -> tuple[mx.array, mx.array, dict[str, Any]]:
        inp = h_t + self.anchor_weight.astype(h_t.dtype) * h_0
        h_upd = self.token_block(inp, sin, cos, valid_mask)
        h_mid = h_t + mx.tanh(self.token_step_gate.astype(mx.float32)).astype(h_t.dtype) * (h_upd - inp)
        gamma = mx.sigmoid(self.salience_head(self.salience_norm(h_mid)).squeeze(-1).astype(mx.float32))
        if valid_mask is not None:
            gamma = gamma * valid_mask.astype(mx.float32)
        m_read = m_t + mx.tanh(self.read_gate.astype(mx.float32)).astype(m_t.dtype) * self.slot_read(
            m_t, h_mid, kv_mask=valid_mask, kv_salience=gamma
        )
        op_delta, _ = self.slot_ops(m_read)
        m_next = m_read + mx.tanh(self.op_gate.astype(mx.float32)).astype(m_read.dtype) * op_delta
        m_next = m_next + self.slot_ffn(self.slot_norm(m_next))
        if intervene_slots is not None:
            m_next = intervene_slots(step_idx, m_next, gamma)
        wb = self.token_writeback(h_mid, m_next, kv_mask=None, kv_salience=None)
        h_next = h_mid + mx.tanh(self.writeback_gate.astype(mx.float32)).astype(h_mid.dtype) * wb
        return h_next, m_next, {}


class CompetitiveSinkSlotRead(nn.Module):
    """COMB-v2 Competitive Softmax-over-Slots Token->Slot Binding with dedicated SINK slot."""

    def __init__(self, dim: int, num_slots: int = 12):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.norm_s = HeadRMSNorm(dim)
        self.norm_t = HeadRMSNorm(dim)
        self.q_slot = nn.Linear(dim, dim, bias=False)
        self.k_tok = nn.Linear(dim, dim, bias=False)
        self.v_tok = nn.Linear(dim, dim, bias=False)
        self.o_slot = nn.Linear(dim, dim, bias=False)
        self.q_norm = HeadRMSNorm(dim)
        self.k_norm = HeadRMSNorm(dim)
        self.logit_scale = mx.array(math.log(8.0), dtype=mx.float32)

    def __call__(
        self,
        active_slots: mx.array,
        sink_slot: mx.array,
        tokens: mx.array,
        valid_mask: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        _, k, d = active_slots.shape
        s = tokens.shape[1]
        all_slots = mx.concatenate([active_slots, sink_slot], axis=1)
        q = self.q_norm(self.q_slot(self.norm_s(all_slots)))
        tn = self.norm_t(tokens)
        kt = self.k_norm(self.k_tok(tn))
        vt = self.v_tok(tn)

        scale = mx.clip(mx.exp(self.logit_scale.astype(mx.float32)), 1.0, 32.0) / math.sqrt(d)
        logits = (q.astype(mx.float32) @ kt.astype(mx.float32).swapaxes(1, 2)) * scale
        vm_f = valid_mask.astype(mx.float32)
        assign_all = mx.softmax(logits, axis=1) * vm_f[:, None, :]
        active_assign = assign_all[:, :k, :]
        sink_assign = assign_all[:, k:, :]
        sink_mass = sink_assign.sum() / mx.maximum(vm_f.sum(), 1.0)

        denom = mx.maximum(active_assign.sum(axis=-1, keepdims=True), 1e-6)
        read_weights = active_assign / denom
        slot_in = self.o_slot(read_weights.astype(vt.dtype) @ vt)

        lengths = mx.maximum(vm_f.sum(axis=1, keepdims=True), 2.0)
        pos = mx.clip(mx.arange(s, dtype=mx.float32)[None, :] / (lengths - 1.0), 0.0, 1.0) * vm_f
        centroids = (read_weights * pos[:, None, :]).sum(axis=-1)
        return slot_in, active_assign, centroids, sink_mass, sink_assign.squeeze(1)


class PositionAwareNonCommutativeSlotBank(nn.Module):
    """COMB-v2 Non-Commutative Gated-Bilinear Slot Operator Bank with relative sentence order."""

    def __init__(self, dim: int, num_ops: int = 4, op_hidden: int = 384, pos_bands: int = 16):
        super().__init__()
        self.dim = dim
        self.num_ops = num_ops
        self.op_hidden = op_hidden
        self.pos_bands = pos_bands
        self.pos_freq = mx.array(
            np.exp(np.linspace(0.0, math.log(16.0), pos_bands, dtype=np.float32)) * math.pi,
            dtype=mx.float32,
        )
        self.pos_proj = nn.Linear(2 * pos_bands, dim, bias=False)
        self.norm = HeadRMSNorm(dim)
        self.q_a = nn.Linear(dim, dim, bias=False)
        self.q_b = nn.Linear(dim, dim, bias=False)
        self.k_slot = nn.Linear(dim, dim, bias=False)
        self.q_a_norm = HeadRMSNorm(dim)
        self.q_b_norm = HeadRMSNorm(dim)
        self.k_norm = HeadRMSNorm(dim)

        # List matches PyTorch nn.Sequential state_dict keys: order_bias_a.{0,2}.{weight,bias}
        self.order_bias_a = [nn.Linear(3, 16, bias=True), nn.SiLU(), nn.Linear(16, 1, bias=True)]
        self.order_bias_b = [nn.Linear(3, 16, bias=True), nn.SiLU(), nn.Linear(16, 1, bias=True)]

        self.w_a = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_b = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_diff = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_out = mx.zeros((num_ops, op_hidden, dim), dtype=mx.float32)
        self.router = nn.Linear(3 * dim, num_ops, bias=True)

    @staticmethod
    def _run_order_mlp(layers: list[nn.Module], feat: mx.array) -> mx.array:
        return layers[2](_silu_like_torch(layers[0](feat)))

    def __call__(self, slots: mx.array, centroids: mx.array) -> tuple[mx.array, dict[str, Any]]:
        b, k, d = slots.shape
        phase = centroids.astype(mx.float32)[..., None] * self.pos_freq[None, None, :]
        p_emb = self.pos_proj(mx.concatenate([mx.sin(phase), mx.cos(phase)], axis=-1).astype(slots.dtype))
        x = self.norm(slots) + p_emb

        ks = self.k_norm(self.k_slot(x))
        qa = self.q_a_norm(self.q_a(x))
        qb = self.q_b_norm(self.q_b(x))

        c_f = centroids.astype(mx.float32)
        dp = c_f[:, :, None] - c_f[:, None, :]
        ord_feat = mx.stack([dp, mx.abs(dp), mx.tanh(4.0 * dp)], axis=-1).astype(slots.dtype)
        ba = self._run_order_mlp(self.order_bias_a, ord_feat).squeeze(-1).astype(mx.float32)
        bb = self._run_order_mlp(self.order_bias_b, ord_feat).squeeze(-1).astype(mx.float32)

        scale = 1.0 / math.sqrt(d)
        pa = mx.softmax(
            (qa.astype(mx.float32) @ ks.astype(mx.float32).swapaxes(1, 2)) * scale + ba, axis=-1
        ).astype(x.dtype)
        pb = mx.softmax(
            (qb.astype(mx.float32) @ ks.astype(mx.float32).swapaxes(1, 2)) * scale + bb, axis=-1
        ).astype(x.dtype)
        u_a = pa @ x
        u_b = pb @ x

        ha = self.w_a(u_a).reshape(b, k, self.num_ops, self.op_hidden)
        hb = self.w_b(u_b).reshape(b, k, self.num_ops, self.op_hidden)
        hd = self.w_diff(u_a - u_b).reshape(b, k, self.num_ops, self.op_hidden)
        mid = _silu_like_torch(ha) * hb + hd
        op_out = mx.einsum("bkmh,mhd->bkmd", mid.astype(mx.float32), self.w_out.astype(mx.float32)).astype(
            x.dtype
        )

        op_weights = mx.softmax(
            self.router(mx.concatenate([x, u_a, u_b], axis=-1)).astype(mx.float32), axis=-1
        )
        delta = (op_out.astype(mx.float32) * op_weights[..., None]).sum(axis=2).astype(x.dtype)
        return delta, {"op_weights": op_weights}


class OwnershipGuidedWriteBack(nn.Module):
    """COMB-v2 Ownership-Guided Active-Slot -> Token Cross-Attention."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_q = HeadRMSNorm(dim)
        self.norm_kv = HeadRMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = HeadRMSNorm(self.head_dim)
        self.k_norm = HeadRMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ownership_scale = mx.array(0.5, dtype=mx.float32)

    def __call__(
        self,
        tokens: mx.array,
        slots: mx.array,
        active_assign: mx.array,
        role_ids: mx.array,
    ) -> mx.array:
        b, s, d = tokens.shape
        k = slots.shape[1]
        q = self.q_norm(
            self.q_proj(self.norm_q(tokens)).reshape(b, s, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        )
        sn = self.norm_kv(slots)
        ks = self.k_norm(
            self.k_proj(sn).reshape(b, k, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        )
        vs = self.v_proj(sn).reshape(b, k, self.heads, self.head_dim).transpose(0, 2, 1, 3)

        is_body = (role_ids == 0).astype(mx.float32)[:, :, None]
        own_log = mx.log(mx.maximum(active_assign.swapaxes(1, 2).astype(mx.float32), 1e-4))
        bias = (
            mx.clip(self.ownership_scale.astype(mx.float32), -2.0, 4.0) * own_log * is_body
        )[:, None, :, :].astype(q.dtype)

        out = mx.fast.scaled_dot_product_attention(q, ks, vs, scale=self.head_dim**-0.5, mask=bias)
        out = out.transpose(0, 2, 1, 3).reshape(b, s, d)
        return self.o_proj(out)


class StateContractionGate(nn.Module):
    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.norm = HeadRMSNorm(2 * dim)
        self.fc1 = nn.Linear(2 * dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def __call__(self, h: mx.array, delta: mx.array) -> mx.array:
        z = self.norm(mx.concatenate([h, delta], axis=-1))
        return mx.sigmoid(self.fc2(_silu_like_torch(self.fc1(z))).astype(mx.float32)).astype(h.dtype)


class LoopedCombV2Block(nn.Module):
    """COMB-v2: Local-Token x Global Position-Aware Competitive Sink-Slot Looped Block."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = int(cfg["dim"])
        heads = int(cfg["heads"])
        conv_k = int(cfg.get("conv_kernel", 5))
        self.slot_init = mx.zeros((1, int(cfg["num_slots"]), d), dtype=mx.float32)
        self.sink_init = mx.zeros((1, 1, d), dtype=mx.float32)
        self.anchor_weight = mx.full((d,), 0.4, dtype=mx.float32)

        self.local_norm1 = HeadRMSNorm(d)
        self.local_conv = nn.Conv1d(
            in_channels=d,
            out_channels=d,
            kernel_size=conv_k,
            padding=conv_k // 2,
            groups=d,
            bias=True,
        )
        self.local_norm2 = HeadRMSNorm(d)
        self.local_ffn = SwiGLU(d, int(cfg["local_mlp_dim"]))
        self.local_gate = mx.full((d,), 0.15, dtype=mx.float32)

        self.slot_read = CompetitiveSinkSlotRead(d, int(cfg["num_slots"]))
        self.read_gate = mx.full((d,), 0.25, dtype=mx.float32)

        self.slot_ops = PositionAwareNonCommutativeSlotBank(
            d, int(cfg["num_ops"]), int(cfg["op_hidden"])
        )
        self.op_gate = mx.full((d,), 0.20, dtype=mx.float32)
        self.slot_norm = HeadRMSNorm(d)
        self.slot_ffn = SwiGLU(d, int(cfg["slot_mlp_dim"]))

        self.writeback = OwnershipGuidedWriteBack(d, heads)
        self.contraction_gate = StateContractionGate(d, hidden=64)

    def initial_slots(self, batch_size: int, dtype: mx.Dtype) -> mx.array:
        return mx.broadcast_to(
            self.slot_init.astype(dtype), (batch_size, self.slot_init.shape[1], self.slot_init.shape[2])
        )

    def forward_step(
        self,
        step_idx: int,
        h_t: mx.array,
        h_0: mx.array,
        m_t: mx.array,
        valid_mask: mx.array,
        role_ids: mx.array,
        intervene_slots: Callable[[int, mx.array, mx.array], mx.array] | None = None,
        collect_diag: bool = False,
    ) -> tuple[mx.array, mx.array, dict[str, Any]]:
        x_in = h_t + self.anchor_weight.astype(h_t.dtype) * h_0
        vm = valid_mask[:, :, None].astype(x_in.dtype)
        x_c = self.local_norm1(x_in) * vm
        conv_out = self.local_conv(x_c) * vm
        ffn_out = self.local_ffn(self.local_norm2(x_in)) * vm
        h_loc = h_t + mx.tanh(self.local_gate.astype(mx.float32)).astype(h_t.dtype) * (conv_out + ffn_out)

        sink = mx.broadcast_to(self.sink_init.astype(m_t.dtype), (h_t.shape[0], 1, h_t.shape[2]))
        slot_in, active_assign, centroids, sink_mass, _sink_assign = self.slot_read(
            m_t, sink, h_loc, valid_mask
        )
        m_read = m_t + mx.tanh(self.read_gate.astype(mx.float32)).astype(m_t.dtype) * slot_in

        op_delta, _ = self.slot_ops(m_read, centroids)
        m_next = m_read + mx.tanh(self.op_gate.astype(mx.float32)).astype(m_read.dtype) * op_delta
        m_next = m_next + self.slot_ffn(self.slot_norm(m_next))

        if intervene_slots is not None:
            m_next = intervene_slots(step_idx, m_next, active_assign)

        wb_delta = self.writeback(h_loc, m_next, active_assign, role_ids)
        alpha = self.contraction_gate(h_loc, wb_delta)
        h_next = h_loc + alpha * wb_delta

        diag: dict[str, Any] = {}
        if collect_diag:
            vm_f = valid_mask.astype(mx.float32)
            denom = mx.maximum(vm_f.sum(), 1.0)
            diff_sq = mx.square(h_next.astype(mx.float32) - h_t.astype(mx.float32)).mean(axis=-1)
            base_sq = mx.maximum(mx.square(h_t.astype(mx.float32)).mean(axis=-1), 1e-6)
            rel_delta = mx.sqrt(((diff_sq / base_sq) * vm_f).sum() / denom)
            alpha_mean = (alpha.astype(mx.float32).mean(axis=-1) * vm_f).sum() / denom
            active_mass = active_assign.sum() / denom
            diag = {
                "step": step_idx + 1,
                "rel_delta": float(rel_delta.item()),
                "sink_mass": float(sink_mass.item()),
                "active_mass": float(active_mass.item()),
                "alpha_mean": float(alpha_mean.item()),
            }
        return h_next, m_next, diag


class FullAttnPyramidTap(nn.Module):
    """v3 Zero-init gated fusion of upper Full-Attention checkpoints (L11, L15, L19) + final L23."""

    def __init__(self, dim: int, num_taps: int = 4):
        super().__init__()
        self.num_taps = num_taps
        self.tap_norms = [HeadRMSNorm(dim) for _ in range(num_taps)]
        self.tap_logits = mx.zeros((num_taps,), dtype=mx.float32)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.pyramid_gate = mx.zeros((dim,), dtype=mx.float32)

    def __call__(self, taps: list[mx.array]) -> mx.array:
        if len(taps) != self.num_taps:
            raise ValueError(f"Expected {self.num_taps} pyramid taps, got {len(taps)}")
        h_last = taps[-1]
        weights = mx.softmax(self.tap_logits.astype(mx.float32), axis=0).astype(h_last.dtype)
        fused = weights[0] * self.tap_norms[0](taps[0].astype(h_last.dtype))
        for i in range(1, self.num_taps):
            fused = fused + weights[i] * self.tap_norms[i](taps[i].astype(h_last.dtype))
        return h_last + mx.tanh(self.pyramid_gate.astype(mx.float32)).astype(h_last.dtype) * self.proj(fused)


class LoopedCombV3Block(nn.Module):
    """COMB-v3: Zero-Init Local Conv(k=5) + Stabilized SINK + Role-Decoupled Ownership Write-Back."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = int(cfg["dim"])
        heads = int(cfg["heads"])
        conv_k = int(cfg.get("conv_kernel", 5))
        self.slot_init = mx.zeros((1, int(cfg["num_slots"]), d), dtype=mx.float32)
        self.sink_init = mx.zeros((1, 1, d), dtype=mx.float32)
        self.anchor_weight = mx.full((d,), 0.4, dtype=mx.float32)

        self.local_norm1 = HeadRMSNorm(d)
        self.local_conv = nn.Conv1d(
            in_channels=d,
            out_channels=d,
            kernel_size=conv_k,
            padding=conv_k // 2,
            groups=d,
            bias=True,
        )
        self.local_norm2 = HeadRMSNorm(d)
        self.local_ffn = SwiGLU(d, int(cfg["local_mlp_dim"]))
        self.local_gate = mx.zeros((d,), dtype=mx.float32)

        self.slot_read = CompetitiveSinkSlotRead(d, int(cfg["num_slots"]))
        self.read_gate = mx.full((d,), 0.25, dtype=mx.float32)

        self.slot_ops = PositionAwareNonCommutativeSlotBank(
            d, int(cfg["num_ops"]), int(cfg["op_hidden"])
        )
        self.op_gate = mx.full((d,), 0.20, dtype=mx.float32)
        self.slot_norm = HeadRMSNorm(d)
        self.slot_ffn = SwiGLU(d, int(cfg["slot_mlp_dim"]))

        self.writeback = OwnershipGuidedWriteBack(d, heads)

    def initial_slots(self, batch_size: int, dtype: mx.Dtype) -> mx.array:
        return mx.broadcast_to(
            self.slot_init.astype(dtype), (batch_size, self.slot_init.shape[1], self.slot_init.shape[2])
        )

    def forward_step(
        self,
        step_idx: int,
        h_t: mx.array,
        h_0: mx.array,
        m_t: mx.array,
        valid_mask: mx.array,
        role_ids: mx.array,
        intervene_slots: Callable[[int, mx.array, mx.array], mx.array] | None = None,
        collect_diag: bool = False,
    ) -> tuple[mx.array, mx.array, dict[str, Any]]:
        x_in = h_t + self.anchor_weight.astype(h_t.dtype) * h_0
        vm = valid_mask[:, :, None].astype(x_in.dtype)
        x_c = self.local_norm1(x_in) * vm
        conv_out = self.local_conv(x_c) * vm
        ffn_out = self.local_ffn(self.local_norm2(x_in)) * vm
        h_loc = h_t + mx.tanh(self.local_gate.astype(mx.float32)).astype(h_t.dtype) * (conv_out + ffn_out)

        sink = mx.broadcast_to(self.sink_init.astype(m_t.dtype), (h_t.shape[0], 1, h_t.shape[2]))
        slot_in, active_assign, centroids, sink_mass, sink_assign = self.slot_read(
            m_t, sink, h_loc, valid_mask
        )
        m_read = m_t + mx.tanh(self.read_gate.astype(mx.float32)).astype(m_t.dtype) * slot_in

        op_delta, _ = self.slot_ops(m_read, centroids)
        m_next = m_read + mx.tanh(self.op_gate.astype(mx.float32)).astype(m_read.dtype) * op_delta
        m_next = m_next + self.slot_ffn(self.slot_norm(m_next))

        if intervene_slots is not None:
            m_next = intervene_slots(step_idx, m_next, active_assign)

        wb_delta = self.writeback(h_loc, m_next, active_assign, role_ids)
        is_body = ((role_ids == 0) & valid_mask)[..., None].astype(h_loc.dtype)
        is_suffix = ((role_ids >= 4) & valid_mask)[..., None].astype(h_loc.dtype)
        active_tok_mass = mx.clip(1.0 - sink_assign, 0.0, 1.0)[..., None].astype(h_loc.dtype)
        wb_scale = is_body * active_tok_mass + is_suffix
        eff_wb = wb_scale * wb_delta
        h_next = h_loc + eff_wb

        diag: dict[str, Any] = {}
        if collect_diag:
            vm_f = valid_mask.astype(mx.float32)
            denom = mx.maximum(vm_f.sum(), 1.0)
            diff_sq = mx.square(h_next.astype(mx.float32) - h_t.astype(mx.float32)).mean(axis=-1)
            base_sq = mx.maximum(mx.square(h_t.astype(mx.float32)).mean(axis=-1), 1e-6)
            rel_delta = mx.sqrt(((diff_sq / base_sq) * vm_f).sum() / denom)
            rel_wb = mx.linalg.norm(eff_wb.astype(mx.float32), axis=-1) / (
                mx.linalg.norm(h_loc.astype(mx.float32), axis=-1) + 1e-6
            )
            body_m = ((role_ids == 0) & valid_mask).astype(mx.float32)
            suf_m = ((role_ids >= 4) & valid_mask).astype(mx.float32)
            alpha_body_mean = (rel_wb * body_m).sum() / mx.maximum(body_m.sum(), 1.0)
            alpha_suf_mean = (rel_wb * suf_m).sum() / mx.maximum(suf_m.sum(), 1.0)
            alpha_mean = (rel_wb * vm_f).sum() / denom
            active_mass = active_assign.sum() / denom
            diag = {
                "step": step_idx + 1,
                "rel_delta": float(rel_delta.item()),
                "sink_mass": float(sink_mass.item()),
                "active_mass": float(active_mass.item()),
                "alpha_mean": float(alpha_mean.item()),
                "alpha_body": float(alpha_body_mean.item()),
                "alpha_suffix": float(alpha_suf_mean.item()),
            }
        return h_next, m_next, diag


class ProjectionReadout(nn.Module):
    """Role-conditioned RMSNorm + SwiGLU projection from dim (1024/2048) -> 4096."""

    def __init__(self, dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.role_mean = mx.zeros((11, out_dim), dtype=mx.float32)
        self.role_scale = mx.ones((11, 1), dtype=mx.float32)
        self.role_emb = nn.Embedding(11, dim)
        self.norm = HeadRMSNorm(dim)
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.out = nn.Linear(hidden, out_dim, bias=True)

    def __call__(self, h: mx.array, role_ids: mx.array) -> mx.array:
        x = self.norm(h + self.role_emb(role_ids).astype(h.dtype))
        g, u = mx.split(self.gate_up(x), 2, axis=-1)
        pred = self.out(_silu_like_torch(g) * u).astype(mx.float32)
        return self.role_mean[role_ids].astype(mx.float32) + pred * self.role_scale[role_ids].astype(
            mx.float32
        )


# ---------------------------------------------------------------------------
# Unified MLX Model & High-Level Runtime Wrapper
# ---------------------------------------------------------------------------


class SeftCombMLXModel(nn.Module):
    """Full Qwen3.5 (0.8B / 2B) Text Backbone + Selected SEFT-COMB Head in MLX."""

    def __init__(self, text_config: dict[str, Any], encoder_cfg: dict[str, Any]):
        super().__init__()
        self.text_config = dict(text_config)
        self.encoder_cfg = dict(encoder_cfg)
        arm = self.encoder_cfg["arm"]
        if arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm: {arm}")
        self.arm = arm
        self.dim = int(self.encoder_cfg["dim"])
        self.heads = int(self.encoder_cfg["heads"])
        self.default_loops = int(self.encoder_cfg.get("default_loops", 4))

        self.backbone = Qwen3_5ReferenceBackbone(self.text_config)

        # Resolve upper Full-Attention pyramid tap indices for v3/v4/v6/v7 arms
        n_layers = len(self.backbone.layers)
        if arm in (
            "v3_pyramid_bidir2",
            "v3_pyramid_comb",
            "v4_pyramid_bidir4",
            "v6_interleaved_bidir4",
            "v7_moss_dit_bidir4",
        ):
            default_taps = (3, 7, 11, 15, 19) if arm == "v7_moss_dit_bidir4" else (11, 15, 19)
            raw_taps = tuple(int(i) for i in self.encoder_cfg.get("pyramid_taps", default_taps))
            valid_taps = tuple(i for i in raw_taps if 0 <= i < n_layers - 1)
            if not valid_taps and n_layers >= 2:
                valid_taps = (0,)
            self.pyramid_tap_indices = valid_taps
            self.pyramid_tap: FullAttnPyramidTap | None = FullAttnPyramidTap(
                self.dim, num_taps=len(valid_taps) + 1
            )
        else:
            self.pyramid_tap_indices = ()
            self.pyramid_tap = None

        # v6/v7 Innovation 1: Interleaved Anti-Causal Bridges
        if arm in ("v6_interleaved_bidir4", "v7_moss_dit_bidir4"):
            raw_br = tuple(int(i) for i in self.encoder_cfg.get("interleaved_layers", (3, 7, 11, 15, 19)))
            valid_br = tuple(i for i in raw_br if 0 <= i < n_layers - 1)
            if not valid_br and n_layers >= 2:
                valid_br = (0,)
            bdim = int(self.encoder_cfg.get("interleaved_bridge_dim", 0))
            self.interleaved_layer_indices = valid_br
            self.interleaved_bridges: dict[str, ZeroInitAntiCausalBridge] | None = {
                f"l{idx}": ZeroInitAntiCausalBridge(self.dim, self.heads, bdim)
                for idx in valid_br
            }
        else:
            self.interleaved_layer_indices = ()
            self.interleaved_bridges = None

        if arm in ("arm0_full24", "v2_keep24_base"):
            self.head_blocks = None
        elif arm == "arm1_bidir4":
            self.head_blocks = [
                BidirTransformerBlock(self.dim, self.heads, int(self.encoder_cfg["mlp_dim"]))
                for _ in range(int(self.encoder_cfg.get("bidir_depth", 4)))
            ]
        elif arm in (
            "v2_keep24_bidir2",
            "v3_pyramid_bidir2",
            "v4_pyramid_bidir4",
            "v6_interleaved_bidir4",
            "v7_moss_dit_bidir4",
        ):
            default_depth = (
                4 if arm in ("v4_pyramid_bidir4", "v6_interleaved_bidir4", "v7_moss_dit_bidir4") else 2
            )
            self.head_blocks = [
                ZeroInitResidualBidirBlock(self.dim, self.heads, int(self.encoder_cfg["mlp_dim"]))
                for _ in range(int(self.encoder_cfg.get("bidir_depth", default_depth)))
            ]
        elif arm == "arm2_loop_bidir":
            self.head_blocks = LoopedBidirBlock(self.encoder_cfg)
        elif arm in ("arm3_loop_comb", "arm4_loop_comb_seft"):
            self.head_blocks = LoopedDualTrackCombBlock(self.encoder_cfg)
        elif arm == "v2_keep24_comb_v2":
            self.head_blocks = LoopedCombV2Block(self.encoder_cfg)
        elif arm == "v3_pyramid_comb":
            self.head_blocks = LoopedCombV3Block(self.encoder_cfg)
        else:
            raise ValueError(arm)

        # v7 MOSS-DiT Innovation #2: Pre-suffix spatial-plan registers (RoPE Δ=8..7+R)
        n_plan = int(self.encoder_cfg.get("num_plan_tokens", 4 if arm == "v7_moss_dit_bidir4" else 0))
        if n_plan > 0:
            self.plan_tokens: mx.array | None = mx.zeros((n_plan, self.dim), dtype=mx.float32)
            self.plan_role_emb: mx.array | None = mx.zeros((n_plan, self.dim), dtype=mx.float32)
        else:
            self.plan_tokens = None
            self.plan_role_emb = None

        out_dim = int(self.encoder_cfg.get("out_dim", 4096))
        self.readout = ProjectionReadout(
            self.dim,
            int(self.encoder_cfg["readout_hidden"]),
            out_dim,
        )

        # v7 MOSS-DiT Innovation #4b: TimestepConditionAdapter
        use_ta = bool(self.encoder_cfg.get("use_time_adapter", arm == "v7_moss_dit_bidir4"))
        self.time_adapter: TimestepConditionAdapter | None = (
            TimestepConditionAdapter(self.dim, out_dim) if use_ta else None
        )

    @property
    def is_looped(self) -> bool:
        return self.arm in (
            "arm2_loop_bidir",
            "arm3_loop_comb",
            "arm4_loop_comb_seft",
            "v2_keep24_comb_v2",
            "v3_pyramid_comb",
        )

    @staticmethod
    def _splice_pre_suffix(
        h: mx.array,
        valid: mx.array,
        role_ids: mx.array,
        insert_tokens: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, list[int]]:
        """Insert `[B, R, D]` right before each row's 7 chat suffix tokens (exact MOSS RoPE Δ=8..7+R)."""
        b, s, d = h.shape
        r = insert_tokens.shape[1]
        lens = [int(valid[i].astype(mx.int32).sum().item()) for i in range(b)]
        s_new = s + r
        h_rows: list[mx.array] = []
        v_np = np.zeros((b, s_new), dtype=np.bool_)
        r_np = np.zeros((b, s_new), dtype=np.int32)
        roles_host = np.array(role_ids, copy=False)
        ins = insert_tokens.astype(h.dtype)
        for i, n in enumerate(lens):
            pre_len = max(n - 7, 0)
            suf_len = n - pre_len
            parts: list[mx.array] = []
            if pre_len > 0:
                parts.append(h[i, :pre_len])
                r_np[i, :pre_len] = roles_host[i, :pre_len]
            parts.append(ins[i])
            if suf_len > 0:
                parts.append(h[i, pre_len:n])
                r_np[i, pre_len + r : n + r] = roles_host[i, pre_len:n]
            pad_len = s_new - (n + r)
            if pad_len > 0:
                parts.append(mx.zeros((pad_len, d), dtype=h.dtype))
            h_rows.append(mx.concatenate(parts, axis=0))
            v_np[i, : n + r] = True
        return mx.stack(h_rows, axis=0), mx.array(v_np), mx.array(r_np, dtype=mx.int32), lens

    @staticmethod
    def _unsplice_pre_suffix(
        h_ext: mx.array, orig_lens: list[int], r: int, orig_s: int
    ) -> mx.array:
        _b, _, d = h_ext.shape
        rows: list[mx.array] = []
        for i, n in enumerate(orig_lens):
            pre_len = max(n - 7, 0)
            suf_len = n - pre_len
            parts: list[mx.array] = []
            if pre_len > 0:
                parts.append(h_ext[i, :pre_len])
            if suf_len > 0:
                parts.append(h_ext[i, pre_len + r : n + r])
            pad_len = orig_s - n
            if pad_len > 0:
                parts.append(mx.zeros((pad_len, d), dtype=h_ext.dtype))
            rows.append(mx.concatenate(parts, axis=0))
        return mx.stack(rows, axis=0)

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array,
        role_ids: mx.array,
        *,
        num_loops: int | None = None,
        intervene_slots: Callable[[int, mx.array, mx.array], mx.array] | None = None,
        collect_diag: bool = False,
        emit_plan_tokens: bool = False,
        concept_mid: mx.array | None = None,
        concept_out: mx.array | None = None,
        concept_tokens: mx.array | None = None,
        timestep: float | None = None,
        output_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, list[dict[str, Any]]]:
        valid = attention_mask.astype(mx.bool_)
        all_valid = bool(mx.all(valid).item())
        valid_opt = None if all_valid else valid

        if self.pyramid_tap is not None:
            h_last, captured = self.backbone(
                input_ids,
                attention_mask=None if all_valid else valid,
                tap_indices=self.pyramid_tap_indices,
                interleaved_bridges=self.interleaved_bridges,
            )
            h_0 = self.pyramid_tap([*captured, h_last])
        else:
            h_0 = self.backbone(
                input_ids,
                attention_mask=None if all_valid else valid,
                interleaved_bridges=self.interleaved_bridges,
            )

        if concept_mid is not None:
            cm = concept_mid.astype(h_0.dtype)
            if cm.ndim == 1:
                cm = cm[None, None, :]
            elif cm.ndim == 2:
                cm = cm[None, :, :]
            if cm.shape[-1] != h_0.shape[-1] or cm.shape[1] not in (1, h_0.shape[1]):
                raise ValueError(
                    f"concept_mid shape {tuple(concept_mid.shape)} incompatible with hidden {tuple(h_0.shape)}"
                )
            h_0 = h_0 + cm

        b, s, _ = h_0.shape
        head_dim = self.dim // self.heads
        out_valid = valid
        out_roles = role_ids
        diagnostics: list[dict[str, Any]] = []

        if self.arm in ("arm0_full24", "v2_keep24_base"):
            h = h_0
        elif self.arm in (
            "arm1_bidir4",
            "v2_keep24_bidir2",
            "v3_pyramid_bidir2",
            "v4_pyramid_bidir4",
            "v6_interleaved_bidir4",
            "v7_moss_dit_bidir4",
        ):
            if self.plan_tokens is not None:
                r_plan = self.plan_tokens.shape[0]
                p_exp = mx.broadcast_to(self.plan_tokens[None, :, :], (b, r_plan, self.dim))
                h, v_ext, r_ext, orig_lens = self._splice_pre_suffix(h_0, valid, role_ids, p_exp)
                v_ext_opt = None if bool(mx.all(v_ext).item()) else v_ext
                sin, cos = compute_1d_rope(h.shape[1], head_dim)
                for blk in self.head_blocks:
                    h = blk(h, sin, cos, v_ext_opt)
                if emit_plan_tokens:
                    if self.plan_role_emb is not None:
                        pre_rows: list[mx.array] = []
                        p_role = self.plan_role_emb.astype(h.dtype)
                        s_ext = h.shape[1]
                        for i, n in enumerate(orig_lens):
                            pre_len = max(n - 7, 0)
                            parts: list[mx.array] = []
                            if pre_len > 0:
                                parts.append(h[i, :pre_len])
                            parts.append(h[i, pre_len : pre_len + r_plan] + p_role)
                            if pre_len + r_plan < s_ext:
                                parts.append(h[i, pre_len + r_plan :])
                            pre_rows.append(mx.concatenate(parts, axis=0))
                        h = mx.stack(pre_rows, axis=0)
                    out_valid = v_ext
                    out_roles = r_ext
                else:
                    h = self._unsplice_pre_suffix(h, orig_lens, r_plan, s)
                    out_valid = valid
                    out_roles = role_ids
            else:
                sin, cos = compute_1d_rope(s, head_dim)
                h = h_0
                for blk in self.head_blocks:
                    h = blk(h, sin, cos, valid_opt)
        elif self.arm == "arm2_loop_bidir":
            sin, cos = compute_1d_rope(s, head_dim)
            t_steps = num_loops if num_loops is not None else self.default_loops
            h = h_0
            for _ in range(t_steps):
                h = self.head_blocks.forward_step(h, h_0, sin, cos, valid_opt)
        elif self.arm in ("v2_keep24_comb_v2", "v3_pyramid_comb"):
            t_steps = num_loops if num_loops is not None else self.default_loops
            h = h_0
            slots = self.head_blocks.initial_slots(b, h.dtype)
            for step_idx in range(t_steps):
                h, slots, diag = self.head_blocks.forward_step(
                    step_idx,
                    h,
                    h_0,
                    slots,
                    valid,
                    role_ids,
                    intervene_slots=intervene_slots,
                    collect_diag=collect_diag,
                )
                if collect_diag:
                    diagnostics.append(diag)
        else:
            sin, cos = compute_1d_rope(s, head_dim)
            t_steps = num_loops if num_loops is not None else self.default_loops
            h = h_0
            slots = self.head_blocks.initial_slots(b, h.dtype)
            for step_idx in range(t_steps):
                h, slots, diag = self.head_blocks.forward_step(
                    step_idx,
                    h,
                    h_0,
                    slots,
                    sin,
                    cos,
                    valid_opt,
                    intervene_slots=intervene_slots,
                )
                if collect_diag:
                    diagnostics.append(diag)

        pred = self.readout(h, out_roles)
        if concept_out is not None:
            co = concept_out.astype(mx.float32)
            if co.ndim == 1:
                co = co[None, None, :]
            elif co.ndim == 2:
                co = co[None, :, :]
            if co.shape[-1] != pred.shape[-1] or co.shape[1] not in (1, pred.shape[1]):
                raise ValueError(
                    f"concept_out shape {tuple(concept_out.shape)} incompatible with readout {tuple(pred.shape)}"
                )
            pred = pred + co
        if self.time_adapter is not None and timestep is not None:
            delta_c = self.time_adapter.compute_delta(h)
            pred = self.time_adapter.apply_timestep(pred, delta_c, timestep)
        if concept_tokens is not None:
            ct = concept_tokens.astype(pred.dtype)
            if ct.ndim == 2:
                ct = ct[None, :, :]
            if ct.shape[0] == 1 and pred.shape[0] > 1:
                ct = mx.broadcast_to(ct, (pred.shape[0], ct.shape[1], ct.shape[2]))
            pred, out_valid, _, _ = self._splice_pre_suffix(pred, out_valid, out_roles, ct)
        if output_dtype != mx.float32:
            pred = pred.astype(output_dtype)
        return pred, diagnostics


@dataclass
class BundleMetadata:
    manifest: dict[str, Any]
    bundle_dir: Path

    @property
    def arm(self) -> str:
        return self.manifest["encoder"]["arm"]

    @property
    def quant_method(self) -> str:
        return self.manifest.get("quantization", {}).get("method", "none")


class SeftCombMLXEncoder:
    """High-level local Apple Silicon encoder loaded from an exported MLX bundle directory."""

    def __init__(self, bundle_dir: str | Path, *, verify_sha: bool = True):
        self.root = Path(bundle_dir).expanduser().resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {self.root}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.meta = BundleMetadata(self.manifest, self.root)

        if verify_sha and "files" in self.manifest:
            for fname, expected in self.manifest["files"].items():
                fpath = self.root / fname
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing bundle asset: {fpath}")
                actual = sha256_file(fpath)
                if actual != expected:
                    raise ValueError(f"SHA-256 mismatch on {fname}: {actual} != {expected}")

        self.tokenizer: Tokenizer | None = None
        tok_path = self.root / "tokenizer.json"
        if tok_path.is_file():
            self.tokenizer = Tokenizer.from_file(str(tok_path))

        self.model = SeftCombMLXModel(self.manifest["text_config"], self.manifest["encoder"])
        cpu_emb = self.manifest.get("cpu_embed")
        if isinstance(cpu_emb, dict) and cpu_emb.get("file"):
            emb_path = self.root / str(cpu_emb["file"])
            if not emb_path.is_file():
                raise FileNotFoundError(f"Missing CPU embedding table: {emb_path}")
            self.model.backbone.embed_tokens = RamWordTable(
                emb_path,
                bits=int(cpu_emb.get("bits", 8)),
                group_size=int(cpu_emb.get("group_size", 64)),
                embed_dtype=mx.bfloat16,
            )
        qcfg = self.manifest.get("quantization") or {}
        if qcfg.get("method", "none") != "none":
            apply_quantized_modules(
                self.model,
                qcfg["quantized_modules"],
                group_size=int(qcfg.get("group_size", 64)),
                bits=int(qcfg.get("bits", 4)),
                mode=str(qcfg.get("mode", "affine")),
                embed_dtype=mx.bfloat16,
                module_bits=qcfg.get("module_bits") or None,
                hadamard_modules=qcfg.get("hadamard_modules") or None,
                hadamard_block=int(qcfg.get("hadamard_block", 0)),
                hadamard_seed=int(qcfg.get("hadamard_seed", 202606)),
            )

        weights = mx.load(str(self.root / "model.safetensors"))
        self.model.load_weights(list(weights.items()), strict=True)
        self.model.eval()
        mx.eval(self.model.parameters())
        canon_doc = self.manifest.get("canon_distill") or {}
        self.default_emit_plan: bool = bool(
            canon_doc.get("emit_plan_tokens", False) and self.model.plan_tokens is not None
        )
        self.default_use_time_adapter: bool = bool(
            canon_doc.get("use_time_adapter", False) and self.model.time_adapter is not None
        )

        self.empty_negative: mx.array | None = None
        empty_path = self.root / "empty_negative.safetensors"
        if empty_path.is_file():
            empty_sd = mx.load(str(empty_path))
            key = "text" if "text" in empty_sd else ("negative" if "negative" in empty_sd else next(iter(empty_sd)))
            self.empty_negative = empty_sd[key].astype(mx.bfloat16)
            if self.empty_negative.ndim != 2 or self.empty_negative.shape[1] != 4096:
                raise ValueError(f"Invalid empty_negative shape: {self.empty_negative.shape}")
            mx.eval(self.empty_negative)

    def tokenize(self, prompt: str, max_tokens: int = MAX_TOKENS) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("Bundle has no tokenizer.json; call encode_ids() directly or copy tokenizer.json")
        formatted = moss_format_prompt(prompt)
        ids = list(self.tokenizer.encode(formatted, add_special_tokens=False).ids)
        if len(ids) > max_tokens:
            raise ValueError(f"Prompt exceeds MOSS token limit ({len(ids)} > {max_tokens})")
        if len(ids) < 10:
            raise ValueError(f"Formatted prompt has < 10 tokens ({len(ids)})")
        return ids

    def encode_ids(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
        role_ids: mx.array | None = None,
        *,
        num_loops: int | None = None,
        intervene_slots: Callable[[int, mx.array, mx.array], mx.array] | None = None,
        collect_diag: bool = False,
        output_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, list[dict[str, Any]]]:
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
        b, s = input_ids.shape
        if attention_mask is None:
            attention_mask = mx.ones((b, s), dtype=mx.bool_)
        if role_ids is None:
            lens = [int(attention_mask[i].astype(mx.int32).sum().item()) for i in range(b)]
            role_ids = mx.array(build_role_ids_np(lens, s), dtype=mx.int32)
        pred, diag = self.model(
            input_ids,
            attention_mask,
            role_ids,
            num_loops=num_loops,
            intervene_slots=intervene_slots,
            collect_diag=collect_diag,
            output_dtype=output_dtype,
        )
        mx.eval(pred)
        return pred, diag

    def encode(
        self,
        prompt: str,
        *,
        num_loops: int | None = None,
        use_cached_empty: bool = True,
        collect_diag: bool = False,
        emit_plan_tokens: bool | None = None,
        concept_tokens: mx.array | None = None,
        cartridges: list[Any] | None = None,
        timestep: float | None = None,
    ) -> mx.array | tuple[mx.array, list[dict[str, Any]]]:
        has_active_cart = any(
            (not isinstance(item, dict)) or item.get("enabled", True) for item in (cartridges or [])
        )
        if (
            not prompt.strip()
            and use_cached_empty
            and self.empty_negative is not None
            and not collect_diag
            and concept_tokens is None
            and not has_active_cart
        ):
            return self.empty_negative[None, :, :]
        ids = self.tokenize(prompt)
        out_dim = int(self.manifest["encoder"].get("out_dim", 4096))
        concept_mid, concept_out, cart_tokens = _combine_cartridges_mlx(
            cartridges,
            seq_len=len(ids),
            expected_mid_dim=self.model.dim,
            expected_out_dim=out_dim,
        )
        eff_ct = concept_tokens
        if cart_tokens is not None:
            if eff_ct is not None:
                base_ct = eff_ct[None, :, :] if eff_ct.ndim == 2 else eff_ct
                eff_ct = mx.concatenate([base_ct.astype(mx.float32), cart_tokens.astype(mx.float32)], axis=1)
            else:
                eff_ct = cart_tokens
        if eff_ct is not None and len(ids) + int(eff_ct.shape[1 if eff_ct.ndim == 3 else 0]) > MAX_TOKENS:
            raise ValueError(f"Prompt ({len(ids)}) + concept_tokens exceeds MAX_TOKENS={MAX_TOKENS}")

        x = mx.array(ids, dtype=mx.int32)[None, :]
        mask = mx.ones((1, len(ids)), dtype=mx.bool_)
        roles = mx.array(build_role_ids_np([len(ids)], len(ids)), dtype=mx.int32)
        eff_emit = self.default_emit_plan if emit_plan_tokens is None else emit_plan_tokens
        pred, diag = self.model(
            x,
            mask,
            roles,
            num_loops=num_loops,
            collect_diag=collect_diag,
            emit_plan_tokens=eff_emit,
            concept_mid=concept_mid,
            concept_out=concept_out,
            concept_tokens=eff_ct,
            timestep=timestep,
            output_dtype=mx.bfloat16,
        )
        mx.eval(pred)
        if not bool(mx.isfinite(pred).all().item()):
            raise RuntimeError("Non-finite values detected in encoder output")
        if collect_diag:
            return pred, diag
        return pred

    def encode_pair(
        self,
        prompt: str,
        negative_prompt: str = "",
        *,
        num_loops: int | None = None,
        cartridges: list[Any] | None = None,
    ) -> tuple[mx.array, mx.array]:
        pos = self.encode(prompt, num_loops=num_loops, use_cached_empty=False, cartridges=cartridges)
        neg = self.encode(negative_prompt, num_loops=num_loops, use_cached_empty=True, cartridges=cartridges)
        mx.eval(pos, neg)
        return pos, neg
