"""SEFT 17-18 Intervention-Aware Per-Group INT4 Quantization & MLX Packing.

Exact pure-NumPy + MLX implementation of `tools/seft_comb/quantize_seft.py`:
  - Symmetric signed INT4 `q in [-7, 7]` with per-group FP16 scale `s`,
    `deq = q * s`, `group_size = 64`.
  - Lossless packing into MLX native affine 4-bit format (`bits=4, mode="affine"`):
        u = q + 8  in {1, ..., 15}  (packed 8 nibbles per uint32, little-endian)
        scales = s  (fp16)
        biases = -8 * s  (fp16 — exact, power-of-two exponent shift!)
    so `u * scales + biases == (q + 8) * s - 8 * s == q * s` identically!
  - Preserves activation dtype (`bfloat16` or `float32`) across `SEFTQuantizedLinear`
    while keeping full FP16 scale mantissa precision (10 bits vs BF16's 7 bits).
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def quantize_tensor_int4_rtn_np(
    weight: np.ndarray,
    group_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric signed INT4 [-7, 7] per-group RTN quantization (exact mirror of quantize_seft.py)."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        raise ValueError(
            f"INT4 group quantization requires 2D weight with cols % {group_size} == 0, got {w.shape}"
        )
    rows, cols = w.shape
    ng = cols // group_size
    wg = w.reshape(rows, ng, group_size)
    peak = np.abs(wg).max(axis=-1, keepdims=True)
    scale_fp16 = np.maximum(peak / 7.0, 1e-7).astype(np.float16)
    scale_f32 = scale_fp16.astype(np.float32)
    # Match PyTorch .round() (round half to even = np.rint)
    q = np.clip(np.rint(wg / scale_f32), -7, 7).astype(np.int8)
    deq = (q.astype(np.float32) * scale_f32).reshape(rows, cols)
    return q.reshape(rows, cols), scale_fp16.squeeze(-1), deq


def quantize_tensor_int4_seft_np(
    weight: np.ndarray,
    sensitivity: np.ndarray,
    group_size: int = 64,
    *,
    alpha_grid: tuple[float, ...] = (0.92, 0.96, 1.00),
    coord_rounds: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SEFT 17-18 Intervention-Aware INT4 Quantization (exact mirror of quantize_seft.py).

    Minimizes sensitivity-weighted squared weight error sum_i S_i * (W_i - q_i * s)^2
    per group via clipping grid search + coordinate-descent scale refinement.
    """
    w = np.asarray(weight, dtype=np.float32)
    # Sanitize FP16-saved sensitivity files where extreme Fisher outliers overflowed to +inf (> 65504)
    s = np.clip(
        np.nan_to_num(np.asarray(sensitivity, dtype=np.float32), nan=1.0, posinf=65504.0, neginf=1e-12),
        1e-12,
        1e6,
    )
    if w.shape != s.shape:
        raise ValueError(f"Weight shape {w.shape} != sensitivity shape {s.shape}")
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        raise ValueError(
            f"SEFT INT4 requires 2D weight with cols % {group_size} == 0, got {w.shape}"
        )

    rows, cols = w.shape
    ng = cols // group_size
    wg = w.reshape(rows, ng, group_size)
    sg = s.reshape(rows, ng, group_size)

    peak = np.abs(wg).max(axis=-1, keepdims=True)
    best_err = np.full((rows, ng), np.inf, dtype=np.float32)
    best_scale = np.maximum(peak / 7.0, 1e-7).astype(np.float16)
    best_q = np.zeros_like(wg, dtype=np.int8)

    for alpha in alpha_grid:
        sc = np.maximum((peak * np.float32(alpha)) / 7.0, 1e-7).astype(np.float16)
        sc_f = sc.astype(np.float32)
        q = np.clip(np.rint(wg / sc_f), -7, 7).astype(np.int8)
        err = np.sum(sg * np.square(wg - q.astype(np.float32) * sc_f), axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_scale = np.where(better[..., None], sc, best_scale)
        best_q = np.where(better[..., None], q, best_q)

    for _ in range(coord_rounds):
        qf = best_q.astype(np.float32)
        num = np.sum(sg * wg * qf, axis=-1, keepdims=True)
        den = np.maximum(np.sum(sg * np.square(qf), axis=-1, keepdims=True), 1e-12)
        cand_sc = np.maximum(np.abs(num / den), 1e-7).astype(np.float16)
        cand_sc_f = cand_sc.astype(np.float32)
        cand_q = np.clip(np.rint(wg / cand_sc_f), -7, 7).astype(np.int8)
        cand_err = np.sum(sg * np.square(wg - cand_q.astype(np.float32) * cand_sc_f), axis=-1)
        better = cand_err < best_err
        best_err = np.where(better, cand_err, best_err)
        best_scale = np.where(better[..., None], cand_sc, best_scale)
        best_q = np.where(better[..., None], cand_q, best_q)

    deq = (best_q.astype(np.float32) * best_scale.astype(np.float32)).reshape(rows, cols)
    return best_q.reshape(rows, cols), best_scale.squeeze(-1), deq


def pack_seft_int4_to_mlx(
    q_int8: np.ndarray,
    scales_fp16: np.ndarray,
    *,
    scale_dtype: mx.Dtype = mx.float16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pack signed INT4 `q in [-7, 7]` + per-group scales into MLX affine 4-bit tensors.

    u = q + 8 in [1, 15], packed 8 nibbles per uint32 (little-endian).
    biases = -8.0 * scales  ->  u * scales + biases == q * scales identically.
    """
    q = np.asarray(q_int8, dtype=np.int8)
    if q.ndim != 2 or q.shape[1] % 8 != 0:
        raise ValueError(f"Expected 2D int8 tensor with cols % 8 == 0, got {q.shape}")
    rows, cols = q.shape
    u = (q.astype(np.int32) + 8).astype(np.uint32).reshape(rows, cols // 8, 8)
    packed = np.zeros((rows, cols // 8), dtype=np.uint32)
    for bit_idx in range(8):
        packed |= u[:, :, bit_idx] << np.uint32(4 * bit_idx)

    scales = mx.array(np.asarray(scales_fp16, dtype=np.float16)).astype(scale_dtype)
    biases = (mx.array(-8.0, dtype=mx.float32) * scales.astype(mx.float32)).astype(scale_dtype)
    return mx.array(packed), scales, biases


class SEFTQuantizedLinear(nn.QuantizedLinear):
    """MLX 4-bit QuantizedLinear preserving input activation dtype when scales are FP16.

    MLX promotes `bf16 @ (u4 * fp16 + fp16)` to `fp32`; casting back to `x.dtype`
    retains 10-bit FP16 scale fidelity while keeping BF16 activation flow intact.
    """

    def __call__(self, x: mx.array) -> mx.array:
        out = mx.quantized_matmul(
            x,
            self["weight"],
            scales=self["scales"],
            biases=self.get("biases"),
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        if "bias" in self:
            out = out + self["bias"]
        return out.astype(x.dtype)


class SEFTQuantizedEmbedding(nn.QuantizedEmbedding):
    """MLX 4-bit QuantizedEmbedding returning `embed_dtype` (BF16) token embeddings."""

    def __init__(
        self,
        num_embeddings: int,
        dims: int,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        embed_dtype: mx.Dtype = mx.bfloat16,
    ):
        super().__init__(num_embeddings, dims, group_size=group_size, bits=bits, mode=mode)
        self.embed_dtype = embed_dtype

    def __call__(self, x: mx.array) -> mx.array:
        s = x.shape
        x_flat = x.flatten()
        out = mx.dequantize(
            self["weight"][x_flat],
            scales=self["scales"][x_flat],
            biases=self["biases"][x_flat] if "biases" in self else None,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        return out.reshape(*s, -1).astype(self.embed_dtype)


def _set_by_path(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    cur: Any = root
    for part in parts[:-1]:
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            cur = getattr(cur, part)
    leaf = parts[-1]
    if isinstance(cur, list):
        cur[int(leaf)] = new_mod
    elif isinstance(cur, dict):
        cur[leaf] = new_mod
    else:
        setattr(cur, leaf, new_mod)


def apply_quantized_modules(
    model: nn.Module,
    quantized_modules: list[str],
    *,
    group_size: int = 64,
    bits: int = 4,
    mode: str = "affine",
    embed_dtype: mx.Dtype = mx.bfloat16,
) -> int:
    """Replace named `nn.Linear` / `nn.Embedding` leaves with `SEFTQuantizedLinear` /
    `SEFTQuantizedEmbedding` prior to `model.load_weights(...)`.
    """
    want = set(quantized_modules)
    replaced = 0
    for path, mod in model.named_modules():
        if path not in want:
            continue
        if isinstance(mod, nn.Linear):
            out_dims, in_dims = mod.weight.shape
            ql = SEFTQuantizedLinear(
                input_dims=in_dims,
                output_dims=out_dims,
                bias="bias" in mod,
                group_size=group_size,
                bits=bits,
                mode=mode,
            )
            _set_by_path(model, path, ql)
            replaced += 1
        elif isinstance(mod, nn.Embedding):
            num_emb, dims = mod.weight.shape
            qe = SEFTQuantizedEmbedding(
                num_embeddings=num_emb,
                dims=dims,
                group_size=group_size,
                bits=bits,
                mode=mode,
                embed_dtype=embed_dtype,
            )
            _set_by_path(model, path, qe)
            replaced += 1
    if replaced != len(want):
        present = {p for p, _ in model.named_modules()}
        missing = sorted(want - present)
        raise RuntimeError(
            f"Quantized module mismatch: replaced {replaced}/{len(want)}, missing={missing[:10]}"
        )
    return replaced
