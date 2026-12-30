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

import hashlib
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

VALID_MIXED_PROFILES = (
    "none",
    "attn_head_int8",
    "attn_bridge_int8",
    "gdn_attn_head_int8",
    "gdn_attn_head_emb_int8",
    "all_int8",
)


def resolve_embedding_quant_bits(mixed_precision: str = "none") -> int:
    """Exact mirror of `quantize_seft.resolve_embedding_quant_bits` (4 or 8 bits)."""
    if mixed_precision not in VALID_MIXED_PROFILES:
        raise ValueError(
            f"Unknown mixed_precision={mixed_precision!r}; expected one of {VALID_MIXED_PROFILES}"
        )
    return 8 if mixed_precision in ("all_int8", "gdn_attn_head_emb_int8", "attn_bridge_int8") else 4


def resolve_module_quant_bits(
    mod_name: str,
    *,
    keep_readout_fp16: bool = True,
    mixed_precision: str = "none",
) -> int:
    """Exact mirror of `quantize_seft.resolve_module_quant_bits` (16, 8, or 4 bits)."""
    if mixed_precision not in VALID_MIXED_PROFILES:
        raise ValueError(
            f"Unknown mixed_precision={mixed_precision!r}; expected one of {VALID_MIXED_PROFILES}"
        )
    clean = mod_name.replace("._orig_mod.", ".")
    if keep_readout_fp16 and clean.startswith(("readout.", "time_adapter.")):
        return 16
    if mixed_precision == "all_int8":
        return 8
    if mixed_precision == "attn_bridge_int8":
        if clean.endswith((".linear_attn.in_proj_a", ".linear_attn.in_proj_b")):
            return 16
        if (
            clean.startswith(("pyramid_tap.", "interleaved_bridges."))
            or ".self_attn." in clean
            or (clean.startswith("head_blocks.") and ".ffn." not in clean)
        ):
            return 8
        return 4
    if mixed_precision in ("gdn_attn_head_int8", "gdn_attn_head_emb_int8"):
        if (
            clean.startswith(("head_blocks.", "pyramid_tap.", "interleaved_bridges."))
            or ".self_attn." in clean
            or ".linear_attn." in clean
        ):
            return 8
    if mixed_precision == "attn_head_int8":
        if (
            clean.startswith(("head_blocks.", "pyramid_tap.", "interleaved_bridges."))
            or ".self_attn." in clean
        ):
            return 8
    return 4


def quantize_tensor_rtn_np(
    weight: np.ndarray,
    group_size: int = 64,
    *,
    bits: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric signed per-group RTN quantization (`bits=4` -> [-7,7], `bits=8` -> [-127,127])."""
    if bits not in (4, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")
    qmax = (1 << (bits - 1)) - 1
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        raise ValueError(
            f"INT{bits} group quantization requires 2D weight with cols % {group_size} == 0, got {w.shape}"
        )
    rows, cols = w.shape
    ng = cols // group_size
    wg = w.reshape(rows, ng, group_size)
    peak = np.abs(wg).max(axis=-1, keepdims=True)
    scale_fp16 = np.maximum(peak / np.float32(qmax), 1e-7).astype(np.float16)
    scale_f32 = scale_fp16.astype(np.float32)
    # Match PyTorch .round() (round half to even = np.rint)
    q = np.clip(np.rint(wg / scale_f32), -qmax, qmax).astype(np.int8)
    deq = (q.astype(np.float32) * scale_f32).reshape(rows, cols)
    return q.reshape(rows, cols), scale_fp16.squeeze(-1), deq


def quantize_tensor_int4_rtn_np(
    weight: np.ndarray,
    group_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric signed INT4 [-7, 7] per-group RTN quantization (exact mirror of quantize_seft.py)."""
    return quantize_tensor_rtn_np(weight, group_size=group_size, bits=4)


def quantize_tensor_seft_np(
    weight: np.ndarray,
    sensitivity: np.ndarray,
    group_size: int = 64,
    *,
    bits: int = 4,
    alpha_grid: tuple[float, ...] = (0.92, 0.96, 1.00),
    coord_rounds: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SEFT 17-18 Intervention-Aware INT4/INT8 Quantization (exact mirror of quantize_seft.py)."""
    if bits not in (4, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")
    qmax = (1 << (bits - 1)) - 1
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
            f"SEFT INT{bits} requires 2D weight with cols % {group_size} == 0, got {w.shape}"
        )

    rows, cols = w.shape
    ng = cols // group_size
    wg = w.reshape(rows, ng, group_size)
    sg = s.reshape(rows, ng, group_size)

    peak = np.abs(wg).max(axis=-1, keepdims=True)
    best_err = np.full((rows, ng), np.inf, dtype=np.float32)
    best_scale = np.maximum(peak / np.float32(qmax), 1e-7).astype(np.float16)
    best_q = np.zeros_like(wg, dtype=np.int8)

    for alpha in alpha_grid:
        sc = np.maximum((peak * np.float32(alpha)) / np.float32(qmax), 1e-7).astype(np.float16)
        sc_f = sc.astype(np.float32)
        q = np.clip(np.rint(wg / sc_f), -qmax, qmax).astype(np.int8)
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
        cand_q = np.clip(np.rint(wg / cand_sc_f), -qmax, qmax).astype(np.int8)
        cand_err = np.sum(sg * np.square(wg - cand_q.astype(np.float32) * cand_sc_f), axis=-1)
        better = cand_err < best_err
        best_err = np.where(better, cand_err, best_err)
        best_scale = np.where(better[..., None], cand_sc, best_scale)
        best_q = np.where(better[..., None], cand_q, best_q)

    deq = (best_q.astype(np.float32) * best_scale.astype(np.float32)).reshape(rows, cols)
    return best_q.reshape(rows, cols), best_scale.squeeze(-1), deq


def quantize_tensor_int4_seft_np(
    weight: np.ndarray,
    sensitivity: np.ndarray,
    group_size: int = 64,
    *,
    alpha_grid: tuple[float, ...] = (0.92, 0.96, 1.00),
    coord_rounds: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SEFT 17-18 Intervention-Aware INT4 Quantization (exact mirror of quantize_seft.py)."""
    return quantize_tensor_seft_np(
        weight,
        sensitivity,
        group_size=group_size,
        bits=4,
        alpha_grid=alpha_grid,
        coord_rounds=coord_rounds,
    )


def pack_seft_to_mlx(
    q_int8: np.ndarray,
    scales_fp16: np.ndarray,
    *,
    bits: int = 4,
    scale_dtype: mx.Dtype = mx.float16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pack signed INT4 (`q in [-7,7]`) or INT8 (`q in [-127,127]`) + per-group FP16 scales
    losslessly into MLX affine `uint32` tensors:
      - bits=4: u = q + 8   (8 per uint32), biases = -8.0 * scales   -> u*s + b == q*s
      - bits=8: u = q + 128 (4 per uint32), biases = -128.0 * scales -> u*s + b == q*s
    """
    if bits not in (4, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")
    q = np.asarray(q_int8, dtype=np.int8)
    per_u32 = 32 // bits
    if q.ndim != 2 or q.shape[1] % per_u32 != 0:
        raise ValueError(f"Expected 2D int8 tensor with cols % {per_u32} == 0, got {q.shape}")
    rows, cols = q.shape
    zero_off = 1 << (bits - 1)  # 8 for INT4, 128 for INT8
    u = (q.astype(np.int32) + zero_off).astype(np.uint32).reshape(rows, cols // per_u32, per_u32)
    packed = np.zeros((rows, cols // per_u32), dtype=np.uint32)
    for elem_idx in range(per_u32):
        packed |= u[:, :, elem_idx] << np.uint32(bits * elem_idx)

    scales = mx.array(np.asarray(scales_fp16, dtype=np.float16)).astype(scale_dtype)
    biases = (mx.array(-float(zero_off), dtype=mx.float32) * scales.astype(mx.float32)).astype(scale_dtype)
    return mx.array(packed), scales, biases


def pack_seft_int4_to_mlx(
    q_int8: np.ndarray,
    scales_fp16: np.ndarray,
    *,
    scale_dtype: mx.Dtype = mx.float16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pack signed INT4 `q in [-7, 7]` + per-group scales into MLX affine 4-bit tensors."""
    return pack_seft_to_mlx(q_int8, scales_fp16, bits=4, scale_dtype=scale_dtype)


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


# ---------------------------------------------------------------------------
# v6 Innovation 4: Orthogonal Block Hadamard-Rotated INT4 MLP (Bit-Exact with PyTorch!)
# ---------------------------------------------------------------------------

HADAMARD_MLP_SUFFIXES = (
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".mlp.down_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
    ".ffn.gate_up",
    ".ffn.down",
)
_MLX_HADAMARD_CACHE: dict[int, mx.array] = {}


def resolve_hadamard_block_size(in_features: int, requested_block: int = 256) -> int:
    if requested_block <= 0 or (requested_block & (requested_block - 1)) != 0:
        raise ValueError(f"requested_block must be a positive power of 2, got {requested_block}")
    b = requested_block
    while b > 1 and (in_features % b != 0):
        b //= 2
    return b


def make_hadamard_signs_np(mod_path: str, in_features: int, seed: int = 202606) -> np.ndarray:
    """Cross-framework deterministic +/-1 signs (exact SHA-256 mirror of quantize_seft.py)."""
    out = np.empty(in_features, dtype=np.float32)
    pos = 0
    ctr = 0
    while pos < in_features:
        digest = hashlib.sha256(f"hadamard:{seed}:{mod_path}:{in_features}:{ctr}".encode("utf-8")).digest()
        for byte in digest:
            for bit in range(8):
                out[pos] = 1.0 if ((byte >> bit) & 1) else -1.0
                pos += 1
                if pos >= in_features:
                    break
            if pos >= in_features:
                break
        ctr += 1
    return out


def build_hadamard_matrix_np(block_size: int) -> np.ndarray:
    """Orthonormal symmetric Sylvester Walsh-Hadamard matrix H_B in float32."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < block_size:
        h = np.block([[h, h], [h, -h]])
    return (h / np.float32(math.sqrt(float(block_size)))).astype(np.float32)


def hadamard_transform_last_dim_np(
    arr: np.ndarray, *, mod_path: str, block_size: int = 256, seed: int = 202606
) -> tuple[np.ndarray, int]:
    """Apply exact orthogonal involution T(W) = (W * signs) @ (I x H_B) offline in NumPy."""
    a = np.asarray(arr, dtype=np.float32)
    in_dim = a.shape[-1]
    eff_b = resolve_hadamard_block_size(in_dim, block_size)
    signs = make_hadamard_signs_np(mod_path, in_dim, seed=seed)
    h_mat = build_hadamard_matrix_np(eff_b)
    orig_shape = a.shape
    a_rot = ((a * signs).reshape(-1, in_dim // eff_b, eff_b) @ h_mat).reshape(orig_shape)
    return a_rot, eff_b


def _get_mlx_hadamard_matrix(block_size: int) -> mx.array:
    if block_size not in _MLX_HADAMARD_CACHE:
        _MLX_HADAMARD_CACHE[block_size] = mx.array(build_hadamard_matrix_np(block_size), dtype=mx.float32)
    return _MLX_HADAMARD_CACHE[block_size]


class HadamardQuantizedLinear(SEFTQuantizedLinear):
    """MLX Hadamard-Rotated QuantizedLinear (zero extra serialized weight bytes on disk!)."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        mod_path: str,
        hadamard_block: int = 256,
        hadamard_seed: int = 202606,
        bias: bool = False,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
    ):
        super().__init__(
            input_dims=input_dims,
            output_dims=output_dims,
            bias=bias,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        self.mod_path = mod_path
        self.hadamard_block = resolve_hadamard_block_size(input_dims, hadamard_block)
        self.hadamard_seed = int(hadamard_seed)
        self._h_signs = mx.array(
            make_hadamard_signs_np(mod_path, input_dims, seed=self.hadamard_seed), dtype=mx.float32
        )

    def __call__(self, x: mx.array) -> mx.array:
        b = self.hadamard_block
        orig_shape = x.shape
        xf = x.astype(mx.float32) * self._h_signs
        xb = xf.reshape(-1, orig_shape[-1] // b, b)
        x_rot = (xb @ _get_mlx_hadamard_matrix(b)).reshape(orig_shape).astype(x.dtype)
        return super().__call__(x_rot)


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


class RamWordTable(nn.Module):
    """Zero-GPU-VRAM CPU mmap embedding lookup table (saves ~515 MiB GPU VRAM on 2B!).

    Reads ONLY the requested token rows (`S ~ 20..128`, ~0.02% of the 248,320-row vocab)
    directly from an OS-mmap'd `embed_table.safetensors` (signed INT8 or packed INT4 +
    per-group FP16 scales), dequantizes those few rows on CPU in <0.15 ms, and uploads a
    tiny `[B, S, D]` BF16 activation tensor to Metal GPU. Zero eager RAM/VRAM load!
    """

    def __init__(
        self,
        table_path: str | Path,
        *,
        bits: int = 8,
        group_size: int = 64,
        embed_dtype: mx.Dtype = mx.bfloat16,
    ):
        super().__init__()
        from safetensors import safe_open

        if bits not in (4, 8):
            raise ValueError(f"RamWordTable supports bits=4 or 8, got {bits}")
        self.table_path = Path(table_path)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.embed_dtype = embed_dtype
        self._handle = safe_open(str(self.table_path), framework="numpy", device="cpu")
        self._w_slice = self._handle.get_slice("weight")
        self._s_slice = self._handle.get_slice("scales")
        s_shape = self._s_slice.get_shape()
        self.vocab_size = int(s_shape[0])
        self.num_groups = int(s_shape[1])
        self.dims = self.num_groups * self.group_size

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        ids = np.asarray(x, dtype=np.int64).reshape(-1)
        uniq, inv = np.unique(ids, return_inverse=True)
        w_rows = np.stack([self._w_slice[int(tid)] for tid in uniq], axis=0)
        s_rows = np.stack([self._s_slice[int(tid)] for tid in uniq], axis=0).astype(np.float32)
        if self.bits == 8:
            q = w_rows.astype(np.float32)
        else:
            # Unpack two signed INT4 [-7, 7] values stored as (q + 8) per uint8 byte
            u = w_rows.astype(np.uint8)
            lo = (u & np.uint8(0x0F)).astype(np.int16) - 8
            hi = ((u >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int16) - 8
            q = np.empty((len(uniq), self.dims), dtype=np.float32)
            q[:, 0::2] = lo
            q[:, 1::2] = hi
        deq_uniq = (
            q.reshape(len(uniq), self.num_groups, self.group_size) * s_rows[:, :, None]
        ).reshape(len(uniq), self.dims)
        out_np = deq_uniq[inv].reshape(*shape, self.dims)
        return mx.array(out_np, dtype=mx.float32).astype(self.embed_dtype)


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
    module_bits: dict[str, int] | None = None,
    hadamard_modules: list[str] | None = None,
    hadamard_block: int = 0,
    hadamard_seed: int = 202606,
) -> int:
    """Replace named `nn.Linear` / `nn.Embedding` leaves with `SEFTQuantizedLinear` /
    `HadamardQuantizedLinear` / `SEFTQuantizedEmbedding` prior to `model.load_weights(...)`.

    Supports mixed precision via `module_bits` mapping `{module_path: 4|8}` and v6 Innovation-4
    orthogonal Hadamard rotation via `hadamard_modules` + `hadamard_block`.
    """
    want = set(quantized_modules)
    bit_map = module_bits or {}
    had_set = set(hadamard_modules or ())
    replaced = 0
    for path, mod in model.named_modules():
        if path not in want:
            continue
        mod_bits = int(bit_map.get(path, bits))
        if isinstance(mod, nn.Linear):
            out_dims, in_dims = mod.weight.shape
            if path in had_set and hadamard_block > 0:
                ql: nn.Module = HadamardQuantizedLinear(
                    input_dims=in_dims,
                    output_dims=out_dims,
                    mod_path=path,
                    hadamard_block=hadamard_block,
                    hadamard_seed=hadamard_seed,
                    bias="bias" in mod,
                    group_size=group_size,
                    bits=mod_bits,
                    mode=mode,
                )
            else:
                ql = SEFTQuantizedLinear(
                    input_dims=in_dims,
                    output_dims=out_dims,
                    bias="bias" in mod,
                    group_size=group_size,
                    bits=mod_bits,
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
                bits=mod_bits,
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
