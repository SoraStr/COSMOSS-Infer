"""v8 MOSS-DiT Accelerators & Compression (Priorities 1-4).

Implements all four high-ROI MOSS-Image DiT optimizations so they can be benchmarked,
trained (Priority 4 MOSS-DiT-Lite on 96 GiB Blackwell G4), and stacked directly on top
of BOTH 20-step Stock AND 8-step DataSpace DMD:

  Priority 1: SageAttention2 (INT8 QK^T w/ per-head K-mean smoothing + per-64-key-block INT8)
              + Blackwell/Ada FP8 W8A8 dynamic GEMMs (`torch._scaled_mm`, `float8_e4m3fn`).
  Priority 2: Sensitivity-Guided Mixed-Precision DiT (`boundary_attn_int8` / `boundary_attn_fp8`):
              Boundary blocks `0..2, 39..41` + all Attention `q/k/v/o` kept in INT8/FP8;
              middle 36 layers' heavy FFNs (`ffn_up_gate`, `ffn_down` = 57% of DiT bytes)
              compressed with zero-calibration Hadamard-256 INT4 (group 64).
  Priority 3: Late-Step Local 2D-Window + Global Text + Strided-Anchor Sparse Attention:
              First `sparse_from_frac` steps (default 0.40) run 100% full FlashAttention;
              late steps restrict video-to-video attention to `[y±W, x±W]` + `stride×stride`
              global anchors while preserving 100% global video-to-text attention.
  Priority 4: MOSS-DiT-Lite (`42L → 32L`, `FFN 8192 → 6144`, `-36.7%` params/FLOPs/VRAM):
              Block Importance (BI) + FFN SiTU saliency profiling, exact structural slicing,
              and Frozen-42L-Teacher hidden+velocity self-distillation recovery (compatible
              with BOTH Stock flow-matching AND 8-step DataSpace DMD!).
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .quantize_seft import build_hadamard_matrix, hadamard_transform_last_dim, quantize_tensor_rtn


# ---------------------------------------------------------------------------
# Priority 1a: SageAttention2 (INT8 QK^T w/ K-Mean Smoothing + Optional Native)
# ---------------------------------------------------------------------------

_SAGE_NATIVE_FN: Any = None
_SAGE_CHECKED = False


def _get_native_sageattn():
    global _SAGE_NATIVE_FN, _SAGE_CHECKED
    if not _SAGE_CHECKED:
        _SAGE_CHECKED = True
        try:
            from sageattention import sageattn  # type: ignore

            _SAGE_NATIVE_FN = sageattn
        except Exception:
            _SAGE_NATIVE_FN = None
    return _SAGE_NATIVE_FN


def sage_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    *,
    block_k: int = 64,
    smooth_k: bool = True,
) -> torch.Tensor:
    """SageAttention2-faithful INT8 QK^T attention (`[B, H, L, D]` layout).

    Uses native `sageattention.sageattn` when installed and `attn_mask is None`.
    Otherwise runs an exact PyTorch INT8-quantized QK^T path matching `mossimage.cpp/src/kernels/attention_q8/`:
      1. Per-head K mean subtraction (softmax-invariant, removes DC offset before INT8 quantization).
      2. Per-row symmetric INT8 quantization on Q and per-`block_k` symmetric INT8 quantization on K.
      3. Dequantized attention logits + standard Flash/SDPA softmax & BF16/FP16 P·V.
    """
    if attn_mask is None and q.is_cuda:
        native = _get_native_sageattn()
        if native is not None:
            return native(q, k, v, tensor_layout="HND", is_causal=False)

    b, h, lq, d = q.shape
    lk = k.shape[2]
    orig_dtype = v.dtype

    # 1. Per-head K-mean smoothing (exact softmax invariance: exp(q·(k - mu)) cancels exp(-q·mu))
    qf = q.float()
    kf = k.float()
    if smooth_k:
        if attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[2] == 1:
            # Broadcast key validity mask [B, 1, 1, Lk]
            km = attn_mask.float().transpose(-1, -2)  # [B, 1, Lk, 1]
            k_mean = (kf * km).sum(dim=2, keepdim=True) / km.sum(dim=2, keepdim=True).clamp_min(1.0)
        else:
            k_mean = kf.mean(dim=2, keepdim=True)
        kf = kf - k_mean

    # 2. Symmetric INT8 quantize Q (per row) and K (per 64-key block)
    q_scale = qf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
    q_i8 = (qf / q_scale).round().clamp(-127.0, 127.0)
    q_dq = (q_i8 * q_scale).to(orig_dtype)

    pad_k = (block_k - (lk % block_k)) % block_k
    if pad_k:
        kf_pad = F.pad(kf, (0, 0, 0, pad_k))
    else:
        kf_pad = kf
    n_blk = kf_pad.shape[2] // block_k
    kb = kf_pad.view(b, h, n_blk, block_k, d)
    k_scale = kb.abs().amax(dim=(3, 4), keepdim=True).clamp_min(1e-6) / 127.0
    k_i8 = (kb / k_scale).round().clamp(-127.0, 127.0)
    k_dq = (k_i8 * k_scale).view(b, h, lk + pad_k, d)[:, :, :lk, :].to(orig_dtype)

    return F.scaled_dot_product_attention(q_dq, k_dq, v, attn_mask=attn_mask)


# ---------------------------------------------------------------------------
# Priority 1b: Blackwell/Ada FP8 W8A8 Dynamic Linear (`torch._scaled_mm`)
# ---------------------------------------------------------------------------

_FP8_MAX = 448.0


def _supports_hw_fp8_scaled_mm(device: torch.device) -> bool:
    if device.type != "cuda" or not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


class _FP8DynamicSTE(torch.autograd.Function):
    """Exact hardware FP8 E4M3 forward + BF16/FP32 STE input-gradient backward for quantized-DiT co-adaptation."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        w_scale_col: torch.Tensor,
        bias: torch.Tensor | None,
        hw_rowwise: bool,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        in_f = int(weight_fp8.shape[1])
        out_f = int(weight_fp8.shape[0])
        x2d = x.reshape(-1, in_f)
        x_row_scale = x2d.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) / _FP8_MAX
        y: torch.Tensor | None = None
        if hw_rowwise and x2d.is_cuda:
            m_orig = int(x2d.shape[0])
            pad_m = (16 - (m_orig % 16)) % 16
            inv_s = (1.0 / x_row_scale).to(x2d.dtype)
            x_q = (x2d * inv_s).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
            scale_a = x_row_scale
            if pad_m:
                x_q = F.pad(x_q, (0, 0, 0, pad_m))
                scale_a = F.pad(scale_a, (0, 0, 0, pad_m), value=1.0)
            try:
                y_hw = torch._scaled_mm(
                    x_q.contiguous(),
                    weight_fp8.t(),
                    scale_a=scale_a.contiguous(),
                    scale_b=w_scale_col,
                    out_dtype=out_dtype if out_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
                )
                if isinstance(y_hw, tuple):
                    y_hw = y_hw[0]
                if pad_m:
                    y_hw = y_hw[:m_orig]
                if bias is not None:
                    y_hw = y_hw + bias.to(y_hw.dtype)
                y = y_hw.reshape(*orig_shape, out_f).to(x.dtype)
            except RuntimeError:
                y = None
        if y is None:
            x_f32 = x2d.float()
            if hasattr(torch, "float8_e4m3fn") and weight_fp8.dtype == torch.float8_e4m3fn:
                x_dq = (x_f32 / x_row_scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).float() * x_row_scale
            else:
                x_dq = (x_f32 / x_row_scale).clamp(-_FP8_MAX, _FP8_MAX) * x_row_scale
            w_dq = weight_fp8.float() * w_scale
            y = F.linear(
                x_dq.to(x.dtype),
                w_dq.to(x.dtype),
                bias.to(x.dtype) if bias is not None else None,
            ).reshape(*orig_shape, out_f)
        ctx.save_for_backward(weight_fp8, w_scale)
        ctx.in_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight_fp8, w_scale = ctx.saved_tensors
        # Exact STE backward wrt activation x (frozen DiT needs only dL/dx -> zero extra weight VRAM!)
        w_dq = (weight_fp8.float() * w_scale).to(grad_output.dtype)
        grad_x = torch.matmul(grad_output, w_dq).to(ctx.in_dtype)
        return grad_x, None, None, None, None, None, None


class FP8DynamicLinear(nn.Module):
    """W8A8 FP8 E4M3 dynamic linear layer using native `torch._scaled_mm` on Ada/Hopper/Blackwell.

    Uses per-output-channel weight scales + dynamic per-token-row activation scales (rowwise FP8
    eliminates cross-token outlier squashing in MOSS DiT!) with automatic fallback to per-tensor
    `_scaled_mm` or bit-faithful software E4M3 emulation on CPU / pre-Ada GPUs. Also supports
    exact STE input gradients when called under `torch.is_grad_enabled()` for quantized-DiT
    encoder pre-compensation distillation (`--student-dit-quant`).
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach()
        self.out_features, self.in_features = int(w.shape[0]), int(w.shape[1])
        self.out_dtype = w.dtype
        dev = w.device

        w_f32 = w.float()
        # Per-output-channel (rowwise) weight scale [N, 1] + scalar fallback for older drivers
        w_row_amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        w_row_scale = (w_row_amax / _FP8_MAX).to(torch.float32)  # [N, 1]
        self.register_buffer("w_scale", w_row_scale.contiguous())
        self.register_buffer("w_scale_col", w_row_scale.t().contiguous())  # [1, N] contiguous for _scaled_mm

        if hasattr(torch, "float8_e4m3fn"):
            w_q = (w_f32 / w_row_scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
            self.register_buffer("weight_fp8", w_q.contiguous())
            self._has_fp8_dtype = True
        else:
            w_q = (w_f32 / w_row_scale).clamp(-_FP8_MAX, _FP8_MAX)
            self.register_buffer("weight_fp8", w_q.to(torch.float16).contiguous())
            self._has_fp8_dtype = False

        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None

        self._hw_fp8 = (
            _supports_hw_fp8_scaled_mm(dev)
            and (self.in_features % 16 == 0)
            and (self.out_features % 16 == 0)
        )
        self._rowwise_ok = self._hw_fp8
        self._hw_calls = 0
        self._sw_calls = 0

    @property
    def weight(self) -> torch.Tensor:
        return self.weight_fp8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and x.requires_grad:
            return _FP8DynamicSTE.apply(
                x,
                self.weight_fp8,
                self.w_scale,
                self.w_scale_col,
                self.bias,
                self._rowwise_ok,
                self.out_dtype,
            )

        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        # Keep amax & scaling in x2d.dtype (BF16 on CUDA) to avoid multi-GiB FP32 copies!
        x_row_scale = (x2d.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) / _FP8_MAX)

        if self._rowwise_ok and x2d.is_cuda:
            m_orig = int(x2d.shape[0])
            pad_m = (16 - (m_orig % 16)) % 16
            inv_s = (1.0 / x_row_scale).to(x2d.dtype)
            x_q = (x2d * inv_s).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
            scale_a = x_row_scale
            if pad_m:
                x_q = F.pad(x_q, (0, 0, 0, pad_m))
                scale_a = F.pad(scale_a, (0, 0, 0, pad_m), value=1.0)
            try:
                y = torch._scaled_mm(
                    x_q.contiguous(),
                    self.weight_fp8.t(),
                    scale_a=scale_a.contiguous(),
                    scale_b=self.w_scale_col,
                    out_dtype=self.out_dtype if self.out_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
                )
                if isinstance(y, tuple):
                    y = y[0]
                if pad_m:
                    y = y[:m_orig]
                if self.bias is not None:
                    y = y + self.bias.to(y.dtype)
                self._hw_calls += 1
                return y.reshape(*orig_shape, self.out_features).to(x.dtype)
            except RuntimeError:
                # Some PyTorch/cuBLAS builds restrict rowwise _scaled_mm -> fall back cleanly
                self._rowwise_ok = False

        # Software-faithful rowwise E4M3 emulation
        self._sw_calls += 1
        x_f32 = x2d.float()
        if self._has_fp8_dtype:
            x_q = (x_f32 / x_row_scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).float() * x_row_scale
            w_dq = self.weight_fp8.float() * self.w_scale
        else:
            x_q = (x_f32 / x_row_scale).clamp(-_FP8_MAX, _FP8_MAX) * x_row_scale
            w_dq = self.weight_fp8.float() * self.w_scale
        y = F.linear(x_q.to(x.dtype), w_dq.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        return y.reshape(*orig_shape, self.out_features)


@torch.no_grad()
def apply_dit_fp8_w8a8(
    dit: nn.Module,
    *,
    keep_boundary_bf16: bool = True,
    boundary_layers: int = 3,
) -> dict[str, Any]:
    """Patch MOSS DiT block GEMMs with Blackwell/Ada W8A8 FP8 dynamic linears."""
    n_layers = len(dit.layers)
    protected = (
        set(range(min(boundary_layers, n_layers)))
        | set(range(max(0, n_layers - boundary_layers), n_layers))
        if keep_boundary_bf16
        else set()
    )
    fp8_count = 0
    bf16_count = 0
    for idx, layer in enumerate(dit.layers):
        layer = getattr(layer, "_orig_mod", layer)
        if idx in protected:
            bf16_count += len(layer.proj)
            continue
        for pname in list(layer.proj.keys()):
            mod = layer.proj[pname]
            if isinstance(mod, nn.Linear):
                layer.proj[pname] = FP8DynamicLinear(mod)
                fp8_count += 1
    return {
        "mode": "fp8_w8a8",
        "fp8_linears": fp8_count,
        "bf16_linears": bf16_count,
        "protected_layers": sorted(protected),
        "hw_scaled_mm": _supports_hw_fp8_scaled_mm(dit.video_embedder.weight.device),
    }


# ---------------------------------------------------------------------------
# Priority 2: Sensitivity-Guided Mixed-Precision DiT (Boundary+Attn INT8/FP8, Mid FFN Hadamard INT4)
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_dit_mixed_precision(
    dit: nn.Module,
    profile: str = "boundary_attn_int8",
    *,
    boundary_layers: int = 3,
    hadamard_block: int = 256,
    group_size: int = 64,
    seed: int = 202608,
) -> dict[str, Any]:
    """Apply Sensitivity-Guided Mixed-Precision Quantization to MOSS DiT in-place.

    Profiles:
      - `"boundary_attn_int8"`: Boundary layers `0..2, N-3..N-1` + all Attention (`q/k/v/o`) in
        ConvRot-256 INT8; middle FFNs (`ffn_up_gate`, `ffn_down` = ~57% of DiT bytes!) in
        Hadamard-256 INT4 (group 64).
      - `"boundary_attn_fp8"`: Boundary layers + all Attention (`q/k/v/o`) in Blackwell FP8 W8A8;
        middle FFNs in Hadamard-256 INT4 (group 64).
    """
    if profile not in ("boundary_attn_int8", "boundary_attn_fp8"):
        raise ValueError(f"Unknown DiT mixed-precision profile: {profile}")

    n_layers = len(dit.layers)
    protected = set(range(min(boundary_layers, n_layers))) | set(range(max(0, n_layers - boundary_layers), n_layers))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    int4_layers = 0
    int8_layers = 0
    fp8_layers = 0
    packed_bytes = 0.0
    rel_l2_int4: list[float] = []
    rel_l2_hi: list[float] = []

    def _convrot_quant_inplace(lin: nn.Linear, bits: int) -> float:
        w = lin.weight.detach()
        orig_dtype = w.dtype
        in_f = int(w.shape[1])
        blk = hadamard_block
        while blk > 1 and (in_f % blk != 0):
            blk //= 2
        if blk >= 2:
            h_mat = build_hadamard_matrix(blk, device=w.device)
            signs = (torch.randint(0, 2, (in_f,), generator=gen, dtype=torch.int8) * 2 - 1).to(
                device=w.device, dtype=torch.float32
            )
            ones = torch.ones_like(signs)
            # Forward T(W) = (W * signs) @ (I x H_B); exact inverse T^-1(Y) = (Y @ (I x H_B)) * signs
            w_rot = hadamard_transform_last_dim(w.float(), h_mat, signs)
            _, _, w_q_rot = quantize_tensor_rtn(w_rot, group_size=group_size, bits=bits)
            w_dq = hadamard_transform_last_dim(w_q_rot.float(), h_mat, ones) * signs.unsqueeze(0)
        else:
            _, _, w_dq = quantize_tensor_rtn(w.float(), group_size=group_size, bits=bits)
            w_dq = w_dq.float()
        err = float((w_dq - w.float()).norm() / w.float().norm().clamp_min(1e-8))
        lin.weight.data.copy_(w_dq.to(orig_dtype))
        return err

    for idx, layer in enumerate(dit.layers):
        layer = getattr(layer, "_orig_mod", layer)
        for pname in list(layer.proj.keys()):
            mod = layer.proj[pname]
            if not isinstance(mod, nn.Linear):
                continue
            n_el = mod.weight.numel()
            is_ffn = pname in ("ffn_up_gate", "ffn_down")
            if is_ffn and idx not in protected:
                err = _convrot_quant_inplace(mod, bits=4)
                rel_l2_int4.append(err)
                int4_layers += 1
                packed_bytes += n_el * 0.5625  # 4-bit + group-64 fp16 scales
            elif profile == "boundary_attn_fp8":
                w_before = mod.weight.detach().float()
                fp8_mod = FP8DynamicLinear(mod)
                w_after = fp8_mod.weight_fp8.float() * fp8_mod.w_scale
                rel_l2_hi.append(float((w_after - w_before).norm() / w_before.norm().clamp_min(1e-8)))
                layer.proj[pname] = fp8_mod
                fp8_layers += 1
                packed_bytes += n_el * 1.0
            else:
                err = _convrot_quant_inplace(mod, bits=8)
                rel_l2_hi.append(err)
                int8_layers += 1
                packed_bytes += n_el * 1.02

    return {
        "profile": profile,
        "int4_ffn_linears": int4_layers,
        "int8_linears": int8_layers,
        "fp8_linears": fp8_layers,
        "protected_layers": sorted(protected),
        "mean_int4_rel_l2": round(sum(rel_l2_int4) / max(len(rel_l2_int4), 1), 5),
        "mean_hi_rel_l2": round(sum(rel_l2_hi) / max(len(rel_l2_hi), 1), 5),
        "packed_dit_gb": round(packed_bytes / (1024**3), 3),
    }


# ---------------------------------------------------------------------------
# Priority 3: Late-Step Local 2D-Window + Global Text + Strided-Anchor Sparse Attention
# ---------------------------------------------------------------------------

_SPARSE_MASK_CACHE: dict[tuple[int, int, int, int, int, str], tuple[torch.Tensor, float]] = {}
_FLEX_BLOCK_MASK_CACHE: dict[tuple[int, int, int, int, int, str], tuple[Any, float]] = {}
_FLEX_ATTN_COMPILED: Any = None
_FLEX_ATTN_CHECKED = False


def get_compiled_flex_attention():
    """Return a compiled `torch.nn.attention.flex_attention` on CUDA (real block-sparse speed!), or None."""
    global _FLEX_ATTN_COMPILED, _FLEX_ATTN_CHECKED
    if not _FLEX_ATTN_CHECKED:
        _FLEX_ATTN_CHECKED = True
        try:
            from torch.nn.attention.flex_attention import flex_attention  # type: ignore

            _FLEX_ATTN_COMPILED = torch.compile(flex_attention, dynamic=True)
        except Exception:
            _FLEX_ATTN_COMPILED = None
    return _FLEX_ATTN_COMPILED


def build_local_window_block_mask(
    height: int,
    width: int,
    text_len: int,
    *,
    window: int = 12,
    stride: int = 4,
    valid_text_lens: list[int] | None = None,
    device: str | torch.device = "cuda",
) -> tuple[Any, float] | None:
    """Build a true Triton block-sparse `BlockMask` for `flex_attention` on CUDA (avoids O(L^2) Math SDPA!).

    Supports BOTH uniform batches (`B=None`, broadcast & cached) AND padded batches with varying
    per-sample `valid_text_lens` (`B=len(valid_text_lens)`), so `eval-arms` batches never drop back
    to slow dense bool SDPA masks!
    """
    dev = torch.device(device)
    if dev.type != "cuda" or get_compiled_flex_attention() is None:
        return None
    has_var_lens = valid_text_lens is not None and any(int(s) != int(text_len) for s in valid_text_lens)
    ckey = (
        height,
        width,
        text_len,
        int(window),
        int(stride),
        tuple(int(s) for s in valid_text_lens) if has_var_lens else (),
        str(dev),
    )
    if ckey in _FLEX_BLOCK_MASK_CACHE:
        return _FLEX_BLOCK_MASK_CACHE[ckey]
    try:
        from torch.nn.attention.flex_attention import create_block_mask  # type: ignore

        hw = int(height * width)
        total = hw + int(text_len)
        w_rad = int(window)
        st = int(stride)
        w_dim = int(width)
        kv_limits = (
            torch.tensor([hw + int(s) for s in valid_text_lens], device=dev, dtype=torch.int32)
            if has_var_lens and valid_text_lens is not None
            else None
        )

        def mask_mod(b, _h, q_idx, kv_idx):
            is_text = (q_idx >= hw) | (kv_idx >= hw)
            qy = q_idx // w_dim
            qx = q_idx % w_dim
            ky = kv_idx // w_dim
            kx = kv_idx % w_dim
            in_win = ((qy - ky).abs() <= w_rad) & ((qx - kx).abs() <= w_rad)
            if st > 0:
                is_anchor = ((ky % st) == 0) & ((kx % st) == 0)
                keep = is_text | in_win | is_anchor
            else:
                keep = is_text | in_win
            if kv_limits is not None:
                keep = keep & (kv_idx < kv_limits[b])
            return keep

        b_dim = len(valid_text_lens) if (has_var_lens and valid_text_lens is not None) else None
        bmask = create_block_mask(mask_mod, B=b_dim, H=None, Q_LEN=total, KV_LEN=total, device=dev)
        density = 1.0 - float(getattr(bmask, "sparsity", lambda: 0.0)()) / 100.0
        if len(_FLEX_BLOCK_MASK_CACHE) > 32:
            _FLEX_BLOCK_MASK_CACHE.clear()
        _FLEX_BLOCK_MASK_CACHE[ckey] = (bmask, density)
        return bmask, density
    except Exception:
        return None


def build_local_window_sparse_mask(
    height: int,
    width: int,
    text_len: int,
    *,
    window: int = 12,
    stride: int = 4,
    key_valid_mask: torch.Tensor | None = None,
    device: str | torch.device = "cuda",
) -> tuple[torch.Tensor, float]:
    """Build exact `[1, 1, L, L]` (or `[B, 1, L, L]`) boolean mask for late-step sparse DiT attention.

    - Video token `(y, x)` attends to:
        1. Local 2D spatial window `[y-window .. y+window] × [x-window .. x+window]`
        2. Strided global spatial anchors `(y % stride == 0) & (x % stride == 0)`
        3. ALL valid text tokens (`hw .. hw + text_len - 1`)
    - Text tokens attend to ALL valid text tokens AND ALL video tokens (zero prompt loss!).
    Returns `(mask_bool, density)` where `density in (0, 1]` is the fraction of active attention edges.
    """
    dev = torch.device(device)
    hw = int(height * width)
    total = hw + int(text_len)
    ckey = (height, width, text_len, int(window), int(stride), str(dev))

    cached = _SPARSE_MASK_CACHE.get(ckey)
    if cached is None:
        ys = torch.arange(height, device=dev).repeat_interleave(width)  # [hw]
        xs = torch.arange(width, device=dev).repeat(height)  # [hw]
        dy = (ys[:, None] - ys[None, :]).abs()
        dx = (xs[:, None] - xs[None, :]).abs()
        local_win = (dy <= int(window)) & (dx <= int(window))
        if int(stride) > 0:
            anchors = ((ys % int(stride)) == 0) & ((xs % int(stride)) == 0)  # [hw]
            vv_mask = local_win | anchors[None, :]
        else:
            vv_mask = local_win

        full = torch.ones((total, total), dtype=torch.bool, device=dev)
        full[:hw, :hw] = vv_mask
        base_mask = full.unsqueeze(0).unsqueeze(0).contiguous()  # [1, 1, L, L]
        density = float(full.float().mean().item())
        if len(_SPARSE_MASK_CACHE) > 32:
            _SPARSE_MASK_CACHE.clear()
        _SPARSE_MASK_CACHE[ckey] = (base_mask, density)
    else:
        base_mask, density = cached

    if key_valid_mask is None:
        return base_mask, density
    # Combine [1, 1, L, L] sparse pattern with [B, 1, 1, L] padded text key validity mask
    return (base_mask & key_valid_mask.to(device=dev, dtype=torch.bool)), density


# ---------------------------------------------------------------------------
# Priority 4: MOSS-DiT-Lite (42L -> 32L + FFN 8192 -> 6144 + Frozen-42L Self-Distillation)
# ---------------------------------------------------------------------------


@torch.no_grad()
def profile_dit_redundancy(
    dit: nn.Module,
    refined_texts: list[torch.Tensor],
    *,
    dmd_bundle: dict[str, Any] | None = None,
    resolution: int = 384,
    seed: int = 202608,
) -> dict[str, Any]:
    """Profile per-layer Block Importance (BI) and FFN SiTU channel saliency across all 42 DiT blocks."""
    from .batched_render import build_batched_rope, compute_timestep_modulation

    dit.eval()
    dev = dit.video_embedder.weight.device
    v_dtype = dit.video_embedder.weight.dtype
    h = resolution // 16
    w = resolution // 16
    hw = h * w
    c = int(dit.config.latent_channels)
    n_layers = len(dit.layers)
    layer0 = getattr(dit.layers[0], "_orig_mod", dit.layers[0])
    ffn_dim = int(layer0.proj["ffn_down"].weight.shape[1])

    dmd_time_emb = dmd_bundle.get("time_embedding") if dmd_bundle else None
    dmd_ds = dmd_bundle.get("dataspace") if dmd_bundle else None
    timesteps = (
        [float(dmd_ds["step_codes"][i]) for i in (0, 2, 4) if i < len(dmd_ds["step_codes"])]
        if dmd_ds is not None
        else [840.0, 640.0, 380.0]
    )

    bi_sum = torch.zeros(n_layers, device=dev, dtype=torch.float64)
    ffn_sal = torch.zeros((n_layers, ffn_dim), device=dev, dtype=torch.float64)
    bi_count = 0
    ffn_tok_count = 0

    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Register hooks on `ffn_down` inputs (= exact SiTU(hidden, gate) activations [B, L, ffn_dim])
    hooks: list[Any] = []

    def _make_ffn_hook(li: int):
        def _pre_down(_mod, args):
            if args and isinstance(args[0], torch.Tensor):
                act = args[0].detach().float()
                ffn_sal[li] += act.abs().sum(dim=(0, 1)).double()

        return getattr(dit.layers[li], "_orig_mod", dit.layers[li]).proj["ffn_down"].register_forward_pre_hook(
            _pre_down
        )

    for li in range(n_layers):
        hooks.append(_make_ffn_hook(li))

    try:
        for rt in refined_texts:
            rt_b = rt.unsqueeze(0).to(device=dev, dtype=v_dtype)
            s_len = int(rt_b.shape[1])
            rope, _ = build_batched_rope(dit, h, w, [s_len], dev, v_dtype)
            noise = torch.randn((1, c, h, w), generator=gen, dtype=torch.float32).to(dev)
            vid = dit.video_embedder(noise.flatten(2).transpose(1, 2).to(v_dtype).contiguous())

            for t_val in timesteps:
                mod, _ = compute_timestep_modulation(dit, t_val, dev, dmd_time_emb=dmd_time_emb)
                x = torch.cat((vid, rt_b), dim=1)
                ffn_tok_count += int(x.shape[1])
                bi_count += 1
                for li, layer in enumerate(dit.layers):
                    x_in = x[:, :hw].float()
                    x = layer(x, rope, mod)
                    x_out = x[:, :hw].float()
                    cos = F.cosine_similarity(x_in, x_out, dim=-1, eps=1e-6).mean().double()
                    bi_sum[li] += 1.0 - cos
    finally:
        for hk in hooks:
            hk.remove()

    bi_scores = (bi_sum / max(bi_count, 1)).float().cpu()
    ffn_sal = ffn_sal / max(ffn_tok_count, 1)
    for li in range(n_layers):
        down_w = getattr(dit.layers[li], "_orig_mod", dit.layers[li]).proj["ffn_down"].weight.detach().float()
        ffn_sal[li] *= down_w.norm(dim=0).double().to(dev)

    return {
        "n_layers": n_layers,
        "ffn_dim": ffn_dim,
        "bi_scores": [round(float(v), 6) for v in bi_scores.tolist()],
        "ffn_saliency": ffn_sal.float().cpu(),
    }


@torch.no_grad()
def build_pruned_dit_lite(
    dit: nn.Module,
    profile: dict[str, Any],
    *,
    target_layers: int = 32,
    target_ffn_dim: int = 6144,
    protect_first: int = 3,
    protect_last: int = 3,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct a physically pruned `MOSS-DiT-Lite` (`target_layers` × `target_ffn_dim`).

    1. Protects boundary blocks `[0..protect_first-1]` and `[N-protect_last..N-1]` and keeps
       the highest-BI middle layers up to `target_layers` (sorted in original depth order).
    2. Slices each kept block's `ffn_up_gate` (`[2*F, D]`) cleanly along BOTH `hidden` (`[:F]`)
       and `gate` (`[F:]`) halves with identical `keep_ch` indices, and slices `ffn_down` (`[D, F]`).
    """
    n_orig = len(dit.layers)
    bi_scores = list(profile["bi_scores"])
    ffn_sal: torch.Tensor = profile["ffn_saliency"]  # [n_orig, orig_ffn_dim]
    orig_ffn = int(ffn_sal.shape[1])

    t_layers = max(protect_first + protect_last, min(int(target_layers), n_orig))
    # Ensure target_ffn_dim stays a clean multiple of 256 (or 16 for tiny test DiTs)
    align = 256 if orig_ffn >= 512 else 16
    t_ffn = min(orig_ffn, max(align, (int(target_ffn_dim) // align) * align))

    protected = set(range(min(protect_first, n_orig))) | set(range(max(0, n_orig - protect_last), n_orig))
    mid_candidates = [i for i in range(n_orig) if i not in protected]
    need_mid = max(0, t_layers - len(protected))
    mid_ranked = sorted(mid_candidates, key=lambda i: bi_scores[i], reverse=True)
    keep_layers = sorted(list(protected) + mid_ranked[:need_mid])
    dropped_layers = sorted(set(range(n_orig)) - set(keep_layers))

    # Deep copy structure and physically replace `layers` with pruned ModuleList
    lite = copy.deepcopy(dit)
    new_layers = nn.ModuleList()
    keep_channels_per_layer: list[list[int]] = []

    for orig_idx in keep_layers:
        blk = getattr(lite.layers[orig_idx], "_orig_mod", lite.layers[orig_idx])
        if t_ffn < orig_ffn:
            ch_idx = torch.topk(ffn_sal[orig_idx], k=t_ffn, largest=True).indices.sort().values
            keep_channels_per_layer.append([int(c) for c in ch_idx.tolist()])
            ug: nn.Linear = blk.proj["ffn_up_gate"]
            dn: nn.Linear = blk.proj["ffn_down"]
            dev = ug.weight.device
            dt = ug.weight.dtype
            ch_dev = ch_idx.to(dev)
            # `ffn_up_gate` packs [hidden (0..F-1) | gate (F..2F-1)] along dim 0!
            ug_idx = torch.cat([ch_dev, ch_dev + orig_ffn], dim=0)
            new_ug = nn.Linear(ug.in_features, 2 * t_ffn, bias=(ug.bias is not None), device=dev, dtype=dt)
            new_ug.weight.data.copy_(ug.weight.data[ug_idx])
            if ug.bias is not None and new_ug.bias is not None:
                new_ug.bias.data.copy_(ug.bias.data[ug_idx])
            new_dn = nn.Linear(t_ffn, dn.out_features, bias=(dn.bias is not None), device=dev, dtype=dt)
            new_dn.weight.data.copy_(dn.weight.data[:, ch_dev])
            if dn.bias is not None and new_dn.bias is not None:
                new_dn.bias.data.copy_(dn.bias.data)
            blk.proj["ffn_up_gate"] = new_ug
            blk.proj["ffn_down"] = new_dn
        else:
            keep_channels_per_layer.append(list(range(orig_ffn)))
        new_layers.append(blk)

    lite.layers = new_layers
    orig_params = sum(p.numel() for p in dit.parameters())
    lite_params = sum(p.numel() for p in lite.parameters())

    manifest = {
        "format": "moss_dit_lite_v1",
        "orig_layers": n_orig,
        "keep_layers": keep_layers,
        "dropped_layers": dropped_layers,
        "orig_ffn_dim": orig_ffn,
        "target_ffn_dim": t_ffn,
        "keep_channels": keep_channels_per_layer,
        "orig_params": int(orig_params),
        "lite_params": int(lite_params),
        "param_reduction_frac": round(1.0 - lite_params / max(orig_params, 1), 4),
        "bi_scores": bi_scores,
    }
    return lite, manifest


def _dit_forward_with_taps(
    dit: nn.Module,
    latents: torch.Tensor,
    refined_texts: torch.Tensor,
    rope: torch.Tensor,
    sdpa_mask: torch.Tensor | None,
    mod: torch.Tensor,
    head: torch.Tensor,
    tap_indices: set[int],
    *,
    checkpoint_layers: bool = False,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Run DiT forward returning `(velocity [B, C, H, W] FP32, {layer_idx: video_hidden [B, HW, D]})`."""
    from .batched_render import _masked_block_forward

    batch, _, height, width = latents.shape
    hw = height * width
    # Inside CUDA bf16 autocast with FP32 master weights, keep activations in BF16 for FlashAttention!
    use_bf16_act = bool(latents.is_cuda and torch.is_autocast_enabled("cuda"))
    v_dtype = torch.bfloat16 if use_bf16_act else dit.video_embedder.weight.dtype
    video = dit.video_embedder(latents.flatten(2).transpose(1, 2).to(v_dtype).contiguous())
    x = torch.cat((video.to(v_dtype), refined_texts.to(v_dtype)), dim=1)
    mod_b = mod.to(v_dtype).expand(batch, -1, -1)
    head_b = head.to(v_dtype).expand(batch, -1, -1)

    taps: dict[int, torch.Tensor] = {}
    for idx, layer in enumerate(dit.layers):
        if checkpoint_layers and torch.is_grad_enabled() and x.requires_grad:
            x = torch.utils.checkpoint.checkpoint(
                _masked_block_forward, layer, x, rope.to(v_dtype), mod_b, sdpa_mask, use_reentrant=False
            )
        else:
            x = _masked_block_forward(layer, x, rope.to(v_dtype), mod_b, sdpa_mask)
        if idx in tap_indices:
            taps[idx] = x[:, :hw]

    vid_out = x[:, :hw]
    x_out = dit.final_norm_video(vid_out.to(v_dtype))
    x_out = x_out * (1.0 + head_b[:, 1, None]) + head_b[:, 0, None]
    x_out = dit.final_linear_video(x_out.to(v_dtype))
    vel = x_out.transpose(1, 2).reshape(batch, -1, height, width).float()
    return vel, taps


def run_dit_lite_distillation(
    teacher_dit: nn.Module,
    student_dit: nn.Module,
    manifest: dict[str, Any],
    teacher_bank,
    out_dir: Path,
    *,
    dmd_bundle: dict[str, Any] | None = None,
    neg_4096: torch.Tensor | None = None,
    steps: int = 2000,
    batch_size: int = 4,
    resolution: int = 384,
    resolutions: tuple[int, ...] | None = None,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    w_vel: float = 1.0,
    w_delta: float = 0.5,
    w_hidden: float = 0.5,
    grad_clip: float = 1.0,
    eval_every: int = 250,
    seed: int = 202608,
    device: str = "cuda",
) -> dict[str, Any]:
    """Frozen-42L-Teacher Hidden + Velocity + Conditional-Delta Self-Distillation for `MOSS-DiT-Lite`.

    Critical numerical stability guarantees:
      1. Promotes all trainable `student_dit` weights to **FP32 master weights** (fixes BF16 AdamW
         half-ULP underflow where `lr=1e-4` on `|w|~0.05` rounds every update to exact `0.0`!),
         while computing forwards in BF16 autocast (`~57 GiB` peak on 96 GiB Blackwell G4).
      2. Matches BOTH full clean `x0` / velocity (image quality) AND conditional delta
         `(v_stu - v_uncond) vs (v_tea - v_uncond)` (counting / color / spatial binding!).
      3. Multi-resolution training (`resolutions=(384, 512, 768)` by default on CUDA) prevents
         RoPE/attention distribution shift when evaluating at `1024×1024`.
    """
    from .batched_render import atomic_write, build_batched_rope, compute_timestep_modulation, dit_velocity_batch, write_json

    dev = torch.device(device)
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher_dit.eval().requires_grad_(False)
    student_dit.train().requires_grad_(True)
    # Keep text_embedder frozen in BF16 so pre-refined text stays 100% compatible with original encoders!
    student_dit.text_embedder.requires_grad_(False)

    # CRITICAL FIX: promote trainable student weights to FP32 master weights so AdamW updates never underflow BF16 ULP!
    trainable_params: list[nn.Parameter] = []
    for p in student_dit.parameters():
        if p.requires_grad:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            trainable_params.append(p)

    keep_layers: list[int] = [int(i) for i in manifest["keep_layers"]]
    stu_taps = set(range(0, len(keep_layers), 4)) | {len(keep_layers) - 1}
    tea_taps = {keep_layers[i] for i in stu_taps}

    dmd_time_emb = dmd_bundle.get("time_embedding") if dmd_bundle else None
    dmd_ds = dmd_bundle.get("dataspace") if dmd_bundle else None
    is_dmd = dmd_ds is not None
    q_mat = dmd_ds["Q"].to(device=dev, dtype=torch.float32) if is_dmd else None
    step_codes = [float(v) for v in dmd_ds["step_codes"]] if is_dmd else []
    stock_timesteps = (920.0, 820.0, 720.0, 600.0, 480.0, 340.0, 200.0)

    train_resolutions = (
        tuple(int(r) for r in resolutions if int(r) % 16 == 0)
        if resolutions
        else ((384, 512, 768) if (dev.type == "cuda" and resolution >= 384) else (int(resolution),))
    )
    eval_res = int(resolution)
    c = int(teacher_dit.config.latent_channels)
    v_dtype = teacher_dit.video_embedder.weight.dtype

    optim = torch.optim.AdamW(
        trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay, fused=(dev.type == "cuda")
    )

    def _refine_batch(y_4096: torch.Tensor, lengths: list[int], h_g: int, w_g: int) -> torch.Tensor:
        s_max = max(lengths)
        y_trim = y_4096[:, :s_max].to(device=dev, dtype=v_dtype)
        rope_r, _ = build_batched_rope(teacher_dit, h_g, w_g, lengths, dev, v_dtype)
        return teacher_dit.text_embedder(y_trim, rope_r[:, h_g * w_g :])

    # Pre-cache refined empty negative prompt per resolution for high-SNR conditional delta loss
    neg_ref_by_res: dict[int, torch.Tensor] = {}
    if neg_4096 is not None and w_delta > 0.0:
        neg_in = neg_4096.unsqueeze(0) if neg_4096.ndim == 2 else neg_4096
        neg_len = int(neg_in.shape[1])
        with torch.no_grad():
            for r_px in set(train_resolutions) | {eval_res}:
                hg = r_px // 16
                neg_ref_by_res[r_px] = _refine_batch(neg_in, [neg_len], hg, hg).detach()

    @torch.no_grad()
    def _eval_dev() -> dict[str, float]:
        student_dit.eval()
        dev_ids = list(teacher_bank.dev_indices[:32])
        if not dev_ids:
            dev_ids = list(teacher_bank.train_indices[:32])
        ev_gen = torch.Generator(device="cpu").manual_seed(20260808)
        hg = eval_res // 16
        v_mse = v_cos = d_mse = h_mse = 0.0
        n_tot = 0
        for st in range(0, len(dev_ids), batch_size):
            sub = dev_ids[st : st + batch_size]
            bt = teacher_bank.collate(sub, dev)
            lens = [int(x) for x in bt["lengths"].tolist()]
            ref_t = _refine_batch(bt["y"], lens, hg, hg)
            rope, smask = build_batched_rope(teacher_dit, hg, hg, lens, dev, v_dtype)
            noise = torch.randn((len(sub), c, hg, hg), generator=ev_gen, dtype=torch.float32).to(dev)
            if is_dmd and q_mat is not None:
                s_idx = min(2, len(step_codes) - 1)
                x0 = torch.zeros_like(noise)
                for k in range(s_idx):
                    mk, hk = compute_timestep_modulation(teacher_dit, step_codes[k], dev, dmd_time_emb=dmd_time_emb)
                    vk = dit_velocity_batch(teacher_dit, noise + torch.einsum("oc,bchw->bohw", q_mat, x0), ref_t, rope, smask, mk, hk)
                    x0 = noise - vk
                x_t = noise + torch.einsum("oc,bchw->bohw", q_mat, x0)
                t_eval = step_codes[s_idx]
            else:
                x_t = noise
                t_eval = 720.0
            mod, head = compute_timestep_modulation(teacher_dit, t_eval, dev, dmd_time_emb=dmd_time_emb)
            v_tea, t_hids = _dit_forward_with_taps(teacher_dit, x_t, ref_t, rope, smask, mod, head, tea_taps)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                v_stu, s_hids = _dit_forward_with_taps(student_dit, x_t, ref_t, rope, smask, mod, head, stu_taps)
            x0_tea = (noise - v_tea) if is_dmd else v_tea
            x0_stu = (noise - v_stu) if is_dmd else v_stu
            rel = float((x0_stu - x0_tea).square().mean() / x0_tea.square().mean().clamp_min(1e-4))
            cos = float(F.cosine_similarity(x0_stu.reshape(1, -1), x0_tea.reshape(1, -1), dim=-1).item())
            if eval_res in neg_ref_by_res:
                nr = neg_ref_by_res[eval_res].expand(len(sub), -1, -1)
                n_rope, _ = build_batched_rope(teacher_dit, hg, hg, [int(nr.shape[1])] * len(sub), dev, v_dtype)
                v_u = dit_velocity_batch(teacher_dit, x_t, nr, n_rope, None, mod, head)
                dv_t = v_tea - v_u
                d_rel = float((v_stu - v_tea).square().mean() / (dv_t.square().mean() + 0.02 * x0_tea.square().mean() + 1e-4))
            else:
                d_rel = rel
            hl = sum(
                float((s_hids[si].float() - t_hids[keep_layers[si]].float()).square().mean() / t_hids[keep_layers[si]].float().square().mean().clamp_min(1e-4))
                for si in stu_taps
            ) / max(len(stu_taps), 1)
            bw = len(sub)
            v_mse += rel * bw
            v_cos += cos * bw
            d_mse += d_rel * bw
            h_mse += hl * bw
            n_tot += bw
        student_dit.train()
        return {
            "vel_rmse": math.sqrt(v_mse / max(n_tot, 1)),
            "delta_rmse": math.sqrt(d_mse / max(n_tot, 1)),
            "vel_cos": v_cos / max(n_tot, 1),
            "hid_rmse": math.sqrt(h_mse / max(n_tot, 1)),
        }

    manifest_out = {
        **manifest,
        "dmd_spec": str(dmd_bundle.get("dmd_spec", "")) if (is_dmd and dmd_bundle) else "",
        "distill_steps": steps,
        "distill_resolutions": list(train_resolutions),
        "fp32_master": True,
        "conditional_delta": bool(neg_ref_by_res),
    }
    write_json(out_dir / "prune_manifest.json", manifest_out)

    best_path = out_dir / "dit_lite.safetensors"
    ev0 = _eval_dev()
    best_score = 0.5 * ev0["vel_rmse"] + 0.5 * ev0["delta_rmse"]
    best_step = 0
    atomic_write(
        best_path,
        lambda p: save_file(
            {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in student_dit.state_dict().items()},
            str(p),
        ),
    )
    history: list[dict[str, Any]] = [{"step": 0, **ev0}]
    print(
        f"DIT_LITE_DEV step 0: vel_rmse={ev0['vel_rmse']:.4f} delta_rmse={ev0['delta_rmse']:.4f} "
        f"cos={ev0['vel_cos']:.4f} hid_rmse={ev0['hid_rmse']:.4f} "
        f"(layers={len(keep_layers)}/{manifest['orig_layers']}, ffn={manifest['target_ffn_dim']}/{manifest['orig_ffn_dim']}, "
        f"reduction={manifest['param_reduction_frac']*100:.1f}%, dmd={is_dmd}, fp32_master=True, res={list(train_resolutions)})",
        flush=True,
    )

    t0 = time.perf_counter()
    train_ids = list(teacher_bank.train_indices)
    for step in range(1, steps + 1):
        warm = max(1, int(0.05 * steps))
        if step <= warm:
            cur_lr = lr * (step / warm)
        else:
            prog = (step - warm) / max(1, steps - warm)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optim.param_groups:
            pg["lr"] = cur_lr

        cur_res = rng.choice(train_resolutions)
        hg = cur_res // 16
        cur_bs = max(1, batch_size // 2) if cur_res >= 768 else batch_size
        sub = rng.sample(train_ids, k=min(cur_bs, len(train_ids)))
        bt = teacher_bank.collate(sub, dev)
        lens = [int(x) for x in bt["lengths"].tolist()]
        noise = torch.randn((len(sub), c, hg, hg), device=dev, dtype=torch.float32)

        with torch.no_grad():
            ref_t = _refine_batch(bt["y"], lens, hg, hg)
            rope, smask = build_batched_rope(teacher_dit, hg, hg, lens, dev, v_dtype)
            if is_dmd and q_mat is not None:
                s_idx = rng.randrange(len(step_codes))
                x0 = torch.zeros_like(noise)
                for k in range(s_idx):
                    mk, hk = compute_timestep_modulation(teacher_dit, step_codes[k], dev, dmd_time_emb=dmd_time_emb)
                    vk = dit_velocity_batch(teacher_dit, noise + torch.einsum("oc,bchw->bohw", q_mat, x0), ref_t, rope, smask, mk, hk)
                    x0 = noise - vk
                x_t = noise + torch.einsum("oc,bchw->bohw", q_mat, x0)
                t_val = step_codes[s_idx]
            else:
                t_val = rng.choice(stock_timesteps)
                if t_val >= 900.0:
                    x_t = noise
                else:
                    m1000, h1000 = compute_timestep_modulation(teacher_dit, 1000.0, dev)
                    v_init = dit_velocity_batch(teacher_dit, noise, ref_t, rope, smask, m1000, h1000)
                    s_raw = t_val / 1000.0
                    sigma = (5.0 * s_raw) / (1.0 + 4.0 * s_raw)
                    x_t = noise + (sigma - 1.0) * v_init
            mod, head = compute_timestep_modulation(teacher_dit, t_val, dev, dmd_time_emb=dmd_time_emb)
            v_tea, t_hids = _dit_forward_with_taps(teacher_dit, x_t, ref_t, rope, smask, mod, head, tea_taps)
            v_uncond = None
            if cur_res in neg_ref_by_res:
                nr = neg_ref_by_res[cur_res].expand(len(sub), -1, -1)
                n_rope, _ = build_batched_rope(teacher_dit, hg, hg, [int(nr.shape[1])] * len(sub), dev, v_dtype)
                v_uncond = dit_velocity_batch(teacher_dit, x_t, nr, n_rope, None, mod, head)

        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            v_stu, s_hids = _dit_forward_with_taps(
                student_dit, x_t, ref_t, rope, smask, mod, head, stu_taps, checkpoint_layers=(dev.type == "cuda")
            )
            x0_tea = (noise - v_tea) if is_dmd else v_tea
            x0_stu = (noise - v_stu) if is_dmd else v_stu
            vel_rel = (x0_stu - x0_tea).square().mean() / x0_tea.square().mean().clamp_min(1e-4)
            vel_cos = 1.0 - F.cosine_similarity(x0_stu.reshape(1, -1), x0_tea.reshape(1, -1), dim=-1, eps=1e-6).squeeze(0)
            vel_loss = vel_rel + 0.25 * vel_cos
            if v_uncond is not None:
                dv_tea = v_tea - v_uncond
                dv_stu = v_stu - v_uncond
                denom_d = dv_tea.square().mean() + 0.02 * x0_tea.square().mean() + 1e-4
                d_rel = (v_stu - v_tea).square().mean() / denom_d
                d_cos = 1.0 - F.cosine_similarity(dv_stu.reshape(1, -1), dv_tea.reshape(1, -1), dim=-1, eps=1e-6).squeeze(0)
                delta_loss = d_rel + 0.25 * d_cos
            else:
                delta_loss = vel_loss.new_zeros(())
            hid_loss = sum(
                (s_hids[si].float() - t_hids[keep_layers[si]].float()).square().mean()
                / t_hids[keep_layers[si]].float().square().mean().clamp_min(1e-4)
                for si in stu_taps
            ) / max(len(stu_taps), 1)
            loss = w_vel * vel_loss + w_delta * delta_loss + w_hidden * hid_loss

        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip))
        if math.isfinite(gn):
            optim.step()

        if step == 1 or step % 50 == 0 or step == steps:
            print(
                f"[MOSS-DiT-Lite] step {step}/{steps} res={cur_res} loss={float(loss.detach()):.4f} "
                f"vel_rmse={math.sqrt(max(float(vel_rel.detach()), 0.0)):.4f} "
                f"d_loss={float(delta_loss.detach()):.4f} "
                f"hid={float(hid_loss.detach()):.4f} gn={gn:.2f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

        if step % eval_every == 0 or step == steps:
            ev = _eval_dev()
            history.append({"step": step, **ev})
            sc = 0.5 * ev["vel_rmse"] + 0.5 * ev["delta_rmse"]
            if sc < best_score:
                best_score = sc
                best_step = step
                atomic_write(
                    best_path,
                    lambda p: save_file(
                        {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in student_dit.state_dict().items()},
                        str(p),
                    ),
                )
            print(
                f"  DIT_LITE_DEV step {step}: vel_rmse={ev['vel_rmse']:.4f} delta_rmse={ev['delta_rmse']:.4f} "
                f"cos={ev['vel_cos']:.4f} hid_rmse={ev['hid_rmse']:.4f} (best={best_score:.4f}@{best_step})",
                flush=True,
            )
            write_json(out_dir / "history.json", history)

    summary = {
        "manifest": manifest_out,
        "best_step": best_step,
        "best_vel_rmse": best_score,
        "elapsed_seconds": time.perf_counter() - t0,
        "checkpoint": str(best_path),
    }
    write_json(out_dir / "summary.json", summary)
    return summary


@torch.no_grad()
def load_dit_lite_checkpoint(base_dit: nn.Module, lite_dir: Path) -> tuple[nn.Module, dict[str, Any]]:
    """Reshape `base_dit` according to `prune_manifest.json` and load `dit_lite.safetensors`."""
    manifest = json.loads((lite_dir / "prune_manifest.json").read_text(encoding="utf-8"))
    keep_layers = [int(i) for i in manifest["keep_layers"]]
    t_ffn = int(manifest["target_ffn_dim"])
    orig_ffn = int(manifest["orig_ffn_dim"])

    new_layers = nn.ModuleList()
    for orig_idx in keep_layers:
        blk = getattr(base_dit.layers[orig_idx], "_orig_mod", base_dit.layers[orig_idx])
        if t_ffn < orig_ffn:
            ug: nn.Linear = blk.proj["ffn_up_gate"]
            dn: nn.Linear = blk.proj["ffn_down"]
            dev, dt = ug.weight.device, ug.weight.dtype
            blk.proj["ffn_up_gate"] = nn.Linear(ug.in_features, 2 * t_ffn, bias=(ug.bias is not None), device=dev, dtype=dt)
            blk.proj["ffn_down"] = nn.Linear(t_ffn, dn.out_features, bias=(dn.bias is not None), device=dev, dtype=dt)
        new_layers.append(blk)
    base_dit.layers = new_layers

    sd = load_file(str(lite_dir / "dit_lite.safetensors"), device=str(base_dit.video_embedder.weight.device))
    missing, unexpected = base_dit.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in dit_lite.safetensors: {unexpected[:6]}")
    if missing:
        raise RuntimeError(f"Missing keys in dit_lite.safetensors: {missing[:6]}")
    return base_dit, manifest
