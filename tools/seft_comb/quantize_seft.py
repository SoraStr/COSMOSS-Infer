"""SEFT 17-18 Intervention-Aware & Balanced Output-Edit Gauss-Newton Per-Group INT4 Quantization.

Directly adapts SEFT 17-18 (`17-protocol.md`, `18-protocol.md`) to MOSS-Image text encoders:
- `rtn`: Standard per-group symmetric RTN INT4 (`nearest`).
- `seft_jacobian`: Paired-edit residual-squared sensitivity `S_j = E[(d L_edit / d W_j)^2]`.
- `seft_gn`: **SEFT-18 Balanced Output-Edit Gauss-Newton Fisher** via Hutchinson-Rademacher
  probes on paired output deltas `F^GN_j = E_v[(d <v, Delta f> / d W_j)^2]` (+ optional small
  normalized residual tilt `resid_mix`), calibrated on a **strictly 50/50 ZH/EN op-stratified**
  dev quad slice. Protects well-fit EN weights (`r ~ 0`) AND poorly-fit ZH weights symmetrically!
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comb_encoder import LoRALinear, MossCombEncoder

VALID_MIXED_PROFILES = (
    "none",
    "attn_head_int8",
    "attn_bridge_int8",
    "gdn_attn_head_int8",
    "gdn_attn_head_emb_int8",
    "all_int8",
)
VALID_QAT_MODES = ("auto", "lora_ste", "full_ste")


def resolve_embedding_quant_bits(mixed_precision: str = "none") -> int:
    """Resolve target bit-width (4 or 8) for large token embeddings."""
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
    """Resolve target bit-width (16, 8, or 4) for a named Linear module.

    - `keep_readout_fp16=True` holds `readout.*` and `time_adapter.*` in FP16/BF16 (16-bit).
    - `mixed_precision='attn_head_int8'` keeps the 6 Full-Attention `.self_attn.*` layers,
      `pyramid_tap.*`, and top `head_blocks.*` in INT8 (~0.476 GiB @ 0.8B).
    - `mixed_precision='attn_bridge_int8'` (sub-1-GiB GPU profile for 2B + Hadamard INT4!):
      keeps tiny GDN decay gates (`.linear_attn.in_proj_a/b`, <0.13 MiB) in FP16, keeps
      Full-Attn + 5 Anti-Causal Bridges + Pyramid + Bidir Head Attention + `embed_tokens` in INT8,
      and routes 24L MLPs + 18L GDN QKV/Z/O + 4L Bidir FFNs to Hadamard INT4 (~0.95 GiB GPU w/ CPU embed!).
    - `mixed_precision='gdn_attn_head_int8'` additionally keeps all 18 GDN `.linear_attn.*`
      layers (including recurrence decay/step gates `in_proj_a`/`in_proj_b`) in INT8, leaving
      only the 24 SwiGLU MLPs and `embed_tokens` in INT4 (~0.565 GiB @ 0.8B).
    - `mixed_precision='gdn_attn_head_emb_int8'` keeps GDN + Full-Attn + Head + `embed_tokens`
      all in INT8, leaving ONLY the 24 SwiGLU MLPs in INT4 (~1.66 GiB @ 2B).
    - `mixed_precision='all_int8'` keeps every Linear & Embedding in INT8.
    """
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


def select_balanced_calib_quads(
    quads: list[dict[str, Any]],
    target_quads: int = 28,
) -> list[dict[str, Any]]:
    """Select a strictly 50/50 ZH/EN op-stratified slice of dev quads for INT4 calibration.

    Fixes the v1 calibration skew (`dev_quads[:16]` = 12 ZH : 4 EN, 0 EN color_swap/count_b!).
    Round-robins over all available `op_type`s within ZH and EN independently so both languages
    receive equal total representation and maximal op diversity.
    """
    if not quads or target_quads <= 0:
        return []
    by_lang_op: dict[str, dict[str, list[dict[str, Any]]]] = {
        "zh": defaultdict(list),
        "en": defaultdict(list),
    }
    other: list[dict[str, Any]] = []
    for q in quads:
        lang = q.get("lang", "")
        op = str(q.get("op_type", "unknown"))
        if lang in by_lang_op:
            by_lang_op[lang][op].append(q)
        else:
            other.append(q)

    def _round_robin(op_map: dict[str, list[dict[str, Any]]], limit: int) -> list[dict[str, Any]]:
        ops = sorted(op_map.keys())
        cursors = {op: 0 for op in ops}
        picked: list[dict[str, Any]] = []
        while len(picked) < limit:
            progressed = False
            for op in ops:
                if len(picked) >= limit:
                    break
                idx = cursors[op]
                if idx < len(op_map[op]):
                    picked.append(op_map[op][idx])
                    cursors[op] = idx + 1
                    progressed = True
            if not progressed:
                break
        return picked

    avail_zh = sum(len(v) for v in by_lang_op["zh"].values())
    avail_en = sum(len(v) for v in by_lang_op["en"].values())
    if avail_zh == 0 and avail_en == 0:
        return list(other[:target_quads])

    half = target_quads // 2
    n_zh = min(half, avail_zh)
    n_en = min(target_quads - n_zh, avail_en)
    # Re-balance if one side had fewer than half
    if n_zh + n_en < target_quads:
        extra_zh = min(target_quads - n_zh - n_en, avail_zh - n_zh)
        n_zh += extra_zh
        extra_en = min(target_quads - n_zh - n_en, avail_en - n_en)
        n_en += extra_en

    picked_zh = _round_robin(by_lang_op["zh"], n_zh)
    picked_en = _round_robin(by_lang_op["en"], n_en)
    # Interleave ZH and EN so every mini-batch of 4 quads is itself 2 ZH + 2 EN!
    out: list[dict[str, Any]] = []
    for i in range(max(len(picked_zh), len(picked_en))):
        if i < len(picked_zh):
            out.append(picked_zh[i])
        if i < len(picked_en):
            out.append(picked_en[i])
    return out


@torch.no_grad()
def merge_all_lora_inplace(module: nn.Module) -> int:
    """Fold every LoRALinear (and v8 NeurogenesisMLP) into plain nn.Linear before INT4 quantization."""
    from .neurogenesis_v8 import NeurogenesisMLP

    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            setattr(module, name, child.merged_linear())
            count += 1
        elif isinstance(child, NeurogenesisMLP):
            setattr(module, name, child.to_standard_mlp())
            count += 1
        else:
            count += merge_all_lora_inplace(child)
    return count


def quantize_tensor_rtn(
    weight: torch.Tensor, group_size: int = 64, *, bits: int = 4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric signed per-group RTN quantization (`bits=4` -> [-7,7], `bits=8` -> [-127,127]).

    Returns:
      - q_int8: int8 tensor in [-qmax, qmax] of same shape as weight
      - scales: fp16 scales of shape [out, num_groups]
      - dequant: float32 reconstructed weight of same shape
    """
    if bits not in (4, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")
    qmax = (1 << (bits - 1)) - 1  # 7 for INT4, 127 for INT8
    w = weight.detach().float()
    orig_shape = w.shape
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        # Fallback: quantize along flattened last dim padded to group_size
        return _quantize_fallback(w, group_size, qmax=qmax)

    rows, cols = w.shape
    ng = cols // group_size
    wg = w.view(rows, ng, group_size)
    peak = wg.abs().amax(dim=-1, keepdim=True)
    scale = (peak / float(qmax)).clamp_min(1e-7).half()
    q = (wg / scale.float()).round().clamp(-qmax, qmax).to(torch.int8)
    deq = (q.float() * scale.float()).view(orig_shape)
    return q.view(orig_shape), scale.squeeze(-1), deq


def quantize_tensor_int4_rtn(
    weight: torch.Tensor, group_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric signed INT4 [-7, 7] per-group RTN quantization."""
    return quantize_tensor_rtn(weight, group_size=group_size, bits=4)


def _quantize_fallback(w: torch.Tensor, group_size: int, *, qmax: int = 7):
    flat = w.reshape(-1)
    pad = (-flat.numel()) % group_size
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    wg = flat.view(-1, group_size)
    scale = (wg.abs().amax(dim=-1, keepdim=True) / float(qmax)).clamp_min(1e-7).half()
    q = (wg / scale.float()).round().clamp(-qmax, qmax).to(torch.int8)
    deq = (q.float() * scale.float()).reshape(-1)[: w.numel()].view(w.shape)
    return q.reshape(-1)[: w.numel()].view(w.shape), scale.squeeze(-1), deq


def quantize_tensor_seft(
    weight: torch.Tensor,
    sensitivity: torch.Tensor,
    group_size: int = 64,
    *,
    bits: int = 4,
    alpha_grid: tuple[float, ...] = (0.92, 0.96, 1.00),
    coord_rounds: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SEFT 17-18 Intervention-Aware per-group INT4/INT8 quantization.

    1. Optimal scale clipping per group minimizing sensitivity-weighted quadratic error
       sum_i S_i * (W_i - deq(W_i))^2 (protects high-edit-Jacobian weights from clipping/rounding!).
    2. Coordinate-descent floor/ceil refinement on group scale + rounding sign bias so
       paired-edit sensitivity error is minimized with zero extra bits stored!
    """
    if bits not in (4, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")
    qmax = (1 << (bits - 1)) - 1
    w = weight.detach().float()
    s = sensitivity.detach().float().nan_to_num(nan=1.0, posinf=65504.0, neginf=1e-12).clamp(1e-12, 1e6)
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        return quantize_tensor_rtn(w, group_size, bits=bits)

    rows, cols = w.shape
    ng = cols // group_size
    wg = w.view(rows, ng, group_size)
    sg = s.view(rows, ng, group_size)

    peak = wg.abs().amax(dim=-1, keepdim=True)  # [R, G, 1]
    best_err = torch.full((rows, ng), float("inf"), device=w.device, dtype=torch.float32)
    best_scale = (peak / float(qmax)).clamp_min(1e-7).half()
    best_q = torch.zeros_like(wg, dtype=torch.int8)

    # Search clipped scales (SEFT-17 weighted Jacobian error minimization)
    for alpha in alpha_grid:
        sc = ((peak * alpha) / float(qmax)).clamp_min(1e-7).half()
        sc_f = sc.float()
        q = (wg / sc_f).round().clamp(-qmax, qmax).to(torch.int8)
        err = (sg * (wg - q.float() * sc_f).square()).sum(dim=-1)  # [R, G]
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better.unsqueeze(-1), sc, best_scale)
        best_q = torch.where(better.unsqueeze(-1), q, best_q)

    # Coordinate refinement of scale given fixed sensitivity-weighted integer assignments
    for _ in range(coord_rounds):
        qf = best_q.float()
        num = (sg * wg * qf).sum(dim=-1, keepdim=True)
        den = (sg * qf.square()).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        cand_sc = (num / den).abs().clamp_min(1e-7).half()
        cand_q = (wg / cand_sc.float()).round().clamp(-qmax, qmax).to(torch.int8)
        cand_err = (sg * (wg - cand_q.float() * cand_sc.float()).square()).sum(dim=-1)
        better = cand_err < best_err
        best_err = torch.where(better, cand_err, best_err)
        best_scale = torch.where(better.unsqueeze(-1), cand_sc, best_scale)
        best_q = torch.where(better.unsqueeze(-1), cand_q, best_q)

    deq = (best_q.float() * best_scale.float()).view(rows, cols)
    return best_q.view(rows, cols), best_scale.squeeze(-1), deq


def quantize_tensor_int4_seft(
    weight: torch.Tensor,
    sensitivity: torch.Tensor,
    group_size: int = 64,
    *,
    alpha_grid: tuple[float, ...] = (0.92, 0.96, 1.00),
    coord_rounds: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SEFT 17-18 Intervention-Aware INT4 Quantization."""
    return quantize_tensor_seft(
        weight,
        sensitivity,
        group_size=group_size,
        bits=4,
        alpha_grid=alpha_grid,
        coord_rounds=coord_rounds,
    )


def collect_paired_edit_sensitivities(
    model: MossCombEncoder,
    calib_batches: list[dict[str, torch.Tensor]],
    dit_readout=None,
    *,
    num_loops: int = 4,
) -> dict[str, torch.Tensor]:
    """Compute diagonal paired-edit Fisher/Jacobian sensitivity E[(d L_edit / d W)^2]
    on calibration quads `(s1_0, s1_1, s2_0, s2_1)` for all linear weights.
    """
    # Merge LoRA BEFORE measuring sensitivities so keys match post-merge nn.Linear weights 1-to-1!
    merge_all_lora_inplace(model)
    model.eval()
    # Temporarily enable gradients on all Linear weights to accumulate squared edit gradients
    linear_params: dict[str, nn.Parameter] = {}
    orig_req: dict[str, bool] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            pname = f"{name}.weight"
            orig_req[pname] = mod.weight.requires_grad
            mod.weight.requires_grad_(True)
            linear_params[pname] = mod.weight

    accum = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in linear_params.items()}
    n_batches = 0
    dev_type = next(model.parameters()).device.type

    # Explicit enable_grad + autocast because caller (_encode_student_for_rows) runs under @torch.no_grad()
    # and backbone weights are BF16 while head weights are FP32.
    with torch.enable_grad():
        for batch in calib_batches:
            model.zero_grad(set_to_none=True)
            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                out = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["role_ids"],
                    num_loops=num_loops if model.cfg.is_looped else None,
                )
            pred = out["pred"].float()
            y = batch["y"].float()
            if dit_readout is not None:
                vmask = batch["attention_mask"]
                with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                    pred = dit_readout.refine(pred, valid_mask=vmask).float()
                    with torch.no_grad():
                        y = dit_readout.refine(y, valid_mask=vmask).float()

            # Paired edit delta loss across consecutive pairs (2i, 2i+1)
            b = pred.shape[0]
            pairs = b // 2
            lens = batch["lengths"]
            loss_terms = []
            for i in range(pairs):
                n0, n1 = int(lens[2 * i]), int(lens[2 * i + 1])
                # Compare exact 7-token suffix edit deltas + pooled body edit delta
                p_d_suf = pred[2 * i + 1, n1 - 7 : n1] - pred[2 * i, n0 - 7 : n0]
                y_d_suf = y[2 * i + 1, n1 - 7 : n1] - y[2 * i, n0 - 7 : n0]
                p_d_body = pred[2 * i + 1, 3 : n1 - 7].mean(0) - pred[2 * i, 3 : n0 - 7].mean(0)
                y_d_body = y[2 * i + 1, 3 : n1 - 7].mean(0) - y[2 * i, 3 : n0 - 7].mean(0)
                loss_terms.append(
                    (p_d_suf - y_d_suf).square().mean() + (p_d_body - y_d_body).square().mean()
                )
            loss = sum(loss_terms) / max(len(loss_terms), 1)
            loss.backward()

            for k, p in linear_params.items():
                if p.grad is not None:
                    accum[k].add_(p.grad.detach().float().square())
            n_batches += 1

    model.zero_grad(set_to_none=True)
    for k, p in linear_params.items():
        p.requires_grad_(orig_req[k])
        accum[k].div_(max(n_batches, 1))
    return accum


def collect_output_edit_gn_sensitivities(
    model: MossCombEncoder,
    calib_batches: list[dict[str, torch.Tensor]],
    dit_readout=None,
    *,
    num_loops: int = 4,
    num_probes: int = 2,
    resid_mix: float = 0.10,
    iso_floor: float = 0.25,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """SEFT-18 Theorem-5 Full-Token + Output-Edit Balanced Gauss-Newton Fisher sensitivity.

    Fixes both Round-1 residual skew AND Round-2 Null-Space Clipping Catastrophe (Theorem 5):
      1. `F^tok_j`: Unpooled full-token Hutchinson-Rademacher Gauss-Newton over EVERY valid token
         position `pred * valid_mask[..., None]` -> protects spatial/placement weights that lie in
         the null space of bag-of-words mean-pooling!
      2. `F^edit_j`: Paired output-edit Hutchinson-Rademacher Gauss-Newton over `(Delta suffix, Delta body)`.
      3. Scale-normalized combination with isotropic spectral floor `iso_floor` (default `0.25`):
             S_j = 0.5 * norm(F^tok_j) + 0.5 * norm(F^edit_j) + iso_floor (+ resid_mix * norm(S^resid_j))
         Guarantees strictly positive protection for zero-residual oracle weights AND uncalibrated
         spatial/positional directions!
    """
    merge_all_lora_inplace(model)
    model.eval()
    linear_params: dict[str, nn.Parameter] = {}
    orig_req: dict[str, bool] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            pname = f"{name}.weight"
            orig_req[pname] = mod.weight.requires_grad
            mod.weight.requires_grad_(True)
            linear_params[pname] = mod.weight

    tok_accum = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in linear_params.items()}
    edit_accum = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in linear_params.items()}
    res_accum = (
        {k: torch.zeros_like(p, dtype=torch.float32) for k, p in linear_params.items()}
        if resid_mix > 0.0
        else None
    )
    n_batches = 0
    dev = next(model.parameters()).device
    dev_type = dev.type
    gen = torch.Generator(device="cpu").manual_seed(seed)

    with torch.enable_grad():
        for batch in calib_batches:
            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                out = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["role_ids"],
                    num_loops=num_loops if model.cfg.is_looped else None,
                )
            pred = out["pred"].float()
            y = batch["y"].float()
            vmask = batch["attention_mask"].bool()
            if dit_readout is not None:
                with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                    pred = dit_readout.refine(pred, valid_mask=vmask).float()
                    with torch.no_grad():
                        y = dit_readout.refine(y, valid_mask=vmask).float()

            b = pred.shape[0]
            pairs = b // 2
            lens = batch["lengths"]
            p_suf_list, p_body_list = [], []
            y_suf_list, y_body_list = [], []
            for i in range(pairs):
                n0, n1 = int(lens[2 * i]), int(lens[2 * i + 1])
                p_suf_list.append(pred[2 * i + 1, n1 - 7 : n1] - pred[2 * i, n0 - 7 : n0])
                p_body_list.append(pred[2 * i + 1, 3 : n1 - 7].mean(0) - pred[2 * i, 3 : n0 - 7].mean(0))
                y_suf_list.append(y[2 * i + 1, n1 - 7 : n1] - y[2 * i, n0 - 7 : n0])
                y_body_list.append(y[2 * i + 1, 3 : n1 - 7].mean(0) - y[2 * i, 3 : n0 - 7].mean(0))

            p_suf = torch.stack(p_suf_list, dim=0)    # [P, 7, D]
            p_body = torch.stack(p_body_list, dim=0)  # [P, D]
            suf_norm = (p_suf.shape[1] * p_suf.shape[2]) ** 0.5
            body_norm = p_body.shape[1] ** 0.5
            vm_f = vmask.unsqueeze(-1).float()
            tok_norm = (vm_f.sum() * pred.shape[-1]).clamp_min(1.0).sqrt()

            total_passes = 2 * num_probes + (1 if resid_mix > 0.0 else 0)
            pass_i = 0

            # 1. Unpooled Full-Token Gauss-Newton probes (protects spatial & positional weights!)
            for _ in range(num_probes):
                pass_i += 1
                model.zero_grad(set_to_none=True)
                v_tok = (
                    torch.randint(0, 2, pred.shape, generator=gen, dtype=torch.int8)
                    .to(dev, dtype=torch.float32)
                    .mul_(2.0)
                    .sub_(1.0)
                ) * vm_f
                proj_tok = (pred * v_tok).sum() / tok_norm
                proj_tok.backward(retain_graph=(pass_i < total_passes))
                for k, p in linear_params.items():
                    if p.grad is not None:
                        tok_accum[k].add_(p.grad.detach().float().square(), alpha=1.0 / max(num_probes, 1))

            # 2. Paired Output-Edit Gauss-Newton probes (protects compositional edit sensitivity!)
            for _ in range(num_probes):
                pass_i += 1
                model.zero_grad(set_to_none=True)
                v_suf = (
                    torch.randint(0, 2, p_suf.shape, generator=gen, dtype=torch.int8)
                    .to(dev, dtype=torch.float32)
                    .mul_(2.0)
                    .sub_(1.0)
                )
                v_body = (
                    torch.randint(0, 2, p_body.shape, generator=gen, dtype=torch.int8)
                    .to(dev, dtype=torch.float32)
                    .mul_(2.0)
                    .sub_(1.0)
                )
                proj = ((p_suf * v_suf).sum() / suf_norm + (p_body * v_body).sum() / body_norm) / max(pairs, 1)
                proj.backward(retain_graph=(pass_i < total_passes))
                for k, p in linear_params.items():
                    if p.grad is not None:
                        edit_accum[k].add_(p.grad.detach().float().square(), alpha=1.0 / max(num_probes, 1))

            # 3. Optional small residual-squared tilt
            if resid_mix > 0.0 and res_accum is not None:
                model.zero_grad(set_to_none=True)
                y_suf = torch.stack(y_suf_list, dim=0)
                y_body = torch.stack(y_body_list, dim=0)
                res_loss = (p_suf - y_suf).square().mean() + (p_body - y_body).square().mean()
                res_loss.backward()
                for k, p in linear_params.items():
                    if p.grad is not None:
                        res_accum[k].add_(p.grad.detach().float().square())

            n_batches += 1

    model.zero_grad(set_to_none=True)
    combined: dict[str, torch.Tensor] = {}

    def _norm_unit(t: torch.Tensor) -> torch.Tensor:
        m = float(t.mean().item())
        return t / m if m > 1e-18 else torch.zeros_like(t)

    for k, p in linear_params.items():
        p.requires_grad_(orig_req[k])
        f_tok = _norm_unit(tok_accum[k].div_(max(n_batches, 1)))
        f_edit = _norm_unit(edit_accum[k].div_(max(n_batches, 1)))
        s_mat = 0.5 * f_tok + 0.5 * f_edit + float(iso_floor)
        if resid_mix > 0.0 and res_accum is not None:
            f_res = _norm_unit(res_accum[k].div_(max(n_batches, 1)))
            s_mat = s_mat + float(resid_mix) * f_res
        combined[k] = s_mat
    del tok_accum, edit_accum, res_accum
    return combined


@torch.no_grad()
def calibrate_and_apply_awq_mlp_smoothing(
    model: MossCombEncoder,
    calib_batches: list[dict[str, torch.Tensor]],
    *,
    group_size: int = 64,
    bits: int = 4,
    alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.40, 0.55, 0.70, 0.85),
    max_sample_tokens: int = 512,
    num_loops: int = 4,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Zero-Training, Zero-Forgetting AWQ / SmoothQuant Activation-Aware Channel Smoothing
    for all 24 Qwen3.5 SwiGLU MLP blocks (exact mathematical identity BEFORE quantization!).

    Folds optimal per-channel scales `s_in` and `s_mid` directly into existing weights with
    ZERO extra runtime ops, ZERO extra parameters, and ZERO rare-subspace gradient drift:
      1. `post_attention_layernorm` (OffsetRMSNorm gain `1+w` -> `(1+w)/s_in - 1`) +
         `gate_proj` & `up_proj` columns (`W * s_in[None, :]`).
      2. `up_proj` rows (`W / s_mid[:, None]`, 100% invariant under per-row group quant!) +
         `down_proj` columns (`W * s_mid[None, :]`).
    Returns `(awq_scales_dict, stats)` so `export_mlx.py --awq-scales` reproduces bit-for-bit!
    """
    merge_all_lora_inplace(model)
    model.eval()
    layers = getattr(model.backbone, "layers", None)
    if layers is None:
        return {}, {"layers_smoothed": 0, "mean_in_mse_ratio": 1.0, "mean_mid_mse_ratio": 1.0}

    dev = next(model.parameters()).device
    dev_type = dev.type

    # Collect per-channel mean-abs activations + small token reservoir for exact AWQ MSE search
    in_sum: dict[int, torch.Tensor] = {}
    in_cnt: dict[int, int] = {}
    in_samples: dict[int, list[torch.Tensor]] = {}
    mid_sum: dict[int, torch.Tensor] = {}
    mid_cnt: dict[int, int] = {}
    mid_samples: dict[int, list[torch.Tensor]] = {}
    valid_mask_holder: list[torch.Tensor | None] = [None]

    def _get_sub(mod, name: str):
        if isinstance(mod, nn.ModuleDict):
            return mod[name] if name in mod else None
        return getattr(mod, name, None)

    hooks = []
    eligible_layers: list[int] = []
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        gp = _get_sub(mlp, "gate_proj")
        up = _get_sub(mlp, "up_proj")
        dp = _get_sub(mlp, "down_proj")
        if not (isinstance(gp, nn.Linear) and isinstance(dp, nn.Linear)):
            continue
        eligible_layers.append(idx)

        def _make_in_hook(li: int):
            def _hook(_mod, inp):
                x = inp[0].detach().float()
                vm = valid_mask_holder[0]
                flat = x[vm] if (vm is not None and vm.shape == x.shape[:2]) else x.reshape(-1, x.shape[-1])
                if flat.numel() == 0:
                    return
                s = flat.abs().sum(dim=0).cpu()
                in_sum[li] = s if li not in in_sum else (in_sum[li] + s)
                in_cnt[li] = in_cnt.get(li, 0) + flat.shape[0]
                cur_n = sum(t.shape[0] for t in in_samples.get(li, []))
                if cur_n < max_sample_tokens:
                    take = min(max_sample_tokens - cur_n, flat.shape[0])
                    in_samples.setdefault(li, []).append(flat[:take].cpu())

            return _hook

        def _make_mid_hook(li: int):
            def _hook(_mod, inp):
                x = inp[0].detach().float()
                vm = valid_mask_holder[0]
                flat = x[vm] if (vm is not None and vm.shape == x.shape[:2]) else x.reshape(-1, x.shape[-1])
                if flat.numel() == 0:
                    return
                s = flat.abs().sum(dim=0).cpu()
                mid_sum[li] = s if li not in mid_sum else (mid_sum[li] + s)
                mid_cnt[li] = mid_cnt.get(li, 0) + flat.shape[0]
                cur_n = sum(t.shape[0] for t in mid_samples.get(li, []))
                if cur_n < max_sample_tokens:
                    take = min(max_sample_tokens - cur_n, flat.shape[0])
                    mid_samples.setdefault(li, []).append(flat[:take].cpu())

            return _hook

        hooks.append(gp.register_forward_pre_hook(_make_in_hook(idx)))
        if isinstance(up, nn.Linear):
            hooks.append(dp.register_forward_pre_hook(_make_mid_hook(idx)))

    try:
        for batch in calib_batches:
            valid_mask_holder[0] = batch["attention_mask"].bool()
            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["role_ids"],
                    num_loops=num_loops if model.cfg.is_looped else None,
                )
    finally:
        for hdl in hooks:
            hdl.remove()

    def _geom_norm(s: torch.Tensor) -> torch.Tensor:
        s = s.clamp(0.15, 6.0)
        return (s / s.log().mean().exp()).clamp(0.15, 6.0)

    def _is_offset_rmsnorm(norm_mod: nn.Module) -> bool:
        cls_name = type(norm_mod).__name__
        if "Qwen3_5" in cls_name or "Offset" in cls_name:
            return True
        if hasattr(norm_mod, "weight"):
            # Qwen3.5 zero-centered RMSNorm weights live around 0.0; standard RMSNorm around 1.0
            return float(norm_mod.weight.detach().float().mean().item()) < 0.5
        return False

    awq_scales: dict[str, torch.Tensor] = {}
    in_ratios: list[float] = []
    mid_ratios: list[float] = []

    for idx in eligible_layers:
        layer = layers[idx]
        mlp = layer.mlp
        gp = _get_sub(mlp, "gate_proj")
        up = _get_sub(mlp, "up_proj")
        dp = _get_sub(mlp, "down_proj")
        norm = getattr(layer, "post_attention_layernorm", None)

        # 1. Input smoothing (post_attention_layernorm -> gate_proj & up_proj)
        if norm is not None and hasattr(norm, "weight") and idx in in_sum and in_samples.get(idx):
            act_in = (in_sum[idx] / max(in_cnt[idx], 1)).to(dev).clamp_min(1e-5)
            x_s = torch.cat(in_samples[idx], dim=0).to(dev)
            w_g = gp.weight.detach().float()
            w_u = up.weight.detach().float() if isinstance(up, nn.Linear) else None
            w_max = w_g.abs().amax(dim=0)
            if w_u is not None:
                w_max = torch.maximum(w_max, w_u.abs().amax(dim=0))
            w_max = w_max.clamp_min(1e-5)

            ref_g = x_s @ w_g.T
            ref_u = (x_s @ w_u.T) if w_u is not None else None
            base_err = float("inf")
            best_err = float("inf")
            best_s_in = torch.ones_like(act_in)

            for alpha in alpha_grid:
                if alpha == 0.0:
                    s_cand = torch.ones_like(act_in)
                else:
                    s_cand = _geom_norm(act_in.pow(alpha) / w_max.pow(1.0 - alpha))
                x_scaled = x_s / s_cand[None, :]
                _, _, dq_g = quantize_tensor_rtn(w_g * s_cand[None, :], group_size=group_size, bits=bits)
                err = float((x_scaled @ dq_g.T - ref_g).square().mean().item())
                if w_u is not None and ref_u is not None:
                    _, _, dq_u = quantize_tensor_rtn(w_u * s_cand[None, :], group_size=group_size, bits=bits)
                    err += float((x_scaled @ dq_u.T - ref_u).square().mean().item())
                if alpha == 0.0:
                    base_err = max(err, 1e-12)
                if err < best_err:
                    best_err = err
                    best_s_in = s_cand

            # Fold exact mathematical identity: norm_gain' = norm_gain / s_in, W' = W * s_in
            nw = norm.weight.detach().float()
            if _is_offset_rmsnorm(norm):
                norm.weight.copy_(((1.0 + nw) / best_s_in - 1.0).to(norm.weight.dtype))
            else:
                norm.weight.copy_((nw / best_s_in).to(norm.weight.dtype))
            gp.weight.copy_((w_g * best_s_in[None, :]).to(gp.weight.dtype))
            if w_u is not None:
                up.weight.copy_((w_u * best_s_in[None, :]).to(up.weight.dtype))
            awq_scales[f"backbone.layers.{idx}.s_in"] = best_s_in.detach().cpu().float().contiguous()
            in_ratios.append(best_err / base_err)

        # 2. Intermediate SwiGLU smoothing (up_proj rows -> down_proj cols; 100% invariant for up_proj!)
        if isinstance(up, nn.Linear) and idx in mid_sum and mid_samples.get(idx):
            act_mid = (mid_sum[idx] / max(mid_cnt[idx], 1)).to(dev).clamp_min(1e-5)
            x_m = torch.cat(mid_samples[idx], dim=0).to(dev)
            w_d = dp.weight.detach().float()
            w_d_max = w_d.abs().amax(dim=0).clamp_min(1e-5)
            ref_d = x_m @ w_d.T
            base_err = float("inf")
            best_err = float("inf")
            best_s_mid = torch.ones_like(act_mid)

            for alpha in alpha_grid:
                if alpha == 0.0:
                    s_cand = torch.ones_like(act_mid)
                else:
                    s_cand = _geom_norm(act_mid.pow(alpha) / w_d_max.pow(1.0 - alpha))
                x_scaled = x_m / s_cand[None, :]
                _, _, dq_d = quantize_tensor_rtn(w_d * s_cand[None, :], group_size=group_size, bits=bits)
                err = float((x_scaled @ dq_d.T - ref_d).square().mean().item())
                if alpha == 0.0:
                    base_err = max(err, 1e-12)
                if err < best_err:
                    best_err = err
                    best_s_mid = s_cand

            up.weight.copy_((up.weight.detach().float() / best_s_mid[:, None]).to(up.weight.dtype))
            dp.weight.copy_((w_d * best_s_mid[None, :]).to(dp.weight.dtype))
            awq_scales[f"backbone.layers.{idx}.s_mid"] = best_s_mid.detach().cpu().float().contiguous()
            mid_ratios.append(best_err / base_err)

    stats = {
        "layers_smoothed": len(eligible_layers),
        "in_folded": len(in_ratios),
        "mid_folded": len(mid_ratios),
        "mean_in_mse_ratio": sum(in_ratios) / max(len(in_ratios), 1),
        "mean_mid_mse_ratio": sum(mid_ratios) / max(len(mid_ratios), 1),
    }
    return awq_scales, stats


# ---------------------------------------------------------------------------
# v6 Innovation 4: Zero-Training, Zero-Calibration Orthogonal Hadamard INT4 MLP
# Exact involution T(z) = (z * s) @ H_B so T(W) @ T(x)^T == W @ x identically!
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


def resolve_hadamard_block_size(in_features: int, requested_block: int = 256) -> int:
    """Return the largest power-of-2 block size <= requested_block that divides in_features."""
    if requested_block <= 0 or (requested_block & (requested_block - 1)) != 0:
        raise ValueError(f"requested_block must be a positive power of 2, got {requested_block}")
    b = requested_block
    while b > 1 and (in_features % b != 0):
        b //= 2
    return b


def make_hadamard_signs_list(mod_path: str, in_features: int, seed: int = 202606) -> list[float]:
    """Cross-framework deterministic +/-1 signs derived purely from stdlib SHA-256.
    Produces bit-identical sign vectors in PyTorch (Colab) and NumPy/MLX (Apple Silicon)!
    """
    out: list[float] = []
    ctr = 0
    while len(out) < in_features:
        digest = hashlib.sha256(f"hadamard:{seed}:{mod_path}:{in_features}:{ctr}".encode("utf-8")).digest()
        for byte in digest:
            for bit in range(8):
                out.append(1.0 if ((byte >> bit) & 1) else -1.0)
                if len(out) >= in_features:
                    break
            if len(out) >= in_features:
                break
        ctr += 1
    return out


def build_hadamard_matrix(block_size: int, *, device: torch.device | str = "cpu") -> torch.Tensor:
    """Build orthonormal symmetric Sylvester Walsh-Hadamard matrix H_B (H_B @ H_B == I_B)."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < block_size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(float(block_size))
    return h.to(device=device)


def hadamard_transform_last_dim(
    x: torch.Tensor, h_mat: torch.Tensor, signs: torch.Tensor
) -> torch.Tensor:
    """Apply exact orthogonal involution T(x) = (x * signs) @ (I x H_B) along last dim."""
    b = h_mat.shape[0]
    orig_shape = x.shape
    xf = x.float() * signs.to(device=x.device, dtype=torch.float32)
    xb = xf.reshape(-1, orig_shape[-1] // b, b)
    yb = torch.matmul(xb, h_mat.to(device=x.device, dtype=torch.float32))
    return yb.reshape(orig_shape)


class HadamardRotatedLinear(nn.Linear):
    """Orthogonal Block Hadamard-Rotated Linear (subclasses nn.Linear for seamless INT4 quant!).

    Pre-rotates weight offline by T(W) = (W * s) @ (I x H_B) and rotates input online by the
    exact same orthogonal involution T(x):
        (W_rot) @ (T(x))^T == W @ x  (exact <1e-5 identity before quantization!)
    Spreads heavy-tailed SwiGLU activation & weight outliers uniformly across B=256 channels
    (4 group-64 quantization blocks) with ZERO calibration data and ZERO forgetting!
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        mod_path: str,
        block_size: int = 256,
        seed: int = 202606,
    ):
        super().__init__(
            base.in_features,
            base.out_features,
            bias=(base.bias is not None),
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        eff_b = resolve_hadamard_block_size(base.in_features, block_size)
        self.hadamard_block = eff_b
        self.hadamard_seed = int(seed)
        self.mod_path = mod_path
        h_mat = build_hadamard_matrix(eff_b, device=base.weight.device)
        signs = torch.tensor(
            make_hadamard_signs_list(mod_path, base.in_features, seed=seed),
            device=base.weight.device,
            dtype=torch.float32,
        )
        self.register_buffer("hadamard_mat", h_mat, persistent=False)
        self.register_buffer("hadamard_signs", signs, persistent=False)
        with torch.no_grad():
            w_rot = hadamard_transform_last_dim(base.weight.detach().float(), h_mat, signs)
            self.weight.copy_(w_rot.to(base.weight.dtype))
            if base.bias is not None and self.bias is not None:
                self.bias.copy_(base.bias.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = hadamard_transform_last_dim(x, self.hadamard_mat, self.hadamard_signs).to(x.dtype)
        return F.linear(x_rot, self.weight, self.bias)


@torch.no_grad()
def apply_hadamard_mlp_rotation(
    model: MossCombEncoder,
    *,
    block_size: int = 256,
    seed: int = 202606,
    group_size: int = 64,
    keep_readout_fp16: bool = True,
    mixed_precision: str = "gdn_attn_head_emb_int8",
) -> dict[str, Any]:
    """Merge LoRA and wrap all INT4-targeted SwiGLU MLP projections in `HadamardRotatedLinear`.

    Zero calibration batches required, zero training steps, exact mathematical identity before
    quantization, and compatible with standard `apply_fake_int4_quantization(..., method='rtn')`!
    """
    merged = merge_all_lora_inplace(model)
    rotated: list[str] = []
    block_sizes_used: set[int] = set()

    for name, mod in list(model.named_modules()):
        clean = name.replace("._orig_mod.", ".")
        if not isinstance(mod, nn.Linear) or isinstance(mod, HadamardRotatedLinear):
            continue
        if not clean.endswith(HADAMARD_MLP_SUFFIXES):
            continue
        bits = resolve_module_quant_bits(
            clean, keep_readout_fp16=keep_readout_fp16, mixed_precision=mixed_precision
        )
        if bits != 4 or (mod.in_features % group_size != 0):
            continue
        eff_b = resolve_hadamard_block_size(mod.in_features, block_size)
        if eff_b < 2:
            continue
        rot_mod = HadamardRotatedLinear(mod, mod_path=clean, block_size=eff_b, seed=seed)
        _set_module_by_name(model, name, rot_mod)
        rotated.append(clean)
        block_sizes_used.add(eff_b)

    return {
        "merged_lora": merged,
        "rotated_layers": len(rotated),
        "block_size": block_size,
        "effective_blocks": sorted(block_sizes_used),
        "seed": seed,
        "rotated_modules": sorted(rotated),
    }


@torch.no_grad()
def apply_fake_int4_quantization(
    model: MossCombEncoder,
    *,
    method: str = "rtn",
    sensitivities: dict[str, torch.Tensor] | None = None,
    group_size: int = 64,
    quantize_embeddings: bool = True,
    keep_readout_fp16: bool = True,
    mixed_precision: str = "none",
) -> dict[str, Any]:
    """Quantize model weights in-place to exact INT4 / mixed INT4+INT8 dequantized values
    (for bit-accurate GPU eval) and report exact packed byte footprint!

    - `keep_readout_fp16=True` preserves the tiny direct-to-4096d `readout.*` projection in FP16
      (+18 MiB @ 0.8B) to avoid weight error directly at the MOSS DiT interface.
    - `mixed_precision='attn_head_int8'` upgrades the 6 Full-Attention `.self_attn.*` layers,
      `pyramid_tap.*`, and top `head_blocks.*` to per-group symmetric INT8 (`[-127, 127]`, +30 MiB)
      while keeping all 18 GDN layers, 24 MLPs, and `embed_tokens` in INT4.
    """
    if method not in ("rtn", "seft_jacobian", "seft_gn"):
        raise ValueError(f"Unknown INT4 method: {method}")
    if method in ("seft_jacobian", "seft_gn") and sensitivities is None:
        raise ValueError(f"{method} requires sensitivities dict")
    if mixed_precision not in VALID_MIXED_PROFILES:
        raise ValueError(f"Unknown mixed_precision: {mixed_precision}")

    merged = merge_all_lora_inplace(model)
    total_q_bytes = 0
    total_fp_bytes = 0
    quantized_layers = 0
    int4_layers = 0
    int8_layers = 0
    fp16_kept_layers = 0
    rel_weight_errs = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            bits = resolve_module_quant_bits(
                name, keep_readout_fp16=keep_readout_fp16, mixed_precision=mixed_precision
            )
            if bits == 16:
                total_fp_bytes += mod.weight.numel() * 2
                if mod.bias is not None:
                    total_fp_bytes += mod.bias.numel() * 2
                fp16_kept_layers += 1
                continue
            w_orig = mod.weight.detach().float().clone()
            pname = f"{name}.weight"
            if method in ("seft_jacobian", "seft_gn") and pname in sensitivities:
                q, sc, deq = quantize_tensor_seft(
                    w_orig, sensitivities[pname], group_size, bits=bits
                )
            else:
                q, sc, deq = quantize_tensor_rtn(w_orig, group_size, bits=bits)
            mod.weight.copy_(deq.to(mod.weight.dtype))
            err = float((deq - w_orig).norm() / w_orig.norm().clamp_min(1e-8))
            rel_weight_errs.append(err)
            # Packed INT4 = 0.5 byte/weight, INT8 = 1 byte/weight, plus 2 bytes/FP16 scale
            w_bytes = (q.numel() + 1) // 2 if bits == 4 else q.numel()
            total_q_bytes += w_bytes + sc.numel() * 2
            quantized_layers += 1
            if bits == 8:
                int8_layers += 1
            else:
                int4_layers += 1
            if mod.bias is not None:
                total_fp_bytes += mod.bias.numel() * 2
        elif isinstance(mod, nn.Embedding) and quantize_embeddings and mod.weight.numel() > 100_000:
            emb_bits = resolve_embedding_quant_bits(mixed_precision)
            w_orig = mod.weight.detach().float()
            q, sc, deq = quantize_tensor_rtn(w_orig, group_size, bits=emb_bits)
            mod.weight.copy_(deq.to(mod.weight.dtype))
            w_bytes = (q.numel() + 1) // 2 if emb_bits == 4 else q.numel()
            total_q_bytes += w_bytes + sc.numel() * 2
            quantized_layers += 1
            if emb_bits == 8:
                int8_layers += 1
            else:
                int4_layers += 1
        elif isinstance(mod, nn.Embedding):
            total_fp_bytes += mod.weight.numel() * 2

    # Account for remaining small FP16/BF16 params (norms, gates, slot_init, w_out)
    counted = set()
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            for pn, _ in mod.named_parameters(recurse=False):
                counted.add(f"{name}.{pn}" if name else pn)
    for name, p in model.named_parameters():
        if name not in counted:
            total_fp_bytes += p.numel() * 2

    total_bytes = total_q_bytes + total_fp_bytes
    return {
        "method": method,
        "mixed_precision": mixed_precision,
        "group_size": group_size,
        "keep_readout_fp16": keep_readout_fp16,
        "merged_lora": merged,
        "quantized_layers": quantized_layers,
        "int4_layers": int4_layers,
        "int8_layers": int8_layers,
        "fp16_kept_layers": fp16_kept_layers,
        "mean_weight_rel_l2": sum(rel_weight_errs) / max(len(rel_weight_errs), 1),
        "packed_int4_mb": total_bytes / (1024 * 1024),
        "packed_int4_gb": total_bytes / (1024**3),
    }


# ---------------------------------------------------------------------------
# End-to-End Straight-Through Estimator (STE) QAT Wrappers (Bit-Exact with MLX)
# ---------------------------------------------------------------------------


class STEQuantLinear(nn.Module):
    """Per-group symmetric INT4/INT8 Straight-Through Estimator Linear for QAT.

    Matches `quantize_tensor_rtn(..., bits=bits, group_size=group_size)` bit-for-bit on forward
    while maintaining full FP32 shadow weights for AdamW updates!
    """

    def __init__(self, base: nn.Linear, *, bits: int = 4, group_size: int = 64):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"Unsupported QAT bits={bits}")
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.bits = bits
        self.qmax = (1 << (bits - 1)) - 1
        self.group_size = group_size
        self.orig_dtype = base.weight.dtype
        # Shadow master weight in FP32 so small QAT AdamW updates never underflow
        self.weight = nn.Parameter(base.weight.detach().float().clone())
        if base.bias is not None:
            self.bias = nn.Parameter(base.bias.detach().float().clone())
        else:
            self.register_parameter("bias", None)

    def _quantize_ste(self) -> torch.Tensor:
        with torch.amp.autocast(self.weight.device.type, enabled=False):
            w = self.weight.float()
            rows, cols = w.shape
            if cols % self.group_size != 0:
                return w
            ng = cols // self.group_size
            wg = w.view(rows, ng, self.group_size)
            with torch.no_grad():
                scale = (wg.abs().amax(dim=-1, keepdim=True) / float(self.qmax)).clamp_min(1e-7).half().float()
                q = (wg / scale).round().clamp(-self.qmax, self.qmax)
                w_q = (q * scale).view(rows, cols)
            if not torch.is_grad_enabled():
                return w_q
            return w + (w_q - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_ste = self._quantize_ste().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_ste, b)

    @torch.no_grad()
    def to_plain_linear(self, *, snap_weights: bool = True) -> nn.Linear:
        out = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.orig_dtype,
        )
        if snap_weights:
            _, _, deq = quantize_tensor_rtn(self.weight, self.group_size, bits=self.bits)
            out.weight.copy_(deq.to(self.orig_dtype))
        else:
            out.weight.copy_(self.weight.to(self.orig_dtype))
        if self.bias is not None and out.bias is not None:
            out.bias.copy_(self.bias.to(self.orig_dtype))
        return out


class LoRASTEQuantLinear(nn.Module):
    """Zero-Full-Rank-Forgetting LoRA-only STE Quantized Linear for QAT.

    Keeps the pretrained base weight `base_weight` 100% FROZEN (`requires_grad=False`) so
    orthogonal rare-character/unseen-object subspaces (e.g. rare CJK glyphs) receive EXACTLY
    ZERO gradient updates during QAT, while low-rank `(lora_a, lora_b)` directly sees and
    absorbs the exact per-group INT4/INT8 quantization error of `W_eff = W_base + scaling * B @ A`.

    Inside the forward pass, `W_eff` is cast to `orig_dtype` (BF16) before computing per-group
    scales & integer codes, matching `LoRALinear.merged_linear()` and `export_mlx.py` bit-for-bit!
    """

    def __init__(self, lora_mod: LoRALinear, *, bits: int = 4, group_size: int = 64):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"Unsupported QAT bits={bits}")
        base = lora_mod.base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = lora_mod.rank
        self.scaling = float(lora_mod.scaling)
        self.bits = bits
        self.qmax = (1 << (bits - 1)) - 1
        self.group_size = group_size
        self.orig_dtype = base.weight.dtype
        self.register_buffer("base_weight", base.weight.detach().clone())
        if base.bias is not None:
            self.register_buffer("base_bias", base.bias.detach().clone())
        else:
            self.register_buffer("base_bias", None)
        # Keep exact LoRA parameter names (`lora_a`, `lora_b`) so trainable_state_dict() stays 100% compatible!
        self.lora_a = nn.Parameter(lora_mod.lora_a.detach().float().clone())
        self.lora_b = nn.Parameter(lora_mod.lora_b.detach().float().clone())

    def _quantize_ste(self) -> torch.Tensor:
        with torch.amp.autocast(self.base_weight.device.type, enabled=False):
            w_eff = self.base_weight.float() + (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            rows, cols = w_eff.shape
            if cols % self.group_size != 0:
                return w_eff
            ng = cols // self.group_size
            with torch.no_grad():
                # Exact BF16 merge rounding parity with LoRALinear.merged_linear() & export_mlx.py!
                wg = w_eff.to(self.orig_dtype).float().view(rows, ng, self.group_size)
                scale = (wg.abs().amax(dim=-1, keepdim=True) / float(self.qmax)).clamp_min(1e-7).half().float()
                q = (wg / scale).round().clamp(-self.qmax, self.qmax)
                w_q = (q * scale).view(rows, cols)
            if not torch.is_grad_enabled():
                return w_q
            return w_eff + (w_q - w_eff).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_ste = self._quantize_ste().to(x.dtype)
        b = self.base_bias.to(x.dtype) if self.base_bias is not None else None
        return F.linear(x, w_ste, b)

    @torch.no_grad()
    def to_lora_linear(self) -> LoRALinear:
        base = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base_bias is not None,
            device=self.base_weight.device,
            dtype=self.orig_dtype,
        )
        base.weight.copy_(self.base_weight.to(self.orig_dtype))
        if self.base_bias is not None and base.bias is not None:
            base.bias.copy_(self.base_bias.to(self.orig_dtype))
        alpha = self.scaling * self.rank
        out = LoRALinear(base, rank=self.rank, alpha=alpha)
        out.lora_a.copy_(self.lora_a)
        out.lora_b.copy_(self.lora_b)
        return out


class FrozenQuantLinear(nn.Module):
    """Frozen pre-quantized Linear wrapper for non-LoRA backbone projections during `lora_ste` QAT."""

    def __init__(self, base: nn.Linear, *, bits: int = 4, group_size: int = 64):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"Unsupported QAT bits={bits}")
        self._orig_linear = base
        for p in self._orig_linear.parameters():
            p.requires_grad_(False)
        self.bits = bits
        self.group_size = group_size
        with torch.no_grad():
            _, _, deq = quantize_tensor_rtn(base.weight, group_size=group_size, bits=bits)
        self.register_buffer("q_weight", deq.to(base.weight.dtype).contiguous())
        if base.bias is not None:
            self.register_buffer("q_bias", base.bias.detach().clone())
        else:
            self.register_buffer("q_bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.q_bias.to(x.dtype) if self.q_bias is not None else None
        return F.linear(x, self.q_weight.to(x.dtype), b)

    def to_plain_linear(self) -> nn.Linear:
        return self._orig_linear


class STEQuantEmbedding(nn.Module):
    """Frozen INT4/INT8-dequantized Embedding wrapper so QAT adapts all 24L + head to vocab noise."""

    def __init__(self, base: nn.Embedding, *, group_size: int = 64, bits: int = 4):
        super().__init__()
        self._orig_emb = base
        for p in self._orig_emb.parameters():
            p.requires_grad_(False)
        self.num_embeddings = base.num_embeddings
        self.embedding_dim = base.embedding_dim
        self.padding_idx = base.padding_idx
        self.group_size = group_size
        self.bits = bits
        with torch.no_grad():
            _, _, deq = quantize_tensor_rtn(base.weight, group_size=group_size, bits=bits)
        self.register_buffer("q_weight", deq.to(base.weight.dtype).contiguous())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.q_weight, padding_idx=self.padding_idx)

    def to_plain_embedding(self) -> nn.Embedding:
        return self._orig_emb


def _set_module_by_name(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent: Any = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() and isinstance(parent, nn.ModuleList) else getattr(parent, p)
    leaf = parts[-1]
    if leaf.isdigit() and isinstance(parent, nn.ModuleList):
        parent[int(leaf)] = new_mod
    else:
        setattr(parent, leaf, new_mod)


def _collect_qat_targets(root: nn.Module, prefix: str = "") -> list[tuple[str, nn.Module]]:
    """Top-down leaf collection stopping at LoRALinear so `LoRALinear.base` is never double-wrapped."""
    out: list[tuple[str, nn.Module]] = []
    for child_name, child in root.named_children():
        full = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, (LoRALinear, nn.Linear, nn.Embedding)):
            out.append((full, child))
        else:
            out.extend(_collect_qat_targets(child, full))
    return out


@torch.no_grad()
def wrap_model_for_ste_qat(
    model: MossCombEncoder,
    *,
    group_size: int = 64,
    keep_readout_fp16: bool = True,
    mixed_precision: str = "attn_head_int8",
    quantize_embeddings: bool = True,
    seft_warm_sensitivities: dict[str, torch.Tensor] | None = None,
    qat_mode: str = "full_ste",
) -> dict[str, Any]:
    """Wrap quantized layers for end-to-end STE QAT!

    Two modes:
      - `qat_mode='lora_ste'`: **Zero-Full-Rank-Forgetting QAT!** Keeps all pretrained Qwen3.5
        base weights 100% FROZEN (`LoRASTEQuantLinear` for LoRA layers, `FrozenQuantLinear` for
        non-LoRA backbone linears like `in_proj_a`/`in_proj_b`, `STEQuantEmbedding` for vocab)
        and trains ONLY `(lora_a, lora_b)` + `backbone.norm` + `pyramid_tap` + `head_blocks` +
        `readout` through exact bit-accurate STE! Prevents rare CJK glyph forgetting completely.
      - `qat_mode='full_ste'`: Merges LoRA and wraps all Linear layers in FP32 `STEQuantLinear`.
    """
    if qat_mode not in ("lora_ste", "full_ste"):
        raise ValueError(f"Unknown qat_mode={qat_mode!r}; expected 'lora_ste' or 'full_ste'")
    if mixed_precision not in VALID_MIXED_PROFILES:
        raise ValueError(f"Unknown mixed_precision={mixed_precision!r}")

    emb_bits = resolve_embedding_quant_bits(mixed_precision)

    if qat_mode == "lora_ste":
        targets = _collect_qat_targets(model)
        n_lora_int4 = n_lora_int8 = n_frozen_bb = n_head_int4 = n_head_int8 = n_fp16 = n_emb = 0
        for name, mod in targets:
            if isinstance(mod, LoRALinear):
                bits = resolve_module_quant_bits(
                    name, keep_readout_fp16=keep_readout_fp16, mixed_precision=mixed_precision
                )
                if bits == 16:
                    n_fp16 += 1
                    continue
                if mod.base.weight.shape[1] % group_size != 0:
                    continue
                _set_module_by_name(model, name, LoRASTEQuantLinear(mod, bits=bits, group_size=group_size))
                if bits == 8:
                    n_lora_int8 += 1
                else:
                    n_lora_int4 += 1
            elif isinstance(mod, nn.Linear):
                bits = resolve_module_quant_bits(
                    name, keep_readout_fp16=keep_readout_fp16, mixed_precision=mixed_precision
                )
                if bits == 16:
                    if mod.weight.dtype != torch.float32:
                        mod.weight.data = mod.weight.data.float()
                    if mod.bias is not None and mod.bias.dtype != torch.float32:
                        mod.bias.data = mod.bias.data.float()
                    mod.weight.requires_grad_(True)
                    if mod.bias is not None:
                        mod.bias.requires_grad_(True)
                    n_fp16 += 1
                    continue
                if mod.weight.shape[1] % group_size != 0:
                    continue
                if name.startswith("backbone."):
                    # Keep non-LoRA backbone projections (e.g. GDN in_proj_a/b) frozen & quantized
                    _set_module_by_name(model, name, FrozenQuantLinear(mod, bits=bits, group_size=group_size))
                    n_frozen_bb += 1
                else:
                    _set_module_by_name(model, name, STEQuantLinear(mod, bits=bits, group_size=group_size))
                    if bits == 8:
                        n_head_int8 += 1
                    else:
                        n_head_int4 += 1
            elif isinstance(mod, nn.Embedding) and quantize_embeddings and mod.weight.numel() > 100_000:
                _set_module_by_name(
                    model, name, STEQuantEmbedding(mod, group_size=group_size, bits=emb_bits)
                )
                n_emb += 1

        # Strictly enforce zero full-rank backbone updates: only LoRA + backbone.norm + head/readout train!
        for name, p in model.named_parameters():
            clean = name.replace("._orig_mod.", ".")
            if clean.startswith("backbone."):
                train_ok = ("lora_" in clean) or clean.startswith("backbone.norm.")
                if train_ok and p.dtype != torch.float32:
                    p.data = p.data.float()
                p.requires_grad_(train_ok)
            else:
                if p.dtype != torch.float32:
                    p.data = p.data.float()
                p.requires_grad_(True)

        return {
            "qat_mode": "lora_ste",
            "lora_ste_int4": n_lora_int4,
            "lora_ste_int8": n_lora_int8,
            "frozen_q_bb": n_frozen_bb,
            "ste_head_int4": n_head_int4,
            "ste_head_int8": n_head_int8,
            "fp16_readout": n_fp16,
            "frozen_q_emb": n_emb,
            "emb_bits": emb_bits,
        }

    # Legacy `full_ste` mode: merge LoRA and wrap every Linear in FP32 STEQuantLinear
    merged = merge_all_lora_inplace(model)
    n_int4 = 0
    n_int8 = 0
    n_fp16 = 0
    n_emb = 0
    targets = _collect_qat_targets(model)

    for name, mod in targets:
        if isinstance(mod, nn.Linear):
            bits = resolve_module_quant_bits(
                name, keep_readout_fp16=keep_readout_fp16, mixed_precision=mixed_precision
            )
            if bits == 16:
                if mod.weight.dtype != torch.float32:
                    mod.weight.data = mod.weight.data.float()
                if mod.bias is not None and mod.bias.dtype != torch.float32:
                    mod.bias.data = mod.bias.data.float()
                mod.weight.requires_grad_(True)
                if mod.bias is not None:
                    mod.bias.requires_grad_(True)
                n_fp16 += 1
                continue
            if mod.weight.shape[1] % group_size != 0:
                continue
            # Optional Theorem-5 SEFT-GN scale warm-start: clip extreme non-sensitive outliers gently
            pname = f"{name}.weight"
            if seft_warm_sensitivities is not None and pname in seft_warm_sensitivities:
                w_orig = mod.weight.detach().float()
                _, sc_seft, _ = quantize_tensor_seft(
                    w_orig, seft_warm_sensitivities[pname], group_size=group_size, bits=bits
                )
                qmax = float((1 << (bits - 1)) - 1)
                lim = (sc_seft.float().unsqueeze(-1) * qmax).expand(
                    w_orig.shape[0], w_orig.shape[1] // group_size, group_size
                ).reshape_as(w_orig)
                mod.weight.copy_(w_orig.clamp(-lim, lim).to(mod.weight.dtype))
            ste_mod = STEQuantLinear(mod, bits=bits, group_size=group_size)
            _set_module_by_name(model, name, ste_mod)
            if bits == 8:
                n_int8 += 1
            else:
                n_int4 += 1
        elif isinstance(mod, nn.Embedding) and quantize_embeddings and mod.weight.numel() > 100_000:
            _set_module_by_name(
                model, name, STEQuantEmbedding(mod, group_size=group_size, bits=emb_bits)
            )
            n_emb += 1

    # Ensure non-embedding norms/gates/A_log/dt_bias remain trainable in FP32 during full_ste QAT
    for name, p in model.named_parameters():
        if name.startswith("backbone.embed_tokens"):
            p.requires_grad_(False)
        else:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            p.requires_grad_(True)

    return {
        "qat_mode": "full_ste",
        "merged_lora": merged,
        "ste_int4": n_int4,
        "ste_int8": n_int8,
        "fp16_readout": n_fp16,
        "frozen_int4_emb": n_emb,
        "emb_bits": emb_bits,
    }


@torch.no_grad()
def unwrap_ste_qat_inplace(model: MossCombEncoder, *, snap_weights: bool = True) -> int:
    """Restore STE QAT wrappers cleanly (`LoRASTEQuantLinear` -> `LoRALinear`,
    `STEQuantLinear` / `FrozenQuantLinear` -> `nn.Linear`, `STEQuantEmbedding` -> `nn.Embedding`).
    """
    unwrapped = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRASTEQuantLinear):
            _set_module_by_name(model, name, mod.to_lora_linear())
            unwrapped += 1
        elif isinstance(mod, FrozenQuantLinear):
            _set_module_by_name(model, name, mod.to_plain_linear())
            unwrapped += 1
        elif isinstance(mod, STEQuantLinear):
            _set_module_by_name(model, name, mod.to_plain_linear(snap_weights=snap_weights))
            unwrapped += 1
        elif isinstance(mod, STEQuantEmbedding):
            _set_module_by_name(model, name, mod.to_plain_embedding())
    return unwrapped
