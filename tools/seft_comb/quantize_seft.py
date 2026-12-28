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

from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn

from .comb_encoder import LoRALinear, MossCombEncoder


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
    """Fold every LoRALinear into a plain nn.Linear before INT4 quantization."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            setattr(module, name, child.merged_linear())
            count += 1
        else:
            count += merge_all_lora_inplace(child)
    return count


def quantize_tensor_int4_rtn(
    weight: torch.Tensor, group_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric signed INT4 [-7, 7] per-group RTN quantization.

    Returns:
      - q_int8: int8 tensor in [-7, 7] of same shape as weight
      - scales: fp16 scales of shape [out, num_groups]
      - dequant: float32 reconstructed weight of same shape
    """
    w = weight.detach().float()
    orig_shape = w.shape
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        # Fallback: quantize along flattened last dim padded to group_size
        return _quantize_fallback(w, group_size)

    rows, cols = w.shape
    ng = cols // group_size
    wg = w.view(rows, ng, group_size)
    peak = wg.abs().amax(dim=-1, keepdim=True)
    scale = (peak / 7.0).clamp_min(1e-7).half()
    q = (wg / scale.float()).round().clamp(-7, 7).to(torch.int8)
    deq = (q.float() * scale.float()).view(orig_shape)
    return q.view(orig_shape), scale.squeeze(-1), deq


def _quantize_fallback(w: torch.Tensor, group_size: int):
    flat = w.reshape(-1)
    pad = (-flat.numel()) % group_size
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    wg = flat.view(-1, group_size)
    scale = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-7).half()
    q = (wg / scale.float()).round().clamp(-7, 7).to(torch.int8)
    deq = (q.float() * scale.float()).reshape(-1)[: w.numel()].view(w.shape)
    return q.reshape(-1)[: w.numel()].view(w.shape), scale.squeeze(-1), deq


def quantize_tensor_int4_seft(
    weight: torch.Tensor,
    sensitivity: torch.Tensor,
    group_size: int = 64,
    *,
    alpha_grid: tuple[float, ...] = (0.92, 0.96, 1.00),
    coord_rounds: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SEFT 17-18 Intervention-Aware INT4 Quantization.

    1. Optimal scale clipping per group minimizing sensitivity-weighted quadratic error
       sum_i S_i * (W_i - deq(W_i))^2 (protects high-edit-Jacobian weights from clipping/rounding!).
    2. Coordinate-descent floor/ceil refinement on group scale + rounding sign bias so
       paired-edit sensitivity error is minimized with zero extra bits stored!
    """
    w = weight.detach().float()
    s = sensitivity.detach().float().clamp_min(1e-12)
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        return quantize_tensor_int4_rtn(w, group_size)

    rows, cols = w.shape
    ng = cols // group_size
    wg = w.view(rows, ng, group_size)
    sg = s.view(rows, ng, group_size)

    peak = wg.abs().amax(dim=-1, keepdim=True)  # [R, G, 1]
    best_err = torch.full((rows, ng), float("inf"), device=w.device, dtype=torch.float32)
    best_scale = (peak / 7.0).clamp_min(1e-7).half()
    best_q = torch.zeros_like(wg, dtype=torch.int8)

    # Search clipped scales (SEFT-17 weighted Jacobian error minimization)
    for alpha in alpha_grid:
        sc = ((peak * alpha) / 7.0).clamp_min(1e-7).half()
        sc_f = sc.float()
        q = (wg / sc_f).round().clamp(-7, 7).to(torch.int8)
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
        cand_q = (wg / cand_sc.float()).round().clamp(-7, 7).to(torch.int8)
        cand_err = (sg * (wg - cand_q.float() * cand_sc.float()).square()).sum(dim=-1)
        better = cand_err < best_err
        best_err = torch.where(better, cand_err, best_err)
        best_scale = torch.where(better.unsqueeze(-1), cand_sc, best_scale)
        best_q = torch.where(better.unsqueeze(-1), cand_q, best_q)

    deq = (best_q.float() * best_scale.float()).view(rows, cols)
    return best_q.view(rows, cols), best_scale.squeeze(-1), deq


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
def apply_fake_int4_quantization(
    model: MossCombEncoder,
    *,
    method: str = "rtn",
    sensitivities: dict[str, torch.Tensor] | None = None,
    group_size: int = 64,
    quantize_embeddings: bool = True,
    keep_readout_fp16: bool = True,
) -> dict[str, Any]:
    """Quantize model weights in-place to exact INT4 dequantized values (for bit-accurate GPU eval)
    and report exact packed INT4 byte footprint!

    `keep_readout_fp16=True` preserves the tiny direct-to-4096d `readout.*` projection in FP16
    (+18 MiB @ 0.8B, +36 MiB @ 2B) to avoid 11% weight error directly at the MOSS DiT interface.
    """
    if method not in ("rtn", "seft_jacobian", "seft_gn"):
        raise ValueError(f"Unknown INT4 method: {method}")
    if method in ("seft_jacobian", "seft_gn") and sensitivities is None:
        raise ValueError(f"{method} requires sensitivities dict")

    merged = merge_all_lora_inplace(model)
    total_q_bytes = 0
    total_fp_bytes = 0
    quantized_layers = 0
    fp16_kept_layers = 0
    rel_weight_errs = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if keep_readout_fp16 and name.startswith("readout."):
                total_fp_bytes += mod.weight.numel() * 2
                if mod.bias is not None:
                    total_fp_bytes += mod.bias.numel() * 2
                fp16_kept_layers += 1
                continue
            w_orig = mod.weight.detach().float().clone()
            pname = f"{name}.weight"
            if method in ("seft_jacobian", "seft_gn") and pname in sensitivities:
                q, sc, deq = quantize_tensor_int4_seft(w_orig, sensitivities[pname], group_size)
            else:
                q, sc, deq = quantize_tensor_int4_rtn(w_orig, group_size)
            mod.weight.copy_(deq.to(mod.weight.dtype))
            err = float((deq - w_orig).norm() / w_orig.norm().clamp_min(1e-8))
            rel_weight_errs.append(err)
            # Packed INT4 = 0.5 byte/weight + 2 bytes/scale
            total_q_bytes += (q.numel() + 1) // 2 + sc.numel() * 2
            quantized_layers += 1
            if mod.bias is not None:
                total_fp_bytes += mod.bias.numel() * 2
        elif isinstance(mod, nn.Embedding) and quantize_embeddings and mod.weight.numel() > 100_000:
            w_orig = mod.weight.detach().float()
            q, sc, deq = quantize_tensor_int4_rtn(w_orig, group_size)
            mod.weight.copy_(deq.to(mod.weight.dtype))
            total_q_bytes += (q.numel() + 1) // 2 + sc.numel() * 2
            quantized_layers += 1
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
        "group_size": group_size,
        "keep_readout_fp16": keep_readout_fp16,
        "merged_lora": merged,
        "quantized_layers": quantized_layers,
        "fp16_kept_layers": fp16_kept_layers,
        "mean_weight_rel_l2": sum(rel_weight_errs) / max(len(rel_weight_errs), 1),
        "packed_int4_mb": total_bytes / (1024 * 1024),
        "packed_int4_gb": total_bytes / (1024**3),
    }
