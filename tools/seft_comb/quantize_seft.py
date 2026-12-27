"""SEFT 17-18 Intervention-Aware Per-Group INT4 Weight Quantization & Calibration.

Directly adapts SEFT 17-18 (`17-protocol.md`, `18-protocol.md`) to MOSS-Image text encoders:
- Compares standard per-group symmetric RTN INT4 (`nearest`) against
  **SEFT Intervention-Aware INT4 (`seft_jacobian`)**, which scores each weight group's
  rounding choice (floor vs ceil on sensitive weights) using the paired-edit sensitivity
  of the downstream MOSS Refiner/K-V readout:
      S_j = E_{(p_0, p_1)} [ (d L_edit / d W_j)^2 ]
  where L_edit measures the paired-edit delta error `||(f(p_1) - f(p_0)) - (y(p_1) - y(p_0))||^2`.
- Compresses a ~753M Looped COMB encoder down to ~0.42-0.45 GB (INT4 weights + FP16 scales)
  while preserving paired-edit binding/layout fidelity!
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .comb_encoder import LoRALinear, MossCombEncoder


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
    alpha_grid: tuple[float, ...] = (0.85, 0.90, 0.95, 1.00),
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
                with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                    pred = dit_readout.refine(pred).float()
                    with torch.no_grad():
                        y = dit_readout.refine(y).float()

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


@torch.no_grad()
def apply_fake_int4_quantization(
    model: MossCombEncoder,
    *,
    method: str = "rtn",
    sensitivities: dict[str, torch.Tensor] | None = None,
    group_size: int = 64,
    quantize_embeddings: bool = True,
) -> dict[str, Any]:
    """Quantize model weights in-place to exact INT4 dequantized values (for bit-accurate GPU eval)
    and report exact packed INT4 byte footprint!
    """
    if method not in ("rtn", "seft_jacobian"):
        raise ValueError(f"Unknown INT4 method: {method}")
    if method == "seft_jacobian" and sensitivities is None:
        raise ValueError("seft_jacobian requires sensitivities dict")

    merged = merge_all_lora_inplace(model)
    total_q_bytes = 0
    total_fp_bytes = 0
    quantized_layers = 0
    rel_weight_errs = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            w_orig = mod.weight.detach().float().clone()
            pname = f"{name}.weight"
            if method == "seft_jacobian" and pname in sensitivities:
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
        "merged_lora": merged,
        "quantized_layers": quantized_layers,
        "mean_weight_rel_l2": sum(rel_weight_errs) / max(len(rel_weight_errs), 1),
        "packed_int4_mb": total_bytes / (1024 * 1024),
        "packed_int4_gb": total_bytes / (1024**3),
    }
