"""Multi-Depth DiT Readout + Multi-Step Looped Deep Supervision + True SEFT-28 Cross-Scene Trainer.

Fixes all core flaws found in H4-H10:
1. Unfrozen Qwen3.5-0.8B text backbone (LoRA r=32 or partial unfreeze, differential lr).
2. Chat suffix weight >= 1.2 (fixing H4-H6's 0.32/0.55 suffix under-weighting that collapsed skill).
3. Multi-Depth DiT Supervision: Text Refiner (2 bidir blocks) + frozen K/V projections at
   early/mid/deep DiT layers (L0, L14, L28) across 4 diffusion timesteps (t=1000, 820, 600, 350).
4. Randomized loop depth T ~ Uniform{2..6} with exponentially weighted deep supervision
   (w_t proportional to 0.5^(T-t)) for smooth stationary convergence and test-time T scaling.
5. True SEFT-28 Cross-Scene Contrastive Edit Loss (arm4_loop_comb_seft):
   - Cross-scene common residual (A) vs scene-specific individual interaction (D) in 15A + 27D ratio
   - Cross-operation InfoNCE contrast across distinct edit types (prevents SEFT-27 global-mean collapse)
   - Null-edit zero-effect invariance on background-only edits
   - Gentle L1 salience sparsity ONLY on body tokens (never suppressing chat suffix)
   - ZERO discrete bottleneck classifier heads (respecting SEFT-14/24 negative-transfer finding).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .batched_render import (
    _rotate,
    _situ,
    atomic_write,
    load_moss_component,
    load_pinned_pipeline_module,
    write_json,
)
from .comb_encoder import (
    EncoderConfig,
    MossCombEncoder,
    default_config_for_arm,
    load_qwen_text_backbone,
)
from .quantize_seft import (
    VALID_MIXED_PROFILES,
    collect_output_edit_gn_sensitivities,
    quantize_tensor_rtn,
    select_balanced_calib_quads,
    STEQuantLinear,
    unwrap_ste_qat_inplace,
    wrap_model_for_ste_qat,
)
from .seft_data import EDIT_OPS, TeacherFeatureBank


@dataclass(frozen=True)
class TrainConfig:
    arm: str = "arm3_loop_comb"
    backbone: str = "qwen35_08b"
    steps: int = 2400
    batch_size: int = 16
    quad_batch: int = 4  # 4 quads = 16 prompts per SEFT step
    quad_every: int = 2  # mix 1 SEFT-28 quad batch every N steps
    head_lr: float = 3e-4
    backbone_lr: float = 6e-5
    weight_decay: float = 0.02
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    seed: int = 2026
    loop_min: int = 2
    loop_max: int = 6
    eval_loops: int = 4
    suffix_weight: float = 1.25
    prefix_weight: float = 0.50
    w_raw: float = 1.0
    w_refiner: float = 1.2
    w_kv_multidepth: float = 1.0
    w_seft_pair: float = 0.65
    w_seft_contrast: float = 0.25
    w_seft_null: float = 0.40
    w_salience_l1: float = 0.004
    w_slot_cf: float = 0.05
    w_slot_div: float = 0.015
    w_fp: float = 0.02
    w_sink_band: float = 0.05
    body_raw_end_weight: float = 1.0  # set to 0.25 on v4_* (0.02 on v3_*) to anneal body raw_loss while keeping suffix=1.0
    dit_probe_layers: tuple[int, ...] = (0, 14, 28)  # (0..41) with sample_probes_per_step=5 for v4_*
    sample_probes_per_step: int = 0  # 0 = use all probe_layers; >0 = stratified random subset per step
    enable_seft_loss: bool = False  # True automatically for arm4; opt-in via --seft-loss for v2/v3/v4 arms
    eval_every: int = 300
    backbone_mode: str = "lora"
    lora_rank: int = 32
    lora_alpha: float = 64.0
    unfreeze_from_layer: int = 16
    compile_head: bool = False
    grad_checkpoint: bool = False
    length_bucketed: bool = True
    # Optional end-to-end STE QAT post-training phase (saves clean sibling dir `<arm_tag>_qat`)
    qat_steps: int = 0
    qat_lr_scale: float = 0.20
    qat_mixed_precision: str = "attn_head_int8"
    qat_group_size: int = 64
    qat_eval_every: int = 200
    qat_warm_seft_gn: bool = True


# ---------------------------------------------------------------------------
# Multi-Depth Frozen MOSS DiT Readout Probe (Refiner + L0, L14, L28 K/V)
# ---------------------------------------------------------------------------


class MultiDepthDiTReadout(nn.Module):
    """Lightweight frozen readout extracted from pinned MOSS-Image-Base DiT.

    Keeps ONLY:
      - `text_embedder` (4096->3072 + 2 bidirectional Transformer blocks)
      - `rope`
      - Frozen `(norm1, k, v, k_norm)` projections from `probe_layers=(0, 14, 28)`
      - Precomputed AdaLN `(shift_a, scale_a)` at 4 diffusion timesteps `(1000, 820, 600, 350)`
    Total VRAM: < 250 MiB!
    """

    def __init__(
        self,
        dit,
        probe_layers: tuple[int, ...] = (0, 14, 28),
        *,
        sample_probes_per_step: int = 0,
    ):
        super().__init__()
        self.text_embedder = dit.text_embedder.eval().requires_grad_(False)
        self.rope = dit.rope
        self.probe_layers = tuple(probe_layers)
        self.sample_probes_per_step = int(sample_probes_per_step)
        self.heads = dit.layers[0].heads
        self.probes = nn.ModuleList()
        for idx in self.probe_layers:
            blk = dit.layers[idx]
            probe = nn.ModuleDict(
                {
                    "norm1": blk.norm1,
                    "k": blk.proj["k"],
                    "v": blk.proj["v"],
                    "k_norm": blk.k_norm,
                }
            )
            self.probes.append(probe.eval().requires_grad_(False))

        self.rope_cache: dict[int, torch.Tensor] = {}
        mods = []
        with torch.no_grad():
            device = self.text_embedder.proj.weight.device
            half = dit.config.freq_dim // 2
            freq = 10000.0 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
            for t_val in (1000.0, 820.0, 600.0, 350.0):
                phase = t_val * freq
                emb = torch.cat([phase.cos(), phase.sin()])[None].float()
                t_emb = dit.time_embedding(emb.to(dit.time_embedding[0].weight.dtype))
                m = dit.shared_block_modulation(
                    t_emb.to(dit.shared_block_modulation.weight.dtype)
                ).reshape(6, -1)
                mods.append(torch.stack([m[0].float(), m[1].float()], dim=0))  # [2, D]
        self.register_buffer("time_mods", torch.stack(mods, dim=0))  # [4, 2, D]

    def refine(self, h_4096: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Project [B, S, 4096] -> [B, S, 3072] through frozen MOSS 2-layer Text Refiner.

        CRITICAL: MOSS `dit.text_embedder` uses unmasked bidirectional SDPA. On mixed-length
        padded batches, passing `valid_mask` runs exact masked SDPA (`attn_mask=valid_mask[:,None,None,:]`)
        and zeroes padded positions before/after, eliminating ~40% spurious pad-contamination error
        and matching unpadded inference `refine_text_once()` to < 1e-6 rel_L2.
        """
        s = h_4096.shape[1]
        te = getattr(self.text_embedder, "_orig_mod", self.text_embedder)
        dtype = te.proj.weight.dtype
        if s not in self.rope_cache or self.rope_cache[s].device != h_4096.device:
            with torch.no_grad():
                self.rope_cache[s] = (
                    self.rope(32, 32, s, h_4096.device)[:, 1024:].to(dtype).clone()
                )
        rope_t = self.rope_cache[s]

        # Fast unmasked FlashAttention path when batch has zero padding
        if valid_mask is None or bool(valid_mask.all().item()):
            return self.text_embedder(h_4096.to(dtype), rope_t)

        vm = valid_mask.bool()
        vm_f = vm.unsqueeze(-1).to(dtype)
        sdpa_mask = vm[:, None, None, :]
        x = te.proj(h_4096.to(dtype) * vm_f) * vm_f
        for blk in te.blocks:
            blk = getattr(blk, "_orig_mod", blk)
            q, k, v = blk.qkv(blk.norm1(x)).chunk(3, -1)
            q = blk.q_norm(q.unflatten(-1, (blk.heads, -1))).flatten(2)
            k = blk.k_norm(k.unflatten(-1, (blk.heads, -1))).flatten(2)
            shape = (*q.shape[:2], blk.heads, q.shape[-1] // blk.heads)
            qr = _rotate(q.reshape(shape), rope_t).transpose(1, 2).to(v.dtype)
            kr = _rotate(k.reshape(shape), rope_t).transpose(1, 2).to(v.dtype)
            vt = v.reshape(shape).transpose(1, 2)
            a = F.scaled_dot_product_attention(qr, kr, vt, attn_mask=sdpa_mask)
            a = a.transpose(1, 2).flatten(2)
            x = x + blk.proj(a)
            y = blk.norm2(x)
            x = x + blk.ffn_down(_situ(blk.ffn_up(y), blk.ffn_gate(y)))
            x = x * vm_f
        return x

    def select_probe_indices(self, step_idx: int) -> list[int]:
        """Select active probe indices for `step_idx`.

        When `sample_probes_per_step > 0` and `< len(probes)` (e.g. 5 of all 42 DiT layers),
        performs deterministic stratified random depth sampling so student & teacher see the
        EXACT same 5 strata on `step_idx` while covering all 42 layers uniformly over training!
        """
        total = len(self.probes)
        k = self.sample_probes_per_step
        if k <= 0 or k >= total:
            return list(range(total))
        rng = random.Random(step_idx * 1_000_003 + 17)
        chosen: list[int] = []
        for s_i in range(k):
            lo = (s_i * total) // k
            hi = ((s_i + 1) * total) // k
            chosen.append(rng.randrange(lo, max(lo + 1, hi)))
        return chosen

    def multidepth_kv(self, z_3072: torch.Tensor, step_idx: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Compute (K, V) projections at sampled early/mid/deep DiT blocks for a sampled timestep."""
        tm = self.time_mods[step_idx % self.time_mods.shape[0]]
        shift_a, scale_a = tm[0], tm[1]
        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for p_idx in self.select_probe_indices(step_idx):
            probe = self.probes[p_idx]
            w_dtype = probe["k"].weight.dtype
            h = (probe["norm1"](z_3072).float() * (1.0 + scale_a) + shift_a).to(w_dtype)
            k = probe["k_norm"](probe["k"](h).unflatten(-1, (self.heads, -1))).flatten(2)
            v = probe["v"](h)
            outputs.append((k, v))
        return outputs


def build_multidepth_readout(
    device: str = "cuda",
    probe_layers: tuple[int, ...] = (0, 14, 28),
    *,
    sample_probes_per_step: int = 0,
) -> MultiDepthDiTReadout:
    api = load_pinned_pipeline_module()
    dit = load_moss_component(api, "transformer", device=device)
    if probe_layers == (-1,):
        probe_layers = tuple(range(len(dit.layers)))
    readout = MultiDepthDiTReadout(
        dit, probe_layers=probe_layers, sample_probes_per_step=sample_probes_per_step
    ).to(device)
    # Free all other transformer blocks immediately!
    del dit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return readout


# ---------------------------------------------------------------------------
# Losses: Token-Weighted Multi-Depth + Deep Supervision + True SEFT-28 Contrast
# ---------------------------------------------------------------------------


def body_raw_anneal_factor(step_idx: int, total_steps: int, end_weight: float) -> float:
    """Cosine-anneal raw 4096d weight on early/body tokens from 1.0 -> `end_weight`
    between 5% and 35% of training while leaving the 7 chat suffix tokens at full 1.0.
    Resolves the Causal-Teacher vs Bidirectional-Head variance tug-of-war in v3!
    """
    if end_weight >= 0.999 or total_steps <= 1:
        return 1.0
    frac = step_idx / max(total_steps, 1)
    if frac <= 0.05:
        return 1.0
    if frac >= 0.35:
        return float(end_weight)
    prog = (frac - 0.05) / 0.30
    return float(end_weight + (1.0 - end_weight) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def token_weights(
    role_ids: torch.Tensor,
    valid: torch.Tensor,
    cfg: TrainConfig,
    *,
    body_scale: float = 1.0,
) -> torch.Tensor:
    """Upweight chat suffix (>= 1.25) and keep body = `body_scale` (fixing H4-H6's 0.32/0.55 bug)."""
    w = torch.full_like(role_ids, float(body_scale), dtype=torch.float32)
    is_prefix = (role_ids >= 1) & (role_ids <= 3)
    is_suffix = role_ids >= 4
    w = torch.where(is_prefix, torch.full_like(w, cfg.prefix_weight), w)
    w = torch.where(is_suffix, torch.full_like(w, cfg.suffix_weight), w)
    return w * valid.float()


def weighted_feature_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    cos_weight: float = 0.30,
    *,
    denom: torch.Tensor | None = None,
) -> torch.Tensor:
    p, y = pred.float(), target.float()
    rel_mse = (p - y).square().mean(dim=-1) / y.square().mean(dim=-1).clamp_min(1e-6)
    cos_loss = 1.0 - F.cosine_similarity(p, y, dim=-1, eps=1e-6)
    norm_denom = weights.sum().clamp_min(1.0) if denom is None else denom.clamp_min(1.0)
    return ((rel_mse + cos_weight * cos_loss) * weights).sum() / norm_denom


def extract_operational_summary(
    z_ref: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """Extract fixed-shape [B, 8, 3072] operational summary from Refiner states:
      slots 0..6 = exact 7 chat suffix tokens (aligned token-for-token across any scene length!)
      slot  7    = mean-pooled body representation.
    """
    b, _, d = z_ref.shape
    out = torch.empty(b, 8, d, device=z_ref.device, dtype=torch.float32)
    zf = z_ref.float()
    for i in range(b):
        n = int(lengths[i].item())
        out[i, :7] = zf[i, n - 7 : n]
        out[i, 7] = zf[i, 3 : n - 7].mean(dim=0)
    return out


def compute_seft28_quad_loss(
    student_ref: torch.Tensor,
    teacher_ref: torch.Tensor,
    lengths: torch.Tensor,
    op_ids: list[int],
    slots: torch.Tensor | None,
    cfg: TrainConfig,
) -> dict[str, torch.Tensor]:
    """True SEFT-26/27/28 Cross-Scene Orthogonal Decomposition + Cross-Op Contrast + Null Control.

    Input batch has 4*Q items arranged as Q quads:
      quad q -> [4q+0: s1_base, 4q+1: s1_edit, 4q+2: s2_base, 4q+3: s2_edit]
    where scene 1 != scene 2 share the EXACT same edit operator `op_ids[q]`.
    """
    q_count = len(op_ids)
    assert student_ref.shape[0] == 4 * q_count
    s_u = extract_operational_summary(student_ref, lengths).view(q_count, 4, 8, -1)
    t_u = extract_operational_summary(teacher_ref, lengths).view(q_count, 4, 8, -1)

    # Edit vectors on scene 1 and scene 2: [Q, 8, 3072]
    ds1, ds2 = s_u[:, 1] - s_u[:, 0], s_u[:, 3] - s_u[:, 2]
    dt1, dt2 = t_u[:, 1] - t_u[:, 0], t_u[:, 3] - t_u[:, 2]

    # Orthogonal residuals L, R
    L = ds1 - dt1
    R = ds2 - dt2
    energy = (0.5 * (dt1.square().mean(dim=(1, 2)) + dt2.square().mean(dim=(1, 2)))).clamp_min(1e-4)

    # SEFT-26 exact decomposition: A = ||(L+R)/2||^2 (cross-scene common), D = ||(L-R)/2||^2 (individual)
    A = ((L + R) * 0.5).square().mean(dim=(1, 2)) / energy
    D = ((L - R) * 0.5).square().mean(dim=(1, 2)) / energy
    # Maintain SEFT-26/28 15:27 emphasis on individual interaction fidelity
    pair_loss = ((15.0 * A + 27.0 * D) / 42.0).mean()

    # SEFT-28 Cross-Operation Contrast across distinct edit types in the batch
    null_op_id = EDIT_OPS.index("null_bg_edit")
    common_s = F.normalize(((ds1 + ds2) * 0.5).flatten(1), dim=-1)  # [Q, 8*3072]
    common_t = F.normalize(((dt1 + dt2) * 0.5).flatten(1), dim=-1)  # [Q, 8*3072]
    contrast_loss = student_ref.new_zeros(())
    if q_count >= 2:
        sim = (common_s @ common_t.T) / 0.12  # [Q, Q]
        op_tensor = torch.tensor(op_ids, device=student_ref.device)
        # Only contrast quads against quads with a DIFFERENT op_type (mask same-op off-diagonals)
        same_op = op_tensor[:, None] == op_tensor[None, :]
        eye = torch.eye(q_count, dtype=torch.bool, device=student_ref.device)
        invalid_neg = same_op & (~eye)
        sim_masked = sim.masked_fill(invalid_neg, -1e4)
        # Only include rows that have at least one valid negative of a different op_type
        has_neg = (~same_op).any(dim=1)
        if has_neg.any():
            labels = torch.arange(q_count, device=student_ref.device)
            contrast_loss = F.cross_entropy(sim_masked[has_neg], labels[has_neg])

    # SEFT-28 Zero-Effect Negative Control on `null_bg_edit` quads
    null_mask = torch.tensor([oid == null_op_id for oid in op_ids], device=student_ref.device)
    if null_mask.any():
        # Match teacher's small shift AND penalize excess student edit norm over teacher edit norm
        s_null_norm = 0.5 * (ds1[null_mask].square().mean(dim=(1, 2)) + ds2[null_mask].square().mean(dim=(1, 2)))
        t_null_norm = 0.5 * (dt1[null_mask].square().mean(dim=(1, 2)) + dt2[null_mask].square().mean(dim=(1, 2)))
        null_loss = F.relu(s_null_norm - 1.1 * t_null_norm).mean() / t_null_norm.mean().clamp_min(1e-4)
        null_loss = null_loss + 0.5 * (A[null_mask].mean() + D[null_mask].mean())
    else:
        null_loss = student_ref.new_zeros(())

    # COMB Slot Counterfactual Sensitivity Regularizer (scale-invariant on unit-normalized slots
    # so residual slot norm growth across T loops can NEVER cause gn=35-124 gradient bombs!)
    slot_cf_loss = student_ref.new_zeros(())
    if slots is not None and null_mask.any() and (~null_mask).any():
        sl = F.normalize(slots.float(), dim=-1).view(q_count, 4, slots.shape[1], slots.shape[2])
        slot_delta = 0.5 * (
            (sl[:, 1] - sl[:, 0]).norm(dim=-1).mean(dim=-1)
            + (sl[:, 3] - sl[:, 2]).norm(dim=-1).mean(dim=-1)
        )  # [Q] in [0, 2]
        causal_d = slot_delta[~null_mask].mean()
        null_d = slot_delta[null_mask].mean()
        # Encourage COMB slots to respond more strongly to causal binding/layout edits than null background edits
        slot_cf_loss = F.relu(null_d - 0.5 * causal_d + 0.05)

    return {
        "pair": pair_loss,
        "contrast": contrast_loss,
        "null": null_loss,
        "slot_cf": slot_cf_loss,
    }


def compute_step_loss(
    model: MossCombEncoder,
    batch: dict[str, torch.Tensor],
    dit_readout: MultiDepthDiTReadout | None,
    cfg: TrainConfig,
    step_idx: int,
    *,
    num_loops: int | None = None,
    quad_op_ids: list[int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute full multi-step deep supervision + multi-depth DiT + optional SEFT-28 loss."""
    out = model(
        batch["input_ids"],
        batch["attention_mask"],
        batch["role_ids"],
        num_loops=num_loops,
        return_all_steps=model.cfg.is_looped,
    )
    y = batch["y"]
    w = token_weights(batch["role_ids"], batch["attention_mask"], cfg)
    body_raw_scale = body_raw_anneal_factor(step_idx, cfg.steps, cfg.body_raw_end_weight)
    w_raw_tok = (
        token_weights(batch["role_ids"], batch["attention_mask"], cfg, body_scale=body_raw_scale)
        if body_raw_scale < 0.999
        else w
    )

    # 1. Multi-step deep supervision in 4096d raw space (weights proportional to 0.5^(T-t))
    # CRITICAL: normalize annealed w_raw_tok by un-annealed w.sum() so shrinking body weight
    # actually shrinks body gradient (preventing denominator renormalization!).
    preds = out["step_preds"] if out["step_preds"] else [out["pred"]]
    t_len = len(preds)
    step_w = [0.5 ** (t_len - 1 - i) for i in range(t_len)]
    sw_sum = sum(step_w)
    w_denom = w.sum().clamp_min(1.0)
    raw_loss = sum(
        (sw / sw_sum) * weighted_feature_loss(p, y, w_raw_tok, cos_weight=0.30, denom=w_denom)
        for sw, p in zip(step_w, preds, strict=True)
    )

    final_pred = out["pred"]
    ref_loss = final_pred.new_zeros(())
    kv_loss = final_pred.new_zeros(())
    seft_losses = {
        "pair": final_pred.new_zeros(()),
        "contrast": final_pred.new_zeros(()),
        "null": final_pred.new_zeros(()),
        "slot_cf": final_pred.new_zeros(()),
    }

    # 2. Multi-Depth Frozen DiT Readout Supervision (Masked Refiner + Multi-Depth K/V)
    use_seft = (quad_op_ids is not None) and (
        cfg.enable_seft_loss or model.cfg.arm == "arm4_loop_comb_seft"
    )
    if dit_readout is not None:
        vmask = batch["attention_mask"]
        with torch.no_grad():
            t_ref = dit_readout.refine(y, valid_mask=vmask)
            t_kvs = dit_readout.multidepth_kv(t_ref, step_idx)
        s_ref = dit_readout.refine(final_pred, valid_mask=vmask)
        if model.cfg.is_v3 and model.cfg.is_looped and len(preds) >= 2:
            # v3 DiT-native multi-step deep supervision in bidirectional Refiner space!
            ref_terms = []
            for idx_p, (sw, p) in enumerate(zip(step_w, preds, strict=True)):
                sr_i = s_ref if idx_p == len(preds) - 1 else dit_readout.refine(p, valid_mask=vmask)
                ref_terms.append((sw / sw_sum) * weighted_feature_loss(sr_i, t_ref, w, cos_weight=0.25))
            ref_loss = sum(ref_terms)
        else:
            ref_loss = weighted_feature_loss(s_ref, t_ref, w, cos_weight=0.25)
            # For v1/v2 looped arms (T >= 2), also supervise penultimate step in Refiner space
            if model.cfg.is_looped and len(preds) >= 2:
                s_ref_prev = dit_readout.refine(preds[-2], valid_mask=vmask)
                ref_loss = 0.75 * ref_loss + 0.25 * weighted_feature_loss(
                    s_ref_prev, t_ref, w, cos_weight=0.25
                )

        s_kvs = dit_readout.multidepth_kv(s_ref, step_idx)
        kv_terms = []
        for (sk, sv), (tk, tv) in zip(s_kvs, t_kvs, strict=True):
            kv_terms.append(0.5 * (weighted_feature_loss(sk, tk, w, 0.25) + weighted_feature_loss(sv, tv, w, 0.25)))
        kv_loss = sum(kv_terms) / len(kv_terms)

        # 3. True SEFT-28 Cross-Scene Loss (on quad batches when enabled)
        if use_seft:
            seft_losses = compute_seft28_quad_loss(
                s_ref, t_ref, batch["lengths"], quad_op_ids, out["slots"], cfg
            )
    elif use_seft:
        # Fallback for CPU unit tests without DiT weights: compute SEFT-28 directly on 4096d output
        seft_losses = compute_seft28_quad_loss(
            final_pred, y, batch["lengths"], quad_op_ids, out["slots"], cfg
        )

    # 4. Gentle L1 salience sparsity ONLY for v1 COMB arms (COMB-v2/v3 use competitive SINK slot instead!)
    sal_loss = final_pred.new_zeros(())
    if out["salience"]:
        body_mask = (batch["role_ids"] == 0) & batch["attention_mask"].bool()
        if body_mask.any():
            sal_terms = [
                (g * body_mask.float()).sum() / body_mask.float().sum().clamp_min(1.0)
                for g in out["salience"]
            ]
            sal_loss = sum(sal_terms) / len(sal_terms)

    # 5. COMB-v2/v3 slot diversity + fixed-point contraction + stabilized SINK band regularizers
    slot_div_loss = out.get("slot_div_loss", final_pred.new_zeros(()))
    fp_loss = out.get("fp_loss", final_pred.new_zeros(()))
    sink_band_loss = out.get("sink_band_loss", final_pred.new_zeros(()))

    total = (
        cfg.w_raw * raw_loss
        + cfg.w_refiner * ref_loss
        + cfg.w_kv_multidepth * kv_loss
        + cfg.w_seft_pair * seft_losses["pair"]
        + cfg.w_seft_contrast * seft_losses["contrast"]
        + cfg.w_seft_null * seft_losses["null"]
        + cfg.w_slot_cf * seft_losses["slot_cf"]
        + cfg.w_salience_l1 * sal_loss
        + cfg.w_slot_div * slot_div_loss
        + cfg.w_fp * fp_loss
        + cfg.w_sink_band * sink_band_loss
    )
    diags = out["diagnostics"]
    last_diag = diags[-1] if diags else {}

    def _mean_diag(key: str) -> float:
        vals = [float(d[key]) for d in diags if key in d]
        return sum(vals) / len(vals) if vals else 0.0

    metrics = {
        "total": float(total.detach()),
        "raw": float(raw_loss.detach()),
        "refiner": float(ref_loss.detach()),
        "kv_multi": float(kv_loss.detach()),
        "seft_pair": float(seft_losses["pair"].detach()),
        "seft_contrast": float(seft_losses["contrast"].detach()),
        "seft_null": float(seft_losses["null"].detach()),
        "salience": float(sal_loss.detach()),
        "slot_div": float(slot_div_loss.detach()),
        "fp": float(fp_loss.detach()),
        "sink_band": float(sink_band_loss.detach()),
        "body_raw_scale": float(body_raw_scale),
        "sink_mass": float(last_diag.get("sink_mass", 0.0)),
        "alpha_mean": _mean_diag("alpha_mean"),
        "alpha_body": _mean_diag("alpha_body"),
        "alpha_suffix": _mean_diag("alpha_suffix"),
    }
    return total, metrics


def build_length_bucketed_batches(
    indices: list[int],
    lengths: Any,
    batch_size: int,
    rng: random.Random,
    *,
    jitter: float = 2.0,
) -> list[list[int]]:
    """Form unbiased length-bucketed minibatches for one epoch.

    Sorts indices by (length + U(-jitter, jitter)), slices into contiguous batches,
    and shuffles batch order. Every sample appears exactly once per epoch while
    padding waste drops by ~70% and exact-length batches hit pure FlashAttention!
    """
    if not indices:
        return []
    keyed = sorted(indices, key=lambda i: float(lengths[i]) + rng.uniform(-jitter, jitter))
    batches = [keyed[s : s + batch_size] for s in range(0, len(keyed), batch_size)]
    rng.shuffle(batches)
    return batches


def cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_ratio: float = 0.06) -> float:
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    prog = (step - warmup) / max(total_steps - warmup, 1)
    return peak_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))


@torch.no_grad()
def evaluate_dev(
    model: MossCombEncoder,
    bank: TeacherFeatureBank,
    dit_readout: MultiDepthDiTReadout | None,
    cfg: TrainConfig,
    device: torch.device,
    *,
    loop_counts: tuple[int, ...] = (4,),
) -> dict[str, Any]:
    """Evaluate dev body/suffix RMSE, Refiner RMSE, and optional variable-T scaling curve."""
    model.eval()
    results: dict[str, Any] = {}
    # Sort dev_ids by length so dev eval minimizes padding and maximizes pure FlashAttention
    dev_ids = sorted(bank.dev_indices, key=lambda i: int(bank.lengths[i]))
    for t_loops in (loop_counts if model.cfg.is_looped else (1,)):
        body_se = body_n = suf_se = suf_n = ref_se = ref_n = 0.0
        cos_sum = 0.0
        for start in range(0, len(dev_ids), cfg.batch_size):
            sub = dev_ids[start : start + cfg.batch_size]
            batch = bank.collate(sub, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["role_ids"],
                    num_loops=t_loops if model.cfg.is_looped else None,
                )
            p = out["pred"].float()
            y = batch["y"].float()
            rel = (p - y).square().mean(dim=-1) / y.square().mean(dim=-1).clamp_min(1e-6)
            cos = F.cosine_similarity(p, y, dim=-1, eps=1e-6)
            valid = batch["attention_mask"].bool()
            body = valid & (batch["role_ids"] == 0)
            suf = valid & (batch["role_ids"] >= 4)

            body_se += float((rel * body.float()).sum())
            body_n += float(body.float().sum())
            suf_se += float((rel * suf.float()).sum())
            suf_n += float(suf.float().sum())
            cos_sum += float((cos * body.float()).sum())

            if dit_readout is not None:
                sr = dit_readout.refine(p, valid_mask=valid).float()
                tr = dit_readout.refine(y, valid_mask=valid).float()
                r_rel = (sr - tr).square().mean(dim=-1) / tr.square().mean(dim=-1).clamp_min(1e-6)
                ref_se += float((r_rel * valid.float()).sum())
                ref_n += float(valid.float().sum())

        results[f"T{t_loops}"] = {
            "body_rmse": math.sqrt(body_se / max(body_n, 1.0)),
            "suffix_rmse": math.sqrt(suf_se / max(suf_n, 1.0)),
            "body_cos": cos_sum / max(body_n, 1.0),
            "refiner_rmse": math.sqrt(ref_se / max(ref_n, 1.0)) if ref_n > 0 else None,
        }
    return results


def _build_adamw_param_groups(
    model: MossCombEncoder,
    *,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build differential-LR AdamW groups with zero weight decay on 1D/norm/bias/GDN decay params."""
    head_decay, head_nodecay = [], []
    bb_decay, bb_nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        clean = n.replace("._orig_mod.", ".")
        no_decay = (
            p.ndim <= 1
            or clean.endswith((".bias", ".A_log", ".dt_bias"))
            or "norm" in clean
            or "embed" in clean
        )
        if clean.startswith("backbone."):
            (bb_nodecay if no_decay else bb_decay).append(p)
        else:
            (head_nodecay if no_decay else head_decay).append(p)

    groups: list[dict[str, Any]] = []
    if head_decay:
        groups.append({"params": head_decay, "lr": head_lr, "base_lr": head_lr, "weight_decay": weight_decay})
    if head_nodecay:
        groups.append({"params": head_nodecay, "lr": head_lr, "base_lr": head_lr, "weight_decay": 0.0})
    if bb_decay:
        groups.append({"params": bb_decay, "lr": backbone_lr, "base_lr": backbone_lr, "weight_decay": weight_decay})
    if bb_nodecay:
        groups.append({"params": bb_nodecay, "lr": backbone_lr, "base_lr": backbone_lr, "weight_decay": 0.0})
    return groups


def _unwrap_compiled_submodules(model: MossCombEncoder) -> None:
    """Restore raw nn.Module references if `torch.compile` wrapped submodules (needed before QAT)."""
    hb = model.head_blocks
    if isinstance(hb, nn.ModuleList):
        for idx in range(len(hb)):
            if hasattr(hb[idx], "_orig_mod"):
                hb[idx] = hb[idx]._orig_mod
    elif hb is not None:
        for child_name in list(hb._modules.keys()):
            child = getattr(hb, child_name)
            if child is not None and hasattr(child, "_orig_mod"):
                setattr(hb, child_name, child._orig_mod)
    if model.pyramid_tap is not None and hasattr(model.pyramid_tap, "_orig_mod"):
        model.pyramid_tap = model.pyramid_tap._orig_mod
    if hasattr(model.readout, "_orig_mod"):
        model.readout = model.readout._orig_mod


@torch.no_grad()
def _snapped_qat_state_dict(model: MossCombEncoder) -> dict[str, torch.Tensor]:
    """Export snapped INT4/INT8 QAT weights without mutating live FP32 shadow weights in memory."""
    sd = model.trainable_state_dict()
    for name, mod in model.named_modules():
        if isinstance(mod, STEQuantLinear):
            clean = name.replace("._orig_mod.", ".")
            w_key = f"{clean}.weight"
            _, _, deq = quantize_tensor_rtn(mod.weight, mod.group_size, bits=mod.bits)
            if clean.startswith("backbone."):
                sd[w_key] = deq.detach().cpu().to(torch.bfloat16).contiguous()
            else:
                sd[w_key] = deq.detach().cpu().to(torch.float32).contiguous()
    return sd


def run_ste_qat_phase(
    model: MossCombEncoder,
    bank: TeacherFeatureBank,
    out_dir: Path,
    tcfg: TrainConfig,
    *,
    dit_readout: MultiDepthDiTReadout | None = None,
    device: str = "cuda",
    arm_tag: str | None = None,
) -> dict[str, Any]:
    """Run end-to-end STE QAT on a trained model, saving a clean sibling dir `<arm_tag>_qat`."""
    if tcfg.qat_mixed_precision not in VALID_MIXED_PROFILES:
        raise ValueError(f"Unknown qat_mixed_precision: {tcfg.qat_mixed_precision}")
    dev = torch.device(device)
    rng = random.Random(tcfg.seed + 7777)
    base_tag = arm_tag or tcfg.arm
    qat_tag = f"{base_tag}_qat"
    _unwrap_compiled_submodules(model)

    # Optional Theorem-5 SEFT-GN warm-start before wrapping STEQuantLinear
    warm_sens = None
    if tcfg.qat_warm_seft_gn and bank.quads.get("dev"):
        dev_quads = select_balanced_calib_quads(bank.quads.get("dev", []), target_quads=28)
        if dev_quads:
            calib_batches = []
            for start in range(0, len(dev_quads), 4):
                sub_q = dev_quads[start : start + 4]
                ids = [idx for q in sub_q for idx in q["indices"]]
                calib_batches.append(bank.collate(ids, dev))
            warm_sens = collect_output_edit_gn_sensitivities(
                model, calib_batches, dit_readout=dit_readout, num_loops=tcfg.eval_loops
            )
            print(f"QAT_SEFT_GN_WARMSTART {qat_tag}: calibrated {len(warm_sens)} layers", flush=True)

    wrap_stats = wrap_model_for_ste_qat(
        model,
        group_size=tcfg.qat_group_size,
        keep_readout_fp16=True,
        mixed_precision=tcfg.qat_mixed_precision,
        quantize_embeddings=True,
        seft_warm_sensitivities=warm_sens,
    )
    del warm_sens
    # After merge + QAT, checkpoint holds all 24L + head weights -> record backbone_mode='full'
    qat_ecfg = EncoderConfig(**{**model.cfg.to_dict(), "pyramid_taps": model.cfg.pyramid_taps, "backbone_mode": "full"})
    print(f"QAT_INIT {qat_tag}: {wrap_stats}", flush=True)

    qat_head_lr = tcfg.head_lr * tcfg.qat_lr_scale
    qat_bb_lr = tcfg.backbone_lr * tcfg.qat_lr_scale
    param_groups = _build_adamw_param_groups(
        model, head_lr=qat_head_lr, backbone_lr=qat_bb_lr, weight_decay=tcfg.weight_decay
    )
    optim = torch.optim.AdamW(
        param_groups, betas=(0.9, 0.95), fused=(dev.type == "cuda")
    )

    # During QAT, lock body_raw_end_weight directly at its post-anneal value (no second warmup)
    qat_tcfg = TrainConfig(
        **{
            **asdict(tcfg),
            "steps": tcfg.qat_steps,
            "dit_probe_layers": tcfg.dit_probe_layers,
            "w_raw": tcfg.w_raw,
            "body_raw_end_weight": tcfg.body_raw_end_weight,
        }
    )

    qat_dir = out_dir / qat_tag
    qat_dir.mkdir(parents=True, exist_ok=True)
    best_path = qat_dir / "best_delta.safetensors"
    qat_meta = {
        "mixed_precision": tcfg.qat_mixed_precision,
        "group_size": tcfg.qat_group_size,
        "keep_readout_fp16": True,
        "quantize_embeddings": True,
        "qat_steps": tcfg.qat_steps,
        "wrap_stats": wrap_stats,
    }
    write_json(
        qat_dir / "config.json",
        {
            "arm_tag": qat_tag,
            "encoder": qat_ecfg.to_dict(),
            "train": asdict(qat_tcfg),
            "qat": qat_meta,
            "params": model.parameter_summary(),
        },
    )

    # Baseline dev score right after QAT wrap (step 0)
    def _score_dev(dev_res: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        key_t = f"T{tcfg.eval_loops}" if model.cfg.is_looped else "T1"
        cur = dev_res[key_t]
        ref_val = cur["refiner_rmse"] if cur["refiner_rmse"] is not None else cur["body_rmse"]
        if tcfg.body_raw_end_weight < 0.5 and cur["refiner_rmse"] is not None:
            sc = 0.55 * ref_val + 0.30 * cur["suffix_rmse"] + 0.15 * cur["body_rmse"]
        else:
            sc = 0.50 * cur["body_rmse"] + 0.30 * cur["suffix_rmse"] + 0.20 * ref_val
        return sc, cur

    dev0 = evaluate_dev(model, bank, dit_readout, qat_tcfg, dev, loop_counts=(tcfg.eval_loops,))
    best_score, cur0 = _score_dev(dev0)
    best_step = 0
    atomic_write(best_path, lambda p: save_file(_snapped_qat_state_dict(model), str(p)))
    history: list[dict[str, Any]] = [{"step": 0, "score": best_score, "dev": dev0}]
    print(
        f"  QAT_DEV [{qat_tag}] step 0: body={cur0['body_rmse']:.4f} "
        f"suffix={cur0['suffix_rmse']:.4f} ref={cur0['refiner_rmse']} cos={cur0['body_cos']:.4f}",
        flush=True,
    )

    train_quads = bank.quads.get("train", [])
    bucket_queue: list[list[int]] = []
    t_start = time.perf_counter()

    for step in range(1, tcfg.qat_steps + 1):
        model.train()
        for pg in optim.param_groups:
            pg["lr"] = cosine_lr(step - 1, tcfg.qat_steps, pg["base_lr"], warmup_ratio=0.05)

        use_quad = bool(train_quads) and (step % tcfg.quad_every == 0)
        if use_quad:
            chosen = rng.sample(train_quads, min(tcfg.quad_batch, len(train_quads)))
            indices = [idx for q in chosen for idx in q["indices"]]
            quad_ops = [int(q["op_id"]) for q in chosen]
        elif tcfg.length_bucketed:
            if not bucket_queue:
                bucket_queue = build_length_bucketed_batches(
                    bank.train_indices, bank.lengths, tcfg.batch_size, rng
                )
            indices = bucket_queue.pop()
            quad_ops = None
        else:
            indices = rng.sample(bank.train_indices, min(tcfg.batch_size, len(bank.train_indices)))
            quad_ops = None

        batch = bank.collate(indices, dev)
        loops_t = rng.randint(tcfg.loop_min, tcfg.loop_max) if model.cfg.is_looped else None
        optim.zero_grad(set_to_none=True)
        # Pass step_idx = tcfg.steps + step so body_raw_anneal stays locked at body_raw_end_weight
        # while still cycling stratified DiT probe layers cleanly!
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss, metrics = compute_step_loss(
                model, batch, dit_readout, tcfg, tcfg.steps + step, num_loops=loops_t, quad_op_ids=quad_ops
            )
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip))
        optim.step()

        if step == 1 or step % 50 == 0 or step == tcfg.qat_steps:
            print(
                f"[{qat_tag}] step {step}/{tcfg.qat_steps} "
                f"loss={metrics['total']:.4f} raw={metrics['raw']:.4f} ref={metrics['refiner']:.4f} "
                f"kv={metrics['kv_multi']:.4f} gn={grad_norm:.2f} ({time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )

        if step % tcfg.qat_eval_every == 0 or step == tcfg.qat_steps:
            dev_res = evaluate_dev(model, bank, dit_readout, qat_tcfg, dev, loop_counts=(tcfg.eval_loops,))
            score, cur = _score_dev(dev_res)
            history.append({"step": step, "score": score, "dev": dev_res, "train_metrics": metrics})
            if score < best_score:
                best_score = score
                best_step = step
                atomic_write(best_path, lambda p: save_file(_snapped_qat_state_dict(model), str(p)))
            print(
                f"  QAT_DEV [{qat_tag}] step {step}: body={cur['body_rmse']:.4f} "
                f"suffix={cur['suffix_rmse']:.4f} ref={cur['refiner_rmse']} "
                f"cos={cur['body_cos']:.4f} (best={best_score:.4f}@{best_step})",
                flush=True,
            )
            write_json(qat_dir / "history.json", history)

    unwrap_ste_qat_inplace(model, snap_weights=True)
    qat_summary = {
        "arm_tag": qat_tag,
        "arm": tcfg.arm,
        "backbone": tcfg.backbone,
        "qat": qat_meta,
        "best_step": best_step,
        "best_score": best_score,
        "elapsed_seconds": time.perf_counter() - t_start,
        "checkpoint": str(best_path),
    }
    write_json(qat_dir / "summary.json", qat_summary)
    print(f"QAT_DONE {qat_tag}: best={best_score:.4f}@{best_step}", flush=True)
    return qat_summary


def train_arm(
    bank: TeacherFeatureBank,
    out_dir: Path,
    tcfg: TrainConfig,
    *,
    dit_readout: MultiDepthDiTReadout | None = None,
    backbone: nn.Module | None = None,
    device: str = "cuda",
    arm_tag: str | None = None,
) -> dict[str, Any]:
    """Train one ablation arm end-to-end with differential LR, checkpointing, and T-scaling eval."""
    dev = torch.device(device)
    torch.manual_seed(tcfg.seed)
    rng = random.Random(tcfg.seed)
    tag = arm_tag or tcfg.arm

    ecfg = default_config_for_arm(
        tcfg.arm,
        backbone=tcfg.backbone,
        backbone_mode=tcfg.backbone_mode,
        lora_rank=tcfg.lora_rank,
        lora_alpha=tcfg.lora_alpha,
        unfreeze_from_layer=tcfg.unfreeze_from_layer,
        default_loops=tcfg.eval_loops,
    )
    if backbone is None:
        backbone = load_qwen_text_backbone(
            backbone=ecfg.backbone, keep_layers=ecfg.keep_layers, device=dev
        )
    if tcfg.grad_checkpoint and hasattr(backbone, "gradient_checkpointing_enable"):
        backbone.gradient_checkpointing_enable()
        print(f"GRAD_CHECKPOINT: enabled on {ecfg.backbone} backbone", flush=True)
    model = MossCombEncoder(ecfg, backbone).to(dev)

    # Fit exact teacher role means & scales on training slice (first 2048 train prompts)
    fit_ids = bank.train_indices[: min(2048, len(bank.train_indices))]
    fit_chunks_y, fit_chunks_r, fit_chunks_v = [], [], []
    for start in range(0, len(fit_ids), 64):
        b_fit = bank.collate(fit_ids[start : start + 64], dev)
        fit_chunks_y.append(b_fit["y"].float().reshape(-1, 4096))
        fit_chunks_r.append(b_fit["role_ids"].reshape(-1))
        fit_chunks_v.append(b_fit["attention_mask"].reshape(-1))
    model.readout.fit_role_priors(
        torch.cat(fit_chunks_y, dim=0),
        torch.cat(fit_chunks_r, dim=0),
        torch.cat(fit_chunks_v, dim=0),
    )
    del fit_chunks_y, fit_chunks_r, fit_chunks_v

    psummary = model.parameter_summary()
    print(f"TRAIN_INIT {tag} ({ecfg.backbone}/{ecfg.arm}): {psummary}", flush=True)

    if tcfg.compile_head and dev.type == "cuda":
        try:
            hb = model.head_blocks
            if isinstance(hb, nn.ModuleList):
                for idx in range(len(hb)):
                    hb[idx] = torch.compile(hb[idx], dynamic=True)
            elif hb is not None:
                # Compile standard forward() child modules inside looped blocks (avoids OptimizedModule
                # hiding custom methods like `.forward_step()` / `.initial_slots()`).
                for child_name in (
                    "block",
                    "token_block",
                    "local_ffn",
                    "slot_read",
                    "slot_ops",
                    "slot_ffn",
                    "token_writeback",
                    "writeback",
                    "contraction_gate",
                    "body_contraction_gate",
                    "suffix_contraction_gate",
                ):
                    if hasattr(hb, child_name):
                        setattr(hb, child_name, torch.compile(getattr(hb, child_name), dynamic=True))
            if model.pyramid_tap is not None:
                model.pyramid_tap = torch.compile(model.pyramid_tap, dynamic=True)
            model.readout = torch.compile(model.readout, dynamic=True)
            if dit_readout is not None and not hasattr(dit_readout.text_embedder, "_orig_mod"):
                dit_readout.text_embedder = torch.compile(dit_readout.text_embedder, dynamic=True)
            print("COMPILE_HEAD: enabled torch.compile(dynamic=True) on head submodules + readout + refiner", flush=True)
        except Exception as exc:
            print(f"COMPILE_HEAD_FALLBACK: {exc}", flush=True)

    # Differential LR parameter groups (zero weight decay on 1D/norms/biases/GDN A_log & dt_bias)
    param_groups = _build_adamw_param_groups(
        model, head_lr=tcfg.head_lr, backbone_lr=tcfg.backbone_lr, weight_decay=tcfg.weight_decay
    )

    optim = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )

    arm_dir = out_dir / tag
    arm_dir.mkdir(parents=True, exist_ok=True)
    best_path = arm_dir / "best_delta.safetensors"
    write_json(
        arm_dir / "config.json",
        {"arm_tag": tag, "encoder": ecfg.to_dict(), "train": asdict(tcfg), "params": psummary},
    )

    train_quads = bank.quads.get("train", [])
    bucket_queue: list[list[int]] = []
    best_score = float("inf")
    best_step = 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for step in range(1, tcfg.steps + 1):
        model.train()
        for pg in optim.param_groups:
            pg["lr"] = cosine_lr(step - 1, tcfg.steps, pg["base_lr"], tcfg.warmup_ratio)

        use_quad = bool(train_quads) and (step % tcfg.quad_every == 0)
        if use_quad:
            # Sample quad_batch quads covering distinct op types for strong SEFT-28 contrast!
            chosen = rng.sample(train_quads, min(tcfg.quad_batch, len(train_quads)))
            indices = [idx for q in chosen for idx in q["indices"]]
            quad_ops = [int(q["op_id"]) for q in chosen]
        elif tcfg.length_bucketed:
            if not bucket_queue:
                bucket_queue = build_length_bucketed_batches(
                    bank.train_indices, bank.lengths, tcfg.batch_size, rng
                )
            indices = bucket_queue.pop()
            quad_ops = None
        else:
            indices = rng.sample(bank.train_indices, min(tcfg.batch_size, len(bank.train_indices)))
            quad_ops = None

        batch = bank.collate(indices, dev)
        loops_t = rng.randint(tcfg.loop_min, tcfg.loop_max) if ecfg.is_looped else None

        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss, metrics = compute_step_loss(
                model, batch, dit_readout, tcfg, step, num_loops=loops_t, quad_op_ids=quad_ops
            )
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip))
        optim.step()

        if step == 1 or step % 50 == 0 or step == tcfg.steps:
            if ecfg.arm == "v3_pyramid_comb":
                extra_s = (
                    f" sink={metrics['sink_mass']:.2f} ab={metrics['alpha_body']:.2f} "
                    f"as={metrics['alpha_suffix']:.2f} div={metrics['slot_div']:.3f} "
                    f"b_raw={metrics['body_raw_scale']:.2f}"
                )
            elif ecfg.is_comb_v2:
                extra_s = (
                    f" sink={metrics['sink_mass']:.2f} alpha={metrics['alpha_mean']:.2f} div={metrics['slot_div']:.3f}"
                )
            elif ecfg.is_v3:
                extra_s = f" b_raw={metrics['body_raw_scale']:.2f}"
            else:
                extra_s = ""
            print(
                f"[{tag}] step {step}/{tcfg.steps} T={loops_t} "
                f"loss={metrics['total']:.4f} raw={metrics['raw']:.4f} ref={metrics['refiner']:.4f} "
                f"kv={metrics['kv_multi']:.4f} seft={metrics['seft_pair']:.3f}/{metrics['seft_contrast']:.3f}"
                f"{extra_s} gn={grad_norm:.2f} ({time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )

        if step % tcfg.eval_every == 0 or step == tcfg.steps:
            dev_res = evaluate_dev(model, bank, dit_readout, tcfg, dev, loop_counts=(tcfg.eval_loops,))
            key_t = f"T{tcfg.eval_loops}" if ecfg.is_looped else "T1"
            cur = dev_res[key_t]
            ref_val = cur["refiner_rmse"] if cur["refiner_rmse"] is not None else cur["body_rmse"]
            if tcfg.body_raw_end_weight < 0.5 and cur["refiner_rmse"] is not None:
                # v3/v4 DiT-native selection: prioritize Refiner & suffix fidelity while preventing body drift
                score = 0.55 * ref_val + 0.30 * cur["suffix_rmse"] + 0.15 * cur["body_rmse"]
            else:
                score = 0.50 * cur["body_rmse"] + 0.30 * cur["suffix_rmse"] + 0.20 * ref_val
            entry = {"step": step, "score": score, "dev": dev_res, "train_metrics": metrics}
            history.append(entry)
            if score < best_score:
                best_score = score
                best_step = step
                atomic_write(best_path, lambda p: save_file(model.trainable_state_dict(), str(p)))
            print(
                f"  DEV [{tag}] step {step}: body={cur['body_rmse']:.4f} "
                f"suffix={cur['suffix_rmse']:.4f} ref={cur['refiner_rmse']} "
                f"cos={cur['body_cos']:.4f} (best={best_score:.4f}@{best_step})",
                flush=True,
            )
            write_json(arm_dir / "history.json", history)

    # Reload best checkpoint and run test-time scaling sweep T in {1, 2, 4, 6, 8}!
    model.load_trainable_state_dict(load_file(str(best_path), device=str(dev)))
    t_sweep = evaluate_dev(
        model,
        bank,
        dit_readout,
        tcfg,
        dev,
        loop_counts=(1, 2, 4, 6, 8) if ecfg.is_looped else (1,),
    )
    summary = {
        "arm_tag": tag,
        "arm": tcfg.arm,
        "backbone": tcfg.backbone,
        "best_step": best_step,
        "best_score": best_score,
        "elapsed_seconds": time.perf_counter() - t_start,
        "params": psummary,
        "t_scaling_dev": t_sweep,
        "checkpoint": str(best_path),
    }
    write_json(arm_dir / "summary.json", summary)
    print(f"TRAIN_DONE {tag}: best={best_score:.4f}@{best_step} T-sweep={t_sweep}", flush=True)

    # Optional end-to-end STE QAT post-training phase (saves clean sibling `<tag>_qat` dir!)
    if tcfg.qat_steps > 0:
        # Free main-stage AdamW buffers before QAT allocates its own FP32 optimizer
        del optim
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        summary["qat_summary"] = run_ste_qat_phase(
            model,
            bank,
            out_dir,
            tcfg,
            dit_readout=dit_readout,
            device=device,
            arm_tag=tag,
        )
        write_json(arm_dir / "summary.json", summary)
    return summary
