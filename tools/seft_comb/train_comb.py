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
    _masked_block_forward,
    _rotate,
    _situ,
    atomic_write,
    build_batched_rope,
    compute_timestep_modulation,
    dit_velocity_batch,
    dit_velocity_batch_differentiable,
    load_moss_component,
    load_pinned_pipeline_module,
    write_json,
)
from .comb_encoder import (
    EncoderConfig,
    LoRALinear,
    MossCombEncoder,
    default_config_for_arm,
    load_qwen_text_backbone,
)
from .quantize_seft import (
    VALID_MIXED_PROFILES,
    VALID_QAT_MODES,
    collect_output_edit_gn_sensitivities,
    quantize_tensor_rtn,
    select_balanced_calib_quads,
    STEQuantLinear,
    unwrap_ste_qat_inplace,
    wrap_model_for_ste_qat,
)
from .seft_data import EDIT_OPS, CanonicalPairBank, TeacherFeatureBank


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
    dit_fisher: bool = False  # v6 Innovation 2: offline DiT CFG-Jacobian Fisher weighting on K/V probes
    dit_svd_raw: bool = False  # v7 MOSS-DiT Innovation #1: project raw_loss onto 3072d SVD row space (drop 1024d null space!)
    dit_text_traj: bool = False  # experimental opt-in (OFF by default: pure-text 42L rollout is OOD without image tokens)
    w_text_traj: float = 0.25
    text_traj_every: int = 3
    asym_kv_loss: bool = False  # v7 MOSS-DiT Innovation #5: direction-focused K + magnitude+direction V
    pyramid_taps: tuple[int, ...] | None = None  # optional override (e.g. (3,7,11,15,19) for v6.5 / v7)
    enable_seft_loss: bool = False  # True automatically for arm4; opt-in via --seft-loss for v2/v3/v4 arms
    eval_every: int = 300
    backbone_mode: str = "lora"
    lora_rank: int = 32
    lora_alpha: float = 64.0
    unfreeze_from_layer: int = 16
    neuro_evict_frac: float = -1.0  # <0 -> auto (0.30 for v8_*, 0.0 otherwise); >0 runs CT scan + Targeted Neurogenesis!
    compile_head: bool = False
    grad_checkpoint: bool = False
    length_bucketed: bool = True
    balance_lang: bool = False  # default OFF (mixed natural bucketing); opt-in uses IN-BATCH mixing (never pure-lang steps!)
    comp_floor: float = 0.0  # v8.2 anti-dilution floor for compositional/SEFT/concept/OCR batches on huge 100k+ caches
    # Optional end-to-end STE QAT post-training phase (saves clean sibling dir `<arm_tag><suffix>`)
    qat_steps: int = 0
    qat_lr_scale: float = 0.25
    qat_mode: str = "auto"  # 'auto' (-> 'lora_ste' for LoRA arms, 'full_ste' for full), 'lora_ste', 'full_ste'
    qat_mixed_precision: str = "gdn_attn_head_int8"
    qat_group_size: int = 64
    qat_eval_every: int = 200
    qat_warm_seft_gn: bool = True
    qat_tag_suffix: str = "_qat"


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
        keep_dit_for_traj: bool = False,
        traj_layers: tuple[int, ...] = (10, 21, 31, 41),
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

        # v7 MOSS-DiT Innovation #3: optional frozen DiT reference for pure-text self-evolution trajectory
        self._traj_dit_layers = dit.layers.eval().requires_grad_(False) if keep_dit_for_traj else None
        n_dit_l = len(dit.layers)
        valid_traj = tuple(i for i in traj_layers if 0 <= i < n_dit_l)
        if keep_dit_for_traj and not valid_traj and n_dit_l > 0:
            valid_traj = (n_dit_l - 1,)
        self.traj_layers = valid_traj

        self.rope_cache: dict[int, torch.Tensor] = {}
        self.traj_rope_cache: dict[int, torch.Tensor] = {}
        mods = []
        mods_full = []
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
                mods_full.append(m.float())  # [6, D]

            # v7 MOSS-DiT Innovation #1: Exact SVD row-space basis of `text_embedder.proj` [D_dit, D_raw]
            # Drops the 1,024-dim exact mathematical null space ker(W_proj) from raw_loss!
            w_proj = self.text_embedder.proj.weight.detach().float()
            _, svd_s, svd_vh = torch.linalg.svd(w_proj, full_matrices=False)
            w_sig = (svd_s / svd_s.mean().clamp_min(1e-6)).clamp_min(1e-6).sqrt().clamp(0.35, 2.5)
            w_sig = w_sig / w_sig.square().mean().sqrt().clamp_min(1e-6)
            svd_proj = (svd_vh * w_sig[:, None]).contiguous()  # [rank, D_raw]

        self.register_buffer("time_mods", torch.stack(mods, dim=0))  # [4, 2, D]
        self.register_buffer("time_mods_full", torch.stack(mods_full, dim=0))  # [4, 6, D]
        self.register_buffer("svd_proj", svd_proj)  # [D_dit, D_raw] (singular-value weighted)
        self.register_buffer("svd_vh", svd_vh.contiguous())  # [D_dit, D_raw] (exact orthonormal row basis)
        # Optional v6 Innovation-2 offline CFG-Jacobian Fisher weights (None -> uniform 1.0)
        self.register_buffer("fisher_layer_w", None)
        self.register_buffer("fisher_k_w", None)
        self.register_buffer("fisher_v_w", None)

    def set_fisher_weights(
        self,
        layer_w: torch.Tensor,
        k_w: torch.Tensor,
        v_w: torch.Tensor,
    ) -> None:
        """Install offline-calibrated DiT CFG-Jacobian Fisher weights for `self.probe_layers`."""
        dev = self.time_mods.device
        lw = layer_w.detach().float().to(dev)
        kw = k_w.detach().float().to(dev)
        vw = v_w.detach().float().to(dev)
        n_probes = len(self.probe_layers)
        if lw.shape[0] != n_probes:
            idx = torch.tensor(self.probe_layers, device=dev, dtype=torch.long)
            lw = lw[idx]
            kw = kw[idx]
            vw = vw[idx]
        lw = lw.clamp(0.25, 3.0)
        lw = lw / lw.mean().clamp_min(1e-6)
        kw = kw.clamp(0.35, 2.5)
        kw = kw / kw.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        vw = vw.clamp(0.35, 2.5)
        vw = vw / vw.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        self.fisher_layer_w = lw.contiguous()
        self.fisher_k_w = kw.contiguous()
        self.fisher_v_w = vw.contiguous()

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

    def multidepth_kv_with_indices(
        self, z_3072: torch.Tensor, step_idx: int
    ) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        """Compute `(probe_idx, K, V)` projections at sampled early/mid/deep DiT blocks."""
        tm = self.time_mods[step_idx % self.time_mods.shape[0]]
        shift_a, scale_a = tm[0], tm[1]
        outputs: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        for p_idx in self.select_probe_indices(step_idx):
            probe = self.probes[p_idx]
            w_dtype = probe["k"].weight.dtype
            h = (probe["norm1"](z_3072).float() * (1.0 + scale_a) + shift_a).to(w_dtype)
            k = probe["k_norm"](probe["k"](h).unflatten(-1, (self.heads, -1))).flatten(2)
            v = probe["v"](h)
            outputs.append((p_idx, k, v))
        return outputs

    def multidepth_kv(self, z_3072: torch.Tensor, step_idx: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Compute (K, V) projections at sampled early/mid/deep DiT blocks for a sampled timestep."""
        return [(k, v) for _, k, v in self.multidepth_kv_with_indices(z_3072, step_idx)]

    def multidepth_text_trajectory(
        self,
        z_3072: torch.Tensor,
        valid_mask: torch.Tensor | None,
        step_idx: int,
    ) -> list[tuple[int, torch.Tensor]]:
        """v7 MOSS-DiT Innovation #3: Pure-text self-evolution trajectory through frozen MOSS DiT!

        Passes ONLY the text sequence `[B, S, 3072]` (no 1024 image patches -> 25x cheaper!) through
        MOSS DiT's shared single-stream blocks with gradient checkpointing, capturing real evolved
        deep text representations after `_situ` FFN saturation & `shared_block_modulation(t)`.
        """
        if self._traj_dit_layers is None or not self.traj_layers:
            return []
        b, s, _ = z_3072.shape
        dev = z_3072.device
        dtype = self._traj_dit_layers[0].proj["q"].weight.dtype
        if s not in self.traj_rope_cache or self.traj_rope_cache[s].device != dev:
            with torch.no_grad():
                self.traj_rope_cache[s] = self.rope(1, 1, s, dev)[:, 1:].to(dtype).clone()
        rope_t = self.traj_rope_cache[s]
        mod_b = self.time_mods_full[step_idx % self.time_mods_full.shape[0]].unsqueeze(0).expand(b, -1, -1)

        if valid_mask is None or bool(valid_mask.all().item()):
            sdpa_mask = None
            vm_f = None
        else:
            vm = valid_mask.bool()
            sdpa_mask = vm[:, None, None, :]
            vm_f = vm.unsqueeze(-1).to(dtype)

        x = z_3072.to(dtype)
        if vm_f is not None:
            x = x * vm_f

        tap_set = set(self.traj_layers)
        max_tap = max(self.traj_layers)
        outputs: list[tuple[int, torch.Tensor]] = []
        for idx in range(max_tap + 1):
            layer = self._traj_dit_layers[idx]
            if torch.is_grad_enabled() and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(
                    _masked_block_forward,
                    layer,
                    x,
                    rope_t,
                    mod_b,
                    sdpa_mask,
                    use_reentrant=False,
                )
            else:
                x = _masked_block_forward(layer, x, rope_t, mod_b, sdpa_mask)
            if vm_f is not None:
                x = x * vm_f
            if idx in tap_set:
                outputs.append((idx, x))
        return outputs


def calibrate_dit_probe_fisher(
    dit,
    dit_readout: MultiDepthDiTReadout,
    bank: TeacherFeatureBank,
    *,
    neg_4096: torch.Tensor | None = None,
    skip_negative: tuple[int, ...] = (),
    device: str | torch.device = "cuda",
    num_samples: int = 32,
    batch_size: int = 4,
    resolution: int = 256,
    timesteps: tuple[float, ...] = (840.0, 640.0, 420.0),
    shift: float = 5.0,
    seed: int = 202606,
) -> dict[str, torch.Tensor]:
    """v6 Innovation 2: Offline 42-Layer MOSS DiT CFG-Jacobian Fisher Calibration.

    Measures the exact per-layer & per-channel Gauss-Newton sensitivity of the MOSS DiT
    velocity field `v_DiT(x_t, t, R(c))` with respect to every layer's text K/V projections:
      - Probe 1 (directional CFG-Delta): `d <u_cfg, v_DiT> / d (k_l, v_l)` where
        `u_cfg = (v_tea - v_uncond) / rms(v_tea - v_uncond)` targets pure text guidance!
      - Probe 2 (isotropic Hutchinson-Rademacher): `d <r, v_DiT> / d (k_l, v_l)` guarantees
        Theorem-5 Null-Space Completeness across all spatial/channel directions.
    Combines both with square-root damping & bounded clamping (`layer_w in [0.25, 3.0]`,
    `k_w/v_w in [0.35, 2.5]`, unit-mean normalized) for ZERO extra training step cost!
    """
    if resolution % 16 != 0:
        raise ValueError(f"resolution must be divisible by 16, got {resolution}")
    dev = torch.device(device)
    dit.eval().requires_grad_(False)
    dit_readout.eval().requires_grad_(False)

    n_layers = len(dit.layers)
    dim = int(dit.config.dim)
    latent_c = int(dit.config.latent_channels)
    lh = lw_sp = resolution // 16
    hw = lh * lw_sp
    v_dtype = dit.video_embedder.weight.dtype

    # Strictly balanced ZH/EN dev subset sorted by length for clean low-pad batches
    dev_zh = bank.dev_zh_indices[: num_samples // 2]
    dev_en = bank.dev_en_indices[: num_samples - len(dev_zh)]
    sample_ids = sorted(dev_zh + dev_en, key=lambda i: int(bank.lengths[i]))
    if not sample_ids:
        sample_ids = sorted(bank.dev_indices[:num_samples], key=lambda i: int(bank.lengths[i]))
    if not sample_ids:
        sample_ids = sorted(bank.train_indices[:num_samples], key=lambda i: int(bank.lengths[i]))

    neg_ref = None
    neg_len = 0
    if neg_4096 is not None:
        neg_in = neg_4096.unsqueeze(0) if neg_4096.ndim == 2 else neg_4096
        neg_in = neg_in.to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            neg_ref = dit_readout.refine(
                neg_in, valid_mask=torch.ones((1, neg_in.shape[1]), device=dev, dtype=torch.bool)
            ).to(v_dtype)
        neg_len = int(neg_ref.shape[1])

    k_cfg = torch.zeros((n_layers, dim), device=dev, dtype=torch.float32)
    v_cfg = torch.zeros((n_layers, dim), device=dev, dtype=torch.float32)
    k_hutch = torch.zeros((n_layers, dim), device=dev, dtype=torch.float32)
    v_hutch = torch.zeros((n_layers, dim), device=dev, dtype=torch.float32)
    active_acc: list[tuple[torch.Tensor, torch.Tensor]] = [(k_hutch, v_hutch)]
    active_vm: list[torch.Tensor] = [torch.ones((1, 1, 1), device=dev, dtype=torch.float32)]

    # Register ephemeral hooks on every layer's k_norm & proj['v'] to accumulate exact text-slice gradients
    fwd_handles = []
    for li, layer in enumerate(dit.layers):
        def _make_k_hook(layer_idx: int):
            def _fwd_hook(_mod, _inp, out):
                if out.requires_grad:
                    def _on_grad(grad):
                        ka, _ = active_acc[0]
                        g_txt = grad[:, hw:].flatten(2).detach().float() * active_vm[0]
                        ka[layer_idx].add_(g_txt.square().sum(dim=(0, 1)))
                    out.register_hook(_on_grad)
            return _fwd_hook

        def _make_v_hook(layer_idx: int):
            def _fwd_hook(_mod, _inp, out):
                if out.requires_grad:
                    def _on_grad(grad):
                        _, va = active_acc[0]
                        g_txt = grad[:, hw:].detach().float() * active_vm[0]
                        va[layer_idx].add_(g_txt.square().sum(dim=(0, 1)))
                    out.register_hook(_on_grad)
            return _fwd_hook

        fwd_handles.append(layer.k_norm.register_forward_hook(_make_k_hook(li)))
        fwd_handles.append(layer.proj["v"].register_forward_hook(_make_v_hook(li)))

    gen = torch.Generator(device="cpu").manual_seed(seed)
    has_cfg = False
    n_tokens_tot = 0.0

    def _shifted_sigma(t_v: float) -> float:
        s_raw = max(min(t_v / 1000.0, 1.0), 1e-4)
        return (shift * s_raw) / (1.0 + (shift - 1.0) * s_raw)

    try:
        with torch.enable_grad():
            for start in range(0, len(sample_ids), batch_size):
                sub = sample_ids[start : start + batch_size]
                batch = bank.collate(sub, dev)
                bsz = len(sub)
                vmask = batch["attention_mask"].bool()
                active_vm[0] = vmask.unsqueeze(-1).float()
                text_lens = [int(x) for x in batch["lengths"].tolist()]
                n_tokens_tot += float(vmask.float().sum().item()) * len(timesteps)

                with torch.no_grad():
                    rope, sdpa_mask = build_batched_rope(dit, lh, lw_sp, text_lens, dev, v_dtype)
                    t_ref_base = dit_readout.refine(batch["y"], valid_mask=vmask).to(v_dtype)
                    noise = torch.randn((bsz, latent_c, lh, lw_sp), generator=gen, dtype=torch.float32).to(dev)
                    mod_1000, head_1000 = compute_timestep_modulation(dit, 1000.0, dev)
                    v_init = dit_velocity_batch(dit, noise, t_ref_base, rope, sdpa_mask, mod_1000, head_1000)
                    neg_rope = (
                        build_batched_rope(dit, lh, lw_sp, [neg_len] * bsz, dev, v_dtype)[0]
                        if neg_ref is not None
                        else None
                    )

                for t_val in timesteps:
                    with torch.no_grad():
                        if t_val >= 950.0:
                            x_t = noise
                        else:
                            x_t = noise + (_shifted_sigma(t_val) - 1.0) * v_init
                        mod_t, head_t = compute_timestep_modulation(dit, t_val, dev)
                        u_cfg = None
                        if neg_ref is not None and neg_rope is not None:
                            v_tea = dit_velocity_batch(dit, x_t, t_ref_base, rope, sdpa_mask, mod_t, head_t)
                            skip_neg = frozenset(i for i in skip_negative if 0 <= i < n_layers)
                            v_unc = dit_velocity_batch(
                                dit,
                                x_t,
                                neg_ref.expand(bsz, -1, -1),
                                neg_rope,
                                None,
                                mod_t,
                                head_t,
                                skip_layers=skip_neg,
                            )
                            dv = (v_tea - v_unc).float()
                            u_cfg = dv / (dv.square().mean().sqrt().clamp_min(1e-4) * math.sqrt(dv.numel()))

                    # Single differentiable 42L DiT forward (`checkpoint_layers=False` at res=256 is fast & <3.5 GiB!)
                    t_ref_req = t_ref_base.detach().clone().requires_grad_(True)
                    v_out = dit_velocity_batch_differentiable(
                        dit,
                        x_t,
                        t_ref_req,
                        rope,
                        sdpa_mask,
                        mod_t,
                        head_t,
                        checkpoint_layers=False,
                    )
                    r_hutch = (
                        torch.randint(0, 2, v_out.shape, generator=gen, dtype=torch.int8)
                        .to(dev, dtype=torch.float32)
                        .mul_(2.0)
                        .sub_(1.0)
                        / math.sqrt(float(v_out.numel()))
                    )
                    if u_cfg is not None:
                        has_cfg = True
                        active_acc[0] = (k_cfg, v_cfg)
                        (v_out.float() * u_cfg).sum().backward(retain_graph=True)
                    active_acc[0] = (k_hutch, v_hutch)
                    (v_out.float() * r_hutch).sum().backward()
                    del v_out, t_ref_req
    finally:
        for hdl in fwd_handles:
            hdl.remove()

    # Combine CFG-Delta + isotropic Hutchinson Fisher with square-root damping & bounded clamping
    def _norm_tensor(t: torch.Tensor) -> torch.Tensor:
        return t / t.mean().clamp_min(1e-18)

    if has_cfg:
        f_k = 0.5 * _norm_tensor(k_cfg) + 0.5 * _norm_tensor(k_hutch)
        f_v = 0.5 * _norm_tensor(v_cfg) + 0.5 * _norm_tensor(v_hutch)
    else:
        f_k = _norm_tensor(k_hutch)
        f_v = _norm_tensor(v_hutch)

    raw_layer_energy = 0.5 * (f_k.mean(dim=-1) + f_v.mean(dim=-1))  # [L]
    layer_w = (raw_layer_energy / raw_layer_energy.mean().clamp_min(1e-18)).clamp_min(1e-12).sqrt().clamp(0.25, 3.0)
    layer_w = layer_w / layer_w.mean().clamp_min(1e-6)

    k_w = (f_k / f_k.mean(dim=-1, keepdim=True).clamp_min(1e-18)).clamp_min(1e-12).sqrt().clamp(0.35, 2.5)
    k_w = k_w / k_w.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    v_w = (f_v / f_v.mean(dim=-1, keepdim=True).clamp_min(1e-18)).clamp_min(1e-12).sqrt().clamp(0.35, 2.5)
    v_w = v_w / v_w.mean(dim=-1, keepdim=True).clamp_min(1e-6)

    top_idx = torch.topk(layer_w, k=min(5, n_layers)).indices.tolist()
    bot_idx = torch.topk(-layer_w, k=min(5, n_layers)).indices.tolist()
    print(
        f"DIT_FISHER_CALIBRATED ({n_layers}L, samples={len(sample_ids)}, cfg_delta={has_cfg}, tokens={int(n_tokens_tot)}): "
        f"top5={[(i, round(float(layer_w[i]), 2)) for i in top_idx]} "
        f"bot5={[(i, round(float(layer_w[i]), 2)) for i in bot_idx]}",
        flush=True,
    )
    return {
        "layer_w": layer_w.detach().cpu().contiguous(),
        "k_w": k_w.detach().cpu().contiguous(),
        "v_w": v_w.detach().cpu().contiguous(),
        "raw_layer_energy": raw_layer_energy.detach().cpu().contiguous(),
    }


def build_multidepth_readout(
    device: str = "cuda",
    probe_layers: tuple[int, ...] = (0, 14, 28),
    *,
    sample_probes_per_step: int = 0,
    fisher_weights: dict[str, torch.Tensor] | None = None,
    keep_dit_for_traj: bool = False,
    traj_layers: tuple[int, ...] = (10, 21, 31, 41),
) -> MultiDepthDiTReadout:
    api = load_pinned_pipeline_module()
    dit = load_moss_component(api, "transformer", device=device)
    if probe_layers == (-1,):
        probe_layers = tuple(range(len(dit.layers)))
    readout = MultiDepthDiTReadout(
        dit,
        probe_layers=probe_layers,
        sample_probes_per_step=sample_probes_per_step,
        keep_dit_for_traj=keep_dit_for_traj,
        traj_layers=traj_layers,
    ).to(device)
    if fisher_weights is not None:
        readout.set_fisher_weights(
            fisher_weights["layer_w"], fisher_weights["k_w"], fisher_weights["v_w"]
        )
    # Free unused transformer blocks unless keeping full frozen DiT for pure-text trajectory!
    if not keep_dit_for_traj:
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
    channel_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    p, y = pred.float(), target.float()
    if channel_weight is None:
        rel_mse = (p - y).square().mean(dim=-1) / y.square().mean(dim=-1).clamp_min(1e-6)
        cos_loss = 1.0 - F.cosine_similarity(p, y, dim=-1, eps=1e-6)
    else:
        cw = channel_weight.to(device=p.device, dtype=torch.float32)
        rel_mse = ((p - y).square() * cw).mean(dim=-1) / (y.square() * cw).mean(dim=-1).clamp_min(1e-6)
        num = (p * y * cw).sum(dim=-1)
        den = (
            (p.square() * cw).sum(dim=-1).clamp_min(1e-12)
            * (y.square() * cw).sum(dim=-1).clamp_min(1e-12)
        ).sqrt()
        cos_loss = 1.0 - (num / den)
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


def svd_row_space_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    svd_proj: torch.Tensor,
    cos_weight: float = 0.30,
    *,
    denom: torch.Tensor | None = None,
) -> torch.Tensor:
    """v7 MOSS-DiT Innovation #1: Project 4096d raw features onto the exact 3072d SVD row space
    of `dit.text_embedder.proj`, completely eliminating the 1,024-dim DiT null space!
    """
    proj = svd_proj.to(device=pred.device, dtype=torch.float32)
    p_row = F.linear(pred.float(), proj)
    y_row = F.linear(target.float(), proj)
    return weighted_feature_loss(p_row, y_row, weights, cos_weight=cos_weight, denom=denom)


def asymmetric_v_loss(
    sv: torch.Tensor,
    tv: torch.Tensor,
    weights: torch.Tensor,
    *,
    channel_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """v7 MOSS-DiT Innovation #5: Unnormalized V loss emphasizing BOTH direction AND exact L2 norm."""
    base = weighted_feature_loss(sv, tv, weights, cos_weight=0.20, channel_weight=channel_weight)
    sn = sv.float().norm(dim=-1)
    tn = tv.float().norm(dim=-1).clamp_min(1e-6)
    norm_err = ((sn - tn) / tn).square()
    norm_loss = (norm_err * weights).sum() / weights.sum().clamp_min(1.0)
    return base + 0.15 * norm_loss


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

    # 1. Multi-step deep supervision in 4096d raw space (or v7 exact 3072d SVD row space!)
    # CRITICAL: normalize annealed w_raw_tok by un-annealed w.sum() so shrinking body weight
    # actually shrinks body gradient (preventing denominator renormalization!).
    preds = out["step_preds"] if out["step_preds"] else [out["pred"]]
    t_len = len(preds)
    step_w = [0.5 ** (t_len - 1 - i) for i in range(t_len)]
    sw_sum = sum(step_w)
    w_denom = w.sum().clamp_min(1.0)
    use_svd_raw = bool(cfg.dit_svd_raw and dit_readout is not None and hasattr(dit_readout, "svd_proj"))
    if use_svd_raw:
        raw_loss = sum(
            (sw / sw_sum)
            * svd_row_space_loss(p, y, w_raw_tok, dit_readout.svd_proj, cos_weight=0.30, denom=w_denom)
            for sw, p in zip(step_w, preds, strict=True)
        )
    else:
        raw_loss = sum(
            (sw / sw_sum) * weighted_feature_loss(p, y, w_raw_tok, cos_weight=0.30, denom=w_denom)
            for sw, p in zip(step_w, preds, strict=True)
        )

    final_pred = out["pred"]
    ref_loss = final_pred.new_zeros(())
    kv_loss = final_pred.new_zeros(())
    traj_loss = final_pred.new_zeros(())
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
            t_kvs = dit_readout.multidepth_kv_with_indices(t_ref, step_idx)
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

        s_kvs = dit_readout.multidepth_kv_with_indices(s_ref, step_idx)
        use_fisher = (
            dit_readout.fisher_layer_w is not None
            and dit_readout.fisher_k_w is not None
            and dit_readout.fisher_v_w is not None
        )
        kv_terms = []
        lw_sum = 0.0
        for (p_idx, sk, sv), (_, tk, tv) in zip(s_kvs, t_kvs, strict=True):
            if use_fisher:
                lw_i = float(dit_readout.fisher_layer_w[p_idx].item())
                kw_i = dit_readout.fisher_k_w[p_idx]
                vw_i = dit_readout.fisher_v_w[p_idx]
            else:
                lw_i = 1.0
                kw_i = None
                vw_i = None
            if cfg.asym_kv_loss:
                # v7 MOSS-DiT Innovation #5: K is post-k_norm (direction-focused), V is unnormalized (norm + direction)
                k_l = weighted_feature_loss(sk, tk, w, 0.65, channel_weight=kw_i)
                v_l = asymmetric_v_loss(sv, tv, w, channel_weight=vw_i)
            else:
                k_l = weighted_feature_loss(sk, tk, w, 0.25, channel_weight=kw_i)
                v_l = weighted_feature_loss(sv, tv, w, 0.25, channel_weight=vw_i)
            kv_terms.append(lw_i * 0.5 * (k_l + v_l))
            lw_sum += lw_i
        kv_loss = sum(kv_terms) / max(lw_sum, 1e-6)

        # 2b. v7 MOSS-DiT Innovation #3: 42-Layer Pure-Text Self-Evolution Trajectory Supervision!
        if (
            cfg.dit_text_traj
            and dit_readout._traj_dit_layers is not None
            and (step_idx % max(cfg.text_traj_every, 1) == 0)
        ):
            with torch.no_grad():
                t_trajs = dit_readout.multidepth_text_trajectory(t_ref, vmask, step_idx)
            s_trajs = dit_readout.multidepth_text_trajectory(s_ref, vmask, step_idx)
            if s_trajs:
                t_terms = []
                tw_sum = 0.0
                for (l_idx, sx), (_, tx) in zip(s_trajs, t_trajs, strict=True):
                    lw_t = 1.0
                    if use_fisher and l_idx in dit_readout.probe_layers:
                        p_pos = dit_readout.probe_layers.index(l_idx)
                        lw_t = float(dit_readout.fisher_layer_w[p_pos].item())
                    t_terms.append(lw_t * weighted_feature_loss(sx, tx, w, cos_weight=0.25))
                    tw_sum += lw_t
                traj_loss = sum(t_terms) / max(tw_sum, 1e-6)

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
        + cfg.w_text_traj * traj_loss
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
        "text_traj": float(traj_loss.detach()),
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


def build_balanced_length_bucketed_batches(
    zh_indices: list[int],
    en_indices: list[int],
    lengths,
    batch_size: int,
    rng: random.Random,
    *,
    jitter: float = 4.0,
    max_upsample: float = 1.25,
) -> list[list[int]]:
    """Build IN-BATCH mixed bilingual length-bucketed batches with gentle capped balancing.

    Fixes v4.1's segregated pure-ZH / pure-EN batch oscillation bug:
      1. Caps minority-language upsampling at `max_upsample` (default 1.25x) so narrow synthetic
         pools are never duplicated 3x-4x per epoch.
      2. Pools both languages into ONE length-sorted stream so EVERY batch contains mixed ZH+EN
         prompts of matched length (smooth bilingual AdamW momentum + minimal padding).
    """
    if not zh_indices or not en_indices:
        return build_length_bucketed_batches(zh_indices or en_indices, lengths, batch_size, rng, jitter=jitter)

    def _cap_upsample(pool: list[int], other_len: int) -> list[int]:
        if len(pool) >= other_len:
            return list(pool)
        target = min(other_len, int(round(len(pool) * max_upsample)))
        out = list(pool)
        extra = target - len(out)
        if extra > 0:
            out.extend(rng.sample(pool, min(extra, len(pool))))
        return out

    merged = _cap_upsample(zh_indices, len(en_indices)) + _cap_upsample(en_indices, len(zh_indices))
    return build_length_bucketed_batches(merged, lengths, batch_size, rng, jitter=jitter)


def sample_balanced_quads(
    train_quads: list[dict[str, Any]],
    zh_quads: list[dict[str, Any]],
    en_quads: list[dict[str, Any]],
    quad_batch: int,
    rng: random.Random,
    *,
    balance_lang: bool = True,
) -> list[dict[str, Any]]:
    """Sample `quad_batch` SEFT-28 edit quads with strict 50/50 ZH/EN balance & diverse op_ids."""
    if not balance_lang or not zh_quads or not en_quads or quad_batch < 2:
        return rng.sample(train_quads, min(quad_batch, len(train_quads)))

    n_zh = quad_batch // 2
    n_en = quad_batch - n_zh

    def _pick_diverse(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if k >= len(pool):
            return list(pool)
        # Prefer distinct op_ids inside each mini-batch for stronger SEFT-28 cross-op InfoNCE!
        by_op: dict[int, list[dict[str, Any]]] = {}
        for q in pool:
            by_op.setdefault(int(q["op_id"]), []).append(q)
        ops = list(by_op.keys())
        rng.shuffle(ops)
        picked: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        for op in ops:
            if len(picked) >= k:
                break
            cand = rng.choice(by_op[op])
            picked.append(cand)
            used_ids.add(cand["quad_id"])
        while len(picked) < k:
            cand = rng.choice(pool)
            if cand["quad_id"] not in used_ids:
                picked.append(cand)
                used_ids.add(cand["quad_id"])
        return picked

    chosen = _pick_diverse(zh_quads, n_zh) + _pick_diverse(en_quads, n_en)
    rng.shuffle(chosen)
    return chosen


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
        row_body_se = row_suf_se = row_cos_sum = 0.0
        has_row = dit_readout is not None and hasattr(dit_readout, "svd_vh")
        zh_body_se = zh_body_n = en_body_se = en_body_n = 0.0
        zh_ref_se = zh_ref_n = en_ref_se = en_ref_n = 0.0
        cos_sum = 0.0
        for start in range(0, len(dev_ids), cfg.batch_size):
            sub = dev_ids[start : start + cfg.batch_size]
            batch = bank.collate(sub, device)
            is_zh = torch.tensor(
                [1.0 if bank.record_langs[i] == "zh" else 0.0 for i in sub],
                device=device,
                dtype=torch.float32,
            )[:, None]
            is_en = 1.0 - is_zh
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

            body_f = body.float()
            suf_f = suf.float()
            body_se += float((rel * body_f).sum())
            body_n += float(body_f.sum())
            zh_body_se += float((rel * body_f * is_zh).sum())
            zh_body_n += float((body_f * is_zh).sum())
            en_body_se += float((rel * body_f * is_en).sum())
            en_body_n += float((body_f * is_en).sum())
            suf_se += float((rel * suf_f).sum())
            suf_n += float(suf_f.sum())
            cos_sum += float((cos * body_f).sum())

            if has_row:
                vh = dit_readout.svd_vh.to(device=p.device, dtype=torch.float32)
                p_row = F.linear(p, vh)
                y_row = F.linear(y, vh)
                row_rel = (p_row - y_row).square().mean(dim=-1) / y_row.square().mean(dim=-1).clamp_min(1e-6)
                row_cos = F.cosine_similarity(p_row, y_row, dim=-1, eps=1e-6)
                row_body_se += float((row_rel * body_f).sum())
                row_suf_se += float((row_rel * suf_f).sum())
                row_cos_sum += float((row_cos * body_f).sum())

            if dit_readout is not None:
                sr = dit_readout.refine(p, valid_mask=valid).float()
                tr = dit_readout.refine(y, valid_mask=valid).float()
                r_rel = (sr - tr).square().mean(dim=-1) / tr.square().mean(dim=-1).clamp_min(1e-6)
                val_f = valid.float()
                ref_se += float((r_rel * val_f).sum())
                ref_n += float(val_f.sum())
                zh_ref_se += float((r_rel * val_f * is_zh).sum())
                zh_ref_n += float((val_f * is_zh).sum())
                en_ref_se += float((r_rel * val_f * is_en).sum())
                en_ref_n += float((val_f * is_en).sum())

        results[f"T{t_loops}"] = {
            "body_rmse": math.sqrt(body_se / max(body_n, 1.0)),
            "suffix_rmse": math.sqrt(suf_se / max(suf_n, 1.0)),
            "body_cos": cos_sum / max(body_n, 1.0),
            "row_body_rmse": math.sqrt(row_body_se / max(body_n, 1.0)) if has_row else None,
            "row_suffix_rmse": math.sqrt(row_suf_se / max(suf_n, 1.0)) if has_row else None,
            "row_cos": (row_cos_sum / max(body_n, 1.0)) if has_row else None,
            "refiner_rmse": math.sqrt(ref_se / max(ref_n, 1.0)) if ref_n > 0 else None,
            "zh_body_rmse": math.sqrt(zh_body_se / max(zh_body_n, 1.0)) if zh_body_n > 0 else None,
            "en_body_rmse": math.sqrt(en_body_se / max(en_body_n, 1.0)) if en_body_n > 0 else None,
            "zh_refiner_rmse": math.sqrt(zh_ref_se / max(zh_ref_n, 1.0)) if zh_ref_n > 0 else None,
            "en_refiner_rmse": math.sqrt(en_ref_se / max(en_ref_n, 1.0)) if en_ref_n > 0 else None,
        }
    return results


def _build_adamw_param_groups(
    model: MossCombEncoder,
    *,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
    reborn_lr: float | None = None,
) -> list[dict[str, Any]]:
    """Build differential-LR AdamW groups with zero weight decay on 1D/norm/bias/GDN decay params."""
    head_decay, head_nodecay = [], []
    bb_decay, bb_nodecay = [], []
    reb_decay, reb_nodecay = [], []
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
        is_reborn = clean.endswith((".reborn_gate", ".reborn_up", ".reborn_down"))
        if is_reborn and reborn_lr is not None:
            if reborn_lr > 0.0:
                (reb_nodecay if no_decay else reb_decay).append(p)
        elif clean.startswith("backbone.") and not is_reborn:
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
    if reb_decay and reborn_lr is not None:
        groups.append({"params": reb_decay, "lr": reborn_lr, "base_lr": reborn_lr, "weight_decay": weight_decay})
    if reb_nodecay and reborn_lr is not None:
        groups.append({"params": reb_nodecay, "lr": reborn_lr, "base_lr": reborn_lr, "weight_decay": 0.0})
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
    if model.interleaved_bridges is not None:
        for k in list(model.interleaved_bridges.keys()):
            if hasattr(model.interleaved_bridges[k], "_orig_mod"):
                model.interleaved_bridges[k] = model.interleaved_bridges[k]._orig_mod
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
    qat_tag_suffix: str | None = None,
    qat_mode: str | None = None,
) -> dict[str, Any]:
    """Run end-to-end STE QAT on a trained model, saving a clean sibling dir `<arm_tag><suffix>`.

    Supports two modes:
      - `lora_ste` (default for LoRA arms): Zero-full-rank-forgetting QAT! Pretrained base
        weights stay 100% frozen; only `(lora_a, lora_b) + backbone.norm + head + readout`
        adapt through exact bit-accurate STE (`LoRASTEQuantLinear`), saving a compact LoRA
        delta checkpoint that merges & quantizes bit-for-bit identically at eval/MLX export.
      - `full_ste`: Merges LoRA and trains FP32 shadow weights via `STEQuantLinear`.
    """
    if tcfg.qat_mixed_precision not in VALID_MIXED_PROFILES:
        raise ValueError(f"Unknown qat_mixed_precision: {tcfg.qat_mixed_precision}")
    req_mode = qat_mode or tcfg.qat_mode
    if req_mode not in VALID_QAT_MODES:
        raise ValueError(f"Unknown qat_mode: {req_mode}")
    dev = torch.device(device)
    rng = random.Random(tcfg.seed + 7777)
    base_tag = arm_tag or tcfg.arm
    suffix = qat_tag_suffix if qat_tag_suffix is not None else tcfg.qat_tag_suffix
    qat_tag = f"{base_tag}{suffix}"
    _unwrap_compiled_submodules(model)

    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if req_mode == "auto":
        eff_qat_mode = "lora_ste" if (model.cfg.backbone_mode == "lora" and has_lora) else "full_ste"
    else:
        eff_qat_mode = req_mode
        if eff_qat_mode == "lora_ste" and not has_lora:
            raise ValueError("qat_mode='lora_ste' requires a model with active LoRALinear adapters")

    # Optional Theorem-5 SEFT-GN warm-start (only for full_ste; lora_ste keeps base weights strictly frozen!)
    warm_sens = None
    if eff_qat_mode == "full_ste" and tcfg.qat_warm_seft_gn and bank.quads.get("dev"):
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
        qat_mode=eff_qat_mode,
    )
    del warm_sens
    # lora_ste preserves backbone_mode='lora' (compact LoRA delta); full_ste records backbone_mode='full'
    saved_bb_mode = model.cfg.backbone_mode if eff_qat_mode == "lora_ste" else "full"
    qat_ecfg = EncoderConfig(
        **{
            **model.cfg.to_dict(),
            "pyramid_taps": model.cfg.pyramid_taps,
            "interleaved_layers": model.cfg.interleaved_layers,
            "backbone_mode": saved_bb_mode,
        }
    )
    print(f"QAT_INIT {qat_tag} (mode={eff_qat_mode}, mixed={tcfg.qat_mixed_precision}): {wrap_stats}", flush=True)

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
            "qat_mode": eff_qat_mode,
        }
    )

    qat_dir = out_dir / qat_tag
    qat_dir.mkdir(parents=True, exist_ok=True)
    best_path = qat_dir / "best_delta.safetensors"
    qat_meta = {
        "qat_mode": eff_qat_mode,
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
        use_row = bool(tcfg.dit_svd_raw and cur.get("row_body_rmse") is not None and cur.get("row_suffix_rmse") is not None)
        b_v = cur["row_body_rmse"] if use_row else cur["body_rmse"]
        s_v = cur["row_suffix_rmse"] if use_row else cur["suffix_rmse"]
        ref_val = cur["refiner_rmse"] if cur["refiner_rmse"] is not None else b_v
        if tcfg.body_raw_end_weight < 0.5 and cur["refiner_rmse"] is not None:
            sc = 0.55 * ref_val + 0.30 * s_v + 0.15 * b_v
        else:
            sc = 0.50 * b_v + 0.30 * s_v + 0.20 * ref_val
        return sc, cur

    dev0 = evaluate_dev(model, bank, dit_readout, qat_tcfg, dev, loop_counts=(tcfg.eval_loops,))
    best_score, cur0 = _score_dev(dev0)
    best_step = 0
    atomic_write(best_path, lambda p: save_file(_snapped_qat_state_dict(model), str(p)))
    history: list[dict[str, Any]] = [{"step": 0, "score": best_score, "dev": dev0}]
    z_en0 = (
        f" [ZH={cur0['zh_refiner_rmse']:.4f} EN={cur0['en_refiner_rmse']:.4f}]"
        if cur0.get("zh_refiner_rmse") is not None and cur0.get("en_refiner_rmse") is not None
        else ""
    )
    print(
        f"  QAT_DEV [{qat_tag}] step 0: body={cur0['body_rmse']:.4f} "
        f"suffix={cur0['suffix_rmse']:.4f} ref={cur0['refiner_rmse']}{z_en0} cos={cur0['body_cos']:.4f}",
        flush=True,
    )

    train_quads = bank.quads.get("train", [])
    zh_quads = [q for q in train_quads if q.get("lang") == "zh"]
    en_quads = [q for q in train_quads if q.get("lang") == "en"]
    bucket_queue: list[list[int]] = []
    t_start = time.perf_counter()

    for step in range(1, tcfg.qat_steps + 1):
        model.train()
        for pg in optim.param_groups:
            pg["lr"] = cosine_lr(step - 1, tcfg.qat_steps, pg["base_lr"], warmup_ratio=0.05)

        use_quad = bool(train_quads) and (step % tcfg.quad_every == 0)
        if use_quad:
            chosen = sample_balanced_quads(
                train_quads, zh_quads, en_quads, tcfg.quad_batch, rng, balance_lang=tcfg.balance_lang
            )
            indices = [idx for q in chosen for idx in q["indices"]]
            quad_ops = [int(q["op_id"]) for q in chosen]
        elif tcfg.length_bucketed:
            if not bucket_queue:
                if tcfg.balance_lang and bank.train_zh_indices and bank.train_en_indices:
                    bucket_queue = build_balanced_length_bucketed_batches(
                        bank.train_zh_indices, bank.train_en_indices, bank.lengths, tcfg.batch_size, rng
                    )
                else:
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
            z_en = (
                f" [ZH={cur['zh_refiner_rmse']:.4f} EN={cur['en_refiner_rmse']:.4f}]"
                if cur.get("zh_refiner_rmse") is not None and cur.get("en_refiner_rmse") is not None
                else ""
            )
            print(
                f"  QAT_DEV [{qat_tag}] step {step}: body={cur['body_rmse']:.4f} "
                f"suffix={cur['suffix_rmse']:.4f} ref={cur['refiner_rmse']}{z_en} "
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

    ecfg_overrides: dict[str, Any] = {
        "backbone": tcfg.backbone,
        "backbone_mode": tcfg.backbone_mode,
        "lora_rank": tcfg.lora_rank,
        "lora_alpha": tcfg.lora_alpha,
        "unfreeze_from_layer": tcfg.unfreeze_from_layer,
        "default_loops": tcfg.eval_loops,
    }
    if tcfg.pyramid_taps is not None:
        ecfg_overrides["pyramid_taps"] = tuple(tcfg.pyramid_taps)
    if tcfg.neuro_evict_frac >= 0.0:
        ecfg_overrides["neuro_evict_frac"] = float(tcfg.neuro_evict_frac)
    ecfg = default_config_for_arm(tcfg.arm, **ecfg_overrides)
    if backbone is None:
        backbone = load_qwen_text_backbone(
            backbone=ecfg.backbone, keep_layers=ecfg.keep_layers, device=dev
        )

    # v8 Targeted Neurogenesis: Contrastive DiT-Pullback CT Scan -> Zero-Drift Eviction & Rebirth!
    # Must execute BEFORE `gradient_checkpointing_enable()` and BEFORE `MossCombEncoder` bridge/LoRA wrapping.
    neuro_stats: dict[str, Any] | None = None
    if ecfg.neuro_evict_frac > 0.0:
        from .neurogenesis_v8 import (
            apply_targeted_neurogenesis,
            build_code_probe_batches,
            run_contrastive_ct_scan,
        )
        from .seft_data import load_moss_teacher_tokenizer

        n_vis_scan = min(256, len(bank.train_indices))
        vis_scan_ids = list(bank.train_indices[:n_vis_scan])
        vis_batches = [
            bank.collate(vis_scan_ids[s : s + 8], dev) for s in range(0, len(vis_scan_ids), 8)
        ]
        try:
            tok_ct = load_moss_teacher_tokenizer()
            code_batches = build_code_probe_batches(tok_ct, batch_size=8, max_len=256, max_prompts=96)
        except Exception as exc:
            print(f"NEURO_CT_CODE_TOKENIZER_FALLBACK: {exc}; using synthetic non-visual probe ids", flush=True)
            vocab_n = int(backbone.embed_tokens.weight.shape[0])
            g_fb = torch.Generator(device="cpu").manual_seed(tcfg.seed + 808)
            code_batches = [
                {
                    "input_ids": torch.randint(10, max(11, vocab_n - 10), (8, 64), generator=g_fb),
                    "attention_mask": torch.ones((8, 64), dtype=torch.long),
                }
                for _ in range(4)
            ]
        ct_res = run_contrastive_ct_scan(
            backbone,
            vis_batches,
            code_batches,
            dit_readout=dit_readout,
            evict_frac=ecfg.neuro_evict_frac,
            device=dev,
        )
        neuro_stats = apply_targeted_neurogenesis(backbone, ct_res, seed=tcfg.seed + 808)
        print(
            f"NEURO_CT_SCAN_DONE {tag}: evicted={ecfg.neuro_evict_frac*100:.0f}% "
            f"({ct_res['n_evict_per_layer']}/{ct_res['d_ff']}/layer, reclaimed={neuro_stats['reclaimed_params']/1e6:.1f}M params) | "
            f"vis_saliency_evicted={neuro_stats['mean_vis_saliency_evicted_frac']*100:.2f}% | "
            f"code_energy_evicted={neuro_stats['mean_code_energy_evicted_frac']*100:.2f}% | "
            f"selectivity={neuro_stats['mean_selectivity_ratio']:.2f}x",
            flush=True,
        )
        arm_out_pre = out_dir / tag
        arm_out_pre.mkdir(parents=True, exist_ok=True)
        write_json(
            arm_out_pre / "neuro_ct_scan.json",
            {
                k: v
                for k, v in ct_res.items()
                if k not in ("evict_indices", "keep_indices", "vis_svd_dirs", "s_vis", "e_code")
            },
        )
        del ct_res, vis_batches, code_batches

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
    print(f"CORPUS_LANG_STATS (balance_lang={tcfg.balance_lang}): {bank.lang_stats()}", flush=True)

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
            if model.interleaved_bridges is not None:
                for k in list(model.interleaved_bridges.keys()):
                    model.interleaved_bridges[k] = torch.compile(model.interleaved_bridges[k], dynamic=True)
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
    zh_quads = [q for q in train_quads if q.get("lang") == "zh"]
    en_quads = [q for q in train_quads if q.get("lang") == "en"]
    comp_indices = list(getattr(bank, "train_comp_indices", []))
    bucket_queue: list[list[int]] = []
    comp_queue: list[list[int]] = []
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
            # Strictly 50/50 ZH/EN balanced quads across distinct op_ids for strong SEFT-28 contrast!
            chosen = sample_balanced_quads(
                train_quads, zh_quads, en_quads, tcfg.quad_batch, rng, balance_lang=tcfg.balance_lang
            )
            indices = [idx for q in chosen for idx in q["indices"]]
            quad_ops = [int(q["op_id"]) for q in chosen]
        elif tcfg.length_bucketed:
            if tcfg.comp_floor > 0.0 and comp_indices and (rng.random() < float(tcfg.comp_floor)):
                if not comp_queue:
                    comp_queue = build_length_bucketed_batches(
                        comp_indices, bank.lengths, tcfg.batch_size, rng
                    )
                indices = comp_queue.pop()
            else:
                if not bucket_queue:
                    if tcfg.balance_lang and bank.train_zh_indices and bank.train_en_indices:
                        bucket_queue = build_balanced_length_bucketed_batches(
                            bank.train_zh_indices, bank.train_en_indices, bank.lengths, tcfg.batch_size, rng
                        )
                    else:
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
                traj_s = f" traj={metrics['text_traj']:.4f}" if tcfg.dit_text_traj else ""
                extra_s = f"{traj_s} b_raw={metrics['body_raw_scale']:.2f}"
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
            use_row = bool(
                tcfg.dit_svd_raw
                and cur.get("row_body_rmse") is not None
                and cur.get("row_suffix_rmse") is not None
            )
            eff_body = cur["row_body_rmse"] if use_row else cur["body_rmse"]
            eff_suf = cur["row_suffix_rmse"] if use_row else cur["suffix_rmse"]
            ref_val = cur["refiner_rmse"] if cur["refiner_rmse"] is not None else eff_body
            if tcfg.body_raw_end_weight < 0.5 and cur["refiner_rmse"] is not None:
                # v3/v4/v6/v7 DiT-native selection: prioritize Refiner & suffix fidelity in DiT row space
                score = 0.55 * ref_val + 0.30 * eff_suf + 0.15 * eff_body
            else:
                score = 0.50 * eff_body + 0.30 * eff_suf + 0.20 * ref_val
            entry = {"step": step, "score": score, "dev": dev_res, "train_metrics": metrics}
            history.append(entry)
            if score < best_score:
                best_score = score
                best_step = step
                atomic_write(best_path, lambda p: save_file(model.trainable_state_dict(), str(p)))
            z_en = (
                f" [ZH={cur['zh_refiner_rmse']:.4f} EN={cur['en_refiner_rmse']:.4f}]"
                if cur.get("zh_refiner_rmse") is not None and cur.get("en_refiner_rmse") is not None
                else ""
            )
            if use_row:
                print(
                    f"  DEV [{tag}] step {step}: row_body={cur['row_body_rmse']:.4f} "
                    f"row_suf={cur['row_suffix_rmse']:.4f} ref={cur['refiner_rmse']}{z_en} "
                    f"row_cos={cur['row_cos']:.4f} (raw_cos={cur['body_cos']:.4f}) "
                    f"(best={best_score:.4f}@{best_step})",
                    flush=True,
                )
            else:
                print(
                    f"  DEV [{tag}] step {step}: body={cur['body_rmse']:.4f} "
                    f"suffix={cur['suffix_rmse']:.4f} ref={cur['refiner_rmse']}{z_en} "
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


# ---------------------------------------------------------------------------
# Frozen-DiT 1-Step Flow-Matching Velocity Distillation (Blackwell sm120 Ready)
# ---------------------------------------------------------------------------


class FrozenDiTVelocityDistiller(nn.Module):
    """Differentiable 1-Step Frozen-DiT CFG-Delta Velocity Matcher for MOSS-Image text encoders.

    Directly backpropagates the EXACT 42-layer MOSS DiT spatial cross-attention Jacobian
    into the student text encoder (`LoRA + 4L Head + Readout`) while keeping all 42 DiT
    blocks frozen and gradient-checkpointed:
      1. Draws a layout/composition timestep `t in (960, 900, 820, 740, 640, 520)`.
      2. Anchors `x_t` on the exact teacher flow-matching manifold via 1 `no_grad` teacher
         Euler step from `t=1000` -> `sigma(t)` (for `t < 950`, or `x_t = eps` for `t >= 950`).
      3. When `neg_4096` (official empty-prompt teacher state `""`) is provided, subtracts the
         unconditional denoising trunk `v_uncond = v_DiT(x_t, t, R(∅))` (which otherwise carries
         95-99% of `||v||^2` and dilutes text gradients ~25x) and matches the pure CFG text-
         guidance delta `Δv = v_DiT(x_t, t, R(c)) - v_uncond`!
    """

    def __init__(
        self,
        dit,
        dit_readout: MultiDepthDiTReadout,
        *,
        neg_4096: torch.Tensor | None = None,
        skip_negative: tuple[int, ...] = (),
        resolution: int = 384,
        timesteps: tuple[float, ...] = (840.0, 740.0, 640.0, 520.0, 420.0),
        shift: float = 5.0,
        checkpoint_layers: bool = True,
    ):
        super().__init__()
        if resolution % 16 != 0:
            raise ValueError(f"resolution must be divisible by 16, got {resolution}")
        self.dit = dit.eval().requires_grad_(False)
        self.dit_readout = dit_readout.eval().requires_grad_(False)
        self.resolution = int(resolution)
        self.latent_h = self.resolution // 16
        self.latent_w = self.resolution // 16
        self.latent_c = int(dit.config.latent_channels)
        self.timesteps = tuple(float(t) for t in timesteps)
        self.shift = float(shift)
        self.checkpoint_layers = bool(checkpoint_layers)
        n_dit_layers = len(dit.layers)
        self.skip_negative = frozenset(int(i) for i in skip_negative if 0 <= int(i) < n_dit_layers)
        self._neg_rope_cache: dict[tuple[int, str], torch.Tensor] = {}

        self.neg_ref: torch.Tensor | None = None
        self.neg_len: int = 0
        if neg_4096 is not None:
            dev = next(dit.parameters()).device
            v_dtype = dit.video_embedder.weight.dtype
            neg_in = neg_4096.unsqueeze(0) if neg_4096.ndim == 2 else neg_4096
            neg_in = neg_in.to(device=dev, dtype=torch.float32)
            vm = torch.ones((1, neg_in.shape[1]), device=dev, dtype=torch.bool)
            with torch.no_grad():
                self.neg_ref = self.dit_readout.refine(neg_in, valid_mask=vm).to(v_dtype).detach()
            self.neg_len = int(self.neg_ref.shape[1])

    def _get_neg_rope(self, batch_size: int, dev: torch.device, v_dtype: torch.dtype) -> torch.Tensor:
        key = (batch_size, str(dev))
        if key not in self._neg_rope_cache:
            rope, _ = build_batched_rope(
                self.dit, self.latent_h, self.latent_w, [self.neg_len] * batch_size, dev, v_dtype
            )
            self._neg_rope_cache[key] = rope
        return self._neg_rope_cache[key]

    def _shifted_sigma(self, t_val: float) -> float:
        s_raw = max(min(t_val / 1000.0, 1.0), 1e-4)
        return (self.shift * s_raw) / (1.0 + (self.shift - 1.0) * s_raw)

    def compute_velocity_loss(
        self,
        pred_4096: torch.Tensor,
        y_4096: torch.Tensor,
        valid_mask: torch.Tensor,
        lengths: torch.Tensor,
        *,
        t_val: float,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        dev = pred_4096.device
        v_dtype = self.dit.video_embedder.weight.dtype
        b = pred_4096.shape[0]
        text_lens = [int(x) for x in lengths.tolist()]

        if noise is None:
            noise = torch.randn(
                (b, self.latent_c, self.latent_h, self.latent_w),
                device=dev,
                dtype=torch.float32,
            )
        else:
            noise = noise.to(device=dev, dtype=torch.float32)

        with torch.no_grad():
            rope, sdpa_mask = build_batched_rope(
                self.dit, self.latent_h, self.latent_w, text_lens, dev, v_dtype
            )
            t_ref = self.dit_readout.refine(y_4096, valid_mask=valid_mask).to(v_dtype)
            if t_val >= 950.0:
                x_t = noise
            else:
                mod_1000, head_1000 = compute_timestep_modulation(self.dit, 1000.0, dev)
                v_init = dit_velocity_batch(
                    self.dit, noise, t_ref, rope, sdpa_mask, mod_1000, head_1000
                )
                sigma_t = self._shifted_sigma(t_val)
                x_t = noise + (sigma_t - 1.0) * v_init

            mod_t, head_t = compute_timestep_modulation(self.dit, t_val, dev)
            v_tea = dit_velocity_batch(self.dit, x_t, t_ref, rope, sdpa_mask, mod_t, head_t)
            v_uncond = None
            if self.neg_ref is not None:
                neg_rope = self._get_neg_rope(b, dev, v_dtype)
                neg_cond = self.neg_ref.to(device=dev, dtype=v_dtype).expand(b, -1, -1)
                v_uncond = dit_velocity_batch(
                    self.dit,
                    x_t,
                    neg_cond,
                    neg_rope,
                    None,
                    mod_t,
                    head_t,
                    skip_layers=self.skip_negative,
                )

        # Differentiable student refiner + gradient-checkpointed 42-layer DiT velocity forward!
        s_ref = self.dit_readout.refine(pred_4096, valid_mask=valid_mask)
        v_stu = dit_velocity_batch_differentiable(
            self.dit,
            x_t,
            s_ref,
            rope,
            sdpa_mask,
            mod_t,
            head_t,
            checkpoint_layers=self.checkpoint_layers,
        )

        err_sq = (v_stu - v_tea).square().mean(dim=(1, 2, 3))
        v_sq = v_tea.square().mean(dim=(1, 2, 3))
        full_rel_l2 = err_sq.mean() / v_sq.mean().clamp_min(1e-4)
        if v_uncond is not None:
            # Batch-pooled Tikhonov-stabilized CFG-Delta matching:
            # 1) Removes the 95-99% unconditional denoising trunk so gradients focus on CFG delta.
            # 2) Batch-pooled denominator + 2% full-velocity Tikhonov floor + batch-flat cosine
            #    completely eliminate per-sample 1/||dv_tea||^2 explosions (which caused gn=269)
            #    while preserving an EXACT zero minimum & zero gradient at dv_stu == dv_tea!
            dv_stu = v_stu - v_uncond
            dv_tea = v_tea - v_uncond
            dv_sq = dv_tea.square().mean(dim=(1, 2, 3))
            denom_stable = dv_sq.mean() + 0.02 * v_sq.mean() + 1e-4
            rel_l2_loss = err_sq.mean() / denom_stable
            cos_batch = F.cosine_similarity(
                dv_stu.reshape(1, -1), dv_tea.reshape(1, -1), dim=-1, eps=1e-6
            ).squeeze(0)
            vel_loss = rel_l2_loss + 0.25 * (1.0 - cos_batch)
            # Report pure batch-pooled CFG-Delta RMSE & cosine for clean comparability
            metric_rel_l2 = err_sq.detach().mean() / dv_sq.detach().mean().clamp_min(1e-4)
            metric_cos = cos_batch.detach()
        else:
            rel_l2_loss = full_rel_l2
            cos_batch = F.cosine_similarity(
                v_stu.reshape(1, -1), v_tea.reshape(1, -1), dim=-1, eps=1e-6
            ).squeeze(0)
            vel_loss = rel_l2_loss + 0.25 * (1.0 - cos_batch)
            metric_rel_l2 = full_rel_l2.detach()
            metric_cos = cos_batch.detach()

        return vel_loss, {
            "vel_rmse": float(metric_rel_l2.clamp_min(0.0).sqrt().item()),
            "vel_cos": float(metric_cos.item()),
            "full_rmse": float(full_rel_l2.detach().clamp_min(0.0).sqrt().item()),
            "cfg_delta": v_uncond is not None,
            "t_val": float(t_val),
        }


@torch.no_grad()
def evaluate_dev_velocity(
    model: MossCombEncoder,
    distiller: FrozenDiTVelocityDistiller,
    bank: TeacherFeatureBank,
    device: torch.device,
    *,
    max_samples: int = 32,
    batch_size: int = 4,
    num_loops: int = 4,
) -> dict[str, float]:
    """Deterministic dev velocity RMSE/cosine on a balanced ZH/EN dev subset at t=740."""
    model.eval()
    dev_zh = bank.dev_zh_indices[: max_samples // 2]
    dev_en = bank.dev_en_indices[: max_samples - len(dev_zh)]
    ids = sorted(dev_zh + dev_en, key=lambda i: int(bank.lengths[i]))
    if not ids:
        ids = sorted(bank.dev_indices[:max_samples], key=lambda i: int(bank.lengths[i]))
    gen = torch.Generator(device="cpu").manual_seed(20261229)

    mse_sum = cos_sum = 0.0
    n_tot = 0
    for start in range(0, len(ids), batch_size):
        sub = ids[start : start + batch_size]
        batch = bank.collate(sub, device)
        noise = torch.randn(
            (len(sub), distiller.latent_c, distiller.latent_h, distiller.latent_w),
            generator=gen,
            dtype=torch.float32,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch["role_ids"],
                num_loops=num_loops if model.cfg.is_looped else None,
            )
            _, met = distiller.compute_velocity_loss(
                out["pred"],
                batch["y"],
                batch["attention_mask"].bool(),
                batch["lengths"],
                t_val=740.0,
                noise=noise,
            )
        w = len(sub)
        mse_sum += (met["vel_rmse"] ** 2) * w
        cos_sum += met["vel_cos"] * w
        n_tot += w
    return {
        "vel_rmse": math.sqrt(mse_sum / max(n_tot, 1)),
        "vel_cos": cos_sum / max(n_tot, 1),
        "n_dev_vel": n_tot,
    }


def run_dit_velocity_distillation(
    model: MossCombEncoder,
    dit,
    bank: TeacherFeatureBank,
    out_dir: Path,
    tcfg: TrainConfig,
    *,
    dit_readout: MultiDepthDiTReadout,
    neg_4096: torch.Tensor | None = None,
    device: str = "cuda",
    arm_tag: str | None = None,
    vel_steps: int = 800,
    vel_batch_size: int = 4,
    vel_grad_accum: int = 2,
    vel_resolution: int = 384,
    vel_lr_scale: float = 0.04,
    w_vel: float = 1.0,
    w_anchor_raw: float = 0.35,
    w_anchor_ref: float = 1.0,
    vel_grad_clip: float = 0.5,
    vel_eval_every: int = 100,
    vel_tag_suffix: str = "_vel",
) -> dict[str, Any]:
    """Post-Stage-1 Frozen-DiT 1-Step CFG-Delta Velocity Distillation saving `<arm_tag><vel_tag_suffix>`.

    Preserves exact Stage-1 LoRA/frozen-base parameter mask (0 full-rank updates -> zero rare-CJK
    forgetting) while directly aligning the 42-layer MOSS DiT CFG text-guidance Jacobian!
    """
    dev = torch.device(device)
    rng = random.Random(tcfg.seed + 5555)
    base_tag = arm_tag or tcfg.arm
    vel_tag = f"{base_tag}{vel_tag_suffix}"
    _unwrap_compiled_submodules(model)

    distiller = FrozenDiTVelocityDistiller(
        dit,
        dit_readout,
        neg_4096=neg_4096,
        resolution=vel_resolution,
        checkpoint_layers=True,
    )
    print(
        f"VEL_DISTILL_MODE {vel_tag}: cfg_delta={distiller.neg_ref is not None} "
        f"(neg_len={distiller.neg_len}, res={vel_resolution}, lr_scale={vel_lr_scale}, "
        f"head_lr={tcfg.head_lr * vel_lr_scale:.2e}, bb_lr={tcfg.backbone_lr * vel_lr_scale:.2e}, "
        f"w_vel={w_vel}, w_raw={w_anchor_raw}, w_ref={w_anchor_ref}, clip={vel_grad_clip})",
        flush=True,
    )

    vel_head_lr = tcfg.head_lr * vel_lr_scale
    vel_bb_lr = tcfg.backbone_lr * vel_lr_scale
    param_groups = _build_adamw_param_groups(
        model, head_lr=vel_head_lr, backbone_lr=vel_bb_lr, weight_decay=tcfg.weight_decay
    )
    optim = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(dev.type == "cuda"))

    vel_dir = out_dir / vel_tag
    vel_dir.mkdir(parents=True, exist_ok=True)
    best_path = vel_dir / "best_delta.safetensors"
    vel_meta = {
        "vel_steps": vel_steps,
        "vel_batch_size": vel_batch_size,
        "vel_grad_accum": vel_grad_accum,
        "vel_resolution": vel_resolution,
        "vel_lr_scale": vel_lr_scale,
        "w_vel": w_vel,
        "w_anchor_raw": w_anchor_raw,
        "w_anchor_ref": w_anchor_ref,
        "cfg_delta": distiller.neg_ref is not None,
        "source_arm": base_tag,
    }
    write_json(
        vel_dir / "config.json",
        {
            "arm_tag": vel_tag,
            "encoder": model.cfg.to_dict(),
            "train": asdict(tcfg),
            "vel_distill": vel_meta,
            "params": model.parameter_summary(),
        },
    )

    def _eval_combined(step_i: int) -> tuple[float, dict[str, Any]]:
        dev_feat = evaluate_dev(model, bank, dit_readout, tcfg, dev, loop_counts=(tcfg.eval_loops,))
        dev_vel = evaluate_dev_velocity(
            model, distiller, bank, dev, max_samples=32, batch_size=vel_batch_size, num_loops=tcfg.eval_loops
        )
        key_t = f"T{tcfg.eval_loops}" if model.cfg.is_looped else "T1"
        cur = dev_feat[key_t]
        ref_v = cur["refiner_rmse"] if cur["refiner_rmse"] is not None else cur["body_rmse"]
        # Balanced velocity + refiner + suffix score (prevents velocity-only drift!)
        sc = 0.50 * dev_vel["vel_rmse"] + 0.30 * ref_v + 0.20 * cur["suffix_rmse"]
        z_en = (
            f" [ZH={cur['zh_refiner_rmse']:.4f} EN={cur['en_refiner_rmse']:.4f}]"
            if cur.get("zh_refiner_rmse") is not None and cur.get("en_refiner_rmse") is not None
            else ""
        )
        print(
            f"  VEL_DEV [{vel_tag}] step {step_i}: vel={dev_vel['vel_rmse']:.4f} (cos={dev_vel['vel_cos']:.4f}) "
            f"| body={cur['body_rmse']:.4f} suf={cur['suffix_rmse']:.4f} ref={ref_v:.4f}{z_en}",
            flush=True,
        )
        return sc, {"feat": dev_feat, "vel": dev_vel}

    best_score, eval0 = _eval_combined(0)
    best_step = 0
    atomic_write(best_path, lambda p: save_file(model.trainable_state_dict(), str(p)))
    history: list[dict[str, Any]] = [{"step": 0, "score": best_score, **eval0}]

    train_quads = bank.quads.get("train", [])
    zh_quads = [q for q in train_quads if q.get("lang") == "zh"]
    en_quads = [q for q in train_quads if q.get("lang") == "en"]
    bucket_queue: list[list[int]] = []
    t_start = time.perf_counter()

    for step in range(1, vel_steps + 1):
        model.train()
        for pg in optim.param_groups:
            pg["lr"] = cosine_lr(step - 1, vel_steps, pg["base_lr"], warmup_ratio=0.10)

        optim.zero_grad(set_to_none=True)
        agg_vel = agg_raw = agg_ref = agg_vrmse = agg_vcos = 0.0

        for micro in range(vel_grad_accum):
            use_quad = bool(train_quads) and (micro == 0) and (step % tcfg.quad_every == 0)
            if use_quad:
                n_q = max(1, vel_batch_size // 4)
                chosen = sample_balanced_quads(
                    train_quads, zh_quads, en_quads, n_q, rng, balance_lang=True
                )
                indices = [idx for q in chosen for idx in q["indices"]][:vel_batch_size]
            else:
                if not bucket_queue:
                    bucket_queue = build_length_bucketed_batches(
                        bank.train_indices, bank.lengths, vel_batch_size, rng
                    )
                indices = bucket_queue.pop()

            batch = bank.collate(indices, dev)
            loops_t = rng.randint(tcfg.loop_min, tcfg.loop_max) if model.cfg.is_looped else None
            t_val = rng.choice(distiller.timesteps)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["role_ids"],
                    num_loops=loops_t,
                )
                pred = out["pred"]
                y = batch["y"]
                vmask = batch["attention_mask"].bool()
                roles = batch["role_ids"]

                vel_loss, vmet = distiller.compute_velocity_loss(
                    pred, y, vmask, batch["lengths"], t_val=t_val
                )
                # Anchor losses keep student tightly bound to 4096d & Refiner manifold
                w_full = token_weights(roles, vmask, tcfg, body_scale=1.0)
                w_raw = token_weights(roles, vmask, tcfg, body_scale=tcfg.body_raw_end_weight)
                raw_loss = weighted_feature_loss(pred, y, w_raw, denom=w_full.sum())
                s_ref = dit_readout.refine(pred, valid_mask=vmask)
                with torch.no_grad():
                    t_ref = dit_readout.refine(y, valid_mask=vmask)
                ref_loss = weighted_feature_loss(s_ref, t_ref, w_full)

                total = (w_vel * vel_loss + w_anchor_raw * raw_loss + w_anchor_ref * ref_loss) / vel_grad_accum

            total.backward()
            agg_vel += float(vel_loss.detach().item()) / vel_grad_accum
            agg_raw += float(raw_loss.detach().item()) / vel_grad_accum
            agg_ref += float(ref_loss.detach().item()) / vel_grad_accum
            agg_vrmse += vmet["vel_rmse"] / vel_grad_accum
            agg_vcos += vmet["vel_cos"] / vel_grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), vel_grad_clip))
        skipped = not math.isfinite(grad_norm) or grad_norm > 50.0
        if not skipped:
            optim.step()

        if step == 1 or step % 25 == 0 or step == vel_steps or skipped:
            sk_str = " [SKIPPED_SPIKE]" if skipped else ""
            print(
                f"[{vel_tag}] step {step}/{vel_steps} vel={agg_vel:.4f} (rmse={agg_vrmse:.4f} cos={agg_vcos:.4f}) "
                f"raw={agg_raw:.4f} ref={agg_ref:.4f} gn={grad_norm:.2f}{sk_str} ({time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )

        if step % vel_eval_every == 0 or step == vel_steps:
            sc, ev = _eval_combined(step)
            history.append({"step": step, "score": sc, **ev})
            if sc < best_score:
                best_score = sc
                best_step = step
                atomic_write(best_path, lambda p: save_file(model.trainable_state_dict(), str(p)))
            print(f"    -> score={sc:.4f} (best={best_score:.4f}@{best_step})", flush=True)
            write_json(vel_dir / "history.json", history)

    model.load_trainable_state_dict(load_file(str(best_path), device=str(dev)))
    vel_summary = {
        "arm_tag": vel_tag,
        "arm": model.cfg.arm,
        "backbone": model.cfg.backbone,
        "vel_distill": vel_meta,
        "best_step": best_step,
        "best_score": best_score,
        "elapsed_seconds": time.perf_counter() - t_start,
        "checkpoint": str(best_path),
    }
    write_json(vel_dir / "summary.json", vel_summary)
    print(f"VEL_DISTILL_DONE {vel_tag}: best={best_score:.4f}@{best_step}", flush=True)
    return vel_summary


# ---------------------------------------------------------------------------
# v6 Innovation 5: Canonical-Prompt Latent Velocity + Suffix Super-Distillation
# Aligns `student(p_hard)` -> `teacher_9B(p_canon)` in length-agnostic DiT latent
# space (`128 x h x w`) + fixed 7-token chat suffix Refiner space!
# ---------------------------------------------------------------------------


class CanonicalVelocitySuperDistiller(FrozenDiTVelocityDistiller):
    """Length-agnostic CFG-Delta Velocity + 7-Token Chat Suffix Super-Distiller.

    Overcomes the teacher's own failure on tricky discourse phrasing (`order_flip + rows`,
    reversed anaphora) where Qwen3.5-9B drops from ~98% -> ~45%:
      1. Anchors `x_t` and teacher guidance `Δv_tea = v_DiT(x_t, t, R(p_canon)) - v_uncond`
         using the canonical explicit `named` phrasing `p_canon` of the EXACT SAME scene!
      2. Runs the student differentiably on `p_hard` (different length `L_hard != L_canon`)
         with its own `(rope_hard, sdpa_hard)` on the SAME `x_t`, yielding `Δv_stu` of
         IDENTICAL latent shape `[B, C, h, w]`!
      3. Adds fixed-length 7-token chat suffix Refiner alignment `s_ref_hard[:, -7:]` vs
         `t_ref_canon[:, -7:]` for fast, low-variance global layout signal.
      4. Optionally operates in **8-Step DataSpace DMD mode** (`dmd_bundle` supplied with
         `dataspace` + FP32 `time_embedding` + pre-merged DiT LoRA): performs exact `no_grad`
         teacher DataSpace rollout `x_in[s] = z + Q @ x0[s-1]` up to step `s`, then aligns
         student vs teacher in clean `x0`-space (`z` cancelled, `v_uncond` subtracted without
         SLG) so the student encoder matches 9B's `CFG=1.0` 8-step DMD manifold on both
         tricky (`p_hard`) and canonical (`p_nat` / `en named`) prompts!
    """

    def __init__(
        self,
        dit,
        dit_readout: MultiDepthDiTReadout,
        *,
        neg_4096: torch.Tensor | None = None,
        skip_negative: tuple[int, ...] = (),
        resolution: int = 384,
        timesteps: tuple[float, ...] = (840.0, 740.0, 640.0, 520.0, 420.0),
        shift: float = 5.0,
        checkpoint_layers: bool = True,
        dmd_bundle: dict[str, Any] | None = None,
        student_dit=None,
    ):
        super().__init__(
            dit,
            dit_readout,
            neg_4096=neg_4096,
            skip_negative=skip_negative,
            resolution=resolution,
            timesteps=timesteps,
            shift=shift,
            checkpoint_layers=checkpoint_layers,
        )
        self.student_dit = student_dit
        if self.student_dit is not None:
            self.student_dit.eval().requires_grad_(False)
        self.dmd_time_emb: dict[str, torch.Tensor] | None = (
            dmd_bundle.get("time_embedding") if dmd_bundle else None
        )
        dmd_ds = dmd_bundle.get("dataspace") if dmd_bundle else None
        self.is_dmd: bool = dmd_ds is not None
        if self.is_dmd:
            assert dmd_ds is not None
            dev = next(dit.parameters()).device
            self.dmd_Q: torch.Tensor | None = dmd_ds["Q"].to(device=dev, dtype=torch.float32)
            self.dmd_step_codes: tuple[float, ...] = tuple(float(v) for v in dmd_ds["step_codes"])
            # First 6 of 8 DataSpace steps govern layout, counting, color binding, and text
            self.dmd_train_steps: tuple[int, ...] = tuple(range(min(len(self.dmd_step_codes), 6)))
        else:
            self.dmd_Q = None
            self.dmd_step_codes = ()
            self.dmd_train_steps = ()

    def compute_canonical_loss(
        self,
        pred_hard_4096: torch.Tensor,
        hard_mask: torch.Tensor,
        hard_lengths: torch.Tensor,
        canon_y_4096: torch.Tensor,
        canon_mask: torch.Tensor,
        canon_lengths: torch.Tensor,
        *,
        t_val: float,
        noise: torch.Tensor | None = None,
        dmd_step_idx: int | None = None,
        use_student_dit: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        dev = pred_hard_4096.device
        v_dtype = self.dit.video_embedder.weight.dtype
        b = pred_hard_4096.shape[0]
        h_lens = [int(x) for x in hard_lengths.tolist()]
        c_lens = [int(x) for x in canon_lengths.tolist()]
        max_h = max(h_lens)
        max_c = max(c_lens)
        if pred_hard_4096.shape[1] > max_h:
            pred_hard_4096 = pred_hard_4096[:, :max_h]
            hard_mask = hard_mask[:, :max_h]
        if canon_y_4096.shape[1] > max_c:
            canon_y_4096 = canon_y_4096[:, :max_c]
            canon_mask = canon_mask[:, :max_c]

        if noise is None:
            noise = torch.randn(
                (b, self.latent_c, self.latent_h, self.latent_w),
                device=dev,
                dtype=torch.float32,
            )
        else:
            noise = noise.to(device=dev, dtype=torch.float32)

        with torch.no_grad():
            rope_c, sdpa_c = build_batched_rope(
                self.dit, self.latent_h, self.latent_w, c_lens, dev, v_dtype
            )
            rope_h, sdpa_h = build_batched_rope(
                self.dit, self.latent_h, self.latent_w, h_lens, dev, v_dtype
            )
            t_ref_c = self.dit_readout.refine(canon_y_4096, valid_mask=canon_mask).to(v_dtype)
            if self.is_dmd:
                assert self.dmd_Q is not None and self.dmd_step_codes
                s_idx = int(dmd_step_idx) if dmd_step_idx is not None else 0
                s_idx = max(0, min(s_idx, len(self.dmd_step_codes) - 1))
                q_mat = self.dmd_Q.to(device=dev, dtype=torch.float32)
                x0 = torch.zeros_like(noise)
                for k in range(s_idx):
                    mod_k, head_k = compute_timestep_modulation(
                        self.dit,
                        self.dmd_step_codes[k],
                        dev,
                        dmd_time_emb=self.dmd_time_emb,
                    )
                    x_in_k = noise + torch.einsum("oc,bchw->bohw", q_mat, x0)
                    v_k = dit_velocity_batch(self.dit, x_in_k, t_ref_c, rope_c, sdpa_c, mod_k, head_k)
                    x0 = noise - v_k
                x_t = noise + torch.einsum("oc,bchw->bohw", q_mat, x0)
                t_eff = float(self.dmd_step_codes[s_idx])
                mod_t, head_t = compute_timestep_modulation(
                    self.dit, t_eff, dev, dmd_time_emb=self.dmd_time_emb
                )
                v_tea = dit_velocity_batch(self.dit, x_t, t_ref_c, rope_c, sdpa_c, mod_t, head_t)
                v_uncond = None
                if self.neg_ref is not None:
                    neg_rope = self._get_neg_rope(b, dev, v_dtype)
                    neg_cond = self.neg_ref.to(device=dev, dtype=v_dtype).expand(b, -1, -1)
                    # DataSpace DMD has no SLG; subtracting v_uncond cancels BOTH z and image prior!
                    v_uncond = dit_velocity_batch(
                        self.dit,
                        x_t,
                        neg_cond,
                        neg_rope,
                        None,
                        mod_t,
                        head_t,
                        skip_layers=frozenset(),
                    )
            else:
                t_eff = float(t_val)
                if t_eff >= 950.0:
                    x_t = noise
                else:
                    mod_1000, head_1000 = compute_timestep_modulation(self.dit, 1000.0, dev)
                    v_init = dit_velocity_batch(
                        self.dit, noise, t_ref_c, rope_c, sdpa_c, mod_1000, head_1000
                    )
                    x_t = noise + (self._shifted_sigma(t_eff) - 1.0) * v_init

                mod_t, head_t = compute_timestep_modulation(self.dit, t_eff, dev)
                v_tea = dit_velocity_batch(self.dit, x_t, t_ref_c, rope_c, sdpa_c, mod_t, head_t)
                v_uncond = None
                if self.neg_ref is not None:
                    neg_rope = self._get_neg_rope(b, dev, v_dtype)
                    neg_cond = self.neg_ref.to(device=dev, dtype=v_dtype).expand(b, -1, -1)
                    v_uncond = dit_velocity_batch(
                        self.dit,
                        x_t,
                        neg_cond,
                        neg_rope,
                        None,
                        mod_t,
                        head_t,
                        skip_layers=self.skip_negative,
                    )

        # Differentiable student forward on `p_hard` (optionally through quantized P2 student_dit
        # while teacher target stays on gold unquantized BF16 `self.dit` -> pre-compensates P2 error!)
        s_ref_h = self.dit_readout.refine(pred_hard_4096, valid_mask=hard_mask)
        active_stu_dit = self.student_dit if (self.student_dit is not None and use_student_dit) else self.dit
        v_stu = dit_velocity_batch_differentiable(
            active_stu_dit,
            x_t,
            s_ref_h,
            rope_h,
            sdpa_h,
            mod_t,
            head_t,
            checkpoint_layers=self.checkpoint_layers,
        )

        # 1. Batch-pooled Tikhonov-stabilized velocity / clean-x0 delta matching in latent space
        # Note: in DataSpace DMD, x0 = z - v so (v_stu - v_tea) == -(x0_stu - x0_tea), and
        # (v - v_uncond) == -(x0 - x0_uncond) cancels BOTH raw Gaussian noise z AND prior!
        err_sq = (v_stu - v_tea).square().mean(dim=(1, 2, 3))
        if self.is_dmd:
            x0_tea = noise - v_tea
            x0_stu = noise - v_stu
            ref_energy_sq = x0_tea.square().mean(dim=(1, 2, 3))
        else:
            x0_tea = v_tea
            x0_stu = v_stu
            ref_energy_sq = v_tea.square().mean(dim=(1, 2, 3))

        if v_uncond is not None:
            dv_stu = v_stu - v_uncond
            dv_tea = v_tea - v_uncond
            dv_sq = dv_tea.square().mean(dim=(1, 2, 3))
            denom_stable = dv_sq.mean() + 0.02 * ref_energy_sq.mean() + 1e-4
            rel_l2_loss = err_sq.mean() / denom_stable
            cos_batch = F.cosine_similarity(
                dv_stu.reshape(1, -1), dv_tea.reshape(1, -1), dim=-1, eps=1e-6
            ).squeeze(0)
            vel_loss = rel_l2_loss + 0.25 * (1.0 - cos_batch)
            metric_rel_l2 = err_sq.detach().mean() / dv_sq.detach().mean().clamp_min(1e-4)
            metric_cos = cos_batch.detach()
        else:
            rel_l2_loss = err_sq.mean() / ref_energy_sq.mean().clamp_min(1e-4)
            cos_batch = F.cosine_similarity(
                x0_stu.reshape(1, -1), x0_tea.reshape(1, -1), dim=-1, eps=1e-6
            ).squeeze(0)
            vel_loss = rel_l2_loss + 0.25 * (1.0 - cos_batch)
            metric_rel_l2 = rel_l2_loss.detach()
            metric_cos = cos_batch.detach()

        # 2. Fixed-length 7-token chat suffix Refiner alignment (`p_hard` suffix -> `p_canon` suffix!)
        s_suf = torch.stack(
            [s_ref_h[i, h_lens[i] - 7 : h_lens[i]].float() for i in range(b)], dim=0
        )  # [B, 7, D_dit]
        t_suf = torch.stack(
            [t_ref_c[i, c_lens[i] - 7 : c_lens[i]].float() for i in range(b)], dim=0
        )
        suf_rel = (s_suf - t_suf).square().mean(dim=-1) / t_suf.square().mean(dim=-1).clamp_min(1e-6)
        suf_cos = 1.0 - F.cosine_similarity(s_suf, t_suf, dim=-1, eps=1e-6)
        suf_loss = (suf_rel + 0.25 * suf_cos).mean()

        return vel_loss, suf_loss, {
            "canon_vel_rmse": float(metric_rel_l2.clamp_min(0.0).sqrt().item()),
            "canon_vel_cos": float(metric_cos.item()),
            "canon_suf_rmse": float(suf_rel.detach().mean().clamp_min(0.0).sqrt().item()),
            "t_val": float(t_eff),
        }


@torch.no_grad()
def evaluate_dev_canonical(
    model: MossCombEncoder,
    distiller: CanonicalVelocitySuperDistiller,
    canon_bank: CanonicalPairBank,
    device: torch.device,
    *,
    max_samples: int = 32,
    batch_size: int = 4,
    num_loops: int = 4,
    emit_plan_tokens: bool = False,
    use_time_adapter: bool = False,
) -> dict[str, float]:
    """Deterministic dev eval on unseen canonical `(p_hard -> teacher_9B(p_canon))` pairs at t=740."""
    model.eval()
    ids = sorted(canon_bank.dev_indices[:max_samples], key=lambda i: int(canon_bank.hard_lengths[i]))
    if not ids:
        ids = sorted(canon_bank.train_indices[:max_samples], key=lambda i: int(canon_bank.hard_lengths[i]))
    gen = torch.Generator(device="cpu").manual_seed(20260609)

    v_mse = v_cos = s_mse = 0.0
    n_tot = 0
    for start in range(0, len(ids), batch_size):
        sub = ids[start : start + batch_size]
        cb = canon_bank.collate(sub, device)
        noise = torch.randn(
            (len(sub), distiller.latent_c, distiller.latent_h, distiller.latent_w),
            generator=gen,
            dtype=torch.float32,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            dev_dmd_step = min(2, len(distiller.dmd_step_codes) - 1) if distiller.is_dmd else None
            dev_t = float(distiller.dmd_step_codes[dev_dmd_step]) if dev_dmd_step is not None else 740.0
            out = model(
                cb["hard_input_ids"],
                cb["hard_attention_mask"],
                cb["hard_role_ids"],
                num_loops=num_loops if model.cfg.is_looped else None,
                emit_plan_tokens=emit_plan_tokens,
                timestep=dev_t if use_time_adapter else None,
            )
            _, _, met = distiller.compute_canonical_loss(
                out["pred"],
                out["out_mask"],
                out["out_lengths"],
                cb["canon_y"],
                cb["canon_attention_mask"].bool(),
                cb["canon_lengths"],
                t_val=dev_t,
                noise=noise,
                dmd_step_idx=dev_dmd_step,
            )
        w = len(sub)
        v_mse += (met["canon_vel_rmse"] ** 2) * w
        v_cos += met["canon_vel_cos"] * w
        s_mse += (met["canon_suf_rmse"] ** 2) * w
        n_tot += w
    return {
        "canon_vel_rmse": math.sqrt(v_mse / max(n_tot, 1)),
        "canon_vel_cos": v_cos / max(n_tot, 1),
        "canon_suf_rmse": math.sqrt(s_mse / max(n_tot, 1)),
        "n_dev_canon": n_tot,
    }


def run_canonical_super_distillation(
    model: MossCombEncoder,
    dit,
    nat_bank: TeacherFeatureBank,
    canon_bank: CanonicalPairBank,
    out_dir: Path,
    tcfg: TrainConfig,
    *,
    dit_readout: MultiDepthDiTReadout,
    neg_4096: torch.Tensor | None = None,
    skip_negative: tuple[int, ...] = (),
    emit_plan_tokens: bool = False,
    use_time_adapter: bool = False,
    dmd_bundle: dict[str, Any] | None = None,
    student_dit=None,
    student_dit_quant_name: str = "none",
    student_dit_quant_prob: float = 0.75,
    w_nat_vel: float = -1.0,
    device: str = "cuda",
    arm_tag: str | None = None,
    canon_steps: int = 600,
    canon_batch_size: int = 4,
    anchor_batch_size: int = 8,
    canon_resolution: int = 384,
    canon_lr_scale: float = 0.04,
    w_canon_vel: float = 1.0,
    w_canon_suf: float = 0.50,
    w_anchor_raw: float = 0.35,
    w_anchor_ref: float = 1.0,
    w_anchor_kv: float = 0.50,
    canon_grad_clip: float = 0.5,
    canon_eval_every: int = 100,
    canon_tag_suffix: str = "_canon",
) -> dict[str, Any]:
    """v6/v7 Canonical-Prompt Super-Distillation saving sibling `<arm_tag><canon_tag_suffix>`.

    Supports:
      - Exact MOSS SLG alignment (`skip_negative=(22,)` on `v_uncond`)
      - Pre-suffix `<PLAN_1..4>` token emission (`emit_plan_tokens=True` -> RoPE Δ=8..11) trained
        consistently on BOTH canonical (`p_hard -> p_canon`) AND natural anchor (`p_nat -> p_nat`)!
      - Dual-phase `TimestepConditionAdapter` (`use_time_adapter=True`): high-noise `t in [840..520]`
        drives canonical layout while low-noise `t in [420..220]` pins natural detail & typography!
      - 8-Step DataSpace DMD manifold alignment (`dmd_bundle` supplied): aligns BOTH canonical pairs
        AND natural prompts (`w_nat_vel`, auto `0.50` in DMD mode) through the exact DMD-merged DiT
        (`CFG=1.0`, `Q`-mixed trajectory, FP32 `time_embedding`) to fix EN/long-prompt CFG=1 drop!
    """
    dev = torch.device(device)
    rng = random.Random(tcfg.seed + 6099)
    base_tag = arm_tag or tcfg.arm
    canon_tag = f"{base_tag}{canon_tag_suffix}"
    _unwrap_compiled_submodules(model)

    eff_emit_plan = bool(emit_plan_tokens and model.plan_tokens is not None)
    eff_time_adp = bool(use_time_adapter and model.time_adapter is not None)
    is_dmd = bool(dmd_bundle is not None and dmd_bundle.get("dataspace") is not None)
    eff_w_nat_vel = float(w_nat_vel) if w_nat_vel >= 0.0 else (0.50 if is_dmd else 0.0)

    distiller = CanonicalVelocitySuperDistiller(
        dit,
        dit_readout,
        neg_4096=neg_4096,
        skip_negative=skip_negative,
        resolution=canon_resolution,
        checkpoint_layers=True,
        dmd_bundle=dmd_bundle,
        student_dit=student_dit,
    )
    dmd_info = (
        f" dmd={dmd_bundle.get('dmd_spec', 'custom')}(steps={len(distiller.dmd_step_codes)},w_nat_vel={eff_w_nat_vel})"
        if is_dmd and dmd_bundle is not None
        else ""
    )
    sdit_info = (
        f" student_dit={student_dit_quant_name}(p={student_dit_quant_prob:.2f})"
        if student_dit is not None
        else ""
    )
    # CRITICAL v8 FIX: Freeze the 272M Stage-1 `reborn_*` MLP visual-knowledge neurons during
    # Stage-2 canonical/DMD8 distillation! Putting 272M full-rank MLP weights into `head_lr` on
    # only 600 canonical pairs causes immediate memorization (train c_vel->0.03 while dev climbs!).
    # Freezing `reborn_*` lets head + 5 bridges + pyramid + readout + LoRA-64 align the DMD8/canon
    # manifold cleanly (identical to v6.5) while keeping `reborn_*` preserved in best_delta.safetensors.
    reborn_frozen_params = 0
    for n, p in model.named_parameters():
        if n.replace("._orig_mod.", ".").endswith((".reborn_gate", ".reborn_up", ".reborn_down")):
            p.requires_grad_(False)
            reborn_frozen_params += p.numel()

    reb_info = f" reborn_frozen={reborn_frozen_params/1e6:.1f}M" if reborn_frozen_params > 0 else ""
    print(
        f"CANON_DISTILL_MODE {canon_tag}: cfg_delta={distiller.neg_ref is not None} "
        f"slg_skip={sorted(distiller.skip_negative)} emit_plan={eff_emit_plan} time_adapter={eff_time_adp}{dmd_info}{sdit_info}{reb_info} "
        f"(pairs={len(canon_bank.train_indices)}/{len(canon_bank.dev_indices)}, res={canon_resolution}, "
        f"lr_scale={canon_lr_scale}, w_vel={w_canon_vel}, w_suf={w_canon_suf}, "
        f"w_anchor_ref={w_anchor_ref}, clip={canon_grad_clip})",
        flush=True,
    )

    param_groups = _build_adamw_param_groups(
        model,
        head_lr=tcfg.head_lr * canon_lr_scale,
        backbone_lr=tcfg.backbone_lr * canon_lr_scale,
        weight_decay=tcfg.weight_decay,
        reborn_lr=0.0,
    )
    optim = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(dev.type == "cuda"))

    canon_dir = out_dir / canon_tag
    canon_dir.mkdir(parents=True, exist_ok=True)
    best_path = canon_dir / "best_delta.safetensors"
    canon_meta = {
        "canon_steps": canon_steps,
        "canon_batch_size": canon_batch_size,
        "anchor_batch_size": anchor_batch_size,
        "canon_resolution": canon_resolution,
        "canon_lr_scale": canon_lr_scale,
        "w_canon_vel": w_canon_vel,
        "w_canon_suf": w_canon_suf,
        "w_nat_vel": eff_w_nat_vel,
        "w_anchor_raw": w_anchor_raw,
        "w_anchor_ref": w_anchor_ref,
        "w_anchor_kv": w_anchor_kv,
        "cfg_delta": distiller.neg_ref is not None,
        "skip_negative": sorted(distiller.skip_negative),
        "emit_plan_tokens": eff_emit_plan,
        "use_time_adapter": eff_time_adp,
        "dmd_spec": str(dmd_bundle.get("dmd_spec", "")) if (is_dmd and dmd_bundle is not None) else "",
        "student_dit_quant": student_dit_quant_name if student_dit is not None else "none",
        "student_dit_quant_prob": float(student_dit_quant_prob) if student_dit is not None else 0.0,
        "source_arm": base_tag,
    }
    write_json(
        canon_dir / "config.json",
        {
            "arm_tag": canon_tag,
            "encoder": model.cfg.to_dict(),
            "train": asdict(tcfg),
            "canon_distill": canon_meta,
            "params": model.parameter_summary(),
        },
    )

    def _eval_both(step_i: int) -> tuple[float, dict[str, Any]]:
        dev_feat = evaluate_dev(model, nat_bank, dit_readout, tcfg, dev, loop_counts=(tcfg.eval_loops,))
        dev_can = evaluate_dev_canonical(
            model,
            distiller,
            canon_bank,
            dev,
            max_samples=32,
            batch_size=canon_batch_size,
            num_loops=tcfg.eval_loops,
            emit_plan_tokens=eff_emit_plan,
            use_time_adapter=eff_time_adp,
        )
        key_t = f"T{tcfg.eval_loops}" if model.cfg.is_looped else "T1"
        cur = dev_feat[key_t]
        ref_v = cur["refiner_rmse"] if cur["refiner_rmse"] is not None else cur["body_rmse"]
        # Balanced canonical-alignment + natural-anchor score
        sc = 0.45 * dev_can["canon_vel_rmse"] + 0.25 * dev_can["canon_suf_rmse"] + 0.30 * ref_v
        z_en = (
            f" [ZH={cur['zh_refiner_rmse']:.4f} EN={cur['en_refiner_rmse']:.4f}]"
            if cur.get("zh_refiner_rmse") is not None and cur.get("en_refiner_rmse") is not None
            else ""
        )
        print(
            f"  CANON_DEV [{canon_tag}] step {step_i}: c_vel={dev_can['canon_vel_rmse']:.4f} "
            f"(cos={dev_can['canon_vel_cos']:.4f}) c_suf={dev_can['canon_suf_rmse']:.4f} "
            f"| nat_body={cur['body_rmse']:.4f} nat_suf={cur['suffix_rmse']:.4f} nat_ref={ref_v:.4f}{z_en}",
            flush=True,
        )
        return sc, {"feat": dev_feat, "canon": dev_can}

    best_score, eval0 = _eval_both(0)
    best_step = 0
    atomic_write(best_path, lambda p: save_file(model.trainable_state_dict(), str(p)))
    history: list[dict[str, Any]] = [{"step": 0, "score": best_score, **eval0}]

    canon_queue: list[list[int]] = []
    anchor_queue: list[list[int]] = []
    layout_timesteps = (840.0, 740.0, 640.0, 520.0) if eff_time_adp else distiller.timesteps
    detail_timesteps = (420.0, 320.0, 220.0)
    t_start = time.perf_counter()

    for step in range(1, canon_steps + 1):
        model.train()
        for pg in optim.param_groups:
            pg["lr"] = cosine_lr(step - 1, canon_steps, pg["base_lr"], warmup_ratio=0.10)

        optim.zero_grad(set_to_none=True)
        loops_t = rng.randint(tcfg.loop_min, tcfg.loop_max) if model.cfg.is_looped else None
        if distiller.is_dmd:
            dmd_step_idx = rng.choice(distiller.dmd_train_steps)
            t_val = float(distiller.dmd_step_codes[dmd_step_idx])
        else:
            dmd_step_idx = None
            t_val = rng.choice(layout_timesteps)

        # Micro-batch 0: Canonical Super-Distill (`p_hard` -> `teacher_9B(p_canon)`)
        if not canon_queue:
            canon_queue = build_length_bucketed_batches(
                canon_bank.train_indices, canon_bank.hard_lengths, canon_batch_size, rng
            )
        c_ids = canon_queue.pop()
        cb = canon_bank.collate(c_ids, dev)
        use_q_sdit = bool(student_dit is not None and (rng.random() < float(student_dit_quant_prob)))

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out_h = model(
                cb["hard_input_ids"],
                cb["hard_attention_mask"],
                cb["hard_role_ids"],
                num_loops=loops_t,
                emit_plan_tokens=eff_emit_plan,
                timestep=t_val if eff_time_adp else None,
            )
            c_vel_loss, c_suf_loss, c_met = distiller.compute_canonical_loss(
                out_h["pred"],
                out_h["out_mask"],
                out_h["out_lengths"],
                cb["canon_y"],
                cb["canon_attention_mask"].bool(),
                cb["canon_lengths"],
                t_val=t_val,
                dmd_step_idx=dmd_step_idx,
                use_student_dit=use_q_sdit,
            )
            loss_canon = 0.5 * (w_canon_vel * c_vel_loss + w_canon_suf * c_suf_loss)
        loss_canon.backward()

        # Micro-batch 1: Natural Anchor (`TeacherFeatureBank`, preserves wild + CJK + low-t detail!)
        eff_anchor_bs = min(anchor_batch_size, canon_batch_size) if eff_emit_plan else anchor_batch_size
        if not anchor_queue:
            anchor_queue = build_length_bucketed_batches(
                nat_bank.train_indices, nat_bank.lengths, eff_anchor_bs, rng
            )
        a_ids = anchor_queue.pop()
        ab = nat_bank.collate(a_ids, dev)
        t_lo = rng.choice(detail_timesteps) if eff_time_adp else None
        nat_vel_rmse_val: float | None = None

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out_a = model(
                ab["input_ids"],
                ab["attention_mask"],
                ab["role_ids"],
                num_loops=loops_t,
                emit_plan_tokens=eff_emit_plan,
                timestep=t_lo,
            )
            y_a = ab["y"]
            vm_a = ab["attention_mask"].bool()
            w_full = token_weights(ab["role_ids"], vm_a, tcfg, body_scale=1.0)
            w_raw = token_weights(ab["role_ids"], vm_a, tcfg, body_scale=tcfg.body_raw_end_weight)

            use_svd_a = bool(tcfg.dit_svd_raw and hasattr(dit_readout, "svd_proj"))
            if eff_emit_plan:
                # Train emitted <PLAN_1..4> tokens cleanly on natural prompts too via length-agnostic DiT vel+suffix!
                nat_vel_loss, nat_suf_loss, nat_vmet = distiller.compute_canonical_loss(
                    out_a["pred"],
                    out_a["out_mask"],
                    out_a["out_lengths"],
                    y_a,
                    vm_a,
                    ab["lengths"],
                    t_val=t_lo if t_lo is not None else rng.choice(distiller.timesteps),
                    dmd_step_idx=dmd_step_idx,
                )
                nat_vel_rmse_val = nat_vmet["canon_vel_rmse"]
                r_plan = model.plan_tokens.shape[0]
                orig_lens = [int(x) for x in ab["lengths"].tolist()]
                pred_a = model._unsplice_pre_suffix(out_a["pred"], orig_lens, r_plan, y_a.shape[1])
                raw_loss = (
                    svd_row_space_loss(pred_a, y_a, w_raw, dit_readout.svd_proj, denom=w_full.sum())
                    if use_svd_a
                    else weighted_feature_loss(pred_a, y_a, w_raw, denom=w_full.sum())
                )
                ref_loss = nat_suf_loss
                loss_anchor = 0.5 * (
                    0.65 * nat_vel_loss + w_anchor_ref * nat_suf_loss + w_anchor_raw * raw_loss
                )
            else:
                pred_a = out_a["pred"]
                raw_loss = (
                    svd_row_space_loss(pred_a, y_a, w_raw, dit_readout.svd_proj, denom=w_full.sum())
                    if use_svd_a
                    else weighted_feature_loss(pred_a, y_a, w_raw, denom=w_full.sum())
                )
                s_ref_a = dit_readout.refine(pred_a, valid_mask=vm_a)
                with torch.no_grad():
                    t_ref_a = dit_readout.refine(y_a, valid_mask=vm_a)
                    t_kvs_a = dit_readout.multidepth_kv_with_indices(t_ref_a, step)
                ref_loss = weighted_feature_loss(s_ref_a, t_ref_a, w_full, cos_weight=0.25)
                s_kvs_a = dit_readout.multidepth_kv_with_indices(s_ref_a, step)
                kv_loss = sum(
                    0.5 * (weighted_feature_loss(sk, tk, w_full, 0.25) + weighted_feature_loss(sv, tv, w_full, 0.25))
                    for (_, sk, sv), (_, tk, tv) in zip(s_kvs_a, t_kvs_a, strict=True)
                ) / max(len(s_kvs_a), 1)
                anchor_total = w_anchor_raw * raw_loss + w_anchor_ref * ref_loss + w_anchor_kv * kv_loss
                if eff_w_nat_vel > 0.0:
                    # Direct end-to-end DMD8 / DiT velocity alignment on natural (including EN named!) prompts
                    nv_b = min(pred_a.shape[0], canon_batch_size)
                    nat_dmd_step = (
                        rng.choice(distiller.dmd_train_steps) if distiller.is_dmd else None
                    )
                    nat_vel_loss, _, nat_vmet = distiller.compute_canonical_loss(
                        pred_a[:nv_b],
                        vm_a[:nv_b],
                        ab["lengths"][:nv_b],
                        y_a[:nv_b],
                        vm_a[:nv_b],
                        ab["lengths"][:nv_b],
                        t_val=t_val,
                        dmd_step_idx=nat_dmd_step,
                        use_student_dit=use_q_sdit,
                    )
                    nat_vel_rmse_val = nat_vmet["canon_vel_rmse"]
                    anchor_total = anchor_total + eff_w_nat_vel * nat_vel_loss
                loss_anchor = 0.5 * anchor_total
        loss_anchor.backward()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), canon_grad_clip))
        skipped = not math.isfinite(grad_norm) or grad_norm > 50.0
        if not skipped:
            optim.step()

        if step == 1 or step % 25 == 0 or step == canon_steps or skipped:
            sk_str = " [SKIPPED_SPIKE]" if skipped else ""
            nv_str = f" n_vel={nat_vel_rmse_val:.4f}" if nat_vel_rmse_val is not None else ""
            print(
                f"[{canon_tag}] step {step}/{canon_steps} "
                f"c_vel={float(c_vel_loss.detach()):.4f} (rmse={c_met['canon_vel_rmse']:.4f} cos={c_met['canon_vel_cos']:.4f}) "
                f"c_suf={float(c_suf_loss.detach()):.4f} | a_ref={float(ref_loss.detach()):.4f}{nv_str} "
                f"gn={grad_norm:.2f}{sk_str} ({time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )

        if step % canon_eval_every == 0 or step == canon_steps:
            sc, ev = _eval_both(step)
            history.append({"step": step, "score": sc, **ev})
            if sc < best_score:
                best_score = sc
                best_step = step
                atomic_write(best_path, lambda p: save_file(model.trainable_state_dict(), str(p)))
            print(f"    -> score={sc:.4f} (best={best_score:.4f}@{best_step})", flush=True)
            write_json(canon_dir / "history.json", history)

    model.load_trainable_state_dict(load_file(str(best_path), device=str(dev)))
    canon_summary = {
        "arm_tag": canon_tag,
        "arm": model.cfg.arm,
        "backbone": model.cfg.backbone,
        "canon_distill": canon_meta,
        "best_step": best_step,
        "best_score": best_score,
        "elapsed_seconds": time.perf_counter() - t_start,
        "checkpoint": str(best_path),
    }
    write_json(canon_dir / "summary.json", canon_summary)
    print(f"CANON_DISTILL_DONE {canon_tag}: best={best_score:.4f}@{best_step}", flush=True)
    return canon_summary
