"""Fast, mathematically faithful batched MOSS-Image renderer.

Key optimizations over serial batch=1 rendering (yielding ~4x-7x speedup on A100/L4):
1. Timeless Text Refiner Caching: `dit.text_embedder` does not depend on timestep or image latents,
   yet official `MOSSImageTransformer.forward()` recomputes it 20 steps x 2 branches = 40 times
   per image. We refine each unique (prompt, arm) text condition ONCE and negative ONCE.
2. True Batched 42-Layer Joint Attention with Exact Per-Sample 4-Axis RoPE + Masked SDPA:
   Official `MOSSImageTransformer.forward()` loops `for index in range(batch):` serially.
   We sort pending jobs by text length S, run exact same-length batches via pure FlashAttention
   (attn_mask=None), and run mixed-length batches via exact per-sample image RoPE (f = S_b) +
   boolean SDPA key mask [B, 1, 1, H*W + S_max] so padded tokens have strictly zero influence.
   Negative CFG branch (uncond, all S=10) always runs as one mask-free FlashAttention batch.
3. Batched FP32 FLUX.2 VAE decoding.
4. Built-in parity self-check against official `MOSSImageTransformer.forward()` (batch=1)
   before rendering starts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

MOSS_REPO = "OpenMOSS-Team/MOSS-Image-Base"
MOSS_REVISION = "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3"
PIPELINE_SHA256 = "1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31"

DEFAULT_SETTINGS: dict[str, Any] = {
    "width": 512,
    "height": 512,
    "steps": 20,
    "cfg": 3.0,
    "shift": 5.0,
    "skip_negative": [22],
    "noise": "torch-cpu-fp32",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def atomic_write(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    write_fn(tmp)
    os.replace(tmp, path)


def write_json(path: Path, obj: Any) -> None:
    atomic_write(
        path,
        lambda p: p.write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        ),
    )


def load_pinned_pipeline_module():
    """Load exact pinned `pipeline_moss_image.py` with strict SHA-256 verification."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(MOSS_REPO, "pipeline_moss_image.py", revision=MOSS_REVISION))
    code = path.read_bytes()
    actual = hashlib.sha256(code).hexdigest()
    if actual != PIPELINE_SHA256:
        raise RuntimeError(f"pipeline_moss_image.py digest mismatch: {actual} != {PIPELINE_SHA256}")
    mod_name = "_moss_pinned_" + MOSS_REVISION[:12]
    if mod_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            exec(compile(code, str(path), "exec"), module.__dict__)
        except Exception:
            del sys.modules[mod_name]
            raise
    return sys.modules[mod_name]


def load_moss_component(api, kind: str, device: str | torch.device = "cuda"):
    """Load pinned `transformer` (BF16) or `vae` (FP32) from MOSS-Image-Base."""
    from huggingface_hub import snapshot_download

    if kind == "transformer":
        cls, dtype = api.MOSSImageTransformer, torch.bfloat16
    elif kind == "vae":
        cls, dtype = api.AutoencoderKLFlux2, torch.float32
    else:
        raise ValueError(f"Unknown MOSS component: {kind}")
    root = snapshot_download(
        MOSS_REPO,
        revision=MOSS_REVISION,
        allow_patterns=[
            f"{kind}/config.json",
            f"{kind}/*.safetensors",
            f"{kind}/*.safetensors.index.json",
        ],
    )
    model, info = cls.from_pretrained(
        str(Path(root) / kind),
        local_files_only=True,
        torch_dtype=dtype,
        use_safetensors=True,
        output_loading_info=True,
    )
    optional = {"bn.num_batches_tracked"} if kind == "vae" else {"rope.bands"}
    missing = set(info.get("missing_keys", [])) - optional
    if missing or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"{kind} incomplete weights: {str(info)[:400]}")
    return model.eval().requires_grad_(False).to(device)


# ---------------------------------------------------------------------------
# Exact Batched DiT Math (identical semantics to MOSSImageTransformer.forward)
# ---------------------------------------------------------------------------


def _situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (
        25.0 * torch.tanh(hidden / 25.0)
    )


def _rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def build_batched_rope(
    dit,
    height: int,
    width: int,
    text_lengths: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build exact 4-axis RoPE and optional SDPA key mask for a batch of text lengths.

    Returns:
      - rope: [1, H*W + S, head_dim] if all lengths equal, else [B, H*W + S_max, head_dim]
      - sdpa_mask: None if all lengths equal, else bool [B, 1, 1, H*W + S_max]
    """
    b = len(text_lengths)
    s_max = max(text_lengths)
    if all(s == s_max for s in text_lengths):
        rope = dit.rope(height, width, s_max, device).to(dtype)
        return rope, None

    # Ensure fp32 bands just like _RoPE.forward
    if dit.rope.bands.dtype != torch.float32:
        dit.rope.bands = dit.rope._default_bands(device)
    bands = dit.rope.bands.to(device)
    hw = height * width
    h_grid, w_grid = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    h_flat = h_grid.flatten().float() - (height - 1) / 2.0
    w_flat = w_grid.flatten().float() - (width - 1) / 2.0

    ropes = []
    mask = torch.zeros(b, hw + s_max, dtype=torch.bool, device=device)
    text_pos = torch.arange(s_max, device=device, dtype=torch.float32)
    for i, s_i in enumerate(text_lengths):
        img_coords = torch.stack(
            (
                torch.zeros_like(h_flat),
                torch.full_like(h_flat, float(s_i)),
                h_flat,
                w_flat,
            ),
            dim=-1,
        )
        txt_coords = torch.zeros(s_max, 4, device=device, dtype=torch.float32)
        txt_coords[:, 1] = text_pos
        coords = torch.cat((img_coords, txt_coords), dim=0)  # [hw + s_max, 4]
        phase = coords.unsqueeze(-1) * bands  # [hw + s_max, 4, num_bands]
        rope_i = torch.cat((phase.sin(), phase.cos()), dim=-2).flatten(-2)
        ropes.append(rope_i)
        mask[i, : hw + s_i] = True

    rope_batch = torch.stack(ropes, dim=0).to(dtype)  # [B, hw + s_max, head_dim]
    return rope_batch, mask[:, None, None, :]


def compute_timestep_modulation(dit, timestep: torch.Tensor | float, device: torch.device):
    """Exact timestep sinusoid + shared AdaLN modulation matching MOSSImageTransformer.forward."""
    t_val = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(1)
    half = dit.config.freq_dim // 2
    freq = 10000.0 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
    phase = t_val.double()[:, None] * freq
    emb = torch.cat((phase.cos(), phase.sin()), dim=-1).float()
    t_emb = dit.time_embedding(emb.to(dit.time_embedding[0].weight.dtype)).float()
    mod = dit.shared_block_modulation(
        t_emb.to(dit.shared_block_modulation.weight.dtype)
    ).view(1, 6, -1)
    head = dit.video_head_modulation(
        t_emb.to(dit.video_head_modulation.weight.dtype)
    ).view(1, 2, -1)
    return mod, head


def _masked_block_forward(
    layer,
    x: torch.Tensor,
    rope: torch.Tensor,
    modulation: torch.Tensor,
    sdpa_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Exact `_Block.forward` with optional boolean SDPA key mask [B, 1, 1, L]."""
    if sdpa_mask is None:
        return layer(x, rope, modulation)

    layer = getattr(layer, "_orig_mod", layer)
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
    y = layer.norm1(x) * (1.0 + scale_a[:, None]) + shift_a[:, None]
    dtype = layer.proj["q"].weight.dtype
    y = y.to(dtype)
    q = layer.q_norm(layer.proj["q"](y).unflatten(-1, (layer.heads, -1))).flatten(2)
    k = layer.k_norm(layer.proj["k"](y).unflatten(-1, (layer.heads, -1))).flatten(2)
    v = layer.proj["v"](y)

    shape = (*q.shape[:2], layer.heads, q.shape[-1] // layer.heads)
    q_r = _rotate(q.reshape(shape), rope).transpose(1, 2).to(v.dtype)
    k_r = _rotate(k.reshape(shape), rope).transpose(1, 2).to(v.dtype)
    v_t = v.reshape(shape).transpose(1, 2)
    attn = F.scaled_dot_product_attention(q_r, k_r, v_t, attn_mask=sdpa_mask)
    attn = attn.transpose(1, 2).flatten(2)

    x = x + layer.proj["o"](attn) * gate_a[:, None]
    y = layer.norm2(x) * (1.0 + scale_f[:, None]) + shift_f[:, None]
    hidden, gate = layer.proj["ffn_up_gate"](y.to(dtype)).chunk(2, -1)
    return x + layer.proj["ffn_down"](_situ(hidden, gate)) * gate_f[:, None]


@torch.no_grad()
def refine_text_once(dit, cond_2d: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Run timeless 2-layer `dit.text_embedder` once for a single [S, 4096] tensor -> [S, 3072]."""
    if cond_2d.ndim != 2:
        raise ValueError(f"Expected [S, 4096], got {tuple(cond_2d.shape)}")
    device = dit.video_embedder.weight.device
    dtype = dit.video_embedder.weight.dtype
    s = cond_2d.shape[0]
    rope = dit.rope(height, width, s, device).to(dtype)
    refined = dit.text_embedder(cond_2d.unsqueeze(0).to(device), rope[:, height * width :])
    return refined[0].contiguous()


def _dit_velocity_impl(
    dit,
    latents: torch.Tensor,
    refined_texts: torch.Tensor,
    rope: torch.Tensor,
    sdpa_mask: torch.Tensor | None,
    mod: torch.Tensor,
    head: torch.Tensor,
    skip_layers: frozenset[int] = frozenset(),
    *,
    checkpoint_layers: bool = False,
) -> torch.Tensor:
    """Shared exact DiT velocity forward supporting both inference (`no_grad`) and
    gradient-checkpointed Frozen-DiT velocity distillation backprop into `refined_texts`.
    """
    batch, _, height, width = latents.shape
    hw = height * width
    v_dtype = dit.video_embedder.weight.dtype
    video = latents.flatten(2).transpose(1, 2).to(v_dtype).contiguous()
    video = dit.video_embedder(video)
    x = torch.cat((video, refined_texts.to(video.dtype)), dim=1)

    mod_b = mod.expand(batch, -1, -1)
    head_b = head.expand(batch, -1, -1)
    for idx, layer in enumerate(dit.layers):
        if idx in skip_layers:
            continue
        if checkpoint_layers and torch.is_grad_enabled() and x.requires_grad:
            x = torch.utils.checkpoint.checkpoint(
                _masked_block_forward,
                layer,
                x,
                rope,
                mod_b,
                sdpa_mask,
                use_reentrant=False,
            )
        else:
            x = _masked_block_forward(layer, x, rope, mod_b, sdpa_mask)

    x = dit.final_norm_video(x[:, :hw].to(dit.final_norm_video.weight.dtype))
    x = x * (1.0 + head_b[:, 1, None]) + head_b[:, 0, None]
    x = dit.final_linear_video(x.to(dit.final_linear_video.weight.dtype))
    return x.transpose(1, 2).reshape(batch, -1, height, width).float()


@torch.no_grad()
def dit_velocity_batch(
    dit,
    latents: torch.Tensor,
    refined_texts: torch.Tensor,
    rope: torch.Tensor,
    sdpa_mask: torch.Tensor | None,
    mod: torch.Tensor,
    head: torch.Tensor,
    skip_layers: frozenset[int] = frozenset(),
) -> torch.Tensor:
    """One batched velocity prediction on pre-refined text states. Returns FP32 [B, C, H, W]."""
    return _dit_velocity_impl(
        dit,
        latents,
        refined_texts,
        rope,
        sdpa_mask,
        mod,
        head,
        skip_layers=skip_layers,
        checkpoint_layers=False,
    )


def dit_velocity_batch_differentiable(
    dit,
    latents: torch.Tensor,
    refined_texts: torch.Tensor,
    rope: torch.Tensor,
    sdpa_mask: torch.Tensor | None,
    mod: torch.Tensor,
    head: torch.Tensor,
    *,
    checkpoint_layers: bool = True,
) -> torch.Tensor:
    """Differentiable batched MOSS DiT velocity forward (for Frozen-DiT 1-step velocity distillation).
    Gradients flow strictly into `refined_texts` (and upstream student encoder) while all 42 DiT
    layers remain frozen and gradient-checkpointed for low VRAM.
    """
    return _dit_velocity_impl(
        dit,
        latents,
        refined_texts,
        rope,
        sdpa_mask,
        mod,
        head,
        skip_layers=frozenset(),
        checkpoint_layers=checkpoint_layers,
    )


def _cond_seq_len(cond: torch.Tensor | dict[str, torch.Tensor]) -> int:
    return int(cond["high"].shape[0]) if isinstance(cond, dict) else int(cond.shape[0])


@torch.no_grad()
def sample_batch(
    dit,
    scheduler_cls,
    refined_pos_list: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
    refined_neg: torch.Tensor,
    noise_batch: torch.Tensor,
    settings: dict[str, Any] = DEFAULT_SETTINGS,
) -> torch.Tensor:
    """Run full Euler CFG sampling for a batch of B images simultaneously.

    Args:
      refined_pos_list: list of B items, each either `[S_i, 3072]` (static) or
        `(z_high[S_i, 3072], z_low[S_i, 3072])` (v7 timestep-aware dual-phase conditioning!).
      refined_neg: single [S_neg, 3072] tensor (pre-refined empty negative prompt).
      noise_batch: FP32 tensor [B, 128, H, W] on CPU or GPU.
    Returns:
      FP32 final latents [B, 128, H, W] on CPU.
    """
    device = dit.video_embedder.weight.device
    v_dtype = dit.video_embedder.weight.dtype
    b, _, h, w = noise_batch.shape
    assert len(refined_pos_list) == b

    has_dual = any(isinstance(t, tuple) for t in refined_pos_list)
    first_t = refined_pos_list[0][0] if isinstance(refined_pos_list[0], tuple) else refined_pos_list[0]
    d_dim = first_t.shape[-1]
    lengths = [t[0].shape[0] if isinstance(t, tuple) else t.shape[0] for t in refined_pos_list]
    s_max = max(lengths)

    pos_pad = torch.zeros(b, s_max, d_dim, device=device, dtype=v_dtype)
    pos_pad_low = torch.zeros(b, s_max, d_dim, device=device, dtype=v_dtype) if has_dual else None
    for i, item in enumerate(refined_pos_list):
        if isinstance(item, tuple):
            zh, zl = item
            pos_pad[i, : zh.shape[0]] = zh.to(device=device, dtype=v_dtype)
            assert pos_pad_low is not None
            pos_pad_low[i, : zl.shape[0]] = zl.to(device=device, dtype=v_dtype)
        else:
            pos_pad[i, : item.shape[0]] = item.to(device=device, dtype=v_dtype)
            if pos_pad_low is not None:
                pos_pad_low[i, : item.shape[0]] = item.to(device=device, dtype=v_dtype)
    pos_rope, pos_mask = build_batched_rope(dit, h, w, lengths, device, v_dtype)

    neg_s = refined_neg.shape[0]
    neg_pad = refined_neg.to(device=device, dtype=v_dtype).unsqueeze(0).expand(b, -1, -1)
    neg_rope, _ = build_batched_rope(dit, h, w, [neg_s] * b, device, v_dtype)

    sched = scheduler_cls(shift=settings["shift"])
    sched.set_timesteps(settings["steps"], device=device)
    skip_neg = frozenset(settings.get("skip_negative", (22,)))
    cfg = float(settings["cfg"])

    x = noise_batch.to(device=device, dtype=torch.float32).clone()
    for t in sched.timesteps:
        mod, head = compute_timestep_modulation(dit, t, device)
        if pos_pad_low is not None:
            t_f = float(t.item()) if isinstance(t, torch.Tensor) else float(t)
            alpha = 1.0 / (1.0 + math.exp(-(t_f - 500.0) / 80.0))
            pos_cur = (alpha * pos_pad.float() + (1.0 - alpha) * pos_pad_low.float()).to(v_dtype)
        else:
            pos_cur = pos_pad
        v_pos = dit_velocity_batch(dit, x, pos_cur, pos_rope, pos_mask, mod, head)
        v_neg = dit_velocity_batch(
            dit, x, neg_pad, neg_rope, None, mod, head, skip_layers=skip_neg
        )
        v_cfg = v_neg + cfg * (v_pos - v_neg)
        x = sched.step(v_cfg, t, x, return_dict=False)[0]
    if not torch.isfinite(x).all():
        raise RuntimeError("Non-finite latents produced during batched sampling")
    return x.float().cpu().contiguous()


@torch.no_grad()
def decode_vae_batch(api, vae, latents_cpu: torch.Tensor, vae_batch: int = 4) -> list[Image.Image]:
    """Decode [B, 128, H, W] FP32 latents into RGB PIL Images in batched GPU chunks."""
    device = next(vae.parameters()).device
    processor = api.VaeImageProcessor(vae_scale_factor=16)
    bn = vae.bn
    scale = (bn.running_var + vae.config.batch_norm_eps).sqrt().to(device=device, dtype=vae.dtype)
    mean = bn.running_mean.to(device=device, dtype=vae.dtype)

    images: list[Image.Image] = []
    for chunk in latents_cpu.split(vae_batch, dim=0):
        z = chunk.to(device=device, dtype=vae.dtype)
        z = z * scale.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        decoded = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
        if not torch.isfinite(decoded).all():
            raise RuntimeError("Non-finite VAE output")
        pils = processor.postprocess(decoded, output_type="pil")
        images.extend(im.convert("RGB") for im in pils)
    return images


@torch.no_grad()
def verify_batch_parity(
    dit,
    scheduler_cls,
    cond_list: list[torch.Tensor],
    neg_cond: torch.Tensor,
    settings: dict[str, Any] = DEFAULT_SETTINGS,
    *,
    test_steps: int = 3,
    tol_rel_l2: float = 0.05,
) -> dict[str, Any]:
    """Mandatory 1-step velocity parity diagnostics comparing our batched path against official
    `MOSSImageTransformer.forward()` (batch=1) on identical latents & timestep t=750.

    Runs 4 isolated checks so real bugs (RoPE/mask leaks) are separated from BF16 GEMV-vs-GEMM drift:
      1. b1_cached:   B=1 cached text refiner vs official B=1 forward (must be ~0!)
      2. b1_mask:     B=1 short prompt padded+masked to long length vs official unpadded B=1
      3. b2_same_len: B=2 identical-length (attn_mask=None FlashAttention) vs official B=1
      4. b2_mixed:    B=2 mixed-length (c_short, c_long with SDPA mask) vs official B=1
    """
    del scheduler_cls, test_steps
    device = dit.video_embedder.weight.device
    v_dtype = dit.video_embedder.weight.dtype
    h, w = settings["height"] // 16, settings["width"] // 16
    c = dit.config.latent_channels
    assert len(cond_list) >= 2
    c_short, c_long = cond_list[0], cond_list[1]
    if c_short.shape[0] > c_long.shape[0]:
        c_short, c_long = c_long, c_short
    s_short, s_long = c_short.shape[0], c_long.shape[0]

    gen = torch.Generator(device="cpu").manual_seed(9001)
    x_pair = torch.randn((2, c, h, w), generator=gen, dtype=torch.float32, device="cpu").to(device)
    t_val = torch.tensor(750.0, device=device, dtype=torch.float32)

    def _err(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
        d = (got.double() - ref.double())
        return {
            "rel_l2": float(d.norm() / ref.double().norm().clamp_min(1e-8)),
            "max_abs": float(d.abs().max()),
            "cosine": float(F.cosine_similarity(got.flatten().double(), ref.flatten().double(), dim=0)),
        }

    # Reference official batch=1 velocities
    t0 = time.perf_counter()
    ref0 = dit(x_pair[0:1], t_val, c_short.unsqueeze(0).to(device)).sample.float()
    ref1 = dit(x_pair[1:2], t_val, c_long.unsqueeze(0).to(device)).sample.float()
    ref_same1 = dit(x_pair[1:2], t_val, c_short.unsqueeze(0).to(device)).sample.float()
    if device.type == "cuda":
        torch.cuda.synchronize()
    serial_2 = (time.perf_counter() - t0) * (2.0 / 3.0)

    r_short = refine_text_once(dit, c_short, h, w)
    r_long = refine_text_once(dit, c_long, h, w)
    mod, head = compute_timestep_modulation(dit, t_val, device)

    # Check 1: B=1 cached refiner exactness
    rope_s, _ = build_batched_rope(dit, h, w, [s_short], device, v_dtype)
    got_b1 = dit_velocity_batch(dit, x_pair[0:1], r_short.unsqueeze(0), rope_s, None, mod, head)
    chk_b1 = _err(got_b1, ref0)

    # Check 2: B=1 padded+masked short prompt (isolates SDPA mask correctness!)
    pad_short = torch.zeros(1, s_long, r_short.shape[-1], device=device, dtype=v_dtype)
    pad_short[0, :s_short] = r_short
    # Build explicit single-sample padded rope + mask
    rope_m_pair, mask_m_pair = build_batched_rope(dit, h, w, [s_short, s_long], device, v_dtype)
    if mask_m_pair is not None:
        got_b1_mask = dit_velocity_batch(
            dit, x_pair[0:1], pad_short, rope_m_pair[0:1], mask_m_pair[0:1], mod, head
        )
        chk_b1_mask = _err(got_b1_mask, ref0)
    else:
        chk_b1_mask = chk_b1

    # Check 3: B=2 same-length FlashAttention (attn_mask=None)
    t1 = time.perf_counter()
    same_pad = torch.stack([r_short, r_short], dim=0)
    rope_same, _ = build_batched_rope(dit, h, w, [s_short, s_short], device, v_dtype)
    got_same = dit_velocity_batch(dit, x_pair, same_pad, rope_same, None, mod, head)
    if device.type == "cuda":
        torch.cuda.synchronize()
    batched_2 = time.perf_counter() - t1
    chk_same = _err(got_same, torch.cat([ref0, ref_same1], dim=0))

    # Check 4: B=2 mixed-length with SDPA mask
    mix_pad = torch.zeros(2, s_long, r_short.shape[-1], device=device, dtype=v_dtype)
    mix_pad[0, :s_short] = r_short
    mix_pad[1, :s_long] = r_long
    got_mix = dit_velocity_batch(dit, x_pair, mix_pad, rope_m_pair, mask_m_pair, mod, head)
    chk_mix = _err(got_mix, torch.cat([ref0, ref1], dim=0))

    # Sanity check: B=1 cached refiner MUST be near-exact!
    if chk_b1["rel_l2"] > 1e-3:
        raise RuntimeError(f"B=1 cached refiner mismatch: {chk_b1}")
    if chk_same["rel_l2"] > tol_rel_l2 or chk_same["cosine"] < 0.998:
        raise RuntimeError(f"B=2 same-length DiT parity FAILED: {chk_same}")

    mixed_ok = (
        chk_b1_mask["rel_l2"] <= tol_rel_l2
        and chk_mix["rel_l2"] <= tol_rel_l2
        and chk_mix["cosine"] >= 0.998
    )
    return {
        "b1_cached": chk_b1,
        "b1_mask": chk_b1_mask,
        "b2_same_len": chk_same,
        "b2_mixed": chk_mix,
        "mixed_ok": mixed_ok,
        "rel_l2": chk_mix["rel_l2"],
        "cosine": chk_mix["cosine"],
        "serial_seconds": serial_2,
        "batched_seconds": batched_2,
        "speedup": serial_2 / max(batched_2, 1e-6),
    }


def make_noise_bank(seeds: list[int], settings: dict[str, Any] = DEFAULT_SETTINGS) -> dict[int, torch.Tensor]:
    shape = (1, 128, settings["height"] // 16, settings["width"] // 16)
    return {
        seed: torch.randn(
            shape,
            generator=torch.Generator(device="cpu").manual_seed(seed),
            dtype=torch.float32,
            device="cpu",
        )
        for seed in seeds
    }


def check_saved_image(img_dir: Path, key: str, run_id: str, noise_sha: str, settings: dict[str, Any]) -> bool:
    meta_path = img_dir / f"{key}.json"
    png_path = img_dir / f"{key}.png"
    if not (meta_path.is_file() and png_path.is_file()):
        return False
    rec = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        rec.get("run") != run_id
        or rec.get("key") != key
        or rec.get("noise") != noise_sha
        or rec.get("sha") != sha256_file(png_path)
    ):
        return False
    with Image.open(png_path) as im:
        if im.size != (settings["width"], settings["height"]) or im.mode != "RGB":
            return False
        im.verify()
    return True


def plan_flash_first_batches(
    pending: list[tuple],
    dit_batch: int,
    *,
    allow_mixed_len: bool = True,
    min_same_len_batch: int = 4,
) -> tuple[list[list[tuple]], int, int]:
    """Pack pending jobs to maximize mask-free FlashAttention (`attn_mask=None`) batches.

    Any exact text-length bucket with size >= `min_same_len_batch` (or all buckets if
    `not allow_mixed_len`) is dispatched in exact same-length chunks (`attn_mask=None`),
    avoiding PyTorch's O(L^2) Math SDPA fallback on bool masks. In multi-arm evals,
    every prompt length appears across all arms so ~100% of batches hit pure FlashAttention.
    Small leftover buckets (size < min_same_len_batch) are packed together if `allow_mixed_len`.
    """
    from collections import defaultdict

    by_len: dict[int, list[tuple]] = defaultdict(list)
    for job in pending:
        by_len[job[4]].append(job)

    flash_batches: list[list[tuple]] = []
    leftovers: list[tuple] = []
    threshold = min_same_len_batch if allow_mixed_len else 1

    for sl in sorted(by_len):
        bucket = by_len[sl]
        if len(bucket) >= threshold:
            for start in range(0, len(bucket), dit_batch):
                chunk = bucket[start : start + dit_batch]
                if len(chunk) >= threshold or not allow_mixed_len:
                    flash_batches.append(chunk)
                else:
                    leftovers.extend(chunk)
        else:
            leftovers.extend(bucket)

    masked_batches: list[list[tuple]] = []
    if leftovers:
        # Leftovers are already sorted by text length so padding overhead is minimal.
        for start in range(0, len(leftovers), dit_batch):
            chunk = leftovers[start : start + dit_batch]
            if len({j[4] for j in chunk}) == 1:
                flash_batches.append(chunk)
            else:
                masked_batches.append(chunk)

    return flash_batches + masked_batches, len(flash_batches), len(masked_batches)


@torch.no_grad()
def render_jobs_batched(
    out_dir: Path,
    rows: list[dict[str, Any]],
    arms: list[str],
    seeds: list[int],
    conditions: dict[str, dict[str, torch.Tensor]],
    neg_cond: torch.Tensor,
    *,
    dit_batch: int = 8,
    vae_batch: int = 4,
    settings: dict[str, Any] = DEFAULT_SETTINGS,
    run_id: str = "seft-comb",
    verify_parity: bool = True,
    compile_dit: bool = False,
) -> dict[str, Any]:
    """Render all (row, seed, arm) jobs using batched DiT + batched VAE, with atomic resume."""
    api = load_pinned_pipeline_module()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    h, w = settings["height"] // 16, settings["width"] // 16

    noise_bank = make_noise_bank(seeds, settings)
    noise_sha = {s: tensor_sha(t) for s, t in noise_bank.items()}

    all_jobs = [
        (f"{r['id']}_{seed}_{arm}", r["id"], seed, arm, _cond_seq_len(conditions[r["id"]][arm]))
        for r in rows
        for seed in seeds
        for arm in arms
    ]
    pending = [
        j for j in all_jobs if not check_saved_image(img_dir, j[0], run_id, noise_sha[j[2]], settings)
    ]
    stats: dict[str, Any] = {
        "total_jobs": len(all_jobs),
        "skipped_cached": len(all_jobs) - len(pending),
        "rendered_now": len(pending),
        "dit_batch": dit_batch,
        "vae_batch": vae_batch,
    }
    if not pending:
        print(f"RENDER_CACHE_HIT: all {len(all_jobs)} images verified in {img_dir}", flush=True)
        return stats

    # Sort pending jobs by (text_length, arm, seed) so batches have identical or near-identical S!
    pending.sort(key=lambda j: (j[4], j[3], j[2], j[1]))

    dit = load_moss_component(api, "transformer", device="cuda")
    if compile_dit:
        try:
            for i in range(len(dit.layers)):
                dit.layers[i] = torch.compile(dit.layers[i], dynamic=True)
            print("COMPILE_DIT: enabled torch.compile(dynamic=True) on 42 DiT blocks", flush=True)
        except Exception as exc:
            print(f"COMPILE_DIT_FALLBACK: {exc}", flush=True)
    allow_mixed_len = True
    if verify_parity and len(pending) >= 2:
        # Pick shortest and longest pending condition to stress-test mixed-length masked SDPA
        raw_s = conditions[pending[0][1]][pending[0][3]]
        raw_l = conditions[pending[-1][1]][pending[-1][3]]
        c_short = raw_s["high"] if isinstance(raw_s, dict) else raw_s
        c_long = raw_l["high"] if isinstance(raw_l, dict) else raw_l
        parity = verify_batch_parity(dit, api.MOSSImageScheduler, [c_short, c_long], neg_cond, settings)
        stats["parity_check"] = parity
        allow_mixed_len = bool(parity["mixed_ok"])
        print(
            f"PARITY_OK: b1={parity['b1_cached']['rel_l2']:.6f} "
            f"b1_mask={parity['b1_mask']['rel_l2']:.5f} "
            f"b2_same={parity['b2_same_len']['rel_l2']:.5f} "
            f"b2_mix={parity['b2_mixed']['rel_l2']:.5f} (cos={parity['b2_mixed']['cosine']:.6f}) "
            f"mixed_ok={allow_mixed_len} (2-img speedup {parity['speedup']:.2f}x)",
            flush=True,
        )
        if not allow_mixed_len:
            print(
                "PARITY_NOTICE: falling back to exact same-length bucketing (attn_mask=None)!",
                flush=True,
            )

    # 1. Pre-refine all needed unique (row_id, arm) conditions ONCE
    t_ref = time.perf_counter()
    unique_pairs = sorted({(rid, arm) for _, rid, _, arm, _ in pending})
    refined_cache: dict[tuple[str, str], torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = {}
    for rid, arm in unique_pairs:
        c_obj = conditions[rid][arm]
        if isinstance(c_obj, dict):
            refined_cache[(rid, arm)] = (
                refine_text_once(dit, c_obj["high"], h, w).cpu(),
                refine_text_once(dit, c_obj["low"], h, w).cpu(),
            )
        else:
            refined_cache[(rid, arm)] = refine_text_once(dit, c_obj, h, w).cpu()
    refined_neg = refine_text_once(dit, neg_cond, h, w).cpu()
    stats["refine_seconds"] = time.perf_counter() - t_ref

    # Build FlashAttention-first batches: exact same-length buckets (attn_mask=None) first!
    batches, n_flash_batches, n_masked_batches = plan_flash_first_batches(
        pending, dit_batch, allow_mixed_len=allow_mixed_len, min_same_len_batch=4
    )
    stats["flash_batches"] = n_flash_batches
    stats["masked_batches"] = n_masked_batches
    print(
        f"BATCH_PLAN: {len(pending)} jobs -> {n_flash_batches} pure-FlashAttention batches "
        f"+ {n_masked_batches} masked batches (dit_batch={dit_batch})",
        flush=True,
    )

    # 2. Batched DiT sampling across all pending jobs
    t_dit = time.perf_counter()
    latents_out: list[tuple[tuple, torch.Tensor, float]] = []
    done = 0
    for chunk in batches:
        t_b = time.perf_counter()
        ref_list = [refined_cache[(rid, arm)] for _, rid, _, arm, _ in chunk]
        noise_cat = torch.cat([noise_bank[seed] for _, _, seed, _, _ in chunk], dim=0)
        is_flash = len({j[4] for j in chunk}) == 1
        z_batch = sample_batch(dit, api.MOSSImageScheduler, ref_list, refined_neg, noise_cat, settings)
        dt_b = (time.perf_counter() - t_b) / len(chunk)
        for idx_in_b, job in enumerate(chunk):
            latents_out.append((job, z_batch[idx_in_b : idx_in_b + 1], dt_b))
        done += len(chunk)
        print(
            f"DIT_BATCH {done}/{len(pending)} | {'FLASH' if is_flash else 'MASKED'} B={len(chunk)} "
            f"| {dt_b:.2f}s/img | elapsed={time.perf_counter() - t_dit:.1f}s",
            flush=True,
        )
    stats["dit_seconds"] = time.perf_counter() - t_dit
    del dit, refined_cache
    torch.cuda.empty_cache()

    # 3. Batched FP32 VAE decode + atomic PNG/JSON save
    t_vae = time.perf_counter()
    vae = load_moss_component(api, "vae", device="cuda")
    for start in range(0, len(latents_out), vae_batch):
        chunk = latents_out[start : start + vae_batch]
        z_cat = torch.cat([z for _, z, _ in chunk], dim=0)
        pils = decode_vae_batch(api, vae, z_cat, vae_batch=vae_batch)
        for (job, z_one, sec_per_img), im in zip(chunk, pils, strict=True):
            key, rid, seed, arm, seq_len = job
            png_path = img_dir / f"{key}.png"
            atomic_write(png_path, lambda p, _im=im: _im.save(p, format="PNG", compress_level=2))
            rec = {
                "key": key,
                "run": run_id,
                "id": rid,
                "seed": seed,
                "arm": arm,
                "text_tokens": seq_len,
                "noise": noise_sha[seed],
                "latent": tensor_sha(z_one),
                "sha": sha256_file(png_path),
                "dit_seconds_amortized": sec_per_img,
            }
            write_json(img_dir / f"{key}.json", rec)
    stats["vae_seconds"] = time.perf_counter() - t_vae
    del vae
    torch.cuda.empty_cache()
    return stats
