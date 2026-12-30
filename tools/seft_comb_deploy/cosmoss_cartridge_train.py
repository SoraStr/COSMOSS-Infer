"""Visual Flow-Matching Concept Cartridge Trainer (`cosmoss_cartridge.py train-images`).

Trains a compact `cosmoss-cartridge-v1` `.safetensors` (`concept_tokens [R, 4096]`, ~130-260 KB)
directly from 5-20 reference images of a character or art style against frozen MOSS-Image-Base DiT
and FLUX.2 VAE:
  1. Preserves aspect ratios (multiples of 16) with alpha-aware RGBA compositing onto multiple
     neutral backdrops + foreground-weighted latent loss (so transparent anime sprites never bake
     plain white/black backgrounds into the cartridge).
  2. Encodes per-image `.txt` sidecar captions (with caption dropout) using our standalone `<1 GiB`
     `COSMOSS-TE 2B` PyTorch bundle (`--te-bundle`) and initializes `concept_tokens` from an anchor
     prompt so training starts directly inside MOSS DiT's natural 4096-d conditioning manifold.
  3. Unloads VAE and TE completely before loading frozen BF16 `MOSSImageTransformer` with gradient
     checkpointing, splicing `concept_tokens` right before the 7 chat suffix tokens and flowing
     gradients cleanly through `dit.text_embedder` + all 42 DiT layers strictly into `concept_tokens`.
  4. Saves EMA-smoothed `concept_tokens` as `cosmoss-cartridge-v1` (100% compatible with native C++
     `moss-infer --cartridge`, `ComfyUI-COSMOSS`, `moss_lite_gen.py`, and Apple Silicon MLX) and
     optionally renders side-by-side preview PNGs (without vs with cartridge).
"""

from __future__ import annotations

import gc
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
RGBA_NEUTRAL_BACKGROUNDS: tuple[tuple[int, int, int], ...] = (
    (242, 244, 247),  # soft cool light gray
    (247, 243, 236),  # soft warm cream
)


@dataclass
class EncodedSample:
    """Pre-encoded latent and foreground mask for one training view."""

    name: str
    latent: torch.Tensor  # [128, h, w] FP32 (CPU)
    fg_weight: torch.Tensor  # [1, h, w] FP32 (CPU), 1.0 foreground / rgba_bg_weight background
    caption: str


def compute_bucket_size(width: int, height: int, max_edge: int = 512, min_edge: int = 256) -> tuple[int, int]:
    """Compute aspect-ratio-preserving `(W, H)` rounded to multiples of 16."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size {(width, height)}")
    max_edge = max(128, (int(max_edge) // 16) * 16)
    min_edge = min(max_edge, max(64, (int(min_edge) // 16) * 16))
    scale = float(max_edge) / float(max(width, height))
    w = max(min_edge, round(width * scale / 16.0) * 16)
    h = max(min_edge, round(height * scale / 16.0) * 16)
    w = min(max_edge, max(64, (w // 16) * 16))
    h = min(max_edge, max(64, (h // 16) * 16))
    return w, h


def load_image_views(
    image_path: Path,
    *,
    max_edge: int = 512,
    hflip: bool = True,
    rgba_bg_weight: float = 0.20,
) -> list[tuple[torch.Tensor, torch.Tensor, str]]:
    """Load an image into 1+ `(rgb_neg1_pos1 [3, H, W], fg_weight [1, H/16, W/16], tag)` training views.

    For RGBA images with real transparency (`min_alpha < 250`), composites onto two neutral backdrops
    and computes a downsampled foreground weight mask so transparent cutouts do not bake a white/black
    background into the character cartridge.
    """
    with Image.open(image_path) as raw:
        raw.load()
        has_alpha = raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info)
        w, h = compute_bucket_size(raw.width, raw.height, max_edge=max_edge)
        if has_alpha:
            rgba = raw.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
            arr = np.asarray(rgba, dtype=np.float32)
            alpha = arr[:, :, 3] / 255.0
            real_transparency = float(alpha.min()) < 0.98
        else:
            rgb_img = raw.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            arr = np.asarray(rgb_img, dtype=np.float32)
            alpha = None
            real_transparency = False

    views: list[tuple[np.ndarray, np.ndarray, str]] = []
    if real_transparency and alpha is not None:
        rgb_fg = arr[:, :, :3]
        for bg_idx, bg_rgb in enumerate(RGBA_NEUTRAL_BACKGROUNDS):
            bg = np.asarray(bg_rgb, dtype=np.float32)[None, None, :]
            comp = rgb_fg * alpha[:, :, None] + bg * (1.0 - alpha[:, :, None])
            views.append((comp, alpha, f"bg{bg_idx}"))
    else:
        rgb_arr = arr[:, :, :3]
        ones = np.ones((h, w), dtype=np.float32)
        views.append((rgb_arr, ones, "orig"))

    if hflip:
        flipped = [(comp[:, ::-1, :].copy(), m[:, ::-1].copy(), f"{tag}_flip") for comp, m, tag in views]
        views.extend(flipped)

    out: list[tuple[torch.Tensor, torch.Tensor, str]] = []
    lh, lw = h // 16, w // 16
    bg_w = float(max(0.05, min(1.0, rgba_bg_weight)))
    for comp, mask_hw, tag in views:
        # [H, W, 3] in [0, 255] -> [3, H, W] in [-1, 1]
        img_t = torch.from_numpy(comp.transpose(2, 0, 1).copy()).float() / 127.5 - 1.0
        # Downsample alpha to latent grid [1, H/16, W/16]
        m_t = torch.from_numpy(mask_hw.copy()).float().unsqueeze(0).unsqueeze(0)
        m_lat = F.interpolate(m_t, size=(lh, lw), mode="area").squeeze(0)  # [1, lh, lw]
        w_lat = bg_w + (1.0 - bg_w) * m_lat.clamp(0.0, 1.0)
        # Normalize mean weight to 1.0 so loss scale matches full-frame images
        w_lat = w_lat / w_lat.mean().clamp_min(1e-4)
        out.append((img_t, w_lat, tag))
    return out


def pack_flux2_latents(z_unpacked: torch.Tensor, bn_mean: torch.Tensor, bn_var: torch.Tensor, bn_eps: float) -> torch.Tensor:
    """Exact inverse of `batched_render.decode_vae_batch` (`[B, 32, 2h, 2w]` -> normalized `[B, 128, h, w]`)."""
    b, c, h2, w2 = z_unpacked.shape
    if h2 % 2 != 0 or w2 % 2 != 0:
        raise ValueError(f"Unpacked FLUX.2 latent spatial dims must be even, got {(h2, w2)}")
    z_packed = (
        z_unpacked.float()
        .reshape(b, c, h2 // 2, 2, w2 // 2, 2)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(b, c * 4, h2 // 2, w2 // 2)
    )
    mean = bn_mean.to(device=z_packed.device, dtype=torch.float32).view(1, -1, 1, 1)
    scale = (bn_var.to(device=z_packed.device, dtype=torch.float32) + float(bn_eps)).sqrt().view(1, -1, 1, 1)
    return (z_packed - mean) / scale


def unpack_flux2_latents(x_norm: torch.Tensor, bn_mean: torch.Tensor, bn_var: torch.Tensor, bn_eps: float) -> torch.Tensor:
    """Exact match to `batched_render.decode_vae_batch` (`[B, 128, h, w]` -> `[B, 32, 2h, 2w]`)."""
    mean = bn_mean.to(device=x_norm.device, dtype=torch.float32).view(1, -1, 1, 1)
    scale = (bn_var.to(device=x_norm.device, dtype=torch.float32) + float(bn_eps)).sqrt().view(1, -1, 1, 1)
    z = x_norm.float() * scale + mean
    b, c, h, w = z.shape
    return z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)


@torch.no_grad()
def encode_dataset_latents(
    images_dir: Path,
    vae,
    *,
    base_prompt: str,
    max_edge: int = 512,
    hflip: bool = True,
    rgba_bg_weight: float = 0.20,
) -> list[EncodedSample]:
    """Scan image folder + optional `.txt` captions and pre-encode normalized FLUX.2 latents."""
    img_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")
    )
    if not img_paths:
        raise FileNotFoundError(f"No images ({sorted(IMAGE_EXTENSIONS)}) found in {images_dir}")

    device = next(vae.parameters()).device
    vae_dtype = next(vae.parameters()).dtype
    bn_mean = vae.bn.running_mean.float().to(device)
    bn_var = vae.bn.running_var.float().to(device)
    bn_eps = float(vae.config.batch_norm_eps)

    samples: list[EncodedSample] = []
    for p in img_paths:
        txt_p = p.with_suffix(".txt")
        caption = txt_p.read_text(encoding="utf-8").strip() if txt_p.is_file() else base_prompt
        if not caption:
            caption = base_prompt
        views = load_image_views(p, max_edge=max_edge, hflip=hflip, rgba_bg_weight=rgba_bg_weight)
        for img_t, w_lat, tag in views:
            x_in = img_t.unsqueeze(0).to(device=device, dtype=vae_dtype)
            enc_out = vae.encode(x_in)
            z = enc_out.latent_dist.mode() if hasattr(enc_out, "latent_dist") else enc_out[0]
            x0 = pack_flux2_latents(z, bn_mean, bn_var, bn_eps)[0].detach().cpu().contiguous()
            if not bool(torch.isfinite(x0).all().item()):
                raise RuntimeError(f"Non-finite latent encoded for {p.name} ({tag})")
            samples.append(EncodedSample(name=f"{p.stem}_{tag}", latent=x0, fg_weight=w_lat.cpu(), caption=caption))
    return samples


def splice_pre_suffix(base_cond: torch.Tensor, concept_tokens: torch.Tensor, suffix_len: int = 7) -> torch.Tensor:
    """Splice `[R, D]` concept tokens right before the final `suffix_len` chat suffix tokens (differentiable)."""
    if base_cond.ndim != 2 or concept_tokens.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got {tuple(base_cond.shape)} and {tuple(concept_tokens.shape)}")
    s = base_cond.shape[0]
    if s < suffix_len:
        return torch.cat([base_cond, concept_tokens], dim=0)
    cut = s - suffix_len
    return torch.cat([base_cond[:cut], concept_tokens, base_cond[cut:]], dim=0)


def sample_shifted_sigma(gen: torch.Generator, shift: float = 5.0, min_sigma: float = 0.03, max_sigma: float = 0.97) -> float:
    """Logit-normal timestep sampling warped by MOSS-Image's flow shift (`shift=5.0`)."""
    u = float(torch.sigmoid(torch.randn((), generator=gen)).item())
    s = (float(shift) * u) / (1.0 + (float(shift) - 1.0) * u)
    return max(min_sigma, min(max_sigma, s))


def run_cartridge_flow_training(
    *,
    dit,
    samples: list[EncodedSample],
    caption_conds: dict[str, torch.Tensor],
    generic_cond: torch.Tensor,
    init_tokens: torch.Tensor,
    steps: int = 300,
    grad_accum: int = 4,
    lr: float = 2e-2,
    warmup_steps: int = 20,
    anchor_reg: float = 1e-2,
    max_norm_ratio: float = 1.05,
    caption_drop_prob: float = 0.20,
    shift: float = 5.0,
    ema_decay: float = 0.985,
    grad_clip: float = 1.0,
    checkpoint_layers: bool = True,
    seed: int = 42,
    log_every: int = 20,
    save_every: int = 0,
    save_callback=None,
    dit_velocity_fn=None,
    timestep_mod_fn=None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Core differentiable Flow-Matching loop optimizing ONLY `concept_tokens [R, 4096]`."""
    if not samples:
        raise ValueError("samples must be non-empty")
    if dit_velocity_fn is None or timestep_mod_fn is None:
        tools_dir = str(Path(__file__).resolve().parents[1])
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from seft_comb.batched_render import (
            compute_timestep_modulation,
            dit_velocity_batch_differentiable,
        )

        dit_velocity_fn = dit_velocity_fn or dit_velocity_batch_differentiable
        timestep_mod_fn = timestep_mod_fn or compute_timestep_modulation

    device = next(dit.parameters()).device
    dit_dtype = next(dit.parameters()).dtype
    dit.eval().requires_grad_(False)

    anchor = init_tokens.detach().to(device=device, dtype=torch.float32).clone()
    # Record natural per-token L2 norm ceiling so tokens stay inside MOSS DiT's text manifold
    # (prevents high-norm OCR/typography hallucination on clothes & ribbons!).
    anchor_tok_norms = anchor.norm(dim=-1, keepdim=True).clamp_min(1e-4)
    max_tok_norms = anchor_tok_norms * float(max(0.5, max_norm_ratio))
    tokens = torch.nn.Parameter(anchor.clone())
    ema_tokens = anchor.clone()

    opt = torch.optim.AdamW([tokens], lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(int(seed))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1009)

    # Pre-stage conditioning tensors on device (tiny: a few hundred KB total)
    cond_dev = {k: v.detach().to(device=device, dtype=torch.float32) for k, v in caption_conds.items()}
    gen_dev = generic_cond.detach().to(device=device, dtype=torch.float32)

    t0 = time.perf_counter()
    losses: list[float] = []
    grad_norms: list[float] = []

    for step in range(1, int(steps) + 1):
        # Linear warmup + cosine LR decay to 10% of peak LR
        if step <= warmup_steps and warmup_steps > 0:
            cur_lr = float(lr) * float(step) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, int(steps) - warmup_steps))
            cur_lr = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog)))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        acc = max(1, int(grad_accum))

        for _ in range(acc):
            samp = samples[rng.randrange(len(samples))]
            x0 = samp.latent.unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, 128, h, w]
            w_fg = samp.fg_weight.unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, 1, h, w]
            h, w = int(x0.shape[2]), int(x0.shape[3])

            eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(device)
            sigma = sample_shifted_sigma(gen, shift=shift)
            t_code = 1000.0 * sigma
            x_t = sigma * eps + (1.0 - sigma) * x0
            v_target = eps - x0

            use_drop = rng.random() < float(caption_drop_prob)
            base_c = gen_dev if use_drop else cond_dev[samp.caption]
            spliced = splice_pre_suffix(base_c, tokens)  # [S+R, 4096] FP32
            s_tot = int(spliced.shape[0])

            rope = dit.rope(h, w, s_tot, device).to(dit_dtype)
            refined = dit.text_embedder(spliced.unsqueeze(0).to(dit_dtype), rope[:, h * w :])
            mod, head = timestep_mod_fn(dit, t_code, device)
            v_pred = dit_velocity_fn(
                dit,
                x_t.to(dit_dtype),
                refined,
                rope,
                None,
                mod,
                head,
                checkpoint_layers=checkpoint_layers,
            )

            sq_err = (v_pred.float() - v_target).square().mean(dim=1, keepdim=True)  # [1, 1, h, w]
            flow_loss = (sq_err * w_fg).mean()
            drift_loss = float(anchor_reg) * (tokens - anchor).square().mean()
            loss = (flow_loss + drift_loss) / float(acc)
            loss.backward()
            step_loss += float(flow_loss.detach().item()) / float(acc)

        gn = float(torch.nn.utils.clip_grad_norm_([tokens], float(grad_clip)).item())
        opt.step()

        with torch.no_grad():
            if max_norm_ratio > 0.0:
                cur_norms = tokens.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                scale_down = (max_tok_norms / cur_norms).clamp(max=1.0)
                tokens.mul_(scale_down)
            ema_tokens.mul_(float(ema_decay)).add_(tokens.detach(), alpha=1.0 - float(ema_decay))
            if max_norm_ratio > 0.0:
                ema_norms = ema_tokens.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                ema_tokens.mul_((max_tok_norms / ema_norms).clamp(max=1.0))

        if save_every > 0 and save_callback is not None and step % int(save_every) == 0 and step < int(steps):
            save_callback(step, ema_tokens.detach().cpu().contiguous())

        losses.append(step_loss)
        grad_norms.append(gn)
        if log_every > 0 and (step == 1 or step % log_every == 0 or step == int(steps)):
            drift = float((ema_tokens - anchor).norm().item())
            rms = float(ema_tokens.pow(2).mean().sqrt().item())
            elapsed = time.perf_counter() - t0
            print(
                f"[train-images] step {step:4d}/{steps} flow_loss={step_loss:.4f} "
                f"gn={gn:.3f} lr={cur_lr:.4g} tok_rms={rms:.3f} drift={drift:.2f} ({elapsed:.1f}s)",
                flush=True,
            )

    final_tok = ema_tokens.detach().cpu().contiguous()
    stats = {
        "steps": int(steps),
        "grad_accum": int(grad_accum),
        "num_views": len(samples),
        "num_tokens": int(final_tok.shape[0]),
        "initial_flow_loss": round(losses[0], 6),
        "final_flow_loss": round(losses[-1], 6),
        "mean_last20_flow_loss": round(sum(losses[-20:]) / float(min(20, len(losses))), 6),
        "mean_grad_norm": round(sum(grad_norms) / float(len(grad_norms)), 4),
        "token_rms": round(float(final_tok.pow(2).mean().sqrt().item()), 4),
        "anchor_drift_l2": round(float((final_tok - anchor.cpu()).norm().item()), 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return final_tok, stats


def train_images_cli(args) -> dict[str, Any]:
    """End-to-end visual Concept Cartridge trainer entry point for `cosmoss_cartridge.py train-images`."""
    tools_dir = str(Path(__file__).resolve().parents[1])
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)

    from comfyui_moss_v82.lite_encoder import MOSSLiteV82Encoder
    from seft_comb.batched_render import (
        DEFAULT_SETTINGS,
        decode_vae_batch,
        load_and_apply_dmd_bundle,
        load_moss_component,
        load_pinned_pipeline_module,
        refine_text_once,
        sample_batch,
    )

    from seft_comb_deploy.cosmoss_cartridge import _slice_body_span, save_cartridge

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"COSMOSS train-images: device={device} images_dir={args.images_dir} te_bundle={args.te_bundle}", flush=True)

    # 1. Load pinned MOSS-Image pipeline API + FLUX.2 VAE, pre-encode all reference images
    api = load_pinned_pipeline_module()
    vae = load_moss_component(api, "vae", device=device)
    samples = encode_dataset_latents(
        Path(args.images_dir).expanduser().resolve(),
        vae,
        base_prompt=args.base_prompt,
        max_edge=int(args.max_edge),
        hflip=bool(args.hflip),
        rgba_bg_weight=float(args.rgba_bg_weight),
    )
    print(
        f"Encoded {len(samples)} training views from {args.images_dir} "
        f"(res buckets: {sorted({(int(s.latent.shape[2])*16, int(s.latent.shape[1])*16) for s in samples})})",
        flush=True,
    )
    del vae
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Encode all unique captions + anchor init prompt using standalone COSMOSS-TE 2B (<1 GiB), then unload TE
    enc = MOSSLiteV82Encoder(Path(args.te_bundle).expanduser().resolve(), device=str(device), dtype="bf16")
    unique_captions = sorted({s.caption for s in samples})
    caption_conds: dict[str, torch.Tensor] = {}
    for cap in unique_captions:
        caption_conds[cap] = enc.encode(cap)[0].detach().cpu().float()
    generic_cond = enc.encode(args.generic_prompt)[0].detach().cpu().float()

    # Initialize concept_tokens inside MOSS DiT's natural 4096-d conditioning manifold
    init_text = args.init_prompt.strip() if args.init_prompt else args.name
    init_raw = enc.encode(init_text)[0].detach().cpu().float()
    init_body = _slice_body_span(init_raw)
    r_tok = int(args.num_tokens)
    init_tokens = F.adaptive_avg_pool1d(init_body.t().unsqueeze(0), r_tok).squeeze(0).t().contiguous()
    # Add tiny deterministic symmetry-breaking jitter when pooling expanded length
    gen_init = torch.Generator(device="cpu").manual_seed(int(args.seed))
    init_tokens = init_tokens + 0.02 * torch.randn(init_tokens.shape, generator=gen_init)

    # Pre-encode optional preview prompt before unloading TE
    preview_base_cond: torch.Tensor | None = None
    preview_neg_cond: torch.Tensor | None = None
    if args.preview_out is not None:
        preview_base_cond = enc.encode(args.preview_prompt)[0].detach().cpu().float()
        preview_neg_cond = enc.encode("")[0].detach().cpu().float()

    del enc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Load frozen MOSS-Image-Base DiT (BF16) and optimize concept_tokens via Rectified Flow Matching
    dit = load_moss_component(api, "transformer", device=device)

    def _save_step_ckpt(step_idx: int, tok_cpu: torch.Tensor) -> None:
        out_p = Path(args.output).expanduser().resolve()
        ckpt_p = out_p.with_name(f"{out_p.stem}_step{step_idx}{out_p.suffix}")
        save_cartridge(
            ckpt_p,
            name=f"{args.name} (step {step_idx})",
            source="few_shot_opt",
            tensors={"concept_tokens": tok_cpu},
            default_scale=float(args.default_scale),
            trigger=args.trigger,
            extra_meta={"train_steps": str(step_idx), "train_views": str(len(samples))},
            dtype=args.dtype,
        )
        print(f"Saved intermediate cartridge checkpoint: {ckpt_p}", flush=True)

    final_tokens, train_stats = run_cartridge_flow_training(
        dit=dit,
        samples=samples,
        caption_conds=caption_conds,
        generic_cond=generic_cond,
        init_tokens=init_tokens,
        steps=int(args.steps),
        grad_accum=int(args.grad_accum),
        lr=float(args.lr),
        warmup_steps=int(args.warmup_steps),
        anchor_reg=float(args.anchor_reg),
        max_norm_ratio=float(getattr(args, "max_norm_ratio", 1.05)),
        caption_drop_prob=float(args.caption_drop_prob),
        shift=float(args.shift),
        ema_decay=float(args.ema_decay),
        grad_clip=float(args.grad_clip),
        checkpoint_layers=not bool(args.no_grad_checkpoint),
        seed=int(args.seed),
        log_every=int(args.log_every),
        save_every=int(getattr(args, "save_every", 0)),
        save_callback=_save_step_ckpt if int(getattr(args, "save_every", 0)) > 0 else None,
    )

    report = save_cartridge(
        args.output,
        name=args.name,
        source="few_shot_opt",
        tensors={"concept_tokens": final_tokens},
        default_scale=float(args.default_scale),
        trigger=args.trigger,
        extra_meta={
            "train_steps": str(args.steps),
            "train_views": str(len(samples)),
            "train_final_loss": f"{train_stats['mean_last20_flow_loss']:.6g}",
        },
        dtype=args.dtype,
    )
    report["training"] = train_stats

    # 4. Optional side-by-side preview render (without vs with cartridge on an unseen scene!)
    if args.preview_out is not None and preview_base_cond is not None and preview_neg_cond is not None:
        prev_dir = Path(args.preview_out).expanduser().resolve()
        prev_dir.mkdir(parents=True, exist_ok=True)
        dmd_bundle = None
        settings = dict(DEFAULT_SETTINGS)
        settings["width"] = int(args.preview_size)
        settings["height"] = int(args.preview_size)
        if args.preview_dmd:
            dmd_bundle = load_and_apply_dmd_bundle(dit, args.preview_dmd, lora_strength=1.0)
            settings["steps"] = len(dmd_bundle["dataspace"]["step_codes"])
            settings["cfg"] = 1.0
        else:
            settings["steps"] = 20
            settings["cfg"] = 3.0

        ph, pw = settings["height"] // 16, settings["width"] // 16
        dit_dtype = dit.video_embedder.weight.dtype
        with torch.no_grad():
            ref_base = refine_text_once(dit, preview_base_cond.to(dit_dtype), ph, pw)
            spliced_prev = splice_pre_suffix(preview_base_cond, final_tokens * float(args.default_scale))
            ref_cart = refine_text_once(dit, spliced_prev.to(dit_dtype), ph, pw)
            ref_neg = refine_text_once(dit, preview_neg_cond.to(dit_dtype), ph, pw)

            g_noise = torch.Generator(device="cpu").manual_seed(int(args.seed))
            noise_1 = torch.randn((1, 128, ph, pw), generator=g_noise, dtype=torch.float32)
            noise_2 = torch.cat([noise_1, noise_1], dim=0)
            latents = sample_batch(
                dit,
                api.FlowMatchEulerDiscreteScheduler,
                [ref_base, ref_cart],
                ref_neg,
                noise_2,
                settings=settings,
                dmd_bundle=dmd_bundle,
            )
        del dit
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        vae = load_moss_component(api, "vae", device=device)
        imgs = decode_vae_batch(api, vae, latents, vae_batch=2)
        p_base = prev_dir / "preview_without_cartridge.png"
        p_cart = prev_dir / "preview_with_cartridge.png"
        imgs[0].save(p_base)
        imgs[1].save(p_cart)
        report["preview"] = {"without_cartridge": str(p_base), "with_cartridge": str(p_cart)}
        print(f"Saved previews: {p_base} | {p_cart}", flush=True)

    return report
