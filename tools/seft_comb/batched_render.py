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

DEFAULT_DMD_REPO = "lodestones/MOSS-Image-Base-8-steps-dmd"
DMD_REPO_ALIASES: dict[str, str] = {
    "base8": "lodestones/MOSS-Image-Base-8-steps-dmd",
    "base-8": "lodestones/MOSS-Image-Base-8-steps-dmd",
    "sft8": "lodestones/MOSS-Image-SFT-8-steps-dmd",
    "sft-8": "lodestones/MOSS-Image-SFT-8-steps-dmd",
}

DEFAULT_SETTINGS: dict[str, Any] = {
    "width": 512,
    "height": 512,
    "steps": 20,
    "cfg": 3.0,
    "shift": 5.0,
    "skip_negative": [22],
    "noise": "torch-cpu-fp32",
    # Zero-training acceleration defaults (off -> bit-identical to stock 20-step baseline)
    "cfg_truncation": 1.0,
    "cfg_dyn_thresh": 0.0,
    "cfg_dyn_min_frac": 0.45,
    "step_cache": "off",  # "off" | "fbcache" | "taylorseer"
    "step_cache_threshold": 0.0,  # 0 -> auto (0.025 fbcache, 0.045 taylorseer)
    "taylor_order": 2,
    "taylor_max_skip": 3,
    "taylor_warmup": 3,
    # 8-step DataSpace DMD bundle (empty -> disabled)
    "dmd_repo": "",
    "dmd_lora_strength": 1.0,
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


def compute_timestep_modulation(
    dit,
    timestep: torch.Tensor | float,
    device: torch.device,
    *,
    dmd_time_emb: dict[str, torch.Tensor] | None = None,
):
    """Exact timestep sinusoid + shared AdaLN modulation matching MOSSImageTransformer.forward.

    When `dmd_time_emb` is supplied (from a lodestones 8-step DMD `time_embedding.safetensors`),
    computes the replacement step embedder and modulation biases strictly in FP32 and rounds once
    to BF16 at the end (exact bit-faithful mirror of `moss_dit::TimeEmbeddingFp32`).
    """
    t_val = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(1)
    half = dit.config.freq_dim // 2
    freq = 10000.0 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
    phase = t_val.double()[:, None] * freq
    emb = torch.cat((phase.cos(), phase.sin()), dim=-1).float()

    if dmd_time_emb is not None:
        h = F.silu(F.linear(emb, dmd_time_emb["w0"], dmd_time_emb["b0"]))
        t_emb = F.linear(h, dmd_time_emb["w2"], dmd_time_emb["b2"])
        w_mod = dit.shared_block_modulation.weight.float()
        b_mod = dmd_time_emb.get("mod_bias")
        if b_mod is None and dit.shared_block_modulation.bias is not None:
            b_mod = dit.shared_block_modulation.bias.float()
        w_head = dit.video_head_modulation.weight.float()
        b_head = dmd_time_emb.get("head_bias")
        if b_head is None and dit.video_head_modulation.bias is not None:
            b_head = dit.video_head_modulation.bias.float()
        out_dtype = dit.shared_block_modulation.weight.dtype
        mod = F.linear(t_emb, w_mod, b_mod).view(1, 6, -1).to(out_dtype)
        head = F.linear(t_emb, w_head, b_head).view(1, 2, -1).to(out_dtype)
        return mod, head

    t_emb = dit.time_embedding(emb.to(dit.time_embedding[0].weight.dtype)).float()
    mod = dit.shared_block_modulation(
        t_emb.to(dit.shared_block_modulation.weight.dtype)
    ).view(1, 6, -1)
    head = dit.video_head_modulation(
        t_emb.to(dit.video_head_modulation.weight.dtype)
    ).view(1, 2, -1)
    return mod, head


# ---------------------------------------------------------------------------
# 8-Step DataSpace DMD Bundle Loader (lodestones/MOSS-Image-{Base,SFT}-8-steps-dmd)
# ---------------------------------------------------------------------------

_DMD_DOT_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "base_model.model.",
    "transformer.",
)
_DMD_LORA_SUFFIXES = (
    (".lora_down.weight", "down"),
    (".lora_up.weight", "up"),
    (".lora_A.weight", "down"),
    (".lora_B.weight", "up"),
    (".lora_A", "down"),
    (".lora_B", "up"),
    (".lora.down.weight", "down"),
    (".lora.up.weight", "up"),
    (".lora_linear_layer.down.weight", "down"),
    (".lora_linear_layer.up.weight", "up"),
    (".alpha", "alpha"),
    (".diff", "diff"),
    (".diff_b", "diff_b"),
)


def resolve_dmd_bundle_dir(dmd_spec: str) -> Path:
    """Resolve a local directory, alias (`base8`/`sft8`), or HuggingFace repo ID for 8-step DMD."""
    spec = DMD_REPO_ALIASES.get(dmd_spec.strip().lower(), dmd_spec.strip())
    p = Path(spec)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        spec,
        allow_patterns=[
            "time_embedding.safetensors",
            "lora.safetensors",
            "dataspace.safetensors",
        ],
    )
    return Path(root)


def load_dmd_dataspace(path: Path) -> dict[str, Any]:
    """Read `latent_mix.Q` [C, C] FP32 and `step_codes` [N] FP32 from `dataspace.safetensors`."""
    from safetensors.torch import load_file

    sd = load_file(str(path), device="cpu")
    if "latent_mix.Q" not in sd or "step_codes" not in sd:
        raise ValueError(f"{path}: expected tensors 'latent_mix.Q' and 'step_codes', got {sorted(sd)}")
    q = sd["latent_mix.Q"].float().contiguous()
    if q.ndim != 2 or q.shape[0] != q.shape[1] or not torch.isfinite(q).all():
        raise ValueError(f"{path}: latent_mix.Q must be finite square [C, C], got {tuple(q.shape)}")
    codes = sd["step_codes"].float().reshape(-1).contiguous()
    if codes.numel() < 1 or not torch.isfinite(codes).all():
        raise ValueError(f"{path}: step_codes must be finite non-empty 1D tensor")
    return {"Q": q, "step_codes": [float(v) for v in codes.tolist()]}


def load_dmd_time_embedding(path: Path, device: str | torch.device = "cuda") -> dict[str, torch.Tensor]:
    """Read FP32 replacement step-embedder and modulation biases from `time_embedding.safetensors`."""
    from safetensors.torch import load_file

    sd = load_file(str(path), device="cpu")
    key_map = {
        "time_embedding.0.weight": "w0",
        "time_embedding.0.bias": "b0",
        "time_embedding.2.weight": "w2",
        "time_embedding.2.bias": "b2",
        "shared_block_modulation.bias": "mod_bias",
        "video_head_modulation.bias": "head_bias",
    }
    out: dict[str, torch.Tensor] = {}
    for raw_k, tensor in sd.items():
        k = raw_k
        for pref in ("model.diffusion_model.", "diffusion_model."):
            if k.startswith(pref):
                k = k[len(pref) :]
                break
        if k not in key_map:
            raise ValueError(f"{path}: unexpected tensor '{raw_k}' in time_embedding.safetensors")
        t_f32 = tensor.float().contiguous()
        if not torch.isfinite(t_f32).all():
            raise ValueError(f"{path}: non-finite values in '{raw_k}'")
        out[key_map[k]] = t_f32.to(device)
    for req in ("w0", "b0", "w2", "b2"):
        if req not in out:
            raise ValueError(f"{path}: missing required time-embedding tensor for '{req}'")
    return out


def _resolve_dit_linear(dit, module_name: str) -> list[tuple[torch.nn.Module, int, int]]:
    """Map canonical MOSS DiT module path (including fused `layers.i.proj.qkv`) to `(linear, r0, r1)`."""
    parts = module_name.split(".")
    if len(parts) == 4 and parts[0] == "layers" and parts[2] == "proj" and parts[3] == "qkv":
        blk = getattr(dit.layers[int(parts[1])], "_orig_mod", dit.layers[int(parts[1])])
        d = blk.proj["q"].weight.shape[0]
        return [
            (blk.proj["q"], 0, d),
            (blk.proj["k"], d, 2 * d),
            (blk.proj["v"], 2 * d, 3 * d),
        ]
    cur: Any = dit
    for part in parts:
        cur = getattr(cur, "_orig_mod", cur)
        if isinstance(cur, torch.nn.ModuleDict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, (torch.nn.ModuleList, list, tuple)) and part.isdigit():
            cur = cur[int(part)]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return []
    cur = getattr(cur, "_orig_mod", cur)
    if hasattr(cur, "weight") and isinstance(cur.weight, torch.Tensor):
        return [(cur, 0, int(cur.weight.shape[0]))]
    return []


def _normalize_dmd_lora_module(raw: str, underscore_map: dict[str, str]) -> str:
    for pref in ("lora_unet_", "lora_transformer_", "lycoris_"):
        if raw.startswith(pref):
            return underscore_map.get(raw[len(pref) :], "")
    for pref in _DMD_DOT_PREFIXES:
        if raw.startswith(pref):
            return raw[len(pref) :]
    return raw


@torch.no_grad()
def merge_dmd_lora_into_dit(
    dit,
    lora_path: Path,
    *,
    strength: float = 1.0,
) -> dict[str, Any]:
    """Merge a MOSS DiT LoRA safetensors file (e.g. 8-step DMD `lora.safetensors`) in FP32."""
    from safetensors.torch import load_file

    sd = load_file(str(lora_path), device="cpu")
    # Build underscore lookup for Kohya-style keys (strip any torch.compile `_orig_mod.` prefix)
    underscore_map: dict[str, str] = {}
    for name, mod in dit.named_modules():
        clean_name = name.replace("._orig_mod.", ".")
        if hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor):
            underscore_map[clean_name.replace(".", "_")] = clean_name
    for i in range(len(dit.layers)):
        qkv_name = f"layers.{i}.proj.qkv"
        underscore_map[qkv_name.replace(".", "_")] = qkv_name

    grouped: dict[str, dict[str, torch.Tensor]] = {}
    unmatched: list[str] = []
    for k, v in sd.items():
        matched_suf = None
        matched_part = ""
        for suf, part in _DMD_LORA_SUFFIXES:
            if k.endswith(suf) and (matched_suf is None or len(suf) > len(matched_suf)):
                matched_suf = suf
                matched_part = part
        if matched_suf is None:
            unmatched.append(k)
            continue
        raw_mod = k[: -len(matched_suf)]
        mod_name = _normalize_dmd_lora_module(raw_mod, underscore_map)
        if not mod_name or not _resolve_dit_linear(dit, mod_name):
            unmatched.append(k)
            continue
        grouped.setdefault(mod_name, {})[matched_part] = v

    merged_targets = 0
    for mod_name, parts in grouped.items():
        targets = _resolve_dit_linear(dit, mod_name)
        if not targets:
            continue
        device = targets[0][0].weight.device
        delta_w: torch.Tensor | None = None
        delta_b: torch.Tensor | None = None
        if "up" in parts and "down" in parts:
            up = parts["up"].to(device=device, dtype=torch.float32)
            down = parts["down"].to(device=device, dtype=torch.float32)
            rank = int(down.shape[0])
            alpha = float(parts["alpha"].float().item()) if "alpha" in parts else float(rank)
            scale = float(strength) * (alpha / max(rank, 1))
            delta_w = (up @ down) * scale
        elif "diff" in parts:
            delta_w = parts["diff"].to(device=device, dtype=torch.float32) * float(strength)
        if "diff_b" in parts:
            delta_b = parts["diff_b"].to(device=device, dtype=torch.float32) * float(strength)
        for lin, r0, r1 in targets:
            if delta_w is not None:
                dw = delta_w[r0:r1]
                if tuple(dw.shape) != tuple(lin.weight.shape):
                    raise ValueError(
                        f"{lora_path}: shape mismatch for {mod_name}: delta {tuple(dw.shape)} != {tuple(lin.weight.shape)}"
                    )
                lin.weight.data.copy_((lin.weight.data.float() + dw).to(lin.weight.dtype))
            if delta_b is not None and getattr(lin, "bias", None) is not None:
                db = delta_b[r0:r1]
                lin.bias.data.copy_((lin.bias.data.float() + db).to(lin.bias.dtype))
            merged_targets += 1

    if merged_targets == 0:
        raise RuntimeError(f"{lora_path}: matched 0 DiT modules (unmatched sample: {unmatched[:6]})")
    return {
        "lora_path": str(lora_path),
        "merged_modules": len(grouped),
        "merged_targets": merged_targets,
        "unmatched_count": len(unmatched),
    }


def load_and_apply_dmd_bundle(
    dit,
    dmd_spec: str,
    *,
    lora_strength: float = 1.0,
    apply_lora: bool = True,
) -> dict[str, Any]:
    """Load an 8-step DMD bundle (`time_embedding`, `lora`, `dataspace`) and patch `dit` in-place.

    Set `apply_lora=False` when loading a pruned `MOSS-DiT-Lite` checkpoint that already baked
    the 8-step DMD weights during self-distillation!
    """
    bundle_dir = resolve_dmd_bundle_dir(dmd_spec)
    device = dit.video_embedder.weight.device
    out: dict[str, Any] = {"bundle_dir": str(bundle_dir), "dmd_spec": dmd_spec}
    te_path = bundle_dir / "time_embedding.safetensors"
    lora_path = bundle_dir / "lora.safetensors"
    ds_path = bundle_dir / "dataspace.safetensors"
    if not (te_path.is_file() or lora_path.is_file() or ds_path.is_file()):
        raise FileNotFoundError(
            f"DMD bundle at {bundle_dir} contains none of time_embedding.safetensors / lora.safetensors / dataspace.safetensors"
        )
    if te_path.is_file():
        out["time_embedding"] = load_dmd_time_embedding(te_path, device=device)
    if apply_lora and lora_path.is_file():
        out["lora_merge"] = merge_dmd_lora_into_dit(dit, lora_path, strength=lora_strength)
    if ds_path.is_file():
        out["dataspace"] = load_dmd_dataspace(ds_path)
    return out


# ---------------------------------------------------------------------------
# Zero-Training DiT Step Cache: FBCache (0th-order) + TaylorSeer (2nd-order)
# ---------------------------------------------------------------------------

REFERENCE_STEP_COUNT = 50


def scale_step_cache_threshold(
    base_threshold: float,
    num_steps: int,
    ref_steps: int = REFERENCE_STEP_COUNT,
) -> float:
    """Scale a 50-step calibrated Block-0 L1 threshold to `num_steps`.

    Empirical 20-step MOSS-Image G4 distribution: min_diff=0.0471, p25_diff=0.0752,
    median_diff=0.1111. Capping the multiplier at `1.65x` (0.045 -> 0.07425 ≈ p25_diff at
    20 steps) hits the ~20-28% reuse sweet spot (~1.6x speedup, near-zero Strict drop)
    while keeping 50-step defaults bit-identical.
    """
    if num_steps <= 0 or num_steps >= ref_steps:
        return float(base_threshold)
    scale = min(1.65, float(ref_steps) / float(max(num_steps, 1)))
    return min(0.5, round(float(base_threshold) * scale, 6))


class BatchedStepCache:
    """Zero-training step-level DiT accelerator operating on blocks 1..41 video residual `R(k)`.

    Supports two modes:
      - `"fbcache"`: 0th-order reuse `R_pred(k) = R(k_0)` when block-0 relative L1 change < threshold.
      - `"taylorseer"`: 2nd-order Newton divided-difference extrapolation over the last 3 full
        evaluations `(k_0, R_0), (k_{-1}, R_{-1}), (k_{-2}, R_{-2})`, supporting arbitrary
        non-uniform adaptive refresh intervals:
            D1 = (R_0 - R_{-1}) / (k_0 - k_{-1})
            D2 = (D1 - D1_prev) / (k_0 - k_{-2})
            R_pred(k) = R_0 + (k - k_0) * D1 + (k - k_0) * (k - k_{-1}) * D2
        Gated by block-0 relative L1 change + warmup + final-step + `max_skip` safety cap so
        higher-order curvature never overshoots.
    """

    def __init__(
        self,
        mode: str = "off",
        *,
        threshold: float = 0.0,
        order: int = 2,
        max_skip: int = 3,
        warmup: int = 3,
        total_steps: int = REFERENCE_STEP_COUNT,
    ) -> None:
        if mode not in ("off", "fbcache", "taylorseer"):
            raise ValueError(f"Unknown step_cache mode '{mode}' (expected off, fbcache, or taylorseer)")
        self.mode = mode
        if threshold <= 0.0:
            base = 0.045 if mode == "taylorseer" else 0.025
            self.threshold = scale_step_cache_threshold(base, int(total_steps))
        else:
            self.threshold = float(threshold)
        self.order = max(1, min(int(order), 2))
        self.max_skip = max(1, int(max_skip))
        self.warmup = max(1, int(warmup))
        self.total_steps = int(total_steps)
        self._branches: dict[str, dict[str, Any]] = {}
        self.calls = 0
        self.reused = 0
        self.diffs: list[float] = []

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def _state(self, branch: str) -> dict[str, Any]:
        return self._branches.setdefault(
            branch,
            {
                "r0_prev": None,
                "knots": [],  # list of (step_idx: int, R_bf16: Tensor [B, HW, D]) up to 3 most recent
                "consec_skips": 0,
            },
        )

    def should_reuse(
        self,
        branch: str,
        step_idx: int,
        total_steps: int,
        r0: torch.Tensor,
    ) -> tuple[bool, float]:
        """Decide after Block 0 whether blocks 1..41 can be skipped via cache/TaylorSeer."""
        self.calls += 1
        st = self._state(branch)
        if not self.enabled:
            return False, float("nan")
        r0_prev = st["r0_prev"]
        if r0_prev is None or r0_prev.shape != r0.shape:
            self.diffs.append(float("nan"))
            return False, float("nan")

        # Exact relative L1 on block-0 video residual (matches mossimage.cpp FirstBlockCache)
        den = r0_prev.float().abs().sum().item()
        diff = float((r0.float() - r0_prev.float()).abs().sum().item() / den) if den > 0.0 else float("inf")
        self.diffs.append(diff)

        min_knots = 2 if (self.mode == "taylorseer" and self.order >= 1) else 1
        can_skip = (
            step_idx >= self.warmup
            and step_idx < total_steps - 1
            and len(st["knots"]) >= min_knots
            and st["consec_skips"] < self.max_skip
            and diff < self.threshold
        )
        if can_skip:
            self.reused += 1
            st["consec_skips"] += 1
            return True, diff
        return False, diff

    def predict_residual(self, branch: str, step_idx: int, out_dtype: torch.dtype) -> torch.Tensor:
        """Return predicted blocks 1..41 video residual `R_pred(step_idx)` in `out_dtype`."""
        knots = self._state(branch)["knots"]
        k0, r0 = knots[-1]
        if self.mode == "fbcache" or len(knots) == 1:
            return r0.to(out_dtype)

        r0_f = r0.float()
        k1, r1 = knots[-2]
        dt0 = float(step_idx - k0)
        h1 = float(k0 - k1)
        d1 = (r0_f - r1.float()) / h1
        if self.order >= 2 and len(knots) >= 3:
            k2, r2 = knots[-3]
            h2 = float(k1 - k2)
            d1_prev = (r1.float() - r2.float()) / h2
            d2 = (d1 - d1_prev) / float(k0 - k2)
            dt1 = float(step_idx - k1)
            pred = r0_f + dt0 * d1 + (dt0 * dt1) * d2
        else:
            pred = r0_f + dt0 * d1
        return pred.to(out_dtype)

    def record_full(self, branch: str, step_idx: int, r0: torch.Tensor, rest: torch.Tensor) -> None:
        st = self._state(branch)
        st["r0_prev"] = r0.detach().clone()
        st["consec_skips"] = 0
        knots = st["knots"]
        knots.append((int(step_idx), rest.detach().clone()))
        if len(knots) > 3:
            del knots[0]

    def summary(self) -> dict[str, Any]:
        finite = [d for d in self.diffs if math.isfinite(d)]
        return {
            "mode": self.mode,
            "threshold": self.threshold if self.enabled else 0.0,
            "order": self.order if self.mode == "taylorseer" else 0,
            "max_skip": self.max_skip if self.enabled else 0,
            "warmup": self.warmup if self.enabled else 0,
            "dit_calls": self.calls,
            "cached_calls": self.reused,
            "reuse_rate": round(self.reused / max(self.calls, 1), 4),
            "median_diff": round(float(sorted(finite)[len(finite) // 2]), 5) if finite else None,
        }


def _masked_block_forward(
    layer,
    x: torch.Tensor,
    rope: torch.Tensor,
    modulation: torch.Tensor,
    sdpa_mask: Any,
    *,
    use_sage_attn: bool = False,
) -> torch.Tensor:
    """Exact `_Block.forward` with optional SDPA/FlexAttention block mask, SageAttention2, and FP8/FP32-master safety."""
    raw_layer = getattr(layer, "_orig_mod", layer)
    is_fp8_layer = hasattr(raw_layer.proj["q"], "out_dtype")
    in_cuda_autocast = bool(x.is_cuda and torch.is_autocast_enabled("cuda"))
    is_fp32_master = (not is_fp8_layer) and (raw_layer.proj["q"].weight.dtype == torch.float32) and in_cuda_autocast
    if sdpa_mask is None and not use_sage_attn and not is_fp8_layer and not is_fp32_master:
        return layer(x, rope, modulation)

    layer = raw_layer
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
    y = layer.norm1(x) * (1.0 + scale_a[:, None]) + shift_a[:, None]
    dtype = (
        torch.bfloat16
        if is_fp32_master
        else getattr(layer.proj["q"], "out_dtype", layer.proj["q"].weight.dtype)
    )
    y = y.to(dtype)
    q = layer.q_norm(layer.proj["q"](y).unflatten(-1, (layer.heads, -1))).flatten(2)
    k = layer.k_norm(layer.proj["k"](y).unflatten(-1, (layer.heads, -1))).flatten(2)
    v = layer.proj["v"](y)

    shape = (*q.shape[:2], layer.heads, q.shape[-1] // layer.heads)
    q_r = _rotate(q.reshape(shape), rope).transpose(1, 2).to(v.dtype)
    k_r = _rotate(k.reshape(shape), rope).transpose(1, 2).to(v.dtype)
    v_t = v.reshape(shape).transpose(1, 2)
    is_flex_mask = (sdpa_mask is not None) and (not isinstance(sdpa_mask, torch.Tensor))
    if is_flex_mask:
        from .dit_v8 import get_compiled_flex_attention

        flex_fn = get_compiled_flex_attention()
        assert flex_fn is not None
        attn = flex_fn(q_r, k_r, v_t, block_mask=sdpa_mask)
    elif use_sage_attn:
        from .dit_v8 import sage_sdpa

        attn = sage_sdpa(q_r, k_r, v_t, attn_mask=sdpa_mask)
    else:
        attn = F.scaled_dot_product_attention(q_r, k_r, v_t, attn_mask=sdpa_mask)
    attn = attn.transpose(1, 2).flatten(2)

    x = x + layer.proj["o"](attn) * gate_a[:, None]
    y = layer.norm2(x) * (1.0 + scale_f[:, None]) + shift_f[:, None]
    ffn_dtype = torch.bfloat16 if is_fp32_master else getattr(layer.proj["ffn_up_gate"], "out_dtype", dtype)
    hidden, gate = layer.proj["ffn_up_gate"](y.to(ffn_dtype)).chunk(2, -1)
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
    step_cache: BatchedStepCache | None = None,
    cache_branch: str = "pos",
    step_idx: int = 0,
    total_steps: int = 20,
    use_sage_attn: bool = False,
) -> torch.Tensor:
    """Shared exact DiT velocity forward supporting inference (`no_grad`), optional
    zero-training `BatchedStepCache` (FBCache / TaylorSeer 2nd-order residual extrapolation),
    SageAttention2 / sparse masks / FP8DynamicLinear, and gradient-checkpointed velocity distillation.
    """
    batch, _, height, width = latents.shape
    hw = height * width
    v_dtype = dit.video_embedder.weight.dtype
    video = latents.flatten(2).transpose(1, 2).to(v_dtype).contiguous()
    video = dit.video_embedder(video)
    x = torch.cat((video, refined_texts.to(video.dtype)), dim=1)

    mod_b = mod.expand(batch, -1, -1)
    head_b = head.expand(batch, -1, -1)

    use_cache = (
        step_cache is not None
        and step_cache.enabled
        and not checkpoint_layers
        and not torch.is_grad_enabled()
        and len(dit.layers) >= 2
        and (0 not in skip_layers)
    )
    if use_cache:
        assert step_cache is not None
        x0_vid = x[:, :hw].clone()
        x = _masked_block_forward(dit.layers[0], x, rope, mod_b, sdpa_mask, use_sage_attn=use_sage_attn)
        x1_vid = x[:, :hw]
        r0 = x1_vid - x0_vid
        reused, _ = step_cache.should_reuse(cache_branch, step_idx, total_steps, r0)
        if reused:
            pred_rest = step_cache.predict_residual(cache_branch, step_idx, x1_vid.dtype)
            vid_out = x1_vid + pred_rest
        else:
            x1_snap = x1_vid.clone()
            for idx in range(1, len(dit.layers)):
                if idx in skip_layers:
                    continue
                x = _masked_block_forward(dit.layers[idx], x, rope, mod_b, sdpa_mask, use_sage_attn=use_sage_attn)
            vid_out = x[:, :hw]
            step_cache.record_full(cache_branch, step_idx, r0, vid_out - x1_snap)
    else:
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
                x = _masked_block_forward(layer, x, rope, mod_b, sdpa_mask, use_sage_attn=use_sage_attn)
        vid_out = x[:, :hw]

    x_out = dit.final_norm_video(vid_out.to(dit.final_norm_video.weight.dtype))
    x_out = x_out * (1.0 + head_b[:, 1, None]) + head_b[:, 0, None]
    x_out = dit.final_linear_video(x_out.to(dit.final_linear_video.weight.dtype))
    return x_out.transpose(1, 2).reshape(batch, -1, height, width).float()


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
    *,
    step_cache: BatchedStepCache | None = None,
    cache_branch: str = "pos",
    step_idx: int = 0,
    total_steps: int = 20,
    use_sage_attn: bool = False,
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
        step_cache=step_cache,
        cache_branch=cache_branch,
        step_idx=step_idx,
        total_steps=total_steps,
        use_sage_attn=use_sage_attn,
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
    *,
    dmd_bundle: dict[str, Any] | None = None,
    accel_out: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Run full batched MOSS-Image sampling (stock Euler CFG, TaylorSeer + Dynamic CFG, or 8-step DMD).

    Args:
      refined_pos_list: list of B items, each either `[S_i, 3072]` (static) or
        `(z_high[S_i, 3072], z_low[S_i, 3072])` (v7 timestep-aware dual-phase conditioning!).
      refined_neg: single [S_neg, 3072] tensor (pre-refined empty negative prompt).
      noise_batch: FP32 tensor [B, 128, H, W] on CPU or GPU.
      dmd_bundle: optional dict returned by `load_and_apply_dmd_bundle(...)` containing
        `dataspace` (`Q`, `step_codes`) and `time_embedding` (FP32 replacement weights).
      accel_out: optional dict updated in-place with per-batch acceleration counters.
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

    dmd_time_emb = dmd_bundle.get("time_embedding") if dmd_bundle else None
    dmd_ds = dmd_bundle.get("dataspace") if dmd_bundle else None
    use_sage_attn = bool(settings.get("dit_sage_attn", False))
    sparse_win = int(settings.get("dit_sparse_window", 0) or 0)
    sparse_stride = int(settings.get("dit_sparse_stride", 4) or 0)
    sparse_from_frac = float(settings.get("dit_sparse_from_frac", 0.40))
    sparse_pos_mask: Any = None
    sparse_density = 1.0
    sparse_backend = "off"
    if sparse_win > 0:
        from .dit_v8 import build_local_window_block_mask, build_local_window_sparse_mask

        flex_res = (
            build_local_window_block_mask(
                h,
                w,
                s_max,
                window=sparse_win,
                stride=sparse_stride,
                valid_text_lens=(lengths if pos_mask is not None else None),
                device=device,
            )
            if not use_sage_attn
            else None
        )
        if flex_res is not None:
            sparse_pos_mask, sparse_density = flex_res
            sparse_backend = "flex_attention"
        else:
            sparse_pos_mask, sparse_density = build_local_window_sparse_mask(
                h, w, s_max, window=sparse_win, stride=sparse_stride, key_valid_mask=pos_mask, device=device
            )
            sparse_backend = "sdpa_mask"

    # ---- Path A: 8-Step DataSpace DMD Sampler (CFG = 1, bit-faithful to mossimage.cpp kDataSpace) ----
    if dmd_ds is not None:
        step_codes: list[float] = dmd_ds["step_codes"]
        n_steps = int(settings.get("steps") or len(step_codes))
        if n_steps > len(step_codes):
            n_steps = len(step_codes)
        q_mat = dmd_ds["Q"].to(device=device, dtype=torch.float32)
        z = noise_batch.to(device=device, dtype=torch.float32).clone()
        x0 = torch.zeros_like(z)
        sparse_steps_used = 0
        for step_idx in range(n_steps):
            t_code = float(step_codes[step_idx])
            mod, head = compute_timestep_modulation(dit, t_code, device, dmd_time_emb=dmd_time_emb)
            if pos_pad_low is not None:
                alpha = 1.0 / (1.0 + math.exp(-(t_code - 500.0) / 80.0))
                pos_cur = (alpha * pos_pad.float() + (1.0 - alpha) * pos_pad_low.float()).to(v_dtype)
            else:
                pos_cur = pos_pad
            step_frac = float(step_idx) / float(max(n_steps, 1))
            use_sp = sparse_pos_mask is not None and step_frac >= sparse_from_frac
            if use_sp:
                sparse_steps_used += 1
            # Exact dataspace_mix: x_in[b, o, h, w] = z[b, o, h, w] + sum_c Q[o, c] * x0[b, c, h, w]
            x_in = z + torch.einsum("oc,bchw->bohw", q_mat, x0)
            v_pos = dit_velocity_batch(
                dit,
                x_in,
                pos_cur,
                pos_rope,
                sparse_pos_mask if use_sp else pos_mask,
                mod,
                head,
                use_sage_attn=use_sage_attn,
            )
            x0 = z - v_pos
        if not torch.isfinite(x0).all():
            raise RuntimeError("Non-finite latents produced during DataSpace DMD sampling")
        if accel_out is not None:
            accel_out["dit_calls"] = accel_out.get("dit_calls", 0) + n_steps
            accel_out["sampler"] = "dataspace_dmd"
            accel_out["steps"] = n_steps
            if use_sage_attn:
                accel_out["sage_attn"] = True
            if sparse_win > 0:
                accel_out["sparse_window"] = sparse_win
                accel_out["sparse_density"] = round(sparse_density, 4)
                accel_out["sparse_backend"] = sparse_backend
                accel_out["sparse_steps"] = accel_out.get("sparse_steps", 0) + sparse_steps_used
        return x0.float().cpu().contiguous()

    # ---- Path B: Standard Flow-Matching Euler CFG + Optional TaylorSeer & Dynamic CFG Truncation ----
    neg_s = refined_neg.shape[0]
    neg_pad = refined_neg.to(device=device, dtype=v_dtype).unsqueeze(0).expand(b, -1, -1)
    neg_rope, _ = build_batched_rope(dit, h, w, [neg_s] * b, device, v_dtype)
    sparse_neg_mask: Any = None
    if sparse_win > 0:
        from .dit_v8 import build_local_window_block_mask, build_local_window_sparse_mask

        flex_neg = (
            build_local_window_block_mask(h, w, neg_s, window=sparse_win, stride=sparse_stride, device=device)
            if not use_sage_attn
            else None
        )
        if flex_neg is not None:
            sparse_neg_mask, _ = flex_neg
        else:
            sparse_neg_mask, _ = build_local_window_sparse_mask(
                h, w, neg_s, window=sparse_win, stride=sparse_stride, key_valid_mask=None, device=device
            )

    n_steps = int(settings["steps"])
    sched = scheduler_cls(shift=settings["shift"])
    sched.set_timesteps(n_steps, device=device)
    skip_neg = frozenset(settings.get("skip_negative", (22,)))
    cfg = float(settings["cfg"])
    do_cfg = abs(cfg - 1.0) > 1e-6

    cfg_trunc = float(settings.get("cfg_truncation", 1.0))
    cfg_dyn_thresh = float(settings.get("cfg_dyn_thresh", 0.0))
    cfg_dyn_min_frac = float(settings.get("cfg_dyn_min_frac", 0.45))

    raw_max_skip = int(settings.get("taylor_max_skip", 0) or 0)
    eff_max_skip = raw_max_skip if raw_max_skip > 0 else (2 if n_steps <= 25 else 3)
    raw_warmup = int(settings.get("taylor_warmup", 0) or 0)
    eff_warmup = raw_warmup if raw_warmup > 0 else (5 if n_steps <= 25 else 3)
    cache = BatchedStepCache(
        mode=str(settings.get("step_cache", "off")),
        threshold=float(settings.get("step_cache_threshold", 0.0)),
        order=int(settings.get("taylor_order", 2)),
        max_skip=eff_max_skip,
        warmup=eff_warmup,
        total_steps=n_steps,
    )

    x = noise_batch.to(device=device, dtype=torch.float32).clone()
    dyn_cfg_cut = False
    cfg_trunc_steps = 0
    dyn_cfg_steps = 0
    sparse_steps_used = 0
    cfg_ratios: list[float] = []

    for step_idx, t in enumerate(sched.timesteps):
        mod, head = compute_timestep_modulation(dit, t, device, dmd_time_emb=dmd_time_emb)
        if pos_pad_low is not None:
            t_f = float(t.item()) if isinstance(t, torch.Tensor) else float(t)
            alpha = 1.0 / (1.0 + math.exp(-(t_f - 500.0) / 80.0))
            pos_cur = (alpha * pos_pad.float() + (1.0 - alpha) * pos_pad_low.float()).to(v_dtype)
        else:
            pos_cur = pos_pad

        step_frac = float(step_idx) / float(max(n_steps, 1))
        cfg_active = do_cfg and (cfg_trunc >= 1.0 or step_frac < cfg_trunc) and (not dyn_cfg_cut)
        use_sp = sparse_pos_mask is not None and step_frac >= sparse_from_frac
        if use_sp:
            sparse_steps_used += 1

        v_pos = dit_velocity_batch(
            dit,
            x,
            pos_cur,
            pos_rope,
            sparse_pos_mask if use_sp else pos_mask,
            mod,
            head,
            step_cache=cache if cache.enabled else None,
            cache_branch="pos",
            step_idx=step_idx,
            total_steps=n_steps,
            use_sage_attn=use_sage_attn,
        )
        if cfg_active:
            v_neg = dit_velocity_batch(
                dit,
                x,
                neg_pad,
                neg_rope,
                sparse_neg_mask if use_sp else None,
                mod,
                head,
                skip_layers=skip_neg,
                step_cache=cache if cache.enabled else None,
                cache_branch="neg",
                step_idx=step_idx,
                total_steps=n_steps,
                use_sage_attn=use_sage_attn,
            )
            delta = v_pos - v_neg
            v_cfg = v_neg + cfg * delta
            if cfg_dyn_thresh > 0.0:
                num = delta.flatten(1).norm(dim=1)
                den = v_pos.flatten(1).norm(dim=1).clamp_min(1e-8)
                ratio = float((num / den).mean().item())
                cfg_ratios.append(ratio)
                if step_frac >= cfg_dyn_min_frac and ratio < cfg_dyn_thresh:
                    dyn_cfg_cut = True
        else:
            if do_cfg:
                cfg_trunc_steps += 1
                if dyn_cfg_cut:
                    dyn_cfg_steps += 1
            v_cfg = v_pos
        x = sched.step(v_cfg, t, x, return_dict=False)[0]
    if not torch.isfinite(x).all():
        raise RuntimeError("Non-finite latents produced during batched sampling")
    if accel_out is not None:
        cs = cache.summary()
        accel_out["dit_calls"] = accel_out.get("dit_calls", 0) + (
            cs["dit_calls"] if cache.enabled else (2 * n_steps - cfg_trunc_steps if do_cfg else n_steps)
        )
        accel_out["cached_calls"] = accel_out.get("cached_calls", 0) + cs["cached_calls"]
        accel_out["cfg_truncated_steps"] = accel_out.get("cfg_truncated_steps", 0) + cfg_trunc_steps
        accel_out["dyn_cfg_steps"] = accel_out.get("dyn_cfg_steps", 0) + dyn_cfg_steps
        if cfg_ratios:
            accel_out.setdefault("cfg_ratios", []).extend(cfg_ratios)
        finite_diffs = [d for d in cache.diffs if math.isfinite(d)]
        if finite_diffs:
            accel_out.setdefault("step_cache_diffs", []).extend(finite_diffs)
        accel_out["step_cache_mode"] = cache.mode
        accel_out["step_cache_threshold"] = cache.threshold if cache.enabled else 0.0
        if use_sage_attn:
            accel_out["sage_attn"] = True
        if sparse_win > 0:
            accel_out["sparse_window"] = sparse_win
            accel_out["sparse_density"] = round(sparse_density, 4)
            accel_out["sparse_backend"] = sparse_backend
            accel_out["sparse_steps"] = accel_out.get("sparse_steps", 0) + sparse_steps_used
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
    arm_settings: dict[str, dict[str, Any]] | None = None,
    run_id: str = "seft-comb",
    verify_parity: bool = True,
    compile_dit: bool = False,
) -> dict[str, Any]:
    """Render all (row, seed, arm) jobs using batched DiT + batched VAE, with atomic resume.

    Supports both single-profile runs (`settings`) and heterogeneous speed-benchmark runs
    (`arm_settings`: maps each arm name to its own settings dict, e.g. stock 20-step,
    TaylorSeer + dynamic CFG truncation, and 8-step DataSpace DMD — all rendered in ONE
    DiT load (stock arms first, then in-place DMD LoRA merge for DMD arms) and ONE VAE load!).
    """
    api = load_pinned_pipeline_module()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    h, w = settings["height"] // 16, settings["width"] // 16

    noise_bank = make_noise_bank(seeds, settings)
    noise_sha = {s: tensor_sha(t) for s, t in noise_bank.items()}

    def _cfg_for_arm(arm_name: str) -> dict[str, Any]:
        base = dict(DEFAULT_SETTINGS)
        base.update(settings)
        if arm_settings and arm_name in arm_settings:
            base.update(arm_settings[arm_name])
        return base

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

    # Group pending jobs by rendering profile key so stock/TaylorSeer run BEFORE in-place DMD/quant patches!
    def _profile_key(arm_name: str) -> tuple:
        cfg = _cfg_for_arm(arm_name)
        return (
            bool(cfg.get("dit_lite_dir", "")),
            str(cfg.get("dit_lite_dir", "")),
            bool(cfg.get("dmd_repo", "")),  # False (stock/TaylorSeer) ALWAYS runs before True (DMD)!
            str(cfg.get("dmd_repo", "")),
            float(cfg.get("dmd_lora_strength", 1.0)),
            bool(cfg.get("dit_fp8", False)),
            str(cfg.get("dit_mixed_quant", "none")),
            bool(cfg.get("dit_sage_attn", False)),
            int(cfg.get("dit_sparse_window", 0) or 0),
            int(cfg.get("dit_sparse_stride", 4) or 0),
            float(cfg.get("dit_sparse_from_frac", 0.40)),
            int(cfg["steps"]),
            float(cfg["cfg"]),
            float(cfg.get("cfg_truncation", 1.0)),
            float(cfg.get("cfg_dyn_thresh", 0.0)),
            float(cfg.get("cfg_dyn_min_frac", 0.45)),
            str(cfg.get("step_cache", "off")),
            float(cfg.get("step_cache_threshold", 0.0)),
            int(cfg.get("taylor_order", 2)),
            int(cfg.get("taylor_max_skip", 0) or 0),
            int(cfg.get("taylor_warmup", 3)),
        )

    profile_groups: dict[tuple, list[tuple]] = {}
    profile_cfg: dict[tuple, dict[str, Any]] = {}
    for job in pending:
        pk = _profile_key(job[3])
        profile_groups.setdefault(pk, []).append(job)
        profile_cfg.setdefault(pk, _cfg_for_arm(job[3]))

    # Sort pending jobs by (text_length, arm, seed) inside each profile group
    for pk in profile_groups:
        profile_groups[pk].sort(key=lambda j: (j[4], j[3], j[2], j[1]))

    dit = load_moss_component(api, "transformer", device="cuda")
    # Parity check on stock DiT BEFORE any in-place DMD LoRA merge or torch.compile!
    allow_mixed_len = True
    pending_by_len = sorted(pending, key=lambda j: j[4])
    if verify_parity and len(pending_by_len) >= 2:
        raw_s = conditions[pending_by_len[0][1]][pending_by_len[0][3]]
        raw_l = conditions[pending_by_len[-1][1]][pending_by_len[-1][3]]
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

    # 1. Pre-refine all needed unique (row_id, arm) conditions ONCE (text_embedder is unchanged by DMD block LoRAs)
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

    # 2. Batched DiT sampling across profile groups (stock/TaylorSeer first, then DMD in-place merge)
    t_dit = time.perf_counter()
    latents_out: list[tuple[tuple, torch.Tensor, float]] = []
    done = 0
    total_flash = 0
    total_masked = 0
    active_dit_state: tuple[str, str, float, bool, str] = ("", "", 1.0, False, "none")
    active_dmd_bundle: dict[str, Any] | None = None
    profile_stats: list[dict[str, Any]] = []

    compiled_stock = False
    for pk in sorted(profile_groups):
        p_jobs = profile_groups[pk]
        p_cfg = profile_cfg[pk]
        lite_dir = str(p_cfg.get("dit_lite_dir", "") or "")
        dmd_repo = str(p_cfg.get("dmd_repo", "") or "")
        dmd_strength = float(p_cfg.get("dmd_lora_strength", 1.0))
        want_fp8 = bool(p_cfg.get("dit_fp8", False))
        want_mix = str(p_cfg.get("dit_mixed_quant", "none") or "none")
        desired_state = (lite_dir, dmd_repo, dmd_strength, want_fp8, want_mix)

        if desired_state != active_dit_state:
            # Reload clean DiT whenever a prior destructive patch (lite/DMD/FP8/mixed) was applied
            if active_dit_state != ("", "", 1.0, False, "none"):
                del dit
                torch.cuda.empty_cache()
                dit = load_moss_component(api, "transformer", device="cuda")
                compiled_stock = False

            if lite_dir:
                from .dit_v8 import load_dit_lite_checkpoint

                dit, lite_manifest = load_dit_lite_checkpoint(dit, Path(lite_dir))
                print(
                    f"DIT_LITE_LOADED: {lite_dir} | layers={len(dit.layers)}/{lite_manifest['orig_layers']} "
                    f"| ffn={lite_manifest['target_ffn_dim']}/{lite_manifest['orig_ffn_dim']} "
                    f"| reduction={lite_manifest['param_reduction_frac']*100:.1f}%",
                    flush=True,
                )

            if dmd_repo:
                # Pruned MOSS-DiT-Lite trained on DMD already baked DMD LoRA into its 32 layers!
                active_dmd_bundle = load_and_apply_dmd_bundle(
                    dit, dmd_repo, lora_strength=dmd_strength, apply_lora=(not bool(lite_dir))
                )
                ds_steps = len(active_dmd_bundle.get("dataspace", {}).get("step_codes", []))
                lm = active_dmd_bundle.get("lora_merge", {})
                print(
                    f"DMD_LOADED: {dmd_repo} | steps={ds_steps} | "
                    f"lora_merged={lm.get('merged_targets', 0)} ({lm.get('unmatched_count', 0)} unmatched) | "
                    f"fp32_time_emb={'time_embedding' in active_dmd_bundle}",
                    flush=True,
                )
            else:
                active_dmd_bundle = None

            if want_mix != "none":
                from .dit_v8 import apply_dit_mixed_precision

                mq_stats = apply_dit_mixed_precision(dit, profile=want_mix)
                print(f"DIT_MIXED_QUANT_APPLIED: {mq_stats}", flush=True)
            elif want_fp8:
                from .dit_v8 import apply_dit_fp8_w8a8

                fp8_stats = apply_dit_fp8_w8a8(dit)
                print(f"DIT_FP8_W8A8_APPLIED: {fp8_stats}", flush=True)

            active_dit_state = desired_state

        if compile_dit and not compiled_stock:
            try:
                for i in range(len(dit.layers)):
                    dit.layers[i] = torch.compile(dit.layers[i], dynamic=True)
                compiled_stock = True
                print("COMPILE_DIT: enabled torch.compile(dynamic=True) on 42 DiT blocks", flush=True)
            except Exception as exc:
                print(f"COMPILE_DIT_FALLBACK: {exc}", flush=True)

        batches, n_flash, n_masked = plan_flash_first_batches(
            p_jobs, dit_batch, allow_mixed_len=allow_mixed_len, min_same_len_batch=4
        )
        total_flash += n_flash
        total_masked += n_masked
        tag_desc = (
            f"DMD({dmd_repo})"
            if dmd_repo
            else (
                f"ACCEL(cache={p_cfg.get('step_cache','off')},cfg_trunc={p_cfg.get('cfg_truncation',1.0)},"
                f"dyn={p_cfg.get('cfg_dyn_thresh',0.0)})"
                if (p_cfg.get("step_cache", "off") != "off" or p_cfg.get("cfg_truncation", 1.0) < 1.0 or p_cfg.get("cfg_dyn_thresh", 0.0) > 0.0)
                else f"STOCK(steps={p_cfg['steps']},cfg={p_cfg['cfg']})"
            )
        )
        print(
            f"BATCH_PLAN [{tag_desc}]: {len(p_jobs)} jobs -> {n_flash} FlashAttention "
            f"+ {n_masked} masked batches (dit_batch={dit_batch})",
            flush=True,
        )

        p_t0 = time.perf_counter()
        p_accel: dict[str, Any] = {}
        for chunk in batches:
            t_b = time.perf_counter()
            ref_list = [refined_cache[(rid, arm)] for _, rid, _, arm, _ in chunk]
            noise_cat = torch.cat([noise_bank[seed] for _, _, seed, _, _ in chunk], dim=0)
            is_flash = len({j[4] for j in chunk}) == 1
            z_batch = sample_batch(
                dit,
                api.MOSSImageScheduler,
                ref_list,
                refined_neg,
                noise_cat,
                p_cfg,
                dmd_bundle=active_dmd_bundle,
                accel_out=p_accel,
            )
            dt_b = (time.perf_counter() - t_b) / len(chunk)
            for idx_in_b, job in enumerate(chunk):
                latents_out.append((job, z_batch[idx_in_b : idx_in_b + 1], dt_b))
            done += len(chunk)
            print(
                f"DIT_BATCH {done}/{len(pending)} [{tag_desc}] | {'FLASH' if is_flash else 'MASKED'} B={len(chunk)} "
                f"| {dt_b:.2f}s/img | elapsed={time.perf_counter() - t_dit:.1f}s",
                flush=True,
            )
        p_dt = time.perf_counter() - p_t0
        ratios = p_accel.pop("cfg_ratios", [])
        if ratios:
            p_accel["mean_cfg_ratio"] = round(sum(ratios) / len(ratios), 4)
        sc_diffs = sorted(p_accel.pop("step_cache_diffs", []))
        if sc_diffs:
            p_accel["min_diff"] = round(sc_diffs[0], 5)
            p_accel["p25_diff"] = round(sc_diffs[len(sc_diffs) // 4], 5)
            p_accel["median_diff"] = round(sc_diffs[len(sc_diffs) // 2], 5)
            p_accel["reuse_rate"] = round(
                p_accel.get("cached_calls", 0) / max(p_accel.get("dit_calls", 1), 1), 4
            )
        fp8_hw = sum(int(getattr(m, "_hw_calls", 0)) for m in dit.modules())
        fp8_sw = sum(int(getattr(m, "_sw_calls", 0)) for m in dit.modules())
        if fp8_hw or fp8_sw:
            p_accel["fp8_hw_calls"] = fp8_hw
            p_accel["fp8_sw_calls"] = fp8_sw
        profile_stats.append(
            {
                "profile": tag_desc,
                "arms": sorted({j[3] for j in p_jobs}),
                "jobs": len(p_jobs),
                "seconds": round(p_dt, 3),
                "sec_per_img": round(p_dt / max(len(p_jobs), 1), 4),
                "accel": p_accel,
            }
        )

    stats["flash_batches"] = total_flash
    stats["masked_batches"] = total_masked
    stats["dit_seconds"] = time.perf_counter() - t_dit
    stats["profiles"] = profile_stats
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
