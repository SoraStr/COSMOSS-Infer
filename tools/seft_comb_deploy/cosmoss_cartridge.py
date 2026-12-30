#!/usr/bin/env python3
"""COSMOSS Concept Cartridge Maker Toolkit (`cosmoss-cartridge-v1` `.safetensors`).

Subcommands:
  - `extract-teacher`: Extract compact `concept_tokens` (`[R, 4096]`) and/or `concept_out` (`[1, 4096]`)
      from a precomputed 9B teacher conditioning `.safetensors` (or optional live model encoding).
  - `optimize`: Fit compact `concept_tokens` (`[R, 4096]`) against target conditioning tensor(s)
      using lightweight AdamW optimization with L2 regularization.
  - `train-images`: Train a compact `cosmoss-cartridge-v1` (`concept_tokens [R, 4096]`, ~130-260 KB)
      directly from 5-20 reference images via Rectified Flow Matching against frozen MOSS DiT + FLUX.2 VAE.
  - `inspect`: Validate a `cosmoss-cartridge-v1` file and print metadata, tensor shapes, norms, and size.
  - `merge`: Concatenate or weighted-blend multiple cartridges into one `.safetensors`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as torch_load_safetensors
from safetensors.torch import save_file as torch_save_safetensors

CARTRIDGE_FORMAT = "cosmoss-cartridge-v1"
CARTRIDGE_KEYS = ("concept_tokens", "concept_mid", "concept_out")
VALID_SOURCES = ("teacher_9b_extract", "few_shot_opt", "merged")
DEFAULT_MID_DIM = 2048
DEFAULT_OUT_DIM = 4096
MAX_CONCEPT_TOKENS = 256
MOSS_PREFIX_LEN = 3
MOSS_SUFFIX_LEN = 7


def _atomic_save_safetensors(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        torch_save_safetensors(tensors, str(tmp_p), metadata=metadata)
        os.replace(tmp_p, path)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise


def _pick_conditioning_tensor(path: Path, key: str | None = None) -> tuple[torch.Tensor, str]:
    sd = torch_load_safetensors(str(path), device="cpu")
    if not sd:
        raise ValueError(f"Empty safetensors file: {path}")
    if key is not None:
        if key not in sd:
            raise KeyError(f"Key {key!r} not found in {path}; available={sorted(sd.keys())}")
        chosen = key
    else:
        for cand in ("positive", "text", "conditioning", "hidden_states"):
            if cand in sd:
                chosen = cand
                break
        else:
            chosen = next(iter(sorted(sd.keys())))
    t = sd[chosen].float()
    if t.ndim == 3 and t.shape[0] == 1:
        t = t[0]
    if t.ndim != 2 or t.shape[0] < 1:
        raise ValueError(f"Expected 2D [S, D] or 3D [1, S, D] tensor for {chosen!r} in {path}, got {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"Non-finite values in tensor {chosen!r} of {path}")
    return t, chosen


def _slice_body_span(t: torch.Tensor, prefix_len: int = MOSS_PREFIX_LEN, suffix_len: int = MOSS_SUFFIX_LEN) -> torch.Tensor:
    s = t.shape[0]
    if s > prefix_len + suffix_len:
        return t[prefix_len : s - suffix_len]
    return t


def _resolve_save_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Cartridge dtype must be BF16 or F32, got {dtype}")
        return dtype
    d = str(dtype).lower()
    if d in ("bf16", "bfloat16"):
        return torch.bfloat16
    if d in ("f32", "fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported cartridge dtype {dtype!r}; expected 'bf16' or 'f32'")


def validate_and_load_cartridge(
    path: str | Path,
    *,
    expected_mid_dim: int = DEFAULT_MID_DIM,
    expected_out_dim: int = DEFAULT_OUT_DIM,
    max_tokens: int = MAX_CONCEPT_TOKENS,
) -> dict[str, Any]:
    """Load and strictly validate a `cosmoss-cartridge-v1` `.safetensors` file."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Cartridge file not found: {p}")

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        fmt = meta.get("format", "")
        if fmt != CARTRIDGE_FORMAT:
            raise ValueError(f"Invalid format in {p}: expected {CARTRIDGE_FORMAT!r}, got {fmt!r}")
        src = meta.get("source", "")
        if src and src not in VALID_SOURCES:
            raise ValueError(f"Invalid source in {p}: {src!r}; expected one of {VALID_SOURCES}")
        keys = sorted(f.keys())
        unknown = [k for k in keys if k not in CARTRIDGE_KEYS]
        if unknown:
            raise ValueError(f"Unknown tensor key(s) in {p}: {unknown}")
        if not keys:
            raise ValueError(f"Cartridge {p} contains no tensors (expected at least one of {CARTRIDGE_KEYS})")

        for k in keys:
            t = f.get_tensor(k)
            if t.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"Tensor {k!r} in {p} must be BF16 or F32, got {t.dtype}")
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Tensor {k!r} in {p} contains non-finite values")
            if k == "concept_tokens":
                if t.ndim == 3 and t.shape[0] == 1:
                    t = t[0]
                if t.ndim != 2 or t.shape[1] != expected_out_dim:
                    raise ValueError(
                        f"concept_tokens in {p} must be [R, {expected_out_dim}] or [1, R, {expected_out_dim}], "
                        f"got {tuple(t.shape)}"
                    )
                if not (1 <= t.shape[0] <= max_tokens):
                    raise ValueError(f"concept_tokens R={t.shape[0]} in {p} out of range [1, {max_tokens}]")
            elif k == "concept_mid":
                if t.ndim == 1:
                    t = t.unsqueeze(0)
                if t.ndim != 2 or t.shape[1] != expected_mid_dim or t.shape[0] < 1:
                    raise ValueError(
                        f"concept_mid in {p} must be [{expected_mid_dim}], [1, {expected_mid_dim}], "
                        f"or [S, {expected_mid_dim}], got {tuple(t.shape)}"
                    )
            elif k == "concept_out":
                if t.ndim == 1:
                    t = t.unsqueeze(0)
                if t.ndim != 2 or t.shape[1] != expected_out_dim or t.shape[0] < 1:
                    raise ValueError(
                        f"concept_out in {p} must be [{expected_out_dim}], [1, {expected_out_dim}], "
                        f"or [S, {expected_out_dim}], got {tuple(t.shape)}"
                    )
            tensors[k] = t.contiguous()

    raw_scale = meta.get("default_scale")
    default_scale = 1.0
    if raw_scale is not None and str(raw_scale).strip() != "":
        default_scale = float(raw_scale)
        if not math.isfinite(default_scale):
            raise ValueError(f"Non-finite default_scale={raw_scale!r} in {p}")

    return {
        "path": str(p),
        "bytes": p.stat().st_size,
        "metadata": meta,
        "default_scale": default_scale,
        "tensors": tensors,
    }


def save_cartridge(
    output_path: str | Path,
    *,
    name: str,
    source: str,
    tensors: dict[str, torch.Tensor],
    default_scale: float = 1.0,
    trigger: str = "",
    extra_meta: dict[str, str] | None = None,
    dtype: str | torch.dtype = "bf16",
    expected_mid_dim: int = DEFAULT_MID_DIM,
    expected_out_dim: int = DEFAULT_OUT_DIM,
    max_tokens: int = MAX_CONCEPT_TOKENS,
) -> dict[str, Any]:
    """Validate and atomically write a `cosmoss-cartridge-v1` `.safetensors` file."""
    if not name.strip():
        raise ValueError("Cartridge name must be non-empty")
    if source not in VALID_SOURCES:
        raise ValueError(f"Invalid source={source!r}; expected one of {VALID_SOURCES}")
    if not math.isfinite(float(default_scale)):
        raise ValueError(f"default_scale must be finite, got {default_scale!r}")
    if not tensors:
        raise ValueError("At least one cartridge tensor is required")
    unknown = sorted(set(tensors.keys()) - set(CARTRIDGE_KEYS))
    if unknown:
        raise ValueError(f"Unknown cartridge tensor key(s): {unknown}")

    save_dt = _resolve_save_dtype(dtype)
    packed: dict[str, torch.Tensor] = {}
    for k, raw in tensors.items():
        t = raw.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"Tensor {k!r} contains non-finite values")
        if k == "concept_tokens":
            if t.ndim == 3 and t.shape[0] == 1:
                t = t[0]
            if t.ndim != 2 or t.shape[1] != expected_out_dim or not (1 <= t.shape[0] <= max_tokens):
                raise ValueError(f"Invalid concept_tokens shape {tuple(raw.shape)} (out_dim={expected_out_dim})")
        elif k == "concept_mid":
            if t.ndim == 1:
                t = t.unsqueeze(0)
            if t.ndim != 2 or t.shape[1] != expected_mid_dim or t.shape[0] < 1:
                raise ValueError(f"Invalid concept_mid shape {tuple(raw.shape)} (mid_dim={expected_mid_dim})")
        elif k == "concept_out":
            if t.ndim == 1:
                t = t.unsqueeze(0)
            if t.ndim != 2 or t.shape[1] != expected_out_dim or t.shape[0] < 1:
                raise ValueError(f"Invalid concept_out shape {tuple(raw.shape)} (out_dim={expected_out_dim})")
        t_out = t.to(dtype=save_dt).contiguous()
        if not bool(torch.isfinite(t_out).all().item()):
            raise ValueError(f"Tensor {k!r} became non-finite after casting to {save_dt}")
        packed[k] = t_out

    metadata: dict[str, str] = {
        "format": CARTRIDGE_FORMAT,
        "name": name.strip(),
        "source": source,
        "default_scale": f"{float(default_scale):g}",
    }
    if trigger.strip():
        metadata["trigger"] = trigger.strip()
    if extra_meta:
        for mk, mv in extra_meta.items():
            metadata[str(mk)] = str(mv)

    out_p = Path(output_path).expanduser().resolve()
    _atomic_save_safetensors(out_p, packed, metadata)
    return inspect_cartridge(
        out_p,
        expected_mid_dim=expected_mid_dim,
        expected_out_dim=expected_out_dim,
        max_tokens=max_tokens,
    )


def inspect_cartridge(
    path: str | Path,
    *,
    expected_mid_dim: int = DEFAULT_MID_DIM,
    expected_out_dim: int = DEFAULT_OUT_DIM,
    max_tokens: int = MAX_CONCEPT_TOKENS,
) -> dict[str, Any]:
    """Validate and return structured metadata + tensor statistics for a cartridge."""
    info = validate_and_load_cartridge(
        path,
        expected_mid_dim=expected_mid_dim,
        expected_out_dim=expected_out_dim,
        max_tokens=max_tokens,
    )
    meta = info["metadata"]
    tensor_stats: dict[str, Any] = {}
    for k, t in info["tensors"].items():
        tf = t.float()
        tensor_stats[k] = {
            "shape": list(t.shape),
            "dtype": str(t.dtype).replace("torch.", ""),
            "l2_norm": round(float(tf.norm().item()), 6),
            "mean_abs": round(float(tf.abs().mean().item()), 6),
            "max_abs": round(float(tf.abs().max().item()), 6),
            "finite": bool(torch.isfinite(tf).all().item()),
        }
    return {
        "path": info["path"],
        "format": meta.get("format", ""),
        "name": meta.get("name", ""),
        "source": meta.get("source", ""),
        "trigger": meta.get("trigger", ""),
        "default_scale": info["default_scale"],
        "bytes": info["bytes"],
        "kb": round(info["bytes"] / 1024.0, 2),
        "tensors": tensor_stats,
    }


def extract_teacher_cartridge(
    teacher_cond: torch.Tensor,
    *,
    name: str,
    baseline_cond: torch.Tensor | None = None,
    num_tokens: int = 16,
    mode: str = "tokens_and_out",
    method: str = "svd",
    trigger: str = "",
    default_scale: float = 1.0,
    suffix_len: int = MOSS_SUFFIX_LEN,
    prefix_len: int = MOSS_PREFIX_LEN,
    output_path: str | Path | None = None,
    dtype: str = "bf16",
) -> dict[str, Any]:
    """Extract compact `concept_tokens` and/or `concept_out` from a 9B teacher conditioning tensor."""
    if mode not in ("tokens", "out", "tokens_and_out"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'tokens', 'out', or 'tokens_and_out'")
    if method not in ("svd", "pool"):
        raise ValueError(f"Unsupported method={method!r}; expected 'svd' or 'pool'")
    if not (1 <= int(num_tokens) <= MAX_CONCEPT_TOKENS):
        raise ValueError(f"num_tokens must be in [1, {MAX_CONCEPT_TOKENS}], got {num_tokens}")

    t = teacher_cond.detach().float()
    if t.ndim == 3 and t.shape[0] == 1:
        t = t[0]
    if t.ndim != 2 or t.shape[0] < 1:
        raise ValueError(f"Expected teacher_cond [S, D] or [1, S, D], got {tuple(teacher_cond.shape)}")
    out_dim = int(t.shape[1])

    t_body = _slice_body_span(t, prefix_len=prefix_len, suffix_len=suffix_len)
    if baseline_cond is not None:
        b = baseline_cond.detach().float()
        if b.ndim == 3 and b.shape[0] == 1:
            b = b[0]
        if b.ndim != 2 or b.shape[1] != out_dim:
            raise ValueError(f"baseline_cond shape {tuple(baseline_cond.shape)} incompatible with out_dim={out_dim}")
        b_body = _slice_body_span(b, prefix_len=prefix_len, suffix_len=suffix_len)
        if b_body.shape[0] == t_body.shape[0]:
            work = t_body - b_body
        else:
            work = t_body - b_body.mean(dim=0, keepdim=True)
    else:
        work = t_body

    tensors: dict[str, torch.Tensor] = {}
    if mode in ("tokens", "tokens_and_out"):
        r_req = int(num_tokens)
        length = work.shape[0]
        if method == "pool":
            pooled = F.adaptive_avg_pool1d(work.t().unsqueeze(0), r_req).squeeze(0).t()
            tensors["concept_tokens"] = pooled.contiguous()
        else:
            if length <= r_req:
                tensors["concept_tokens"] = work.contiguous()
            else:
                # Top-R right singular factors matched to RMS body token scale
                _, s_vals, vh = torch.linalg.svd(work, full_matrices=False)
                r_eff = min(r_req, s_vals.shape[0])
                scale = 1.0 / math.sqrt(max(float(length) / float(r_eff), 1.0))
                factors = (s_vals[:r_eff, None] * vh[:r_eff, :]) * scale
                tensors["concept_tokens"] = factors.contiguous()

    if mode in ("out", "tokens_and_out"):
        tensors["concept_out"] = work.mean(dim=0, keepdim=True).contiguous()

    if output_path is None:
        return {"tensors": tensors, "name": name, "source": "teacher_9b_extract", "out_dim": out_dim}

    return save_cartridge(
        output_path,
        name=name,
        source="teacher_9b_extract",
        tensors=tensors,
        default_scale=default_scale,
        trigger=trigger,
        extra_meta={"extract_method": method, "extract_mode": mode},
        dtype=dtype,
        expected_out_dim=out_dim,
    )


def optimize_cartridge(
    target_cond: torch.Tensor,
    *,
    name: str,
    base_cond: torch.Tensor | None = None,
    num_tokens: int = 8,
    steps: int = 150,
    lr: float = 5e-2,
    l2_reg: float = 1e-3,
    include_out: bool = False,
    trigger: str = "",
    default_scale: float = 1.0,
    suffix_len: int = MOSS_SUFFIX_LEN,
    prefix_len: int = MOSS_PREFIX_LEN,
    seed: int = 42,
    output_path: str | Path | None = None,
    dtype: str = "bf16",
) -> dict[str, Any]:
    """Fit compact `concept_tokens` ([R, D]) against target conditioning via AdamW + L2 reg."""
    if not (1 <= int(num_tokens) <= MAX_CONCEPT_TOKENS):
        raise ValueError(f"num_tokens must be in [1, {MAX_CONCEPT_TOKENS}], got {num_tokens}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    tgt = target_cond.detach().float()
    if tgt.ndim == 3 and tgt.shape[0] == 1:
        tgt = tgt[0]
    if tgt.ndim != 2 or tgt.shape[0] < 1:
        raise ValueError(f"Expected target_cond [S, D] or [1, S, D], got {tuple(target_cond.shape)}")
    out_dim = int(tgt.shape[1])
    tgt_body = _slice_body_span(tgt, prefix_len=prefix_len, suffix_len=suffix_len)

    base_body: torch.Tensor | None = None
    if base_cond is not None:
        bc = base_cond.detach().float()
        if bc.ndim == 3 and bc.shape[0] == 1:
            bc = bc[0]
        if bc.ndim != 2 or bc.shape[1] != out_dim:
            raise ValueError(f"base_cond shape {tuple(base_cond.shape)} incompatible with out_dim={out_dim}")
        base_body = _slice_body_span(bc, prefix_len=prefix_len, suffix_len=suffix_len)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Initialize from pooled target span with tiny deterministic jitter for fast, stable convergence
    init_tok = F.adaptive_avg_pool1d(tgt_body.t().unsqueeze(0), int(num_tokens)).squeeze(0).t()
    if base_body is not None:
        init_tok = init_tok - base_body.mean(dim=0, keepdim=True)
    init_tok = init_tok + 0.01 * torch.randn(init_tok.shape, generator=gen)

    tokens_param = torch.nn.Parameter(init_tok.clone())
    params: list[torch.nn.Parameter] = [tokens_param]
    out_param: torch.nn.Parameter | None = None
    if include_out:
        init_out = tgt_body.mean(dim=0, keepdim=True)
        if base_body is not None:
            init_out = init_out - base_body.mean(dim=0, keepdim=True)
        out_param = torch.nn.Parameter(init_out.clone())
        params.append(out_param)

    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.0)
    inv_sqrt_d = 1.0 / math.sqrt(float(out_dim))
    tgt_norm = tgt_body.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    tgt_unit = tgt_body / tgt_norm

    losses: list[float] = []
    for _ in range(int(steps)):
        opt.zero_grad()
        bank = torch.cat([base_body, tokens_param], dim=0) if base_body is not None else tokens_param
        attn = torch.softmax((tgt_body @ bank.t()) * inv_sqrt_d, dim=-1)
        recon = attn @ bank
        if out_param is not None:
            recon = recon + out_param
        mse = F.mse_loss(recon, tgt_body)
        recon_unit = recon / recon.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_loss = (1.0 - (recon_unit * tgt_unit).sum(dim=-1)).mean()
        reg = float(l2_reg) * tokens_param.square().mean()
        if out_param is not None:
            reg = reg + float(l2_reg) * out_param.square().mean()
        loss = mse + 0.25 * cos_loss + reg
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))

    tensors: dict[str, torch.Tensor] = {"concept_tokens": tokens_param.detach().contiguous()}
    if out_param is not None:
        tensors["concept_out"] = out_param.detach().contiguous()

    stats = {
        "steps": int(steps),
        "initial_loss": round(losses[0], 6),
        "final_loss": round(losses[-1], 6),
    }
    if output_path is None:
        return {"tensors": tensors, "stats": stats, "out_dim": out_dim}

    report = save_cartridge(
        output_path,
        name=name,
        source="few_shot_opt",
        tensors=tensors,
        default_scale=default_scale,
        trigger=trigger,
        extra_meta={"opt_steps": str(steps), "opt_final_loss": f"{losses[-1]:.6g}"},
        dtype=dtype,
        expected_out_dim=out_dim,
    )
    report["optimization"] = stats
    return report


def merge_cartridges(
    inputs: list[tuple[str | Path, float]],
    *,
    output_path: str | Path,
    name: str,
    mode: str = "concat",
    trigger: str = "",
    default_scale: float = 1.0,
    dtype: str = "bf16",
    expected_mid_dim: int = DEFAULT_MID_DIM,
    expected_out_dim: int = DEFAULT_OUT_DIM,
    max_tokens: int = MAX_CONCEPT_TOKENS,
) -> dict[str, Any]:
    """Merge multiple `cosmoss-cartridge-v1` files via concatenation or weighted blending."""
    if len(inputs) < 2:
        raise ValueError("merge requires at least 2 input cartridges")
    if mode not in ("concat", "blend"):
        raise ValueError(f"Unsupported merge mode={mode!r}; expected 'concat' or 'blend'")

    mid_acc: torch.Tensor | None = None
    out_acc: torch.Tensor | None = None
    tok_parts: list[torch.Tensor] = []
    tok_blend: torch.Tensor | None = None

    for path, weight in inputs:
        w = float(weight)
        if not math.isfinite(w):
            raise ValueError(f"Non-finite merge weight {weight!r} for {path}")
        loaded = validate_and_load_cartridge(
            path,
            expected_mid_dim=expected_mid_dim,
            expected_out_dim=expected_out_dim,
            max_tokens=max_tokens,
        )
        tdict = loaded["tensors"]
        if "concept_mid" in tdict:
            cm = tdict["concept_mid"].float() * w
            if mid_acc is None:
                mid_acc = cm
            else:
                if mid_acc.shape[0] not in (1, cm.shape[0]) and cm.shape[0] != 1:
                    raise ValueError(
                        f"Incompatible concept_mid lengths {mid_acc.shape[0]} vs {cm.shape[0]} when merging {path}"
                    )
                target_s = max(mid_acc.shape[0], cm.shape[0])
                mid_acc = mid_acc.expand(target_s, -1) + cm.expand(target_s, -1)
        if "concept_out" in tdict:
            co = tdict["concept_out"].float() * w
            if out_acc is None:
                out_acc = co
            else:
                if out_acc.shape[0] not in (1, co.shape[0]) and co.shape[0] != 1:
                    raise ValueError(
                        f"Incompatible concept_out lengths {out_acc.shape[0]} vs {co.shape[0]} when merging {path}"
                    )
                target_s = max(out_acc.shape[0], co.shape[0])
                out_acc = out_acc.expand(target_s, -1) + co.expand(target_s, -1)
        if "concept_tokens" in tdict:
            ct = tdict["concept_tokens"].float() * w
            if mode == "concat":
                tok_parts.append(ct)
            else:
                if tok_blend is None:
                    tok_blend = ct
                else:
                    if tok_blend.shape != ct.shape:
                        raise ValueError(
                            f"mode='blend' requires matching concept_tokens shapes, got "
                            f"{tuple(tok_blend.shape)} vs {tuple(ct.shape)} (use --mode concat for different R)"
                        )
                    tok_blend = tok_blend + ct

    merged: dict[str, torch.Tensor] = {}
    if mid_acc is not None:
        merged["concept_mid"] = mid_acc
    if out_acc is not None:
        merged["concept_out"] = out_acc
    if mode == "concat" and tok_parts:
        cat_tok = torch.cat(tok_parts, dim=0)
        if cat_tok.shape[0] > max_tokens:
            raise ValueError(
                f"Concatenated concept_tokens length {cat_tok.shape[0]} exceeds max_tokens={max_tokens}"
            )
        merged["concept_tokens"] = cat_tok
    elif mode == "blend" and tok_blend is not None:
        merged["concept_tokens"] = tok_blend

    return save_cartridge(
        output_path,
        name=name,
        source="merged",
        tensors=merged,
        default_scale=default_scale,
        trigger=trigger,
        extra_meta={"merge_mode": mode, "merge_count": str(len(inputs))},
        dtype=dtype,
        expected_mid_dim=expected_mid_dim,
        expected_out_dim=expected_out_dim,
        max_tokens=max_tokens,
    )


def _encode_live_teacher(teacher_model: str, prompt: str) -> torch.Tensor:
    """Optional live Qwen3.5-9B teacher encoding (never imported on offline `.safetensors` paths)."""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(teacher_model)
    model = AutoModel.from_pretrained(teacher_model, torch_dtype=torch.bfloat16)
    model.eval()
    formatted = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    inp = tok(formatted, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        out = model(**inp)
    hs = out.last_hidden_state[0].detach().to(device="cpu", dtype=torch.float32)
    return hs


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="COSMOSS Concept Cartridge Maker Toolkit (cosmoss-cartridge-v1)")
    sub = p.add_subparsers(dest="command", required=True)

    # 1. extract-teacher
    p_ext = sub.add_parser("extract-teacher", help="Extract concept cartridge from 9B teacher conditioning")
    p_ext.add_argument("--input", type=Path, help="Precomputed teacher conditioning .safetensors")
    p_ext.add_argument("--key", default=None, help="Tensor key inside --input (default: positive/text/first)")
    p_ext.add_argument("--baseline", type=Path, help="Optional baseline conditioning .safetensors to subtract")
    p_ext.add_argument("--baseline-key", default=None, help="Tensor key inside --baseline")
    p_ext.add_argument("--prompt", default=None, help="Prompt text (used with --teacher-model for live encoding)")
    p_ext.add_argument("--teacher-model", default=None, help="Optional local/HF teacher model for live encoding")
    p_ext.add_argument("--name", required=True, help="Cartridge display name")
    p_ext.add_argument("--trigger", default="", help="Optional trigger phrase metadata")
    p_ext.add_argument("--default-scale", type=float, default=1.0)
    p_ext.add_argument("--num-tokens", type=int, default=16, help="Number of concept_tokens R (1..256)")
    p_ext.add_argument("--mode", choices=["tokens", "out", "tokens_and_out"], default="tokens_and_out")
    p_ext.add_argument("--method", choices=["svd", "pool"], default="svd")
    p_ext.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    p_ext.add_argument("-o", "--output", type=Path, required=True)

    # 2. optimize
    p_opt = sub.add_parser("optimize", help="Optimize compact concept_tokens against target conditioning")
    p_opt.add_argument("--target", type=Path, required=True, help="Target conditioning .safetensors")
    p_opt.add_argument("--key", default=None, help="Tensor key inside --target")
    p_opt.add_argument("--base", type=Path, help="Optional base conditioning .safetensors")
    p_opt.add_argument("--base-key", default=None, help="Tensor key inside --base")
    p_opt.add_argument("--name", required=True)
    p_opt.add_argument("--trigger", default="")
    p_opt.add_argument("--default-scale", type=float, default=1.0)
    p_opt.add_argument("--num-tokens", type=int, default=8)
    p_opt.add_argument("--steps", type=int, default=150)
    p_opt.add_argument("--lr", type=float, default=5e-2)
    p_opt.add_argument("--l2-reg", type=float, default=1e-3)
    p_opt.add_argument("--include-out", action="store_true", help="Also optimize a [1, 4096] concept_out bias")
    p_opt.add_argument("--seed", type=int, default=42)
    p_opt.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    p_opt.add_argument("-o", "--output", type=Path, required=True)

    # 3. inspect
    p_ins = sub.add_parser("inspect", help="Validate and inspect a cosmoss-cartridge-v1 .safetensors file")
    p_ins.add_argument("path", type=Path)

    # 4. merge
    p_mrg = sub.add_parser("merge", help="Concatenate or blend multiple cartridges into one")
    p_mrg.add_argument("--input", dest="inputs", action="append", type=Path, required=True, help="Input cartridge path (repeatable)")
    p_mrg.add_argument("--weights", default=None, help="Comma-separated weights matching --input count (default: 1.0 each)")
    p_mrg.add_argument("--mode", choices=["concat", "blend"], default="concat")
    p_mrg.add_argument("--name", required=True)
    p_mrg.add_argument("--trigger", default="")
    p_mrg.add_argument("--default-scale", type=float, default=1.0)
    p_mrg.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    p_mrg.add_argument("-o", "--output", type=Path, required=True)

    # 5. train-images (visual Flow-Matching Concept Cartridge training from 5-20 reference images)
    p_tr = sub.add_parser(
        "train-images",
        help="Train a ~200 KB concept_tokens cartridge from reference images against frozen MOSS DiT + FLUX.2 VAE",
    )
    p_tr.add_argument("--images-dir", type=Path, required=True, help="Folder of reference images (+ optional .txt captions)")
    p_tr.add_argument("--te-bundle", type=Path, required=True, help="Standalone COSMOSS-TE 2B bundle dir (pt_sub1g / pt_bf16)")
    p_tr.add_argument("--name", required=True, help="Cartridge display name (e.g. 'Luo Tianyi')")
    p_tr.add_argument("--trigger", default="", help="Optional trigger phrase metadata")
    p_tr.add_argument("--init-prompt", default="", help="Anchor prompt used to initialize concept_tokens inside MOSS manifold")
    p_tr.add_argument("--base-prompt", default="二次元美少女插画", help="Fallback caption for images without .txt sidecar")
    p_tr.add_argument("--generic-prompt", default="二次元美少女插画", help="Caption used during caption dropout")
    p_tr.add_argument("--num-tokens", type=int, default=12, help="Number of learnable concept_tokens R (default 12 -> ~96 KB)")
    p_tr.add_argument("--max-edge", type=int, default=640, help="Longest-edge training bucket resolution (multiple of 16)")
    p_tr.add_argument("--steps", type=int, default=120, help="Optimizer steps (default 120; avoids overfit & OCR text artifacts)")
    p_tr.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation views per step")
    p_tr.add_argument("--lr", type=float, default=6e-3, help="Peak AdamW learning rate")
    p_tr.add_argument("--warmup-steps", type=int, default=15)
    p_tr.add_argument("--anchor-reg", type=float, default=2e-2, help="L2 drift regularization toward init anchor tokens")
    p_tr.add_argument("--max-norm-ratio", type=float, default=1.05, help="Per-token L2 norm ceiling vs init tokens (prevents OCR text hallucination)")
    p_tr.add_argument("--save-every", type=int, default=40, help="Save intermediate step checkpoints every N steps (0=off)")
    p_tr.add_argument("--caption-drop-prob", type=float, default=0.20, help="Probability of replacing caption with generic prompt")
    p_tr.add_argument("--rgba-bg-weight", type=float, default=0.20, help="Loss weight on transparent RGBA background pixels")
    p_tr.add_argument("--shift", type=float, default=5.0, help="MOSS-Image flow timestep shift")
    p_tr.add_argument("--ema-decay", type=float, default=0.985)
    p_tr.add_argument("--grad-clip", type=float, default=1.0)
    p_tr.add_argument("--hflip", action=argparse.BooleanOptionalAction, default=True, help="Enable horizontal flip views")
    p_tr.add_argument("--no-grad-checkpoint", action="store_true", help="Disable DiT activation checkpointing")
    p_tr.add_argument("--device", default="auto", help="Device (auto / cuda / cpu)")
    p_tr.add_argument("--default-scale", type=float, default=1.0)
    p_tr.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--log-every", type=int, default=25)
    p_tr.add_argument("--preview-out", type=Path, default=None, help="Optional dir to render without/with cartridge previews")
    p_tr.add_argument(
        "--preview-prompt",
        default="女孩穿着蓝白日常连衣裙站在樱花飘落的校园小路上微笑，阳光明媚，精致二次元插画",
        help="Unseen test prompt for side-by-side preview rendering",
    )
    p_tr.add_argument("--preview-dmd", default="base8", help="DMD bundle for fast 8-step preview ('' for 20-step base)")
    p_tr.add_argument("--preview-size", type=int, default=768, help="Preview image square resolution (multiple of 16)")
    p_tr.add_argument("-o", "--output", type=Path, required=True)

    a = p.parse_args(argv)
    if a.command == "inspect":
        rep = inspect_cartridge(a.path)
    elif a.command == "extract-teacher":
        if a.input is not None:
            t_cond, _ = _pick_conditioning_tensor(a.input, key=a.key)
        elif a.teacher_model and a.prompt:
            t_cond = _encode_live_teacher(a.teacher_model, a.prompt)
        else:
            p_ext.error("Provide --input <teacher.safetensors> or both --teacher-model and --prompt")
        b_cond = _pick_conditioning_tensor(a.baseline, key=a.baseline_key)[0] if a.baseline else None
        rep = extract_teacher_cartridge(
            t_cond,
            name=a.name,
            baseline_cond=b_cond,
            num_tokens=a.num_tokens,
            mode=a.mode,
            method=a.method,
            trigger=a.trigger,
            default_scale=a.default_scale,
            output_path=a.output,
            dtype=a.dtype,
        )
    elif a.command == "optimize":
        tgt, _ = _pick_conditioning_tensor(a.target, key=a.key)
        base = _pick_conditioning_tensor(a.base, key=a.base_key)[0] if a.base else None
        rep = optimize_cartridge(
            tgt,
            name=a.name,
            base_cond=base,
            num_tokens=a.num_tokens,
            steps=a.steps,
            lr=a.lr,
            l2_reg=a.l2_reg,
            include_out=a.include_out,
            trigger=a.trigger,
            default_scale=a.default_scale,
            seed=a.seed,
            output_path=a.output,
            dtype=a.dtype,
        )
    elif a.command == "merge":
        if a.weights:
            weights = [float(x.strip()) for x in a.weights.split(",") if x.strip() != ""]
            if len(weights) != len(a.inputs):
                p_mrg.error(f"Expected {len(a.inputs)} weights to match --input count, got {len(weights)}")
        else:
            weights = [1.0] * len(a.inputs)
        rep = merge_cartridges(
            list(zip(a.inputs, weights)),
            output_path=a.output,
            name=a.name,
            mode=a.mode,
            trigger=a.trigger,
            default_scale=a.default_scale,
            dtype=a.dtype,
        )
    elif a.command == "train-images":
        if __package__:
            from .cosmoss_cartridge_train import train_images_cli
        else:
            import sys as _sys

            _sys.path.insert(0, str(Path(__file__).resolve().parent))
            from cosmoss_cartridge_train import train_images_cli  # type: ignore[import-not-found,no-redef]

        rep = train_images_cli(a)
    else:
        raise ValueError(f"Unknown command: {a.command}")

    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
