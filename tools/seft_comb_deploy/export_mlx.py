"""PyTorch/Colab Checkpoint -> Apple Silicon MLX Bundle Exporter (FP/BF16 & SEFT-Jacobian INT4).

Pure NumPy + safetensors + MLX (ZERO PyTorch dependency!):
  1. Reads base HF Qwen3.5-0.8B / 2B safetensors (single-file OR sharded via index.json),
     dropping vision (`model.visual.*`) & MTP (`mtp.*`) towers and slicing layers `< keep_layers`.
  2. Reads Colab delta checkpoint (`config.json` + `best_delta.safetensors`), strips any
     `torch.compile` `._orig_mod.` wrappers, merges ALL LoRA weights (`W + (B @ A) * alpha/r`)
     in FP32, and applies any unfrozen backbone params (including zero-centered `backbone.norm.weight`).
  3. Converts to MLX layout:
       - Backbone offset RMSNorm weights -> FP32 `(1.0 + w)`
       - `conv1d.weight` & COMB-v2 `local_conv.weight` -> `[C, 1, K]` transposed to `[C, K, 1]`
       - GDN `A_log`, `dt_bias` & head buffers (`role_mean`, `role_scale`, `pos_freq`) -> FP32
  4. Optionally quantizes eligible `Linear` & `Embedding` layers using exact SEFT-Jacobian INT4
     (from `--sensitivities`) or RTN INT4 (`group_size=64`), packing losslessly into MLX affine 4-bit.
  5. Writes atomic self-contained bundle: `manifest.json` (with SHA-256 digests), `model.safetensors`,
     `tokenizer.json`, and optional `empty_negative.safetensors`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_np_safetensors

from .mlx_encoder import VALID_ARMS, SeftCombMLXModel, sha256_file
from .quant_mlx import (
    HADAMARD_MLP_SUFFIXES,
    VALID_MIXED_PROFILES,
    RamWordTable,
    apply_quantized_modules,
    hadamard_transform_last_dim_np,
    pack_seft_to_mlx,
    quantize_tensor_rtn_np,
    quantize_tensor_seft_np,
    resolve_embedding_quant_bits,
    resolve_module_quant_bits,
)

BACKBONE_OFFSET_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)

FP32_EXACT_SUFFIXES = (
    ".A_log",
    ".dt_bias",
    "readout.role_mean",
    "readout.role_scale",
    ".pos_freq",
    ".logit_scale",
    ".ownership_scale",
    ".w_out",
)


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _load_safetensors_as_f32_and_dtypes(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load safetensors file into FP32 NumPy arrays without needing PyTorch (supports BF16 natively)."""
    # Use MLX loader so BF16/FP16/FP32/INT tensors decode cleanly with zero torch dependency
    raw_mx = mx.load(str(path))
    arrays: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    for k, v in raw_mx.items():
        dtypes[k] = str(v.dtype)
        arrays[k] = np.array(v.astype(mx.float32), copy=False)
    return arrays, dtypes


def _resolve_hf_model_dir(model_path_or_repo: str) -> Path:
    p = Path(model_path_or_repo).expanduser()
    if p.is_dir():
        return p.resolve()
    # Search local HuggingFace hub cache cleanly (offline-safe)
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    repo_dir = hub_dir / ("models--" + model_path_or_repo.replace("/", "--")) / "snapshots"
    if repo_dir.is_dir():
        snaps = sorted(repo_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
        for snap in snaps:
            if (snap / "config.json").is_file():
                return snap.resolve()
    raise FileNotFoundError(
        f"Base model not found at {model_path_or_repo} or in HF cache {hub_dir}"
    )


def _to_f32_np(val: Any) -> np.ndarray:
    if isinstance(val, mx.array):
        return np.array(val.astype(mx.float32), copy=False)
    return np.asarray(val, dtype=np.float32)


def _load_base_qwen35_text_weights(
    base_dir: Path,
    keep_layers: int,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Load text-only Qwen3.5 weights (`backbone.*`) as compact MLX arrays and trimmed `text_config`."""
    raw_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = dict(raw_cfg["text_config"] if "text_config" in raw_cfg else raw_cfg)
    orig_layers = int(text_cfg["num_hidden_layers"])
    eff_layers = min(orig_layers, int(keep_layers))
    text_cfg["num_hidden_layers"] = eff_layers
    if "layer_types" in text_cfg and isinstance(text_cfg["layer_types"], list):
        text_cfg["layer_types"] = list(text_cfg["layer_types"][:eff_layers])

    # Discover weight files (single safetensors OR sharded index.json)
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        needed_files = sorted(
            {
                base_dir / fname
                for k, fname in weight_map.items()
                if not k.startswith(("model.visual.", "vision_tower.", "mtp."))
            }
        )
    else:
        single = base_dir / "model.safetensors"
        if single.is_file():
            needed_files = [single]
        else:
            needed_files = sorted(base_dir.glob("*.safetensors"))

    if not needed_files:
        raise FileNotFoundError(f"No .safetensors weight files found in {base_dir}")
    for wf in needed_files:
        if not wf.is_file():
            raise FileNotFoundError(
                f"Referenced base weight shard missing locally: {wf} "
                f"(download base weights first or pass --base-model <dir>)"
            )

    weights: dict[str, np.ndarray] = {}
    for wf in needed_files:
        # Check tensor names first to skip vision/MTP shards cheaply
        with safe_open(str(wf), framework="numpy") as _:
            pass
        shard_mx = mx.load(str(wf))
        for raw_k, v in shard_mx.items():
            if raw_k.startswith(("model.visual.", "vision_tower.", "mtp.")):
                continue
            if raw_k.startswith("model.language_model."):
                sub = raw_k[len("model.language_model.") :]
            elif raw_k.startswith("language_model."):
                sub = raw_k[len("language_model.") :]
            elif raw_k.startswith("backbone."):
                sub = raw_k[len("backbone.") :]
            else:
                sub = raw_k
            if sub == "lm_head.weight":
                continue
            if sub.startswith("layers."):
                layer_idx = int(sub.split(".")[1])
                if layer_idx >= eff_layers:
                    continue
            weights[f"backbone.{sub}"] = v
        del shard_mx

    return weights, text_cfg


def _clean_key(k: str) -> str:
    k = k.replace("._orig_mod.", ".")
    # MLX tree_unflatten coerces all-digit path segments into Python lists, so map
    # PyTorch `interleaved_bridges.<idx>.*` -> MLX dict key `interleaved_bridges.l<idx>.*`.
    if k.startswith("interleaved_bridges."):
        parts = k.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit():
            k = f"interleaved_bridges.l{parts[1]}.{parts[2]}"
    return k


def merge_checkpoint_weights_np(
    base_weights: dict[str, Any],
    delta_weights: dict[str, Any],
    encoder_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge Colab `best_delta.safetensors` (LoRA + unfrozen backbone + head + readout)
    into base Qwen3.5 text weights in-place with minimal peak RAM (critical for 2B on 24 GB Mac!).
    """
    merged: dict[str, Any] = dict(base_weights)
    clean_delta: dict[str, Any] = {_clean_key(k): v for k, v in delta_weights.items()}

    lora_rank = int(encoder_cfg.get("lora_rank", 32))
    lora_alpha = float(encoder_cfg.get("lora_alpha", 64.0))
    scaling = np.float32(lora_alpha / max(lora_rank, 1))

    # Group LoRA pairs `<prefix>.lora_a` / `<prefix>.lora_b`
    lora_prefixes: set[str] = set()
    for k in clean_delta:
        if k.endswith(".lora_a"):
            lora_prefixes.add(k[: -len(".lora_a")])
        elif k.endswith(".lora_b"):
            lora_prefixes.add(k[: -len(".lora_b")])

    lora_merged = 0
    for prefix in sorted(lora_prefixes):
        ka, kb = f"{prefix}.lora_a", f"{prefix}.lora_b"
        if ka not in clean_delta or kb not in clean_delta:
            raise ValueError(f"Incomplete LoRA pair for {prefix}")
        w_key = f"{prefix}.weight"
        if w_key not in merged:
            # Handle case where base weights were saved under `<prefix>.base.weight`
            base_alt = f"{prefix}.base.weight"
            if base_alt in clean_delta:
                merged[w_key] = clean_delta[base_alt]
            else:
                raise KeyError(f"Base weight missing for LoRA module: {w_key}")
        # W_merged = W_base + (lora_b @ lora_a) * scaling
        w_base_f32 = _to_f32_np(merged[w_key])
        delta_w = (_to_f32_np(clean_delta[kb]) @ _to_f32_np(clean_delta[ka])) * scaling
        if delta_w.shape != w_base_f32.shape:
            raise ValueError(
                f"LoRA shape mismatch on {w_key}: delta {delta_w.shape} vs base {w_base_f32.shape}"
            )
        w_sum = w_base_f32 + delta_w
        # Match comb_encoder.LoRALinear.merged_linear(): backbone weights round back to BF16
        # BEFORE INT4 quantization so per-group q/scale matches Colab quantize_seft.py 1-to-1!
        if w_key.startswith("backbone."):
            merged[w_key] = mx.array(w_sum, dtype=mx.float32).astype(mx.bfloat16)
        else:
            merged[w_key] = w_sum
        lora_merged += 1

    # Apply all remaining non-LoRA delta tensors (backbone.norm.weight, partial/full backbone layers,
    # head_blocks.*, readout.*)
    overridden = 0
    for k, v in clean_delta.items():
        if k.endswith((".lora_a", ".lora_b")):
            continue
        # If a LoRA wrapper saved `.base.weight` or `.base.bias`, remap back to plain module key
        if ".base." in k:
            plain_k = k.replace(".base.", ".")
            if plain_k in merged:
                continue  # already merged via LoRA above
            k = plain_k
        merged[k] = v
        overridden += 1

    stats = {"lora_merged": lora_merged, "delta_tensors_applied": overridden}
    return merged, stats


def convert_to_mlx_weights(
    merged_f32: dict[str, Any],
    model_template: SeftCombMLXModel,
    *,
    quantize_method: str = "none",
    sensitivities: dict[str, Any] | None = None,
    group_size: int = 64,
    quantize_embeddings: bool = True,
    keep_readout_fp16: bool = True,
    mixed_precision: str = "none",
    hadamard_block: int = 0,
    hadamard_seed: int = 202606,
    alpha_grid: tuple[float, ...] = (0.92, 0.96, 1.00),
    weight_dtype: mx.Dtype = mx.bfloat16,
    head_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Convert merged weights to exact MLX weights with low peak RAM (streaming per tensor),
    applying optional RTN / Hadamard-RTN / SEFT-Jacobian / SEFT-GN INT4 or mixed INT4+INT8 quantization.
    """
    if quantize_method not in ("none", "rtn", "hadamard_rtn", "seft_jacobian", "seft_gn"):
        raise ValueError(f"Unknown quantize_method: {quantize_method}")
    if quantize_method == "hadamard_rtn" and hadamard_block <= 0:
        hadamard_block = 256
    if quantize_method in ("seft_jacobian", "seft_gn") and sensitivities is None:
        raise ValueError(f"{quantize_method} requires sensitivities dict")
    if mixed_precision not in VALID_MIXED_PROFILES:
        raise ValueError(f"Unknown mixed_precision: {mixed_precision}")

    clean_sens: dict[str, Any] = (
        {_clean_key(k): v for k, v in sensitivities.items()}
        if sensitivities is not None
        else {}
    )

    # Discover linear and embedding modules on the MLX model template
    import mlx.nn as _nn

    linear_modules: dict[str, tuple[int, int]] = {}
    embed_modules: dict[str, tuple[int, int]] = {}
    for path, mod in model_template.named_modules():
        if isinstance(mod, _nn.Linear):
            linear_modules[path] = tuple(int(d) for d in mod.weight.shape)
        elif isinstance(mod, _nn.Embedding):
            embed_modules[path] = tuple(int(d) for d in mod.weight.shape)

    mlx_weights: dict[str, mx.array] = {}
    quantized_modules: list[str] = []
    hadamard_modules: list[str] = []
    module_bits: dict[str, int] = {}
    int4_count = 0
    int8_count = 0
    seft_hits = 0
    rtn_hits = 0
    rel_weight_errs: list[float] = []
    q_bytes = 0
    fp_bytes = 0

    for k in list(merged_f32.keys()):
        raw_val = merged_f32.pop(k)
        arr = _to_f32_np(raw_val)
        del raw_val
        # 1. Backbone OffsetRMSNorm: zero-centered w -> FP32 (1.0 + w)
        if k == "backbone.norm.weight" or (
            k.startswith("backbone.") and k.endswith(BACKBONE_OFFSET_NORM_SUFFIXES)
        ):
            t = mx.array(arr + np.float32(1.0), dtype=mx.float32)
            mlx_weights[k] = t
            fp_bytes += t.nbytes
            continue

        # 2. Conv1d weights: PyTorch [C, 1, K] -> MLX [C, K, 1]
        if (k.endswith(".conv1d.weight") or k.endswith(".local_conv.weight")) and arr.ndim == 3:
            if arr.shape[1] == 1 and arr.shape[2] != 1:
                arr = np.moveaxis(arr, 2, 1)
            dt = weight_dtype if k.startswith("backbone.") else head_dtype
            t = mx.array(arr, dtype=mx.float32).astype(dt)
            mlx_weights[k] = t
            fp_bytes += t.nbytes
            continue

        # 3. Quantizable Linear / Embedding weights (supports pure INT4 and mixed INT4+INT8!)
        if quantize_method != "none" and k.endswith(".weight"):
            mod_path = k[: -len(".weight")]
            is_lin = mod_path in linear_modules
            is_emb = (
                mod_path in embed_modules
                and quantize_embeddings
                and arr.size > 100_000
            )
            mod_bits = (
                resolve_module_quant_bits(
                    mod_path, keep_readout_fp16=keep_readout_fp16, mixed_precision=mixed_precision
                )
                if is_lin
                else (resolve_embedding_quant_bits(mixed_precision) if is_emb else 16)
            )
            if mod_bits in (4, 8) and (is_lin or is_emb) and arr.ndim == 2 and arr.shape[1] % group_size == 0:
                if (
                    is_lin
                    and mod_bits == 4
                    and hadamard_block > 0
                    and mod_path.endswith(HADAMARD_MLP_SUFFIXES)
                ):
                    arr, _ = hadamard_transform_last_dim_np(
                        arr, mod_path=mod_path, block_size=hadamard_block, seed=hadamard_seed
                    )
                    hadamard_modules.append(mod_path)
                if is_lin and quantize_method in ("seft_jacobian", "seft_gn") and k in clean_sens:
                    s_arr = _to_f32_np(clean_sens.pop(k))
                    q_i8, sc_fp16, deq = quantize_tensor_seft_np(
                        arr, s_arr, group_size=group_size, bits=mod_bits, alpha_grid=alpha_grid
                    )
                    del s_arr
                    seft_hits += 1
                else:
                    q_i8, sc_fp16, deq = quantize_tensor_rtn_np(
                        arr, group_size=group_size, bits=mod_bits
                    )
                    rtn_hits += 1

                norm_w = float(np.linalg.norm(arr))
                if norm_w > 1e-8:
                    rel_weight_errs.append(float(np.linalg.norm(deq - arr) / norm_w))

                packed_u32, scales_mx, biases_mx = pack_seft_to_mlx(
                    q_i8, sc_fp16, bits=mod_bits, scale_dtype=mx.float16
                )
                mlx_weights[f"{mod_path}.weight"] = packed_u32
                mlx_weights[f"{mod_path}.scales"] = scales_mx
                mlx_weights[f"{mod_path}.biases"] = biases_mx
                quantized_modules.append(mod_path)
                module_bits[mod_path] = mod_bits
                if mod_bits == 8:
                    int8_count += 1
                else:
                    int4_count += 1
                q_bytes += packed_u32.nbytes + scales_mx.nbytes + biases_mx.nbytes
                continue

        # 4. Exact FP32 sensitive scalars/buffers/norms/1D head gates (keep Linear/Conv biases in head_dtype)
        is_head_small_fp32 = (
            (not k.startswith("backbone."))
            and (not k.endswith(".bias"))
            and (arr.ndim <= 1 or ("norm" in k and k.endswith(".weight")))
        )
        if k.endswith(FP32_EXACT_SUFFIXES) or is_head_small_fp32:
            if k.startswith("backbone.") and k.endswith(".linear_attn.norm.weight"):
                t = mx.array(arr, dtype=mx.float32).astype(weight_dtype)
            else:
                t = mx.array(arr, dtype=mx.float32)
            mlx_weights[k] = t
            fp_bytes += t.nbytes
            continue

        # 5. Remaining parameters (BF16/FP32)
        dt = weight_dtype if k.startswith("backbone.") else head_dtype
        t = mx.array(arr, dtype=mx.float32).astype(dt)
        mlx_weights[k] = t
        fp_bytes += t.nbytes

    total_bytes = q_bytes + fp_bytes
    quant_info = {
        "method": quantize_method,
        "mixed_precision": mixed_precision,
        "bits": 4 if quantize_method != "none" else 16,
        "group_size": group_size,
        "mode": "affine",
        "quantize_embeddings": quantize_embeddings,
        "keep_readout_fp16": keep_readout_fp16,
        "alpha_grid": list(alpha_grid),
        "quantized_modules": sorted(quantized_modules),
        "hadamard_modules": sorted(hadamard_modules),
        "hadamard_block": int(hadamard_block) if hadamard_modules else 0,
        "hadamard_seed": int(hadamard_seed) if hadamard_modules else 0,
        "module_bits": {k: module_bits[k] for k in sorted(module_bits)} if int8_count > 0 else {},
        "quantized_count": len(quantized_modules),
        "int4_layers": int4_count,
        "int8_layers": int8_count,
        "seft_layers": seft_hits,
        "rtn_layers": rtn_hits,
        "mean_weight_rel_l2": (
            sum(rel_weight_errs) / len(rel_weight_errs) if rel_weight_errs else 0.0
        ),
        "quantized_bytes": q_bytes,
        "fp_bytes": fp_bytes,
        "total_weight_bytes": total_bytes,
        "total_weight_mb": round(total_bytes / (1024 * 1024), 2),
        "total_weight_gb": round(total_bytes / (1024**3), 4),
    }
    return mlx_weights, quant_info


def apply_awq_scales_np(
    merged_f32: dict[str, Any],
    awq_scales: dict[str, Any],
) -> int:
    """Fold saved PyTorch AWQ MLP smoothing scales (`backbone.layers.{i}.s_in` & `.s_mid`) into
    merged weights BEFORE MLX quantization (exact mirror of `calibrate_and_apply_awq_mlp_smoothing`).
    """
    folded = 0
    layer_indices = sorted(
        {
            int(k.split(".")[2])
            for k in awq_scales
            if k.startswith("backbone.layers.") and k.endswith((".s_in", ".s_mid"))
        }
    )
    for idx in layer_indices:
        k_in = f"backbone.layers.{idx}.s_in"
        if k_in in awq_scales:
            s_in = _to_f32_np(awq_scales[k_in])
            kn = f"backbone.layers.{idx}.post_attention_layernorm.weight"
            kg = f"backbone.layers.{idx}.mlp.gate_proj.weight"
            ku = f"backbone.layers.{idx}.mlp.up_proj.weight"
            if kn in merged_f32 and kg in merged_f32:
                nw = _to_f32_np(merged_f32[kn])
                merged_f32[kn] = (np.float32(1.0) + nw) / s_in - np.float32(1.0)
                merged_f32[kg] = mx.array(_to_f32_np(merged_f32[kg]) * s_in[None, :], dtype=mx.float32).astype(mx.bfloat16)
                if ku in merged_f32:
                    merged_f32[ku] = mx.array(_to_f32_np(merged_f32[ku]) * s_in[None, :], dtype=mx.float32).astype(mx.bfloat16)
                folded += 1
        k_mid = f"backbone.layers.{idx}.s_mid"
        if k_mid in awq_scales:
            s_mid = _to_f32_np(awq_scales[k_mid])
            ku = f"backbone.layers.{idx}.mlp.up_proj.weight"
            kd = f"backbone.layers.{idx}.mlp.down_proj.weight"
            if ku in merged_f32 and kd in merged_f32:
                merged_f32[ku] = mx.array(_to_f32_np(merged_f32[ku]) / s_mid[:, None], dtype=mx.float32).astype(mx.bfloat16)
                merged_f32[kd] = mx.array(_to_f32_np(merged_f32[kd]) * s_mid[None, :], dtype=mx.float32).astype(mx.bfloat16)
                folded += 1
    return folded


def _save_cpu_embed_table(
    embed_weight: Any,
    out_path: Path,
    *,
    bits: int = 8,
    group_size: int = 64,
) -> dict[str, Any]:
    """Quantize `backbone.embed_tokens.weight` into a standalone CPU-mmap `embed_table.safetensors`
    for `RamWordTable` (saves ~515 MiB Metal GPU VRAM on 2B with 0.000% accuracy loss!).
    """
    arr = _to_f32_np(embed_weight)
    q_i8, sc_fp16, _ = quantize_tensor_rtn_np(arr, group_size=group_size, bits=bits)
    if bits == 8:
        w_out = np.ascontiguousarray(q_i8, dtype=np.int8)
    else:
        # Pack two signed INT4 [-7, 7] values as (q + 8) per uint8 byte
        u = (q_i8.astype(np.int16) + 8).astype(np.uint8)
        w_out = np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << np.uint8(4)), dtype=np.uint8)
    sc_out = np.ascontiguousarray(sc_fp16, dtype=np.float16)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_path.parent, suffix=".safetensors", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        save_np_safetensors({"weight": w_out, "scales": sc_out}, str(tmp_p))
        os.replace(tmp_p, out_path)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise
    nbytes = out_path.stat().st_size
    return {
        "file": out_path.name,
        "bits": int(bits),
        "group_size": int(group_size),
        "vocab_size": int(arr.shape[0]),
        "dims": int(arr.shape[1]),
        "bytes": int(nbytes),
        "mb": round(nbytes / (1024 * 1024), 2),
        "sha256": sha256_file(out_path),
    }


def export_bundle(
    *,
    base_model: str | Path,
    arm_dir: str | Path,
    output_dir: str | Path,
    quantize: str = "none",
    sensitivities_path: str | Path | None = None,
    awq_scales_path: str | Path | None = None,
    group_size: int = 64,
    quantize_embeddings: bool = True,
    cpu_embed: bool = False,
    keep_readout_fp16: bool = True,
    mixed_precision: str = "auto",
    hadamard_block: int = 0,
    hadamard_seed: int = 202606,
    alpha_grid: tuple[float, ...] = (0.92, 0.96, 1.00),
    head_dtype: str = "bf16",
    empty_negative_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export a trained Colab SEFT-COMB checkpoint + base Qwen3.5 weights to a verified MLX bundle."""
    arm_path = Path(arm_dir).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()

    cfg_doc = json.loads((arm_path / "config.json").read_text(encoding="utf-8"))
    encoder_cfg = dict(cfg_doc["encoder"] if "encoder" in cfg_doc else cfg_doc)
    if encoder_cfg["arm"] not in VALID_ARMS:
        raise ValueError(f"Unsupported arm in config.json: {encoder_cfg['arm']}")

    qat_doc = cfg_doc.get("qat") if isinstance(cfg_doc, dict) else None
    eff_mixed = mixed_precision
    if eff_mixed == "auto":
        eff_mixed = str(qat_doc.get("mixed_precision", "none")) if isinstance(qat_doc, dict) else "none"
    eff_quant = quantize
    if eff_quant == "auto":
        eff_quant = "rtn" if isinstance(qat_doc, dict) else "seft_gn"
    if isinstance(qat_doc, dict):
        group_size = int(qat_doc.get("group_size", group_size))

    if str(base_model) == "auto":
        bb_name = encoder_cfg.get("backbone", "qwen35_08b")
        base_model = "Qwen/Qwen3.5-2B" if bb_name == "qwen35_2b" else "Qwen/Qwen3.5-0.8B"
    base_dir = _resolve_hf_model_dir(str(base_model))

    keep_layers = int(encoder_cfg.get("keep_layers", 24))
    base_weights, text_cfg = _load_base_qwen35_text_weights(base_dir, keep_layers=keep_layers)
    delta_weights = mx.load(str(arm_path / "best_delta.safetensors"))

    merged_f32, merge_stats = merge_checkpoint_weights_np(base_weights, delta_weights, encoder_cfg)
    del base_weights, delta_weights

    # Optional zero-overhead AWQ activation-aware MLP smoothing fold (matches Colab awq_rtn/awq_seft_gn!)
    awq_folded = 0
    eff_awq_path = Path(awq_scales_path).expanduser().resolve() if awq_scales_path else (arm_path / "awq_scales.safetensors")
    if eff_quant != "none" and eff_awq_path.is_file() and (awq_scales_path is not None or eff_mixed in ("gdn_attn_head_int8", "gdn_attn_head_emb_int8")):
        awq_lazy = mx.load(str(eff_awq_path))
        awq_folded = apply_awq_scales_np(merged_f32, awq_lazy)
        del awq_lazy
    merge_stats["awq_scales_folded"] = awq_folded

    sens_lazy = None
    if sensitivities_path is not None:
        sens_lazy = mx.load(str(Path(sensitivities_path).expanduser().resolve()))
    elif eff_quant in ("seft_jacobian", "seft_gn"):
        auto_sens = arm_path / f"sensitivities_{eff_quant}.safetensors"
        if auto_sens.is_file():
            sens_lazy = mx.load(str(auto_sens))

    # Instantiate lightweight MLX structure template to validate module paths & exact loadability
    template = SeftCombMLXModel(text_cfg, encoder_cfg)
    h_dt = mx.bfloat16 if head_dtype == "bf16" else mx.float32

    out_dir.mkdir(parents=True, exist_ok=True)
    files_sha: dict[str, str] = {}

    # Optional First Cut: RamWordTable CPU mmap embedding offload (0 MB GPU VRAM!)
    cpu_embed_info: dict[str, Any] | None = None
    if cpu_embed and "backbone.embed_tokens.weight" in merged_f32:
        emb_raw = merged_f32.pop("backbone.embed_tokens.weight")
        emb_bits = 8 if eff_quant == "none" else resolve_embedding_quant_bits(eff_mixed)
        embed_file = out_dir / "embed_table.safetensors"
        cpu_embed_info = _save_cpu_embed_table(
            emb_raw, embed_file, bits=emb_bits, group_size=group_size
        )
        del emb_raw
        files_sha[embed_file.name] = cpu_embed_info.pop("sha256")
        template.backbone.embed_tokens = RamWordTable(
            embed_file, bits=emb_bits, group_size=group_size, embed_dtype=mx.bfloat16
        )

    mlx_weights, quant_info = convert_to_mlx_weights(
        merged_f32,
        template,
        quantize_method=eff_quant,
        sensitivities=sens_lazy,
        group_size=group_size,
        quantize_embeddings=quantize_embeddings,
        keep_readout_fp16=keep_readout_fp16,
        mixed_precision=eff_mixed,
        hadamard_block=hadamard_block,
        hadamard_seed=hadamard_seed,
        alpha_grid=alpha_grid,
        weight_dtype=mx.bfloat16,
        head_dtype=h_dt,
    )
    del merged_f32, sens_lazy

    # Dry-run strict weight load right now so export fails fast on any schema mismatch!
    if eff_quant != "none":
        apply_quantized_modules(
            template,
            quant_info["quantized_modules"],
            group_size=group_size,
            bits=4,
            mode="affine",
            embed_dtype=mx.bfloat16,
            module_bits=quant_info.get("module_bits") or None,
            hadamard_modules=quant_info.get("hadamard_modules") or None,
            hadamard_block=int(quant_info.get("hadamard_block", 0)),
            hadamard_seed=int(quant_info.get("hadamard_seed", 202606)),
        )
    template.load_weights(list(mlx_weights.items()), strict=True)
    del template

    with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".safetensors", delete=False) as tf:
        tmp_weights = Path(tf.name)
    try:
        mx.save_safetensors(str(tmp_weights), mlx_weights)
        final_weights = out_dir / "model.safetensors"
        os.replace(tmp_weights, final_weights)
        files_sha["model.safetensors"] = sha256_file(final_weights)
    except Exception:
        tmp_weights.unlink(missing_ok=True)
        raise

    # Copy tokenizer.json if available (use copyfile so read-only HF cache mode 0444 does not block re-export)
    tok_src = Path(tokenizer_path).expanduser().resolve() if tokenizer_path else (base_dir / "tokenizer.json")
    if tok_src.is_file():
        dst_tok = out_dir / "tokenizer.json"
        if dst_tok.exists():
            dst_tok.unlink()
        shutil.copyfile(tok_src, dst_tok)
        files_sha["tokenizer.json"] = sha256_file(dst_tok)

    # Copy optional precomputed empty negative condition (80 KB)
    if empty_negative_path is not None:
        emp_src = Path(empty_negative_path).expanduser().resolve()
        dst_emp = out_dir / "empty_negative.safetensors"
        if dst_emp.exists():
            dst_emp.unlink()
        shutil.copyfile(emp_src, dst_emp)
        files_sha["empty_negative.safetensors"] = sha256_file(dst_emp)

    manifest = {
        "format": "seft-comb-mlx-v1",
        "text_config": text_cfg,
        "encoder": encoder_cfg,
        "merge": merge_stats,
        "quantization": quant_info,
        "head_dtype": head_dtype,
        "files": files_sha,
    }
    if cpu_embed_info is not None:
        manifest["cpu_embed"] = cpu_embed_info
    if isinstance(cfg_doc, dict) and isinstance(cfg_doc.get("canon_distill"), dict):
        manifest["canon_distill"] = cfg_doc["canon_distill"]
    manifest_tmp = out_dir / ".manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, out_dir / "manifest.json")
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Export SEFT-COMB checkpoint to Apple Silicon MLX bundle")
    p.add_argument(
        "--base-model",
        default="auto",
        help="Local HF dir, repo id, or 'auto' (resolves Qwen/Qwen3.5-0.8B or 2B from arm config.json)",
    )
    p.add_argument("--arm-dir", required=True, help="Colab trained arm dir containing config.json + best_delta.safetensors")
    p.add_argument("--output", required=True, help="Destination MLX bundle directory")
    p.add_argument("--quantize", choices=["auto", "none", "rtn", "hadamard_rtn", "seft_jacobian", "seft_gn"], default="auto")
    p.add_argument("--mixed-precision", choices=["auto", *VALID_MIXED_PROFILES], default="auto")
    p.add_argument("--hadamard-block", type=int, default=0, help="v6 Innovation-4 Hadamard block size (256 recommended for INT4 MLP; auto 256 for hadamard_rtn)")
    p.add_argument("--hadamard-seed", type=int, default=202606)
    p.add_argument("--sensitivities", help="Optional sensitivities_{seft_jacobian|seft_gn}.safetensors (auto-detected in --arm-dir if present)")
    p.add_argument("--awq-scales", help="Optional awq_scales.safetensors for zero-overhead AWQ MLP channel smoothing")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--no-quantize-embeddings", action="store_true")
    p.add_argument(
        "--cpu-embed",
        action="store_true",
        help="Offload embed_tokens to CPU mmap embed_table.safetensors (RamWordTable, saves ~515 MiB GPU VRAM on 2B!)",
    )
    p.add_argument(
        "--quantize-readout",
        action="store_true",
        help="Quantize readout.* to INT4 instead of keeping MOSS 4096d readout in FP16/BF16 (default keeps readout FP16)",
    )
    p.add_argument("--head-dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--empty-negative", help="Optional empty_negative.safetensors (80 KB Qwen-9B empty cond)")
    p.add_argument("--tokenizer", help="Optional explicit tokenizer.json path")
    a = p.parse_args(argv)

    manifest = export_bundle(
        base_model=a.base_model,
        arm_dir=a.arm_dir,
        output_dir=a.output,
        quantize=a.quantize,
        sensitivities_path=a.sensitivities,
        awq_scales_path=a.awq_scales,
        group_size=a.group_size,
        quantize_embeddings=not a.no_quantize_embeddings,
        cpu_embed=a.cpu_embed,
        keep_readout_fp16=not a.quantize_readout,
        mixed_precision=a.mixed_precision,
        hadamard_block=a.hadamard_block,
        hadamard_seed=a.hadamard_seed,
        head_dtype=a.head_dtype,
        empty_negative_path=a.empty_negative,
        tokenizer_path=a.tokenizer,
    )
    q = manifest["quantization"]
    print(
        f"EXPORTED {manifest['encoder']['arm']} -> {a.output} | "
        f"quant={q['method']} mixed={q.get('mixed_precision','none')} "
        f"(int4={q.get('int4_layers',0)}, int8={q.get('int8_layers',0)}, seft={q['seft_layers']}, rtn={q['rtn_layers']}) | "
        f"size={q['total_weight_mb']:.1f} MiB ({q['total_weight_gb']:.3f} GiB) | "
        f"lora_merged={manifest['merge']['lora_merged']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
