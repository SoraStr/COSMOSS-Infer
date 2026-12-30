#!/usr/bin/env python3
"""Convert MOSS-Image DiT + 8-step DataSpace DMD LoRA into Apple Silicon MLX Native P2 Mixed-Precision (~3.8 GiB).

Pure MLX + NumPy + safetensors (ZERO PyTorch dependency! Runs directly on Apple Silicon GPU in ~20s).

Quantization profile (`p2_hadamard`, default):
  - Boundary 6 DiT layers (`layers.0..2` and `layers.39..41`): ALL projections (`q,k,v,o,ffn_up_gate,ffn_down`)
    in MLX native symmetric-packed 8-bit (`group_size=64`, FP16 scales + exact biases).
  - Middle 36 DiT layers (`layers.3..38`):
      * Attention (`q, k, v, o`): 8-bit (`group_size=64`).
      * FFN (`ffn_up_gate`, `ffn_down`): Hadamard-256 orthogonal rotated 4-bit (`group_size=64`).
  - `text_embedder.blocks.{0,1}.*`: 8-bit (`group_size=64`).
  - `time_embedding.{0,2}` + `shared_block_modulation.bias` + `video_head_modulation.bias` (from DMD
    `time_embedding.safetensors`): kept strictly in **FP32** (exact match to `moss_dit::TimeEmbeddingFp32`).
  - `video_embedder`, `text_embedder.proj`, `final_linear_video`, modulation weights, and all RMSNorm weights:
    unquantized BF16 / FP32.
  - Also supports `--profile all_int8` (~5.1 GiB) and `--profile bf16` (~9.5 GiB reference).

Merges `lodestones/MOSS-Image-Base-8-steps-dmd` (`lora.safetensors`) in FP32 before rotation & quantization,
and bundles `dataspace.safetensors` + `config.json` + `manifest.json` (with SHA-256 digests).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from safetensors import safe_open

if __package__:
    from .quant_mlx import (
        build_hadamard_matrix_np,
        make_hadamard_signs_np,
        resolve_hadamard_block_size,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from quant_mlx import (  # type: ignore[import-not-found,no-redef]
        build_hadamard_matrix_np,
        make_hadamard_signs_np,
        resolve_hadamard_block_size,
    )

DMD_ALIASES: dict[str, str] = {
    "base8": "lodestones/MOSS-Image-Base-8-steps-dmd",
    "base-8": "lodestones/MOSS-Image-Base-8-steps-dmd",
    "sft8": "lodestones/MOSS-Image-SFT-8-steps-dmd",
    "sft-8": "lodestones/MOSS-Image-SFT-8-steps-dmd",
}

_DOT_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "base_model.model.",
    "transformer.",
)
_LORA_SUFFIXES = (
    (".lora_down.weight", "down"),
    (".lora_up.weight", "up"),
    (".lora_A.weight", "down"),
    (".lora_B.weight", "up"),
    (".lora_A", "down"),
    (".lora_B", "up"),
    (".lora.down.weight", "down"),
    (".lora.up.weight", "up"),
    (".alpha", "alpha"),
    (".diff", "diff"),
    (".diff_b", "diff_b"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_hf_snapshot(spec: str, allow_patterns: list[str] | None = None) -> Path:
    p = Path(spec).expanduser()
    if p.is_dir():
        return p.resolve()
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    snap_root = hub_dir / ("models--" + spec.replace("/", "--")) / "snapshots"
    if snap_root.is_dir():
        snaps = sorted(snap_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
        for snap in snaps:
            if allow_patterns is None or (snap / "transformer" / "config.json").is_file() or (
                snap / "lora.safetensors"
            ).is_file():
                return snap.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(spec, allow_patterns=allow_patterns)).resolve()


def _resolve_transformer_dir(base_spec: str) -> Path:
    root = _resolve_hf_snapshot(base_spec, allow_patterns=["transformer/*"])
    if (root / "transformer" / "config.json").is_file():
        return root / "transformer"
    if (root / "config.json").is_file():
        return root
    raise FileNotFoundError(f"Could not find MOSS transformer config.json under {root}")


def _resolve_dmd_dir(dmd_spec: str) -> Path:
    spec = DMD_ALIASES.get(dmd_spec.strip().lower(), dmd_spec.strip())
    return _resolve_hf_snapshot(
        spec,
        allow_patterns=["lora.safetensors", "time_embedding.safetensors", "dataspace.safetensors"],
    )


def _strip_prefix(name: str) -> str:
    for pref in _DOT_PREFIXES:
        if name.startswith(pref):
            return name[len(pref) :]
    return name


def _index_lora(lora_path: Path) -> dict[str, dict[str, str]]:
    """Index LoRA tensor keys by canonical MOSS module path without loading tensors into RAM."""
    grouped: dict[str, dict[str, str]] = {}
    with safe_open(str(lora_path), framework="numpy") as f:
        for k in list(f.keys()):
            matched_suf = None
            matched_part = ""
            for suf, part in _LORA_SUFFIXES:
                if k.endswith(suf) and (matched_suf is None or len(suf) > len(matched_suf)):
                    matched_suf = suf
                    matched_part = part
            if matched_suf is None:
                continue
            mod_name = _strip_prefix(k[: -len(matched_suf)])
            grouped.setdefault(mod_name, {})[matched_part] = k
    return grouped


def _quantize_mlx_gpu(
    w_f32: mx.array,
    *,
    bits: int,
    group_size: int = 64,
    hadamard_mod_path: str | None = None,
    hadamard_block: int = 256,
    hadamard_seed: int = 202606,
    h_cache: dict[int, mx.array],
) -> tuple[mx.array, mx.array, mx.array, int]:
    """Symmetric signed per-group RTN quantization on MLX GPU packed into exact MLX affine uint32.

    Matches `quant_mlx.py::quantize_tensor_rtn_np` + `pack_seft_to_mlx` identically:
      u = q + zero_off, scales = fp16(peak / qmax), biases = -zero_off * scales.
    """
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    if cols % group_size != 0:
        raise ValueError(f"cols={cols} must be divisible by group_size={group_size}")

    eff_b = 0
    w = w_f32
    if hadamard_mod_path is not None and hadamard_block > 0:
        eff_b = resolve_hadamard_block_size(cols, hadamard_block)
        if eff_b not in h_cache:
            h_cache[eff_b] = mx.array(build_hadamard_matrix_np(eff_b), dtype=mx.float32)
        signs = mx.array(make_hadamard_signs_np(hadamard_mod_path, cols, seed=hadamard_seed), dtype=mx.float32)
        w = ((w * signs).reshape(rows, cols // eff_b, eff_b) @ h_cache[eff_b]).reshape(rows, cols)

    qmax = (1 << (bits - 1)) - 1  # 7 for INT4, 127 for INT8
    zero_off = 1 << (bits - 1)  # 8 for INT4, 128 for INT8
    ng = cols // group_size
    wg = w.reshape(rows, ng, group_size)
    peak = mx.max(mx.abs(wg), axis=-1, keepdims=True)
    scales_fp16 = mx.maximum(peak / float(qmax), 1e-7).astype(mx.float16)
    scales_f32 = scales_fp16.astype(mx.float32)
    q = mx.clip(mx.round(wg / scales_f32), -float(qmax), float(qmax)).astype(mx.int32)
    u = (q + zero_off).astype(mx.uint32).reshape(rows, cols)

    per_u32 = 32 // bits
    u_blk = u.reshape(rows, cols // per_u32, per_u32)
    shifts = mx.arange(0, 32, bits, dtype=mx.uint32)[None, None, :]
    packed = mx.sum(mx.left_shift(u_blk, shifts), axis=-1).astype(mx.uint32)

    scales_out = scales_fp16.squeeze(-1)
    biases_out = (mx.array(-float(zero_off), dtype=mx.float32) * scales_out.astype(mx.float32)).astype(mx.float16)
    mx.eval(packed, scales_out, biases_out)
    return packed, scales_out, biases_out, eff_b


def resolve_dit_linear_plan(
    mod_path: str,
    *,
    num_layers: int = 42,
    boundary_layers: int = 3,
    profile: str = "p2_hadamard",
) -> tuple[int, bool]:
    """Return `(bits, use_hadamard)` for a MOSS DiT 2D linear weight (`16`, `8`, or `4`)."""
    if profile == "bf16":
        return 16, False

    # Always keep small/sensitive I/O & modulation projections unquantized
    if mod_path in (
        "video_embedder",
        "text_embedder.proj",
        "final_linear_video",
        "shared_block_modulation",
        "video_head_modulation",
        "time_embedding.0",
        "time_embedding.2",
    ):
        return 16, False

    if mod_path.startswith("text_embedder.blocks."):
        return 8, False

    if mod_path.startswith("layers."):
        parts = mod_path.split(".")
        if len(parts) == 4 and parts[2] == "proj" and parts[1].isdigit():
            idx = int(parts[1])
            proj_name = parts[3]
            if profile == "all_int8":
                return 8, False
            is_boundary = idx < boundary_layers or idx >= (num_layers - boundary_layers)
            if is_boundary:
                return 8, False
            if proj_name in ("q", "k", "v", "o"):
                return 8, False
            if proj_name in ("ffn_up_gate", "ffn_down"):
                return 4, (profile == "p2_hadamard")
    return 16, False


def export_dit_mlx(
    *,
    base_spec: str,
    out_dir: str | Path,
    dmd_spec: str | None = "base8",
    lora_strength: float = 1.0,
    profile: str = "p2_hadamard",
    boundary_layers: int = 3,
    group_size: int = 64,
    hadamard_block: int = 256,
    hadamard_seed: int = 202606,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if profile not in ("p2_hadamard", "p2_rtn", "all_int8", "bf16"):
        raise ValueError(f"Unknown profile={profile!r}")

    tf_dir = _resolve_transformer_dir(base_spec)
    cfg = json.loads((tf_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg.get("num_layers", 42))

    # Locate base transformer safetensors shards
    idx_path = tf_dir / "diffusion_pytorch_model.safetensors.index.json"
    if idx_path.is_file():
        wmap: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, fn in wmap.items():
            shard_to_keys.setdefault(fn, []).append(k)
        shards = [(tf_dir / fn, ks) for fn, ks in sorted(shard_to_keys.items())]
    else:
        single = tf_dir / "diffusion_pytorch_model.safetensors"
        if not single.is_file():
            cands = sorted(tf_dir.glob("*.safetensors"))
            if not cands:
                raise FileNotFoundError(f"No .safetensors files in {tf_dir}")
            single = cands[0]
        with safe_open(str(single), framework="numpy") as f:
            shards = [(single, list(f.keys()))]

    # Optional 8-step DMD bundle (LoRA + FP32 time_embedding + dataspace)
    dmd_dir: Path | None = None
    lora_path: Path | None = None
    lora_index: dict[str, dict[str, str]] = {}
    lora_tensors: dict[str, mx.array] = {}
    time_emb_fp32: dict[str, mx.array] = {}
    dataspace_src: Path | None = None

    if dmd_spec and dmd_spec.lower() not in ("none", "off"):
        dmd_dir = _resolve_dmd_dir(dmd_spec)
        cand_lora = dmd_dir / "lora.safetensors"
        if cand_lora.is_file():
            lora_path = cand_lora
            lora_index = _index_lora(lora_path)
            # Load lora.safetensors once (~1.1 GiB FP32)
            lora_tensors = mx.load(str(lora_path), format="safetensors")
        cand_te = dmd_dir / "time_embedding.safetensors"
        if cand_te.is_file():
            raw_te = mx.load(str(cand_te), format="safetensors")
            for k, v in raw_te.items():
                time_emb_fp32[_strip_prefix(k)] = v.astype(mx.float32)
        cand_ds = dmd_dir / "dataspace.safetensors"
        if cand_ds.is_file():
            dataspace_src = cand_ds

    out_weights: dict[str, mx.array] = {}
    module_bits: dict[str, int] = {}
    hadamard_modules: list[str] = []
    counts = {"bf16_or_fp32": 0, "int8": 0, "int4_hadamard": 0, "int4_rtn": 0}
    lora_merged = 0
    h_cache: dict[int, mx.array] = {}

    # Track any fused qkv LoRAs if present
    used_lora_mods: set[str] = set()

    for shard_idx, (shard_path, keys) in enumerate(shards):
        print(
            f"[export_dit_mlx] Processing shard {shard_idx + 1}/{len(shards)}: {shard_path.name} ({len(keys)} tensors)...",
            flush=True,
        )
        shard_sd = mx.load(str(shard_path), format="safetensors")
        for raw_k in keys:
            k = _strip_prefix(raw_k)
            if k == "rope.bands":
                continue  # derived FP32 constant in runtime

            arr = shard_sd[raw_k]

            # Replace DMD FP32 time_embedding & modulation biases verbatim
            if k in time_emb_fp32:
                out_weights[k] = time_emb_fp32[k]
                mx.eval(out_weights[k])
                counts["bf16_or_fp32"] += 1
                continue

            # Check if this is a 2D Linear weight eligible for LoRA merge and/or quantization
            if k.endswith(".weight") and arr.ndim == 2:
                mod_path = k[: -len(".weight")]
                w_f32: mx.array | None = None

                # Apply direct LoRA if present
                if mod_path in lora_index:
                    parts = lora_index[mod_path]
                    w_f32 = arr.astype(mx.float32)
                    if "up" in parts and "down" in parts:
                        up = lora_tensors[parts["up"]].astype(mx.float32)
                        down = lora_tensors[parts["down"]].astype(mx.float32)
                        rank = int(down.shape[0])
                        alpha = float(lora_tensors[parts["alpha"]].item()) if "alpha" in parts else float(rank)
                        scale = float(lora_strength) * (alpha / max(rank, 1))
                        w_f32 = w_f32 + (up @ down) * scale
                    elif "diff" in parts:
                        w_f32 = w_f32 + lora_tensors[parts["diff"]].astype(mx.float32) * float(lora_strength)
                    used_lora_mods.add(mod_path)
                    lora_merged += 1

                # Apply fused qkv LoRA slice if LoRA uses layers.i.proj.qkv
                parts_split = mod_path.split(".")
                if (
                    len(parts_split) == 4
                    and parts_split[0] == "layers"
                    and parts_split[2] == "proj"
                    and parts_split[3] in ("q", "k", "v")
                ):
                    qkv_mod = f"layers.{parts_split[1]}.proj.qkv"
                    if qkv_mod in lora_index:
                        qkv_parts = lora_index[qkv_mod]
                        if w_f32 is None:
                            w_f32 = arr.astype(mx.float32)
                        up = lora_tensors[qkv_parts["up"]].astype(mx.float32)
                        down = lora_tensors[qkv_parts["down"]].astype(mx.float32)
                        rank = int(down.shape[0])
                        alpha = (
                            float(lora_tensors[qkv_parts["alpha"]].item()) if "alpha" in qkv_parts else float(rank)
                        )
                        scale = float(lora_strength) * (alpha / max(rank, 1))
                        d = int(arr.shape[0])
                        off = {"q": 0, "k": d, "v": 2 * d}[parts_split[3]]
                        w_f32 = w_f32 + (up[off : off + d, :] @ down) * scale
                        used_lora_mods.add(qkv_mod)
                        lora_merged += 1

                bits, use_had = resolve_dit_linear_plan(
                    mod_path,
                    num_layers=num_layers,
                    boundary_layers=boundary_layers,
                    profile=profile,
                )
                if bits in (4, 8):
                    if w_f32 is None:
                        w_f32 = arr.astype(mx.float32)
                    packed, scales, biases, eff_b = _quantize_mlx_gpu(
                        w_f32,
                        bits=bits,
                        group_size=group_size,
                        hadamard_mod_path=mod_path if use_had else None,
                        hadamard_block=hadamard_block if use_had else 0,
                        hadamard_seed=hadamard_seed,
                        h_cache=h_cache,
                    )
                    out_weights[f"{mod_path}.weight"] = packed
                    out_weights[f"{mod_path}.scales"] = scales
                    out_weights[f"{mod_path}.biases"] = biases
                    module_bits[mod_path] = bits
                    if use_had and eff_b > 0:
                        hadamard_modules.append(mod_path)
                        counts["int4_hadamard"] += 1
                    elif bits == 4:
                        counts["int4_rtn"] += 1
                    else:
                        counts["int8"] += 1
                else:
                    # Keep time_embedding & modulation weights in FP32 when DMD time_embedding is folded!
                    if time_emb_fp32 and mod_path in (
                        "time_embedding.0",
                        "time_embedding.2",
                        "shared_block_modulation",
                        "video_head_modulation",
                    ):
                        t_out = w_f32 if w_f32 is not None else arr.astype(mx.float32)
                    else:
                        t_out = (w_f32 if w_f32 is not None else arr).astype(mx.bfloat16)
                    mx.eval(t_out)
                    out_weights[k] = t_out
                    counts["bf16_or_fp32"] += 1
                continue

            # 1D biases / norms
            if k.endswith(".bias") and k[: -len(".bias")] in lora_index:
                parts = lora_index[k[: -len(".bias")]]
                if "diff_b" in parts:
                    arr = arr.astype(mx.float32) + lora_tensors[parts["diff_b"]].astype(mx.float32) * float(
                        lora_strength
                    )
            if "norm" in k or (time_emb_fp32 and k.startswith(("time_embedding.", "shared_block_modulation.", "video_head_modulation."))):
                t_out = arr.astype(mx.float32)
            else:
                t_out = arr.astype(mx.bfloat16)
            mx.eval(t_out)
            out_weights[k] = t_out
            counts["bf16_or_fp32"] += 1

        del shard_sd
        gc.collect()
        mx.clear_cache()

    # Add any DMD time_embedding tensors that weren't already present in base shards
    for k, v in time_emb_fp32.items():
        if k not in out_weights:
            out_weights[k] = v

    unmatched_lora = sorted(set(lora_index.keys()) - used_lora_mods)
    if unmatched_lora:
        raise RuntimeError(f"Unmatched DMD LoRA modules ({len(unmatched_lora)}): {unmatched_lora[:8]}")

    del lora_tensors
    gc.collect()
    mx.clear_cache()

    # Atomic write to output directory
    out_path = Path(out_dir).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_path.name}_tmp_", dir=str(out_path.parent)))
    try:
        model_file = tmp_dir / "model.safetensors"
        mx.save_safetensors(str(model_file), out_weights)

        files_sha: dict[str, str] = {"model.safetensors": _sha256_file(model_file)}
        has_dataspace = False
        if dataspace_src is not None and dataspace_src.is_file():
            dst_ds = tmp_dir / "dataspace.safetensors"
            shutil.copy2(dataspace_src, dst_ds)
            files_sha["dataspace.safetensors"] = _sha256_file(dst_ds)
            has_dataspace = True

        # Save model config
        (tmp_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        weight_bytes = model_file.stat().st_size
        manifest: dict[str, Any] = {
            "format": "moss-dit-mlx-v1",
            "source_base": str(base_spec),
            "source_dmd": str(dmd_spec) if dmd_dir is not None else None,
            "lora_merged_modules": lora_merged,
            "lora_strength": float(lora_strength),
            "dmd_time_embedding_fp32": bool(time_emb_fp32),
            "has_dataspace": has_dataspace,
            "dit_config": cfg,
            "quantization": {
                "profile": profile,
                "boundary_layers": int(boundary_layers),
                "group_size": int(group_size),
                "hadamard_block": int(hadamard_block) if hadamard_modules else 0,
                "hadamard_seed": int(hadamard_seed) if hadamard_modules else 0,
                "module_bits": module_bits,
                "hadamard_modules": sorted(hadamard_modules),
                "counts": counts,
                "weight_bytes": int(weight_bytes),
                "weight_gib": round(weight_bytes / (1024.0**3), 4),
            },
            "files": files_sha,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        (tmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        if out_path.exists():
            shutil.rmtree(out_path)
        tmp_dir.rename(out_path)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Export MOSS-Image DiT + base8 DMD LoRA to Apple Silicon MLX P2 (~3.8 GiB)")
    p.add_argument("--base", default="OpenMOSS-Team/MOSS-Image-Base", help="Base MOSS-Image repo or local path")
    p.add_argument(
        "--dmd",
        default="base8",
        help="8-step DMD bundle dir, repo ID, alias ('base8'/'sft8'), or 'none' to skip DMD fusion",
    )
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument(
        "--profile",
        default="p2_hadamard",
        choices=["p2_hadamard", "p2_rtn", "all_int8", "bf16"],
        help="p2_hadamard (~3.86 GiB, recommended) | p2_rtn | all_int8 (~5.1 GiB) | bf16 (~9.5 GiB)",
    )
    p.add_argument("--boundary-layers", type=int, default=3, help="First K and last K layers kept in 8-bit (default 3 -> 6 boundary layers)")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--hadamard-block", type=int, default=256)
    p.add_argument("--hadamard-seed", type=int, default=202606)
    p.add_argument("-o", "--output", required=True, help="Output MLX DiT bundle directory")
    a = p.parse_args()

    manifest = export_dit_mlx(
        base_spec=a.base,
        out_dir=a.output,
        dmd_spec=a.dmd,
        lora_strength=a.lora_strength,
        profile=a.profile,
        boundary_layers=a.boundary_layers,
        group_size=a.group_size,
        hadamard_block=a.hadamard_block,
        hadamard_seed=a.hadamard_seed,
    )
    print(json.dumps(manifest["quantization"], indent=2))
    print(
        f"EXPORT_DIT_MLX_DONE: {a.output} ({manifest['quantization']['weight_gib']:.4f} GiB, "
        f"lora_merged={manifest['lora_merged_modules']}, elapsed={manifest['elapsed_seconds']}s)"
    )


if __name__ == "__main__":
    main()
