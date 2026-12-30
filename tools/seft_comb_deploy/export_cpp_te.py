"""Export COSMOSS-TE 2B (Qwen3.5-2B + Interleaved Anti-Causal Bridges + Multi-Layer Pyramid + 4L Bidir + Readout)
into a single self-contained native `mossimage.cpp` safetensors file (`--te cosmoss-te-2b-w4a8.safetensors`).

Pure PyTorch + NumPy + safetensors (works identically on Linux, Windows, and macOS with zero MLX dependency).

Supported `--precision` modes:
  - `sub1g` (default, recommended):
      * GDN (`in_proj_qkv`, `in_proj_z`, `out_proj`), backbone MLPs, and bidir head FFNs:
        W4A8 ConvRot256 (group=16, OCP E4M3FN `weight_s_rel` + F32 `weight_s_channel`,
        bit-exact to `src/kernels/quant/w4a8_decode.cu` + `src/kernels/quant/rotate_quantize.cu`).
      * Full-Attention (`q/k/v/o_proj`), 5 Interleaved Anti-Causal Bridges, `pyramid_tap.proj`,
        and Bidir Head Attention (`qkv`, `o_proj`):
        INT8 ConvRot256 (per-row F32 `weight_scale`, bit-exact to `src/weights/quant/quant_codec.cpp`).
      * `in_proj_a`, `in_proj_b`, and `readout.*`: exact BF16.
      * `backbone.embed_tokens`: host CPU-mmap per-group symmetric INT8 (`group=64`, FP16 scales) -> 0 GiB GPU VRAM.
      * Total GPU weights: ~0.98 GiB (~1.48 GiB on disk; < 350 MiB peak GPU workspace when layer-streamed!).
  - `int8`:
      * All eligible backbone/bridge/pyramid/bidir linears in INT8 ConvRot256; `in_proj_a/b` & `readout.*` in BF16;
        CPU-mmap INT8 `embed_tokens`. (~1.55 GiB GPU weights, ~2.05 GiB disk).
  - `bf16`:
      * Full BF16 weights + F32 head norms/gates/priors + CPU-mmap BF16 `embed_tokens` (~4.1 GiB disk, reference math).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as torch_load_safetensors
from safetensors.torch import save_file as torch_save_safetensors

# ---------------------------------------------------------------------------
# Bit-Exact ConvRot256 + OCP E4M3FN + W4A8 Packing (matches C++ quant_codec.cpp & w4a8_decode.cu)
# ---------------------------------------------------------------------------

_H256_CACHE: torch.Tensor | None = None


def convrot256_matrix(device: torch.device | str = "cpu") -> torch.Tensor:
    """Regular (non-Sylvester) H256 = kron^4(H4) / 16.0 matching `mi::quant::hadamard_sign(256, i, j) / 16`."""
    global _H256_CACHE
    if _H256_CACHE is None:
        h4 = torch.tensor(
            [
                [1.0, 1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        )
        h = h4
        for _ in range(3):
            h = torch.kron(h, h4)
        _H256_CACHE = (h / 16.0).contiguous()
    return _H256_CACHE.to(device=device)


def rotate_convrot256(w: torch.Tensor) -> torch.Tensor:
    """Apply right-hand ConvRot256 per 256-column group: out = w @ H256 (in FP32)."""
    n, k = w.shape
    if k % 256 != 0:
        raise ValueError(f"ConvRot256 requires K % 256 == 0, got shape {(n, k)}")
    h256 = convrot256_matrix(w.device)
    return torch.matmul(w.float().reshape(n, k // 256, 256), h256).reshape(n, k)


def float_to_e4m3fn_u8(x: torch.Tensor) -> torch.Tensor:
    """Convert non-negative finite FP32 tensor to OCP FP8 E4M3FN raw uint8 bytes (exact match to w4a8_decode.cu)."""
    x_clamped = x.float().clamp(0.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        return x_clamped.to(torch.float8_e4m3fn).view(torch.uint8)
    # Pure-math fallback if torch build lacks float8_e4m3fn
    arr = x_clamped.cpu().numpy().astype(np.float32)
    out = np.zeros(arr.shape, dtype=np.uint8)
    flat = arr.ravel()
    oflat = out.ravel()
    # Build exact 127-entry non-negative E4M3 lookup table (codes 0..126; 127 is NaN)
    lut = np.empty(127, dtype=np.float32)
    for code in range(127):
        e = (code >> 3) & 0xF
        m = code & 0x7
        lut[code] = (m * (2.0**-9)) if e == 0 else ((1.0 + m / 8.0) * (2.0 ** (e - 7)))
    idx = np.searchsorted(lut, flat)
    idx = np.clip(idx, 0, 126)
    prev = np.maximum(idx - 1, 0)
    pick_prev = np.abs(flat - lut[prev]) < np.abs(flat - lut[idx])
    oflat[:] = np.where(pick_prev, prev, idx).astype(np.uint8)
    return torch.from_numpy(out).to(device=x.device)


def e4m3fn_u8_to_float(u8: torch.Tensor) -> torch.Tensor:
    """Exact mirror of `w4a8_decode.cu::e4m3`."""
    if hasattr(torch, "float8_e4m3fn"):
        return u8.view(torch.float8_e4m3fn).float()
    v = u8.to(torch.int32)
    e = (v >> 3) & 0xF
    m = v & 0x7
    sub = m.float() * (2.0**-9)
    norm = (1.0 + m.float() / 8.0) * torch.pow(2.0, (e - 7).float())
    mag = torch.where(e == 0, sub, norm)
    return torch.where((v & 0x80) != 0, -mag, mag)


def quantize_int8_convrot256(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(q_i8 [N, K], scale_f32 [N])` matching `mi::quant::quantize_convrot_rows`."""
    w_rot = rotate_convrot256(w)
    amax = w_rot.abs().amax(dim=-1)
    scale = (amax * (1.0 / 127.0)).clamp_min(1e-30)
    q = torch.round(w_rot / scale[:, None]).clamp(-128.0, 127.0).to(torch.int8)
    return q.contiguous(), scale.float().contiguous()


def quantize_w4a8_convrot256(w: torch.Tensor, group_size: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(packed_u8 [N, K//2], s_rel_u8 [N, K//group], s_channel_f32 [N])`
    matching `mi::kernels::quant::decode_grouped_int8` (bits=4, uniform levels `code - 8`) bit-for-bit!
    """
    n, k = w.shape
    if k % 256 != 0 or k % group_size != 0:
        raise ValueError(f"W4A8 ConvRot256 requires K % 256 == 0 and K % {group_size} == 0, got {(n, k)}")
    w_rot = rotate_convrot256(w)
    amax_row = w_rot.abs().amax(dim=-1)
    s_channel = (amax_row * (1.0 / 127.0)).clamp_min(1e-30)  # [N]
    w_norm = w_rot / s_channel[:, None]  # [-127, 127]

    ng = k // group_size
    wg = w_norm.reshape(n, ng, group_size)
    amax_g = wg.abs().amax(dim=-1)  # [N, ng]
    s_rel_u8 = float_to_e4m3fn_u8((amax_g / 7.0).clamp_min(2.0**-9))  # [N, ng] uint8
    s_rel_f = e4m3fn_u8_to_float(s_rel_u8).clamp_min(2.0**-9)  # [N, ng] fp32

    # Signed symmetric levels [-7, 7] encoded as code = level + 8 in [1, 15]
    q4 = torch.round(wg / s_rel_f[:, :, None]).clamp(-7.0, 7.0).to(torch.int32)
    codes = (q4 + 8).reshape(n, k).to(torch.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, s_rel_u8.contiguous(), s_channel.float().contiguous()


def quantize_embed_int8(w: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group INT8 embed table (`q_i8 [V, D]`, `scales_f16 [V, D//g]`) for CPU-mmap lookup."""
    v, d = w.shape
    ng = d // group_size
    wg = w.float().reshape(v, ng, group_size)
    peak = wg.abs().amax(dim=-1, keepdim=True)
    sc_f16 = (peak / 127.0).clamp_min(1e-7).to(torch.float16)
    q = torch.round(wg / sc_f16.float()).clamp(-127.0, 127.0).to(torch.int8)
    return q.reshape(v, d).contiguous(), sc_f16.squeeze(-1).contiguous()


# ---------------------------------------------------------------------------
# Checkpoint Loading & LoRA Merging (Pure PyTorch, Zero MLX Dependency)
# ---------------------------------------------------------------------------


def resolve_hf_model_dir(model_path_or_repo: str) -> Path:
    p = Path(model_path_or_repo).expanduser()
    if p.is_dir():
        return p.resolve()
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    repo_dir = hub_dir / ("models--" + model_path_or_repo.replace("/", "--")) / "snapshots"
    if repo_dir.is_dir():
        snaps = sorted(repo_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
        for snap in snaps:
            if (snap / "config.json").is_file():
                return snap.resolve()
    raise FileNotFoundError(
        f"Base model not found at {model_path_or_repo} or in HF cache {hub_dir}. "
        f"Download Qwen/Qwen3.5-2B first or pass --base-model <local_dir>."
    )


def load_base_qwen_text_torch(base_dir: Path, keep_layers: int = 24) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    raw_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = dict(raw_cfg.get("text_config", raw_cfg))
    eff_layers = min(int(text_cfg["num_hidden_layers"]), int(keep_layers))
    text_cfg["num_hidden_layers"] = eff_layers
    if isinstance(text_cfg.get("layer_types"), list):
        text_cfg["layer_types"] = list(text_cfg["layer_types"][:eff_layers])

    idx_path = base_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(
            {base_dir / fn for k, fn in wm.items() if not k.startswith(("model.visual.", "vision_tower.", "mtp."))}
        )
    else:
        single = base_dir / "model.safetensors"
        shards = [single] if single.is_file() else sorted(base_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {base_dir}")

    weights: dict[str, torch.Tensor] = {}
    for sf in shards:
        sd = torch_load_safetensors(str(sf), device="cpu")
        for raw_k, v in sd.items():
            if raw_k.startswith(("model.visual.", "vision_tower.", "mtp.")):
                continue
            for pref in ("model.language_model.", "language_model.", "backbone."):
                if raw_k.startswith(pref):
                    sub = raw_k[len(pref) :]
                    break
            else:
                sub = raw_k
            if sub == "lm_head.weight":
                continue
            if sub.startswith("layers.") and int(sub.split(".")[1]) >= eff_layers:
                continue
            weights[f"backbone.{sub}"] = v
        del sd
    return weights, text_cfg


def merge_delta_torch(
    base_weights: dict[str, torch.Tensor],
    delta_weights: dict[str, torch.Tensor],
    encoder_cfg: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Merge Colab `best_delta.safetensors` (LoRA + unfrozen backbone + bridges + pyramid + head + readout)."""
    merged = dict(base_weights)
    clean_delta = {k.replace("._orig_mod.", "."): v for k, v in delta_weights.items()}

    lora_rank = int(encoder_cfg.get("lora_rank", 32))
    lora_alpha = float(encoder_cfg.get("lora_alpha", 64.0))
    scaling = lora_alpha / max(lora_rank, 1)

    lora_prefixes = sorted(
        {k[: -len(".lora_a")] for k in clean_delta if k.endswith(".lora_a")}
        | {k[: -len(".lora_b")] for k in clean_delta if k.endswith(".lora_b")}
    )

    lora_merged = 0
    for pref in lora_prefixes:
        ka, kb = f"{pref}.lora_a", f"{pref}.lora_b"
        if ka not in clean_delta or kb not in clean_delta:
            raise ValueError(f"Incomplete LoRA pair for {pref}")
        wk = f"{pref}.weight"
        if wk not in merged:
            alt = f"{pref}.base.weight"
            if alt in clean_delta:
                merged[wk] = clean_delta[alt]
            else:
                raise KeyError(f"Missing base weight for LoRA module {wk}")
        w_sum = merged[wk].float() + (clean_delta[kb].float() @ clean_delta[ka].float()) * scaling
        merged[wk] = w_sum.to(torch.bfloat16) if wk.startswith("backbone.") else w_sum
        lora_merged += 1

    overridden = 0
    for k, v in clean_delta.items():
        if k.endswith((".lora_a", ".lora_b")):
            continue
        if ".base." in k:
            plain = k.replace(".base.", ".")
            if plain in merged:
                continue
            k = plain
        merged[k] = v
        overridden += 1

    return merged, {"lora_merged": lora_merged, "delta_tensors_applied": overridden}


def _module_precision(mod: str, precision: str) -> str:
    """Resolve storage kind ('bf16', 'int8', 'w4a8') for a 2D linear module in native C++ SEFT-COMB."""
    if precision == "bf16":
        return "bf16"
    # Always keep tiny GDN scalar gates and 4096-d MOSS readout in exact BF16
    if mod.endswith((".linear_attn.in_proj_a", ".linear_attn.in_proj_b")) or mod.startswith("readout."):
        return "bf16"
    if precision == "int8":
        return "int8"
    # `sub1g`: preserve Full-Attn, Anti-Causal Bridges, Pyramid Tap, and Bidir Attention in INT8 ConvRot256;
    # compress GDN projections, Backbone MLPs, and Bidir FFNs to W4A8 ConvRot256!
    if (
        mod.startswith(("pyramid_tap.", "interleaved_bridges."))
        or ".self_attn." in mod
        or (mod.startswith("head_blocks.") and ".ffn." not in mod)
    ):
        return "int8"
    return "w4a8"


def _is_linear_weight(k: str, t: torch.Tensor) -> bool:
    if not k.endswith(".weight") or t.ndim != 2:
        return False
    return k not in ("backbone.embed_tokens.weight", "readout.role_emb.weight")


def export_cpp_safetensors(
    *,
    arm_dir: str | Path,
    output_file: str | Path,
    base_model: str | Path = "auto",
    precision: str = "sub1g",
    w4a8_group_size: int = 16,
    embed_group_size: int = 64,
) -> dict[str, Any]:
    """Export a merged single-file native `mossimage.cpp` COSMOSS-TE 2B `.safetensors` file."""
    if precision not in ("bf16", "int8", "sub1g"):
        raise ValueError(f"Unknown precision={precision!r}; expected 'bf16', 'int8', or 'sub1g'")

    arm_path = Path(arm_dir).expanduser().resolve()
    out_path = Path(output_file).expanduser().resolve()
    cfg_doc = json.loads((arm_path / "config.json").read_text(encoding="utf-8"))
    enc_cfg = dict(cfg_doc.get("encoder", cfg_doc))
    if enc_cfg.get("arm") != "v6_interleaved_bidir4" or enc_cfg.get("backbone") != "qwen35_2b":
        raise ValueError(
            f"Native C++ COSMOSS-TE 2B exporter expects arm='v6_interleaved_bidir4' & backbone='qwen35_2b', "
            f"got arm={enc_cfg.get('arm')!r}, backbone={enc_cfg.get('backbone')!r}"
        )

    if str(base_model) == "auto":
        base_model = "Qwen/Qwen3.5-2B"
    base_dir = resolve_hf_model_dir(str(base_model))

    keep_layers = int(enc_cfg.get("keep_layers", 24))
    base_w, text_cfg = load_base_qwen_text_torch(base_dir, keep_layers=keep_layers)
    delta_w = torch_load_safetensors(str(arm_path / "best_delta.safetensors"), device="cpu")
    merged, merge_stats = merge_delta_torch(base_w, delta_w, enc_cfg)
    del base_w, delta_w

    out_tensors: dict[str, torch.Tensor] = {}
    embed_bits = 16 if precision == "bf16" else 8
    counts = {"bf16": 0, "int8": 0, "w4a8": 0}
    gpu_bytes = 0
    embed_bytes = 0

    # 1. Embed tokens (kept CPU-mmap in C++ SeftCombEncoder!)
    emb = merged.pop("backbone.embed_tokens.weight")
    if embed_bits == 16:
        t = emb.to(torch.bfloat16).contiguous()
        out_tensors["backbone.embed_tokens.weight"] = t
        embed_bytes = t.numel() * t.element_size()
    else:
        q_emb, sc_emb = quantize_embed_int8(emb, group_size=embed_group_size)
        out_tensors["backbone.embed_tokens.weight"] = q_emb
        out_tensors["backbone.embed_tokens.scales"] = sc_emb
        embed_bytes = q_emb.numel() * q_emb.element_size() + sc_emb.numel() * sc_emb.element_size()
    del emb

    # 2. All remaining tensors
    for k in sorted(merged.keys()):
        v = merged.pop(k)
        if _is_linear_weight(k, v):
            mod = k[: -len(".weight")]
            kind = _module_precision(mod, precision)
            counts[kind] += 1
            if kind == "bf16":
                t = v.to(torch.bfloat16).contiguous()
                out_tensors[k] = t
                gpu_bytes += t.numel() * t.element_size()
            elif kind == "int8":
                q, sc = quantize_int8_convrot256(v)
                out_tensors[f"{mod}.weight"] = q
                out_tensors[f"{mod}.weight_scale"] = sc
                gpu_bytes += q.numel() * q.element_size() + sc.numel() * sc.element_size()
            else:
                packed, s_rel, s_ch = quantize_w4a8_convrot256(v, group_size=w4a8_group_size)
                out_tensors[f"{mod}.weight"] = packed
                out_tensors[f"{mod}.weight_s_rel"] = s_rel
                out_tensors[f"{mod}.weight_s_channel"] = s_ch
                gpu_bytes += (
                    packed.numel() * packed.element_size()
                    + s_rel.numel() * s_rel.element_size()
                    + s_ch.numel() * s_ch.element_size()
                )
            continue

        # Head F32 priors, gates, tap logits, and RMSNorm weights stay F32; backbone norms/A_log/dt_bias/conv1d & biases BF16
        is_head_f32 = (not k.startswith("backbone.")) and (
            k.endswith((".attn_gate", ".ffn_gate", ".pyramid_gate", ".tap_logits", "role_mean", "role_scale"))
            or ("norm" in k and k.endswith(".weight"))
        )
        t = v.float().contiguous() if is_head_f32 else v.to(torch.bfloat16).contiguous()
        out_tensors[k] = t
        gpu_bytes += t.numel() * t.element_size()

    bridge_dim = int(enc_cfg.get("interleaved_bridge_dim", 0)) or (int(enc_cfg["dim"]) // 2)
    bridge_heads = max(1, int(enc_cfg["heads"]) // 2)
    cpp_cfg = {
        "arch": "seft_comb_v6_2b",
        "vocab_size": int(text_cfg["vocab_size"]),
        "dim": int(text_cfg["hidden_size"]),
        "intermediate_size": int(text_cfg["intermediate_size"]),
        "num_layers": int(text_cfg["num_hidden_layers"]),
        "num_heads": int(text_cfg["num_attention_heads"]),
        "num_kv_heads": int(text_cfg["num_key_value_heads"]),
        "head_dim": int(text_cfg["head_dim"]),
        "linear_num_k_heads": int(text_cfg["linear_num_key_heads"]),
        "linear_num_v_heads": int(text_cfg["linear_num_value_heads"]),
        "linear_head_dim": int(text_cfg["linear_value_head_dim"]),
        "conv_kernel": int(text_cfg["linear_conv_kernel_dim"]),
        "bridge_dim": bridge_dim,
        "bridge_heads": bridge_heads,
        "interleaved_layers": [int(i) for i in enc_cfg.get("interleaved_layers", [3, 7, 11, 15, 19])],
        "pyramid_taps": [int(i) for i in enc_cfg.get("pyramid_taps", [3, 7, 11, 15, 19])],
        "bidir_depth": int(enc_cfg.get("bidir_depth", 4)),
        "bidir_heads": int(enc_cfg.get("heads", 16)),
        "bidir_mlp_dim": int(enc_cfg.get("mlp_dim", 5120)),
        "readout_hidden": int(enc_cfg.get("readout_hidden", 3072)),
        "out_dim": int(enc_cfg.get("out_dim", 4096)),
        "embed_bits": embed_bits,
        "embed_group_size": embed_group_size,
        "w4a8_group_size": w4a8_group_size,
        "precision": precision,
    }
    metadata = {
        "mossinfer_te_arch": "seft_comb_v6_2b",
        "mossinfer_te_config": json.dumps(cpp_cfg, sort_keys=True),
        "mossinfer_te_source_arm": str(arm_path.name),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_path.parent, suffix=".safetensors", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        torch_save_safetensors(out_tensors, str(tmp_p), metadata=metadata)
        os.replace(tmp_p, out_path)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise

    disk_bytes = out_path.stat().st_size
    return {
        "output": str(out_path),
        "precision": precision,
        "merge": merge_stats,
        "linear_counts": counts,
        "gpu_weight_gib": round(gpu_bytes / (1024**3), 4),
        "cpu_embed_gib": round(embed_bytes / (1024**3), 4),
        "disk_gib": round(disk_bytes / (1024**3), 4),
        "config": cpp_cfg,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Export COSMOSS-TE 2B checkpoint to native mossimage.cpp single-file safetensors")
    p.add_argument("--arm-dir", required=True, help="Trained COSMOSS-TE 2B dir with config.json + best_delta.safetensors")
    p.add_argument("-o", "--output", required=True, help="Output .safetensors path (pass to `moss-infer generate --te`, e.g. cosmoss-te-2b-w4a8.safetensors)")
    p.add_argument("--base-model", default="auto", help="Local Qwen3.5-2B dir or 'auto' (searches HF cache)")
    p.add_argument("--precision", choices=["sub1g", "int8", "bf16"], default="sub1g")
    p.add_argument("--w4a8-group", type=int, default=16)
    p.add_argument("--embed-group", type=int, default=64)
    a = p.parse_args(argv)

    rep = export_cpp_safetensors(
        arm_dir=a.arm_dir,
        output_file=a.output,
        base_model=a.base_model,
        precision=a.precision,
        w4a8_group_size=a.w4a8_group,
        embed_group_size=a.embed_group,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
