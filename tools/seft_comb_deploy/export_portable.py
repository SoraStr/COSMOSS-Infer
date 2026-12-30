"""Unified Portable Exporter for SEFT-COMB v8.2 Text Encoders.

Exports a trained Colab `v8.2` / `v6.5` delta checkpoint (`config.json` + `best_delta.safetensors`)
+ `Qwen/Qwen3.5-2B` base weights into ready-to-distribute deployment targets:

  1. `cpp_sub1g` / `cpp_int8` / `cpp_bf16`
       Single-file native `mossimage.cpp` `.safetensors` (`--te v82_lite.safetensors`, 0-Python C++20/CUDA!).
  2. `pt_sub1g` / `pt_bf16`
       Standalone PyTorch / ComfyUI bundle directory (`<1 GiB` GPU VRAM on CUDA/CPU/MPS, CPU-mmap INT8 embed,
       ZERO dependency on `tools/seft_comb` or HuggingFace downloads at runtime!).
  3. `mlx_sub1g`
       Apple Silicon MLX `<1 GiB` Metal GPU bundle (requires macOS + `mlx`).
  4. `openvino`
       Intel / AMD CPU & iGPU OpenVINO IR bundle (`.xml/.bin` compressed via OpenVINO / NNCF when installed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as torch_load_safetensors
from safetensors.torch import save_file as torch_save_safetensors

if __package__:
    from .export_cpp_te import (
        export_cpp_safetensors,
        load_base_qwen_text_torch,
        merge_delta_torch,
        quantize_embed_int8,
        resolve_hf_model_dir,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_cpp_te import (  # type: ignore[import-not-found,no-redef]
        export_cpp_safetensors,
        load_base_qwen_text_torch,
        merge_delta_torch,
        quantize_embed_int8,
        resolve_hf_model_dir,
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Exact randomized Walsh-Hadamard block transform (block=256) matching `quant_mlx.py` & `quantize_seft.py`
def _fwht_last_dim_torch(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[-1]
    y = x.float().reshape(-1, b)
    h = 1
    while h < b:
        y = y.reshape(-1, b // (2 * h), 2, h)
        a = y[:, :, 0, :]
        c = y[:, :, 1, :]
        y = torch.stack((a + c, a - c), dim=2).reshape(-1, b)
        h *= 2
    return (y * (b**-0.5)).reshape_as(x)


def _hadamard_signs(mod_path: str, cols: int, seed: int = 202606) -> torch.Tensor:
    h = hashlib.blake2b(f"{seed}:{mod_path}".encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(h, "little"))
    return torch.from_numpy(rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=cols))


def _hadamard_transform_weight(w: torch.Tensor, mod_path: str, block_size: int = 256, seed: int = 202606) -> torch.Tensor:
    rows, cols = w.shape
    signs = _hadamard_signs(mod_path, cols, seed=seed).to(device=w.device)
    y = (w.float() * signs[None, :]).reshape(rows, cols // block_size, block_size)
    return _fwht_last_dim_torch(y).reshape(rows, cols)


def _quantize_group_sym(w: torch.Tensor, group_size: int, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric signed per-group quantization (`bits=4` packed uint8 `[N, K//2]`, `bits=8` int8 `[N, K]`)."""
    qmax = (1 << (bits - 1)) - 1
    n, k = w.shape
    ng = k // group_size
    wg = w.float().reshape(n, ng, group_size)
    peak = wg.abs().amax(dim=-1, keepdim=True)
    sc_f16 = (peak / float(qmax)).clamp_min(1e-7).to(torch.float16)
    q = torch.round(wg / sc_f16.float()).clamp(-qmax, qmax).to(torch.int8)
    if bits == 8:
        return q.reshape(n, k).contiguous(), sc_f16.squeeze(-1).contiguous()
    u = (q.to(torch.int16) + 8).to(torch.uint8).reshape(n, k)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return packed, sc_f16.squeeze(-1).contiguous()


def _pt_module_bits(mod: str, sub1g: bool) -> tuple[int, bool]:
    """Return `(bits, use_hadamard)` for a 2D linear module in portable PyTorch `pt_sub1g` / `pt_bf16`."""
    if not sub1g:
        return 16, False
    if mod.startswith("readout.") or mod.endswith((".linear_attn.in_proj_a", ".linear_attn.in_proj_b")):
        return 16, False
    if (
        mod.startswith(("pyramid_tap.", "interleaved_bridges."))
        or ".self_attn." in mod
        or (mod.startswith("head_blocks.") and ".ffn." not in mod)
    ):
        return 8, False
    # GDN projections + Backbone MLPs + Bidir FFNs -> Hadamard-256 W4 (matches verified sub1g champion!)
    return 4, True


def export_pytorch_portable(
    *,
    arm_dir: str | Path,
    output_dir: str | Path,
    base_model: str | Path = "auto",
    sub1g: bool = True,
    group_size: int = 64,
    hadamard_block: int = 256,
    hadamard_seed: int = 202606,
    empty_negative_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export standalone PyTorch / ComfyUI `<1 GiB` bundle (zero dependency on HF or training code)."""
    arm_path = Path(arm_dir).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_doc = json.loads((arm_path / "config.json").read_text(encoding="utf-8"))
    enc_cfg = dict(cfg_doc.get("encoder", cfg_doc))
    if str(base_model) == "auto":
        base_model = "Qwen/Qwen3.5-2B" if enc_cfg.get("backbone") == "qwen35_2b" else "Qwen/Qwen3.5-0.8B"
    base_dir = resolve_hf_model_dir(str(base_model))

    keep_layers = int(enc_cfg.get("keep_layers", 24))
    base_w, text_cfg = load_base_qwen_text_torch(base_dir, keep_layers=keep_layers)
    delta_w = torch_load_safetensors(str(arm_path / "best_delta.safetensors"), device="cpu")
    merged, merge_stats = merge_delta_torch(base_w, delta_w, enc_cfg)
    del base_w, delta_w

    files_sha: dict[str, str] = {}

    # 1. CPU-mmap embed table (`embed_table.safetensors`) -> 0 GiB GPU VRAM!
    emb = merged.pop("backbone.embed_tokens.weight")
    embed_file = out_dir / "embed_table.safetensors"
    if sub1g:
        q_emb, sc_emb = quantize_embed_int8(emb, group_size=group_size)
        emb_sd = {"weight": q_emb, "scales": sc_emb}
        emb_bits = 8
    else:
        emb_sd = {"weight": emb.to(torch.bfloat16).contiguous()}
        emb_bits = 16
    with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".safetensors", delete=False) as tf:
        tmp_e = Path(tf.name)
    try:
        torch_save_safetensors(emb_sd, str(tmp_e))
        os.replace(tmp_e, embed_file)
    except Exception:
        tmp_e.unlink(missing_ok=True)
        raise
    files_sha[embed_file.name] = _sha256(embed_file)
    embed_bytes = embed_file.stat().st_size
    del emb, emb_sd

    # 2. Quantize / convert GPU model tensors
    out_tensors: dict[str, torch.Tensor] = {}
    module_bits: dict[str, int] = {}
    hadamard_modules: list[str] = []
    counts = {"bf16": 0, "int8": 0, "int4": 0}
    gpu_bytes = 0

    for k in sorted(merged.keys()):
        v = merged.pop(k)
        is_lin = k.endswith(".weight") and v.ndim == 2 and k != "readout.role_emb.weight"
        if is_lin:
            mod = k[: -len(".weight")]
            bits, use_had = _pt_module_bits(mod, sub1g=sub1g)
            if bits in (4, 8) and v.shape[1] % group_size == 0:
                w_work = v.float()
                if use_had and v.shape[1] % hadamard_block == 0:
                    w_work = _hadamard_transform_weight(w_work, mod, block_size=hadamard_block, seed=hadamard_seed)
                    hadamard_modules.append(mod)
                q, sc = _quantize_group_sym(w_work, group_size=group_size, bits=bits)
                out_tensors[f"{mod}.qweight"] = q
                out_tensors[f"{mod}.scales"] = sc
                module_bits[mod] = bits
                counts[f"int{bits}"] += 1
                gpu_bytes += q.numel() * q.element_size() + sc.numel() * sc.element_size()
                continue
            counts["bf16"] += 1
            t = v.to(torch.bfloat16).contiguous()
            out_tensors[k] = t
            gpu_bytes += t.numel() * t.element_size()
            continue

        is_f32 = k.endswith((".A_log", ".dt_bias", "role_mean", "role_scale", ".tap_logits", ".attn_gate", ".ffn_gate", ".pyramid_gate")) or (
            not k.startswith("backbone.") and "norm" in k and k.endswith(".weight")
        )
        t = v.float().contiguous() if is_f32 else v.to(torch.bfloat16).contiguous()
        out_tensors[k] = t
        gpu_bytes += t.numel() * t.element_size()

    model_file = out_dir / "model.safetensors"
    with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".safetensors", delete=False) as tf:
        tmp_m = Path(tf.name)
    try:
        torch_save_safetensors(out_tensors, str(tmp_m))
        os.replace(tmp_m, model_file)
    except Exception:
        tmp_m.unlink(missing_ok=True)
        raise
    files_sha[model_file.name] = _sha256(model_file)

    tok_src = Path(tokenizer_path).expanduser().resolve() if tokenizer_path else (base_dir / "tokenizer.json")
    if tok_src.is_file():
        dst_tok = out_dir / "tokenizer.json"
        if dst_tok.exists():
            dst_tok.unlink()
        shutil.copyfile(tok_src, dst_tok)
        files_sha[dst_tok.name] = _sha256(dst_tok)

    if empty_negative_path is not None:
        emp_src = Path(empty_negative_path).expanduser().resolve()
        if emp_src.is_file():
            dst_emp = out_dir / "empty_negative.safetensors"
            if dst_emp.exists():
                dst_emp.unlink()
            shutil.copyfile(emp_src, dst_emp)
            files_sha[dst_emp.name] = _sha256(dst_emp)

    manifest = {
        "format": "seft-comb-pt-v1",
        "text_config": text_cfg,
        "encoder": enc_cfg,
        "merge": merge_stats,
        "cpu_embed": {
            "file": embed_file.name,
            "bits": emb_bits,
            "group_size": group_size,
            "vocab_size": int(text_cfg["vocab_size"]),
            "dims": int(text_cfg["hidden_size"]),
            "bytes": embed_bytes,
            "mb": round(embed_bytes / (1024 * 1024), 2),
        },
        "quantization": {
            "profile": "pt_sub1g" if sub1g else "pt_bf16",
            "group_size": group_size,
            "hadamard_block": hadamard_block if hadamard_modules else 0,
            "hadamard_seed": hadamard_seed if hadamard_modules else 0,
            "module_bits": module_bits,
            "hadamard_modules": sorted(hadamard_modules),
            "counts": counts,
            "gpu_weight_bytes": gpu_bytes,
            "gpu_weight_gib": round(gpu_bytes / (1024**3), 4),
        },
        "files": files_sha,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def export_openvino_bundle(
    *,
    arm_dir: str | Path,
    output_dir: str | Path,
    base_model: str | Path = "auto",
    weight_format: str = "int8",
    empty_negative_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export standalone OpenVINO IR (`encoder.xml/.bin` + CPU-mmap `embed_table.safetensors`) for Intel/AMD CPU/iGPU."""
    try:
        import openvino as ov
    except ImportError as exc:
        raise RuntimeError(
            "OpenVINO is not installed in this environment. Install it on the target machine with:\n"
            "  pip install openvino nncf\n"
            "and re-run with `--format openvino`."
        ) from exc

    out_dir = Path(output_dir).expanduser().resolve()
    pt_tmp = out_dir / "_pt_bf16_staging"
    try:
        manifest = export_pytorch_portable(
            arm_dir=arm_dir,
            output_dir=pt_tmp,
            base_model=base_model,
            sub1g=False,
            empty_negative_path=empty_negative_path,
            tokenizer_path=tokenizer_path,
        )
        # Import standalone PyTorch encoder (no training-code dependency)
        import sys

        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from tools.comfyui_moss_v82.lite_encoder import StandaloneV82Model

        model = StandaloneV82Model.from_bundle(pt_tmp, device="cpu", dtype=torch.float32)
        model.eval()

        class _TraceWrapper(torch.nn.Module):
            def __init__(self, inner: StandaloneV82Model):
                super().__init__()
                self.inner = inner

            def forward(self, inputs_embeds: torch.Tensor, role_ids: torch.Tensor) -> torch.Tensor:
                return self.inner.forward_from_embeds(inputs_embeds, role_ids)

        wrapper = _TraceWrapper(model).eval()
        dim = int(manifest["text_config"]["hidden_size"])
        ex_emb = torch.zeros((1, 16, dim), dtype=torch.float32)
        ex_roles = torch.tensor([[1, 2, 3, 0, 0, 0, 0, 0, 0, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)

        ov_model = ov.convert_model(
            wrapper,
            example_input=(ex_emb, ex_roles),
            input=[("inputs_embeds", [-1, -1, dim], ov.Type.f32), ("role_ids", [-1, -1], ov.Type.i64)],
        )
        if weight_format in ("int8", "int4"):
            try:
                import nncf

                mode = (
                    nncf.CompressWeightsMode.INT4_ASYM
                    if weight_format == "int4"
                    else nncf.CompressWeightsMode.INT8_SYM
                )
                ov_model = nncf.compress_weights(ov_model, mode=mode)
            except ImportError:
                pass

        out_dir.mkdir(parents=True, exist_ok=True)
        ir_xml = out_dir / "encoder.xml"
        ov.save_model(ov_model, str(ir_xml))

        # Copy embed_table (quantized INT8 for low RAM!), tokenizer, empty_negative
        emb_raw = torch_load_safetensors(str(pt_tmp / "embed_table.safetensors"), device="cpu")["weight"]
        q_emb, sc_emb = quantize_embed_int8(emb_raw, group_size=64)
        torch_save_safetensors({"weight": q_emb, "scales": sc_emb}, str(out_dir / "embed_table.safetensors"))
        for fn in ("tokenizer.json", "empty_negative.safetensors"):
            src = pt_tmp / fn
            if src.is_file():
                shutil.copyfile(src, out_dir / fn)

        ov_manifest = {
            "format": "seft-comb-openvino-v1",
            "ir_xml": "encoder.xml",
            "weight_format": weight_format,
            "text_config": manifest["text_config"],
            "encoder": manifest["encoder"],
            "cpu_embed": {
                "file": "embed_table.safetensors",
                "bits": 8,
                "group_size": 64,
                "vocab_size": int(manifest["text_config"]["vocab_size"]),
                "dims": dim,
            },
        }
        (out_dir / "manifest.json").write_text(json.dumps(ov_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return ov_manifest
    finally:
        if pt_tmp.exists():
            shutil.rmtree(pt_tmp, ignore_errors=True)


COSMOSS_DEFAULT_DIT = {
    "8step_nvfp4": "cosmoss-dit-8step-rtx50-nvfp4.safetensors",
    "8step_int4": "cosmoss-dit-8step-int4.safetensors",
    "8step_int8": "cosmoss-dit-8step-int8.safetensors",
    "base_nvfp4": "cosmoss-dit-base-rtx50-nvfp4.safetensors",
    "base_int4": "cosmoss-dit-base-int4.safetensors",
    "base_int8": "cosmoss-dit-base-int8.safetensors",
}


def write_cosmoss_manifest(
    bundle_dir: str | Path,
    *,
    name: str = "COSMOSS",
    version: str = "1.0.0",
    tokenizer: str = "tokenizer.json",
    vae: str = "vae.safetensors",
    text_encoder: str = "cosmoss-te-2b-w4a8.safetensors",
    dit: dict[str, str] | None = None,
    dmd8: dict[str, Any] | None = None,
    base_defaults: dict[str, Any] | None = None,
    cartridges_dir: str = "cartridges",
    only_existing: bool = False,
) -> dict[str, Any]:
    """Write a `cosmoss-bundle-v1` `cosmoss.json` turnkey manifest into `bundle_dir`."""
    bdir = Path(bundle_dir).expanduser().resolve()
    bdir.mkdir(parents=True, exist_ok=True)

    dit_map = dict(COSMOSS_DEFAULT_DIT if dit is None else dit)
    if only_existing:
        dit_map = {k: v for k, v in dit_map.items() if (bdir / v).is_file()}

    dmd8_cfg = {
        "time_embedding": "time_embedding.safetensors",
        "dataspace": "dataspace.safetensors",
        "steps": 8,
        "cfg": 1.0,
        "baked_lora": True,
    }
    if dmd8 is not None:
        dmd8_cfg.update(dmd8)

    base_cfg = {
        "steps": 20,
        "cfg": 3.0,
    }
    if base_defaults is not None:
        base_cfg.update(base_defaults)

    doc: dict[str, Any] = {
        "format": "cosmoss-bundle-v1",
        "name": name,
        "version": version,
        "tokenizer": tokenizer,
        "vae": vae,
        "text_encoder": text_encoder,
        "dit": dit_map,
        "dmd8": dmd8_cfg,
        "base_defaults": base_cfg,
        "cartridges_dir": cartridges_dir,
    }
    out_p = bdir / "cosmoss.json"
    out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Unified COSMOSS-TE 2B portable exporter (C++ / PyTorch / MLX / OpenVINO)")
    p.add_argument("--arm-dir", required=True, help="Trained COSMOSS-TE 2B dir with config.json + best_delta.safetensors")
    p.add_argument("-o", "--output", required=True, help="Output file (for cpp_*) or bundle directory")
    p.add_argument(
        "--format",
        choices=["cpp_sub1g", "cpp_int8", "cpp_bf16", "pt_sub1g", "pt_bf16", "mlx_sub1g", "openvino"],
        required=True,
    )
    p.add_argument("--base-model", default="auto", help="Local Qwen3.5-2B dir or 'auto'")
    p.add_argument("--empty-negative", help="Optional empty_negative.safetensors")
    p.add_argument("--tokenizer", help="Optional explicit tokenizer.json")
    p.add_argument("--ov-weight-format", choices=["fp16", "int8", "int4"], default="int8")
    p.add_argument(
        "--write-cosmoss-json",
        action="store_true",
        help="Also emit a turnkey cosmoss-bundle-v1 cosmoss.json manifest",
    )
    p.add_argument(
        "--cosmoss-dir",
        default=None,
        help="Directory for cosmoss.json when --write-cosmoss-json is set (defaults to output dir / parent dir)",
    )
    a = p.parse_args(argv)

    if a.format.startswith("cpp_"):
        prec = a.format[len("cpp_") :]
        rep = export_cpp_safetensors(
            arm_dir=a.arm_dir, output_file=a.output, base_model=a.base_model, precision=prec
        )
    elif a.format in ("pt_sub1g", "pt_bf16"):
        rep = export_pytorch_portable(
            arm_dir=a.arm_dir,
            output_dir=a.output,
            base_model=a.base_model,
            sub1g=(a.format == "pt_sub1g"),
            empty_negative_path=a.empty_negative,
            tokenizer_path=a.tokenizer,
        )
    elif a.format == "mlx_sub1g":
        from .export_mlx import export_bundle

        rep = export_bundle(
            base_model=a.base_model,
            arm_dir=a.arm_dir,
            output_dir=a.output,
            quantize="hadamard_rtn",
            mixed_precision="attn_bridge_int8",
            hadamard_block=256,
            cpu_embed=True,
            empty_negative_path=a.empty_negative,
            tokenizer_path=a.tokenizer,
        )
    else:
        rep = export_openvino_bundle(
            arm_dir=a.arm_dir,
            output_dir=a.output,
            base_model=a.base_model,
            weight_format=a.ov_weight_format,
            empty_negative_path=a.empty_negative,
            tokenizer_path=a.tokenizer,
        )

    if a.write_cosmoss_json:
        out_p = Path(a.output).expanduser().resolve()
        c_dir = Path(a.cosmoss_dir).expanduser().resolve() if a.cosmoss_dir else (
            out_p.parent if a.format.startswith("cpp_") else out_p
        )
        te_name = out_p.name if a.format.startswith("cpp_") else "cosmoss-te-2b-w4a8.safetensors"
        write_cosmoss_manifest(c_dir, text_encoder=te_name)
        rep["cosmoss_json"] = str(c_dir / "cosmoss.json")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
