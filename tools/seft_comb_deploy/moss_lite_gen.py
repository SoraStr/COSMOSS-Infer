#!/usr/bin/env python3
"""One-click launcher for MOSS-Image 5.1 GiB Lite Stack (SEFT-COMB v8.2 + P2 DiT + 8-step DMD).

Supports BOTH deployment modes seamlessly:
  1. Native C++ 0-Python text encoder (`--te-cpp v82_cpp_sub1g.safetensors`):
       Directly invokes `moss-infer generate --te <v82_cpp.safetensors> ...` in one zero-overhead process.
  2. External portable `<1 GiB` text encoder (`--te-bundle <pt_sub1g | openvino | mlx_sub1g>`):
       Encodes prompt (+ optional negative) into BF16 `[S, 4096]` conditioning `.safetensors`
       (auto-releasing encoder GPU memory BEFORE `moss-infer` starts!) and launches
       `moss-infer generate --te none --conditioning <pair.safetensors> ...`.

Examples:
  # Native C++ single-file v8.2 + Blackwell P2 NVFP4 8-step DMD (~5.1 GiB total GPU VRAM)
  python tools/seft_comb_deploy/moss_lite_gen.py \\
      --moss-bin ./build/moss-infer \\
      --model ./MOSS-Image-Base \\
      --dit ./dit_p2_releases/moss_base_dmd8_p2_nvfp4.safetensors \\
      --distill ./base8 \\
      --te-cpp ./v82_cpp_sub1g.safetensors \\
      --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶" \\
      -o out.png

  # Portable PyTorch/OpenVINO/MLX <1 GiB encoder -> moss-infer generate --conditioning
  python tools/seft_comb_deploy/moss_lite_gen.py \\
      --moss-bin ./build/moss-infer \\
      --model ./MOSS-Image-Base \\
      --dit ./dit_p2_releases/moss_base_dmd8_p2_int4.safetensors \\
      --distill ./base8 \\
      --te-bundle ./v82_pt_sub1g \\
      --prompt "A red ceramic mug on the left of a blue glass vase" \\
      -o out.png
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _detect_bundle_kind(bundle_dir: Path) -> str:
    manifest_p = bundle_dir / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Bundle directory missing manifest.json: {bundle_dir}")
    fmt = json.loads(manifest_p.read_text(encoding="utf-8")).get("format", "")
    if fmt == "seft-comb-mlx-v1":
        return "mlx"
    if fmt == "seft-comb-openvino-v1":
        return "openvino"
    if fmt == "seft-comb-pt-v1":
        return "pytorch"
    raise ValueError(f"Unsupported bundle format in {manifest_p}: {fmt!r}")


def _encode_external(
    bundle_dir: Path,
    prompt: str,
    negative: str,
    need_negative: bool,
    device: str,
    out_safetensors: Path,
) -> float:
    t0 = time.perf_counter()
    kind = _detect_bundle_kind(bundle_dir)
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    if kind == "mlx":
        import mlx.core as mx

        from tools.seft_comb_deploy.mlx_encoder import SeftCombMLXEncoder
        from tools.seft_comb_deploy.run_local import export_conditioning_pair

        enc = SeftCombMLXEncoder(bundle_dir)
        pos, neg = enc.encode_pair(prompt, negative)
        export_conditioning_pair(out_safetensors, pos, neg, prompt=prompt)
        del enc, pos, neg
        gc.collect()
        mx.clear_cache()
    else:
        import torch
        from safetensors.torch import save_file as torch_save_safetensors

        from tools.comfyui_moss_v82.lite_encoder import MOSSLiteV82Encoder

        eff_dev = "openvino:CPU" if (kind == "openvino" and device == "auto") else device
        enc = MOSSLiteV82Encoder(bundle_dir, device=eff_dev)
        pos = enc.encode(prompt)[0].to(dtype=torch.bfloat16, device="cpu").contiguous()
        tensors = {"positive": pos}
        if need_negative:
            neg = enc.encode(negative)[0].to(dtype=torch.bfloat16, device="cpu").contiguous()
            tensors["negative"] = neg
        out_safetensors.parent.mkdir(parents=True, exist_ok=True)
        torch_save_safetensors(tensors, str(out_safetensors))
        del enc, tensors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return time.perf_counter() - t0


def _infer_tier(dit_path: Path | None, explicit_tier: str | None) -> str:
    if explicit_tier and explicit_tier != "auto":
        return explicit_tier
    if dit_path is not None:
        name = dit_path.name.lower()
        if "nvfp4" in name or "int4" in name or "w4" in name:
            return "turbo"
    return "high"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="One-click launcher for MOSS-Image 5.1 GiB Lite Stack")
    p.add_argument("--moss-bin", type=Path, default=Path("moss-infer"), help="Path to compiled `moss-infer` binary")
    p.add_argument("--model", type=Path, required=True, help="MOSS-Image bundle dir (configs + tokenizer + VAE)")
    p.add_argument("--dit", type=Path, help="Single-file DiT (.safetensors P2 NVFP4 / INT4 / INT8 or .gguf)")
    p.add_argument("--vae", type=Path, help="Optional standalone FLUX.2 VAE .safetensors")
    p.add_argument("--distill", type=Path, help="Optional 8-step DMD distill dir (e.g. lodestones/MOSS-Image-Base-8-steps-dmd)")
    te_grp = p.add_mutually_exclusive_group(required=True)
    te_grp.add_argument("--te-cpp", type=Path, help="Native C++ single-file SEFT-COMB v8.2 .safetensors (0-Python path)")
    te_grp.add_argument("--te-bundle", type=Path, help="Portable <1 GiB bundle dir (pt_sub1g / openvino / mlx_sub1g)")
    p.add_argument("--device", default="auto", help="Encoder device for --te-bundle (auto|cuda|cpu|mps|openvino:CPU|openvino:GPU)")
    p.add_argument("--prompt", required=True, help="Prompt text")
    p.add_argument("--negative", default="", help="Negative prompt (used when --cfg != 1.0)")
    p.add_argument("-o", "--output", type=Path, required=True, help="Output PNG path")
    p.add_argument("--size", default="1024x1024", help="Output WxH (default 1024x1024)")
    p.add_argument("--steps", type=int, default=None, help="Sampling steps (auto: 8 with --distill, else 20)")
    p.add_argument("--cfg", type=float, default=None, help="CFG scale (auto: 1.0 with --distill, else 3.0)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tier", choices=["auto", "reference", "high", "turbo"], default="auto")
    p.add_argument("--mode", choices=["min_memory", "balanced", "max_speed"], default="balanced")
    p.add_argument("--vram-budget", type=float, default=None, help="Optional explicit VRAM budget in GiB")
    p.add_argument("--save-conditioning", type=Path, default=None, help="Optional path to keep exported conditioning .safetensors")
    p.add_argument("--dry-run", action="store_true", help="Print resolved moss-infer command without executing it")
    a = p.parse_args(argv)

    tier = _infer_tier(a.dit, a.tier)
    steps = a.steps if a.steps is not None else (8 if a.distill else 20)
    cfg = a.cfg if a.cfg is not None else (1.0 if a.distill else 3.0)

    cmd = [
        str(a.moss_bin),
        "generate",
        "--model",
        str(a.model),
        "--tier",
        tier,
        "--mode",
        a.mode,
        "--size",
        a.size,
        "--steps",
        str(steps),
        "--cfg",
        str(cfg),
        "--seed",
        str(a.seed),
        "-o",
        str(a.output),
    ]
    if a.dit:
        cmd += ["--dit", str(a.dit)]
    if a.vae:
        cmd += ["--vae", str(a.vae)]
    if a.distill:
        cmd += ["--distill", str(a.distill)]
    if a.vram_budget is not None:
        cmd += ["--vram-budget", str(a.vram_budget)]

    tmp_cond: Path | None = None
    try:
        if a.te_cpp is not None:
            cmd += ["--te", str(a.te_cpp), "--prompt", a.prompt]
            if cfg != 1.0 and a.negative:
                cmd += ["--negative", a.negative]
        else:
            assert a.te_bundle is not None
            if a.save_conditioning is not None:
                cond_path = a.save_conditioning.expanduser().resolve()
            else:
                with tempfile.NamedTemporaryFile(prefix="moss_v82_cond_", suffix=".safetensors", delete=False) as tf:
                    tmp_cond = Path(tf.name)
                cond_path = tmp_cond
            if not a.dry_run:
                dt = _encode_external(
                    a.te_bundle.expanduser().resolve(),
                    a.prompt,
                    a.negative,
                    need_negative=(cfg != 1.0),
                    device=a.device,
                    out_safetensors=cond_path,
                )
                print(f"[v8.2 encoder] encoded conditioning -> {cond_path} in {dt:.2f}s", flush=True)
            cmd += ["--te", "none", "--conditioning", str(cond_path), "--prompt", a.prompt]

        print("Running:", " ".join(cmd), flush=True)
        if a.dry_run:
            return
        subprocess.run(cmd, check=True)
    finally:
        if tmp_cond is not None and tmp_cond.exists():
            tmp_cond.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
