#!/usr/bin/env python3
"""End-to-End Apple Silicon MLX MOSS-Image 4.8 GiB Lite Generator (v8.2 TE + P2 DiT DMD8 + Flux2 VAE).

Peak unified GPU memory: ~4.0 GiB (loads TE <1 GiB -> encodes -> clears -> loads P2 DiT ~3.86 GiB -> 8 steps
DataSpace CFG=1 -> clears -> loads Flux2 VAE ~170 MB -> decodes -> PNG). Zero PyTorch / diffusers / Pillow!

Example:
  python tools/seft_comb_deploy/mlx_generate.py \\
      --te ./releases/v82-2b-canon-dmd8-mlx-sub1g-cpuemb \\
      --dit ./releases/moss-dit-base-dmd8-mlx-p2 \\
      --prompt "一只戴着复古飞行员护目镜的橘猫坐在霓虹雨夜的东京街角咖啡馆窗边，暖黄色台灯，电影级景深" \\
      --size 1024x1024 --seed 42 -o out_mlx.png
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import mlx.core as mx

if __package__:
    from .mlx_dit import (
        Flux2VaeDecoderMLX,
        MOSSImageTransformerMLX,
        load_dataspace_mlx,
        sample_dataspace_mlx,
        save_rgb_png,
    )
    from .mlx_encoder import SeftCombMLXEncoder
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from seft_comb_deploy.mlx_dit import (  # type: ignore[import-not-found,no-redef]
        Flux2VaeDecoderMLX,
        MOSSImageTransformerMLX,
        load_dataspace_mlx,
        sample_dataspace_mlx,
        save_rgb_png,
    )
    from seft_comb_deploy.mlx_encoder import SeftCombMLXEncoder  # type: ignore[import-not-found,no-redef]


def _parse_size(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected WxH (e.g. 1024x1024), got {spec!r}")
    w, h = int(parts[0]), int(parts[1])
    if w % 16 != 0 or h % 16 != 0 or w < 64 or h < 64:
        raise ValueError(f"Width and height must be >= 64 and multiples of 16, got {w}x{h}")
    return w, h


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end Apple Silicon MLX MOSS-Image Lite Generator")
    p.add_argument("--te", required=True, help="SEFT-COMB v8.2/v6.5 MLX <1 GiB text encoder bundle dir")
    p.add_argument("--dit", required=True, help="MLX P2 DiT bundle dir (from export_dit_mlx.py)")
    p.add_argument("--vae", default="", help="Optional Flux2 VAE decoder path (auto-discovers HF cache if omitted)")
    p.add_argument("--dataspace", default="", help="Optional dataspace.safetensors override (defaults to <dit>/dataspace.safetensors)")
    p.add_argument("--prompt", required=True, help="Prompt string (ZH / EN / mixed)")
    p.add_argument("--size", default="1024x1024", help="Output WxH (default 1024x1024)")
    p.add_argument("--steps", type=int, default=8, help="DataSpace steps (default 8)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-o", "--output", required=True, help="Output PNG path")
    a = p.parse_args()

    width, height = _parse_size(a.size)
    dit_dir = Path(a.dit).expanduser().resolve()
    ds_path = Path(a.dataspace).expanduser().resolve() if a.dataspace else (dit_dir / "dataspace.safetensors")
    if not ds_path.is_file():
        raise FileNotFoundError(f"Missing dataspace.safetensors at {ds_path}")
    vae_path = Path(a.vae).expanduser().resolve() if a.vae else Flux2VaeDecoderMLX.auto_discover_vae_path()

    t_all = time.perf_counter()

    # Stage 1: Text Encoding (<1 GiB GPU)
    t0 = time.perf_counter()
    te = SeftCombMLXEncoder(a.te)
    cond = te.encode(a.prompt)
    mx.eval(cond)
    t_te = time.perf_counter() - t0
    print(f"[1/3 TE ] encoded {tuple(cond.shape)} in {t_te:.2f}s (peak={mx.get_peak_memory()/(1024**3):.2f} GiB)", flush=True)
    del te
    gc.collect()
    mx.clear_cache()

    # Stage 2: MLX P2 DiT + 8-Step DataSpace Sampling (~3.86 GiB GPU)
    t1 = time.perf_counter()
    dit, manifest = MOSSImageTransformerMLX.from_bundle(dit_dir)
    q_mat, step_codes = load_dataspace_mlx(ds_path)
    t_dit_load = time.perf_counter() - t1

    t2 = time.perf_counter()

    def _log_step(step: int, total: int, code: float) -> None:
        print(f"  step {step}/{total} (t={code:.1f}) elapsed={time.perf_counter() - t2:.2f}s", flush=True)

    latents = sample_dataspace_mlx(
        dit,
        cond,
        q_mat,
        step_codes,
        height=height,
        width=width,
        seed=a.seed,
        steps=a.steps,
        on_step=_log_step,
    )
    t_sample = time.perf_counter() - t2
    peak_dit = mx.get_peak_memory() / (1024**3)
    print(
        f"[2/3 DiT] {manifest['quantization']['profile']} load={t_dit_load:.2f}s sample({a.steps}st)={t_sample:.2f}s "
        f"(peak={peak_dit:.2f} GiB)",
        flush=True,
    )
    del dit, cond, q_mat
    gc.collect()
    mx.clear_cache()

    # Stage 3: Flux2 VAE Decode (~170 MB) -> PNG
    t3 = time.perf_counter()
    vae = Flux2VaeDecoderMLX.from_file(vae_path)
    rgb = vae.decode_to_rgb8(latents)
    out_file = save_rgb_png(rgb, a.output)
    t_vae = time.perf_counter() - t3
    print(
        f"[3/3 VAE] decoded {width}x{height} in {t_vae:.2f}s -> {out_file} "
        f"(total={time.perf_counter() - t_all:.2f}s, overall_peak={mx.get_peak_memory()/(1024**3):.2f} GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
