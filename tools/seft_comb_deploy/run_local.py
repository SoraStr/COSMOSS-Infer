"""Local Apple Silicon Inference, Conditioning Export, Image Generation & Benchmarking CLI.

Drop-in replacement for `Liquid-H6-MLX/liquid_run.py`:
  - Exports exact `mossimage.cpp` `conditioning_import` safetensors (`positive`, `negative`, BF16 [S, 4096])
    compatible with `tools/vision_ref/sample_conditioning.py --conditioning-pair` and `moss-server`.
  - Optionally renders real images directly on Apple Silicon via `moss_image_mlx.MOSSImagePipeline`
    with ZERO Qwen-9B text encoder loaded (`assert pipe.text_encoder is None`).
  - Benchmarks load time, encoding latency (ms), GPU memory (GiB), and on-disk footprint vs Liquid-H6-MLX.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import mlx.core as mx

from .mlx_encoder import SeftCombMLXEncoder

LIQUID_H6_BASELINE = {
    "disk_gib": 1.431,
    "load_s": 1.117,
    "encode_ms_mean": 7.5,
    "active_gib": 0.977,
    "peak_gib": 1.111,
}

BENCHMARK_PROMPTS = [
    "A red ceramic mug on the left of a blue glass vase on a wooden table.",
    "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶，放在深色木桌上，背景为白色墙壁。",
    "夜晚的石巷，暖黄色的路灯，蓝色自行车靠在砖墙边。",
]


def default_generator_dir(value: str | Path | None = None) -> Path:
    if value:
        return Path(value).expanduser().resolve()
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    base = hub / "models--VisualInference--MOSS-Image-SFT-MLX-8bit" / "snapshots"
    if base.is_dir():
        candidates = [p for p in sorted(base.glob("*")) if (p / "transformer/config.json").is_file()]
        if candidates:
            return candidates[-1]
    raise FileNotFoundError(
        "Pass --generator pointing to a MOSS-Image MLX directory containing transformer/ and vae/"
    )


def export_conditioning_pair(
    out_path: Path,
    positive: mx.array,
    negative: mx.array,
    *,
    json_path: Path | None = None,
    prompt: str = "",
    meta: dict | None = None,
) -> dict:
    """Save exact MOSS-Image `conditioning_import` safetensors pair (`positive`, `negative` BF16 [S, 4096])."""
    pos_2d = positive[0] if positive.ndim == 3 else positive
    neg_2d = negative[0] if negative.ndim == 3 else negative
    pos_2d = pos_2d.astype(mx.bfloat16)
    neg_2d = neg_2d.astype(mx.bfloat16)
    mx.eval(pos_2d, neg_2d)

    for name, t in (("positive", pos_2d), ("negative", neg_2d)):
        if t.ndim != 2 or t.shape[1] != 4096 or not (1 <= t.shape[0] <= 4096):
            raise ValueError(f"Invalid {name} conditioning shape: {t.shape}")
        if not bool(mx.isfinite(t).all().item()):
            raise ValueError(f"Non-finite values in {name} conditioning")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_path), {"positive": pos_2d, "negative": neg_2d})

    protocol_doc = {
        "protocol": "moss-server-v2-conditioning-import",
        "safetensors": str(out_path.resolve()),
        "tensors": {
            "positive": {
                "dtype": "bf16",
                "shape": [int(pos_2d.shape[0]), int(pos_2d.shape[1])],
                "nbytes": int(pos_2d.nbytes),
            },
            "negative": {
                "dtype": "bf16",
                "shape": [int(neg_2d.shape[0]), int(neg_2d.shape[1])],
                "nbytes": int(neg_2d.nbytes),
            },
        },
        "encoder": meta or {},
        "prompt": prompt,
    }
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(protocol_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return protocol_doc


def run_benchmark(bundle_dir: Path, num_loops: int | None = None, *, verify_sha: bool = False) -> dict:
    mx.reset_peak_memory()
    disk_bytes = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file())
    model_bytes = (bundle_dir / "model.safetensors").stat().st_size
    embed_p = bundle_dir / "embed_table.safetensors"
    embed_bytes = embed_p.stat().st_size if embed_p.is_file() else 0

    t0 = time.perf_counter()
    enc = SeftCombMLXEncoder(bundle_dir, verify_sha=verify_sha)
    load_s = time.perf_counter() - t0
    active_gib = mx.get_active_memory() / 2**30
    load_peak_gib = mx.get_peak_memory() / 2**30

    # Warmup
    w_pos, w_neg = enc.encode_pair(BENCHMARK_PROMPTS[0], num_loops=num_loops)
    mx.eval(w_pos, w_neg)

    mx.reset_peak_memory()
    per_prompt = []
    for prompt in BENCHMARK_PROMPTS:
        t1 = time.perf_counter()
        pos, neg = enc.encode_pair(prompt, num_loops=num_loops)
        mx.eval(pos, neg)
        dt_ms = (time.perf_counter() - t1) * 1000.0
        per_prompt.append(
            {"tokens": int(pos.shape[1]), "neg_tokens": int(neg.shape[1]), "ms": round(dt_ms, 2)}
        )
    infer_peak_gib = mx.get_peak_memory() / 2**30
    mean_ms = sum(x["ms"] for x in per_prompt) / len(per_prompt)

    report = {
        "bundle": str(bundle_dir),
        "arm": enc.meta.arm,
        "quant_method": enc.meta.quant_method,
        "mixed_precision": enc.manifest.get("quantization", {}).get("mixed_precision", "none"),
        "cpu_embed": bool(enc.manifest.get("cpu_embed")),
        "hidden_size": int(enc.manifest["text_config"]["hidden_size"]),
        "num_layers": int(enc.manifest["text_config"]["num_hidden_layers"]),
        "gpu_model_mb": round(model_bytes / (1024 * 1024), 2),
        "gpu_model_gib": round(model_bytes / (1024**3), 4),
        "cpu_embed_mb": round(embed_bytes / (1024 * 1024), 2),
        "disk_mb": round(disk_bytes / (1024 * 1024), 2),
        "disk_gib": round(disk_bytes / (1024**3), 4),
        "load_s": round(load_s, 3),
        "active_gib": round(active_gib, 4),
        "load_peak_gib": round(load_peak_gib, 4),
        "infer_peak_gib": round(infer_peak_gib, 4),
        "mean_encode_ms": round(mean_ms, 2),
        "prompts": per_prompt,
        "vs_liquid_h6": {
            "disk_ratio": round((disk_bytes / (1024**3)) / LIQUID_H6_BASELINE["disk_gib"], 3),
            "memory_ratio": round(active_gib / LIQUID_H6_BASELINE["active_gib"], 3),
        },
    }
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run SEFT-COMB MLX text encoder on Apple Silicon")
    p.add_argument("--bundle", type=Path, required=True, help="Exported MLX bundle directory")
    p.add_argument("prompt", nargs="?")
    p.add_argument("--text-file", type=Path)
    p.add_argument("--negative", default="")
    p.add_argument("--loops", type=int, default=None, help="Override loop count T for looped arms")
    p.add_argument("--condition", type=Path, help="Export BF16 pair safetensors for moss-server")
    p.add_argument("--condition-json", type=Path, help="Optional JSON metadata for conditioning_import")
    p.add_argument("-o", "--output", type=Path, help="Generate PNG locally via moss_image_mlx")
    p.add_argument("--generator", type=Path, help="Path to MOSS-Image MLX generator directory")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cfg", type=float, default=3.0)
    p.add_argument("--shift", type=float, default=5.0)
    p.add_argument("--benchmark", action="store_true", help="Run encode latency & memory benchmark")
    a = p.parse_args(argv)

    if a.benchmark:
        rep = run_benchmark(a.bundle, num_loops=a.loops)
        print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
        return

    if a.text_file:
        if a.prompt is not None:
            p.error("Provide either positional prompt or --text-file, not both")
        a.prompt = a.text_file.read_text(encoding="utf-8")
    if not a.prompt:
        p.error("Provide a prompt, --text-file, or --benchmark")
    if not a.condition and not a.output:
        p.error("Provide --condition <file.safetensors> and/or -o <image.png>")

    t0 = time.perf_counter()
    enc = SeftCombMLXEncoder(a.bundle)
    print(
        f"Loaded {enc.meta.arm} ({enc.meta.quant_method}) in {time.perf_counter() - t0:.2f}s "
        f"(active={mx.get_active_memory() / 2**30:.3f} GiB)",
        flush=True,
    )

    t_enc = time.perf_counter()
    pos, neg = enc.encode_pair(a.prompt, a.negative, num_loops=a.loops)
    enc_ms = (time.perf_counter() - t_enc) * 1000.0
    print(f"Encoded pos={tuple(pos.shape)} neg={tuple(neg.shape)} in {enc_ms:.1f} ms", flush=True)

    if a.condition:
        doc = export_conditioning_pair(
            a.condition,
            pos,
            neg,
            json_path=a.condition_json,
            prompt=a.prompt,
            meta={"arm": enc.meta.arm, "quant": enc.meta.quant_method},
        )
        print(f"Exported conditioning pair: {doc['safetensors']}", flush=True)

    if a.output:
        from moss_image_mlx import MOSSImagePipeline, Request
        from PIL import Image

        gen_root = default_generator_dir(a.generator)
        # Free encoder memory before loading DiT + VAE
        del enc
        gc.collect()
        mx.clear_cache()

        pipe = MOSSImagePipeline(gen_root, cache_dir=False)
        req = Request(
            prompt="",
            width=a.size,
            height=a.size,
            steps=a.steps,
            seed=a.seed,
            guidance=a.cfg,
            shift=a.shift,
            uncond_skip_layers=[22],
        )
        latent = pipe.denoise(
            req,
            pos,
            neg,
            on_step=lambda i, n: print(f"Step {i + 1}/{n}", flush=True)
            if (i + 1) % 5 == 0 or i in (0, n - 1)
            else None,
        )
        rgb = pipe.decode(latent)
        if pipe.text_encoder is not None:
            raise RuntimeError("Unexpected Qwen-9B text encoder load inside MOSSImagePipeline")
        a.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(a.output, format="PNG")
        print(
            f"Saved {a.output} in {time.perf_counter() - t0:.2f}s "
            f"(peak MLX={mx.get_peak_memory() / 2**30:.2f} GiB)",
            flush=True,
        )


if __name__ == "__main__":
    main()
