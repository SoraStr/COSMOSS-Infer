"""Run the exported Liquid model locally with MLX. No prompt or image is uploaded."""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import mlx.core as mx
from PIL import Image

from liquid_mlx import Encoder, require

ROOT = Path(__file__).resolve().parent


def generator_dir(value):
    if value:
        return Path(value).expanduser().resolve()
    root = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub",
        )
    )
    base = root / "models--VisualInference--MOSS-Image-SFT-MLX-8bit" / "snapshots"
    default = base / "0ea450f1bcae3bada72f671135e7e28138ed5fa6"
    if default.is_dir():
        return default
    candidates = [
        p for p in base.glob("*") if (p / "transformer/config.json").is_file()
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(
            "请用 --generator 指向已有的 MLX 生成器目录，应含 transformer 和 vae。"
        )
    return candidates[0]


def read_model(assets):
    return Encoder(
        assets / "weights",
        assets / "liquid.safetensors",
        assets / "teacher-tokenizer.json",
        assets / "liquid-tokenizer.json",
    )


def target(path):
    out = Path(path).expanduser()
    if out.exists():
        raise FileExistsError("已存在，请换一个输出文件名 " + str(out.name))
    out.parent.mkdir(exist_ok=True, parents=True)
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", nargs="?")
    p.add_argument("-o", "--output", type=Path)
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--generator", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument(
        "--condition", type=Path, help="保存可直接传给 MOSS 的 BF16 条件（safetensors）"
    )
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--text-file", type=Path)
    a = p.parse_args()
    if a.text_file:
        if a.prompt is not None:
            p.error("只能提供一个文本来源")
        a.prompt = a.text_file.read_text("utf-8")
    if not a.prompt and not a.self_test:
        p.error("请输入提示词或 --self-test")
    if a.prompt and not a.output and not a.condition:
        p.error("用 -o 选择 PNG 输出，或用 --condition 只导出条件")
    if a.steps < 1 or a.size < 16 or a.size % 16:
        p.error("步数应为正整数，尺寸为 16 的倍数")
    if a.condition and a.condition.suffix != ".safetensors":
        p.error("请使用 .safetensors 作为扩展名")
    if a.output and a.output.suffix.lower() != ".png":
        p.error("请使用 .png 作为扩展名")
    return a


def main():
    a = parse_args()
    start = time.perf_counter()
    enc = read_model(a.assets)
    print(
        f"Liquid {enc.meta['arm']} · 加载及校验 {time.perf_counter() - start:.2f} 秒",
        flush=True,
    )
    if a.self_test:
        checks = enc.check()
        peak = max(v["output"] for v in checks)
        print("同一导出包的跨设备校验", len(checks), "句，最大相对 L2", round(peak, 6))
        require(
            peak <= 0.02 and all(v["lex"] < 0.001 for v in checks),
            "设备数值差超出当前容限",
        )
        if not a.prompt:
            return
    if a.output:
        path = target(a.output)
        root = generator_dir(a.generator)
        require(
            (root / "transformer/config.json").is_file()
            and (root / "vae/config.json").is_file(),
            "需要 transformer/ 和 vae/ 两个目录",
        )
    if a.condition:
        condition = target(a.condition)
    t = time.perf_counter()
    positive = enc.encode(a.prompt)
    negative = enc.encode("")
    mx.eval(positive, negative)
    print(
        f"编码 {positive.shape[1]} 个词元，用时 {(time.perf_counter() - t) * 1e3:.1f} 毫秒",
        flush=True,
    )
    if a.condition:
        mx.save_safetensors(
            str(condition), {"positive": positive[0], "negative": negative[0]}
        )
        print("条件文件", condition, flush=True)
    if not a.output:
        return
    # No TextEncoder object, no Qwen cache, no prompt path in the generator.
    del enc
    gc.collect()
    mx.clear_cache()
    from moss_image_mlx import MOSSImagePipeline, Request

    pipe = MOSSImagePipeline(root, cache_dir=False)
    req = Request(
        prompt="",
        width=a.size,
        height=a.size,
        steps=a.steps,
        seed=a.seed,
        guidance=3.0,
        shift=5.0,
        uncond_skip_layers=[22],
    )

    def log(i, n):
        if (i + 1) % 5 == 0 or i in (0, n - 1):
            print(f"采样 {i + 1}/{n}", flush=True)

    latent = pipe.denoise(req, positive, negative, on_step=log)
    rgb = pipe.decode(latent)
    require(pipe.text_encoder is None, "unexpected second encoder")
    with path.open("xb") as f:
        Image.fromarray(rgb).save(f, format="PNG")
    print(
        f"保存 {path}，总计 {time.perf_counter() - start:.2f} 秒，MLX 峰值 {mx.get_peak_memory() / 2**30:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
