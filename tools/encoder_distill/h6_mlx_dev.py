"""Optional local MLX engineering check. Distinct from the locked MOSS-Image-Base benchmark."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np
from moss_image_mlx import MOSSImagePipeline, Request
from moss_image_mlx.torch_randn import randn
from PIL import Image

from liquid_mlx import require, sha
from liquid_run import generator_dir, read_model
from moss_h4_prompts import development


def record(path, doc):
    if path.is_file():
        require(json.loads(path.read_text()) == doc, path.name + " changed")
        return
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def test(h5, h6, output, seed=42):
    gen = generator_dir(None)
    output.mkdir(exist_ok=True, parents=True)
    items = development()
    embeddings = {}
    timing = {}
    require(len(items) == 24, "dev roster changed")
    for name, base in [("H5-ctx", h5), ("H6-key", h6)]:
        start = time.monotonic()
        enc = read_model(base / "assets")
        require(enc.meta["arm"] == name, "weights mismatch")
        load = time.monotonic() - start
        mx.reset_peak_memory()
        start = time.monotonic()
        embeddings[name] = [enc.encode(i["prompt"]) for i in items]
        if name == "H5-ctx":
            empty = enc.encode("")
        else:
            require(mx.array_equal(empty, enc.encode("")).item(), "wrong negative")
        mx.eval(embeddings[name], empty)
        timing[name] = dict(
            load=load,
            seconds=time.monotonic() - start,
            peak_gib=mx.get_peak_memory() / 2**30,
        )
        del enc
        gc.collect()
        mx.clear_cache()
    print("Both Liquid paths complete", timing, flush=True)
    pipe = MOSSImagePipeline(gen, cache_dir=False, low_memory=False)
    mx.reset_peak_memory()
    start = time.monotonic()
    embeddings["Qwen-8bit"] = pipe.encode([i["prompt"] for i in items], 4096)
    mx.eval(embeddings["Qwen-8bit"])
    timing["Qwen-8bit"] = dict(
        seconds_including_load=time.monotonic() - start,
        peak_gib=mx.get_peak_memory() / 2**30,
    )
    pipe.free_text_encoder()
    require(pipe.text_encoder is None, "Qwen still live")
    print("Reference computed", timing["Qwen-8bit"], flush=True)
    for j in range(len(items)):
        require(
            len({v[j].shape for v in embeddings.values()}) == 1,
            "Mismatched input lengths",
        )
    noise = randn((1, 128, 32, 32), seed)
    digest = hashlib.sha256(noise.tobytes()).hexdigest()
    cfg = dict(
        name="H6 MLX local developer review",
        generator="VisualInference/MOSS-Image-SFT-MLX-8bit",
        revision=gen.name,
        mlx=mx.__version__,
        pipeline=version("moss-image-mlx"),
        device=mx.device_info()["device_name"],
        seed=seed,
        noise=digest,
        negative="frozen ten-token empty",
        arms=list(embeddings),
        rows=items,
        steps=20,
        width=512,
        height=512,
        guidance=3.0,
        shift=5.0,
        skip=[22],
        weights=[sha(d / "assets/weights/release.json") for d in [h5, h6]],
    )
    record(output / "manifest.json", cfg)
    if not (output / "encoder-times.json").exists():
        record(output / "encoder-times.json", timing)
    req = Request(prompt="", seed=seed, width=512, height=512, steps=20)
    mx.reset_peak_memory()
    for i, r in enumerate(items):
        for arm in embeddings:
            name = output / (r["id"] + "_" + arm + ".png")
            info = name.with_suffix(".json")
            if info.exists():
                require(
                    sha(name) == json.loads(info.read_text())["sha"], "changed result"
                )
                continue
            start = time.monotonic()
            z = pipe.denoise(
                req, embeddings[arm][i], empty, latents=mx.array(noise.copy())
            )
            img = pipe.decode(z)
            sec = time.monotonic() - start
            require(
                img.shape == (512, 512, 3) and np.isfinite(img).all(),
                "invalid generation",
            )
            tmp = name.with_suffix(".tmp")
            Image.fromarray(img).save(tmp, format="PNG")
            tmp.replace(name)
            record(
                info,
                dict(
                    id=r["id"],
                    arm=arm,
                    noise=digest,
                    sha=sha(name),
                    sec=sec,
                    peak_gib=mx.get_peak_memory() / 2**30,
                ),
            )
            print(name.name, round(sec, 2), "s", flush=True)
    print("Local development sample complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("h5", "h6", "output"):
        p.add_argument(k, type=Path)
    test(**vars(p.parse_args()))
