"""Local MLX deployment check on four fixed H12 families. Never part of Base scores."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from moss_h12_grid import FORMS, roster


def rows():
    return [
        {
            "id": r["id"] + "_" + source,
            "seed": 13711,
            "prompt": r["variants"][source],
            "case": r["id"],
            "source": source,
        }
        for r in roster()
        if r["x"] == (r["family"] + int(r["lang"] == "en")) % 2 and r["x"] != r["y"]
        for source in FORMS
    ]


def sha(x):
    return hashlib.sha256(x).hexdigest()


def run(package, folder):
    import sys

    sys.path.insert(0, str(package.resolve()))
    import mlx.core as mx
    import numpy as np
    from moss_image_mlx import MOSSImagePipeline, Request
    from moss_image_mlx.torch_randn import randn
    from PIL import Image

    from h6_mlx_dev import record
    from liquid_run import generator_dir, read_model, require

    folder.mkdir(exist_ok=True, parents=True)
    model = read_model(package / "assets")
    source = generator_dir(None)
    release = sha((package / "assets/weights/release.json").read_bytes())
    require(
        model.meta["arm"] == "H6-key"
        and release
        == "6fbb8ec66f5020331390ad9ba66b4009b5e09f12874babe4f413635bc2832b30",
        "model changed",
    )
    require(
        source.name == "0ea450f1bcae3bada72f671135e7e28138ed5fa6", "different generator"
    )
    planned = rows()
    neg = model.encode("")
    cond = [model.encode(p["prompt"]) for p in planned]
    mx.eval(cond, neg)
    del model
    gc.collect()
    mx.clear_cache()
    cfg = {
        "width": 512,
        "height": 512,
        "steps": 20,
        "guidance": 3.0,
        "shift": 5.0,
        "uncond_skip_layers": [22],
    }
    noises = {s: randn((1, 128, 32, 32), s) for s in (13711,)}
    manifest = {
        "rows": planned,
        "release": release,
        "generator": source.name,
        "mlx": mx.__version__,
        "cfg": cfg,
        "negative": sha(np.array(neg.view(mx.uint16)).tobytes()),
        "noise": {str(k): sha(v.tobytes()) for k, v in noises.items()},
        "evaluation": "Separate MLX development check, 8 matched sets, 4 families, bilingual, seed 13711. Deployment examples only. No pooled scores.",
    }
    record(folder / "manifest.json", manifest)
    pipe = MOSSImagePipeline(source, cache_dir=False, low_memory=False)
    for j, (r, c) in enumerate(zip(planned, cond, strict=True), start=1):
        path = folder / (r["id"] + ".png")
        meta = path.with_suffix(".json")
        noise = noises[r["seed"]]
        spec = {
            "id": r["id"],
            "noise": sha(noise.tobytes()),
            "condition": sha(np.array(c.view(mx.uint16)).tobytes()),
            "tokens": c.shape[1],
        }
        if meta.exists():
            prior = json.loads(meta.read_text())
            require(
                prior["sha"] == sha(path.read_bytes())
                and all(prior[k] == v for k, v in spec.items()),
                "stale output",
            )
            continue
        start = time.monotonic()
        req = Request(prompt="", seed=r["seed"], **cfg)
        z = pipe.denoise(req, c, neg, latents=mx.array(noise.copy()))
        img = pipe.decode(z)
        require(
            img.shape == (512, 512, 3)
            and np.isfinite(img).all()
            and pipe.text_encoder is None,
            "invalid image",
        )
        tmp = path.with_suffix(".tmp")
        Image.fromarray(img).save(tmp, format="PNG")
        tmp.replace(path)
        sec = time.monotonic() - start
        record(meta, {**spec, "sha": sha(path.read_bytes()), "sec": sec})
        print(r["id"], j, len(planned), round(sec, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("package", type=Path)
    p.add_argument("folder", type=Path)
    run(**vars(p.parse_args()))
