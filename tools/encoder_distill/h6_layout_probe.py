"""Local exploratory follow-up. Cross placement with language in the style field only."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from moss_h4_prompts import poster
from moss_h6_benchmark import heldout

CASES = [
    ("星河", "深蓝色", "白色", "一颗黄色五角星"),
    ("青柠", "米色", "绿色", "一颗绿色柠檬"),
    ("花开", "白色", "红色", "一朵红色玫瑰"),
    ("海风", "淡蓝色", "黑色", "一艘小帆船"),
    ("晴天", "蓝色", "白色", "一朵白云"),
    ("金秋", "淡黄色", "棕色", "一颗橡果"),
    ("山林", "米色", "墨绿色", "一棵松树"),
    ("雪地", "深灰色", "白色", "一个雪人"),
]
VARIANTS = ["zh_after", "zh_before", "en_after", "en_before"]


def rows():
    if {t[0] for t in CASES}.intersection(r["text"] for r in heldout()):
        raise ValueError("Title reused from B")
    out = []
    for i, (word, bg, fg, obj) in enumerate(CASES):
        up = bool(i % 2)
        top, bottom = (
            ([-208, -214, -97, 214], [-62, -133, 211, 133])
            if up
            else ([101, -214, 209, 214], [-207, -133, 70, 133])
        )
        where = "上方" if up else "下方"
        desc = f"简明的{bg}海报。{obj}的{where}是标题「{word}」。图片里只有这个标题和图案。"
        seed = [1709, 5011, 5011, 1709][i % 4]
        for variant in VARIANTS:
            modifier = "单行" if variant.startswith("zh") else "one line"
            terms = [fg + "标题", modifier]
            caption = "，".join(terms if variant.endswith("after") else terms[::-1])
            prompt = poster(word, desc, obj, top, bottom, caption)
            out.append(
                {
                    "id": f"p{i:02d}_{variant}",
                    "seed": seed,
                    "word": word,
                    "above": up,
                    "object": obj,
                    "colour": fg,
                    "variant": variant,
                    "prompt": prompt,
                }
            )
    return out


def sha(x):
    return hashlib.sha256(x).hexdigest()


def run(package, folder):
    import mlx.core as mx
    import numpy as np
    from h6_mlx_dev import record
    from liquid_run import generator_dir, read_model, require
    from moss_image_mlx import MOSSImagePipeline, Request
    from moss_image_mlx.torch_randn import randn
    from PIL import Image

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
    noises = {s: randn((1, 128, 32, 32), s) for s in (1709, 5011)}
    manifest = {
        "rows": planned,
        "release": release,
        "generator": source.name,
        "mlx": mx.__version__,
        "cfg": cfg,
        "negative": sha(np.array(neg.view(mx.uint16)).tobytes()),
        "noise": {str(k): sha(v.tobytes()) for k, v in noises.items()},
        "evaluation": "Record observed full title, target only, any copied directive, one line, specified position and object. All comparisons within the same 8 title/seed blocks. Exploratory only.",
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
