"""Shared H3 preparation. Original study directories and independent test features are read-only."""

import json
import time
from importlib.metadata import version
from pathlib import Path

import torch

import moss_h3_design as design
import moss_h23_data as old
from moss_h23_data import cell, gd, require, sha

HERE = Path(__file__).resolve().parent
DESIGN = "69dd5fcd881f7e14fa6dd1067b31a27ba91d6ae2725f150f66d78f35251a76a0"
GRID = "b92da5ae9c66bb740ea59cba290d4798c78807bddb43b3fbd7fb8a1f8d07bd6a"
REAL = "4c22ac5d211a28424bd0ad17a74d8e24cf8354d3bb2d6800fc37e4adcfa30b0b"
LOCAL = "/content/moss-h3-features"
VERSION = "h3-transfer-v1"


def progress(items, desc="", **kw):
    start = last = time.monotonic()
    print(f"{desc} · {len(items)} 片", flush=True)
    for index, item in enumerate(items, 1):
        yield item
        now = time.monotonic()
        if index == 1 or index == len(items) or now - last > 10:
            print(f"{desc} {index}/{len(items)} · {now - start:.1f}s", flush=True)
            last = now


def prepare(root):
    require(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
        "需要原生 BF16 的 CUDA 运行时",
    )
    runtime = dict(
        gpu=torch.cuda.get_device_name(),
        capability=list(torch.cuda.get_device_capability()),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        **{k: version(k) for k in ("transformers", "diffusers", "tokenizers", "safetensors", "numpy")},
    )
    print("H3", runtime, "可用显存 %.1f GiB" % (torch.cuda.mem_get_info()[0] / 2**30), flush=True)
    require(Path(root).is_dir(), "请挂载原 Drive，实验根目录不存在")
    history = json.loads((HERE / "historical.json").read_bytes())
    study = old.restore(root, history)
    study.ctx.tqdm = progress
    rows = design.generate(study.cfg)
    require(sha(rows) == DESIGN, "H3 固定题目摘要不符")
    rows["real"] = old.real(root, study.run_h1.cfg["source"])
    require(sha(rows["real"]) == REAL, "H1-A 真实 dev 摘要与 H2.3 不符")
    require(
        not {r["prompt"] for r in rows["real"]}.intersection(
            r["prompt"] for k, v in rows.items() if k != "real" for r in v
        ),
        "real overlap",
    )
    print("原权重已核对。9,216 条交叉题，1,626 条自然开发文本，加载官方管线和分词器。", flush=True)
    old.activate(study)
    cache_code = {
        p: gd._digest(HERE / p)
        for p in (
            "moss_h1_cache.py",
            "moss_ops22_cell.py",
            "moss_h23_data.py",
            "moss_fusion.py",
            "moss_h2.py",
            "moss_h3_design.py",
            "moss_h3_data.py",
        )
    }
    ident = dict(
        version=VERSION,
        design=DESIGN,
        natural=REAL,
        code=cache_code,
        runtime=runtime,
        weights=history["weights"],
        h1=old.H1,
        h2=old.H2,
    )
    ds = old.Features(study, rows, LOCAL, ident, history)
    grids = [s.grid for s in ds.shards["dev"] if not s.key.startswith("real-")]
    require(sha(grids) == GRID, "合成双分词网格与预检不符")
    print(f"H3 分词校验通过，{sum(ds.sizes.values()):,} tokens，缓存 {ds.folder}", flush=True)
    return study, ds, ident


def extract(ds):
    # Keep the H2.3 encoder precision and Liquid per-prompt path.
    from moss_h23_backend import ieee

    with torch.no_grad(), ieee():
        ds.extract(include_test=False)
    print("H3_FEATURES_READY", ds.key, flush=True)
