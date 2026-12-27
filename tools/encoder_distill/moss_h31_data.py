"""Shared H3.1 preparation. Original study directories and independent test features are read-only."""

import json
import time
from importlib.metadata import version
from pathlib import Path

import torch

import moss_h23_data as old
import moss_h31_design as design
from moss_h23_data import cell, gd, require, sha

HERE = Path(__file__).resolve().parent
DESIGN = "de823b8fcfae1b82ba37ea224fb05a0a006a21bf37c059214b5d1e6ffdfdfbc6"
GRID = "3bace915e126661b7962edb128c0c408f0b1bc715fb89e4cff467a7cea9e585c"
REAL = "4c22ac5d211a28424bd0ad17a74d8e24cf8354d3bb2d6800fc37e4adcfa30b0b"
LOCAL = "/content/moss-h31-features"
VERSION = "h31-interaction-v1"


def progress(items, desc="", **kw):
    desc = desc.replace("等长合批", "逐句编码")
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
    print("H3.1", runtime, "可用显存 %.1f GiB" % (torch.cuda.mem_get_info()[0] / 2**30), flush=True)
    require(Path(root).is_dir(), "请挂载原 Drive，实验根目录不存在")
    history = json.loads((HERE / "historical.json").read_bytes())
    study = old.restore(root, history)
    study.ctx.tqdm = progress
    rows = design.generate(study.cfg)
    require(sha(rows) == DESIGN, "H3.1 固定题目摘要不符")
    natural = old.real(root, study.run_h1.cfg["source"])
    require(sha(natural) == REAL, "H1-A 开发集摘要不符")
    require(
        not {r["prompt"] for r in natural}.intersection(
            r["prompt"] for part in rows.values() for r in part
        ),
        "Overlap with natural dev",
    )
    print("H3.1 已验证权重与历史任务编辑槽位，27,648 条全新提示，逐句编码。", flush=True)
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
            "moss_h31_data.py",
            "moss_h31_design.py",
        )
    }
    ident = {
        "version": VERSION,
        "design": DESIGN,
        "exclusion": REAL,
        "teacher_batch": 1,
        "liquid_batch": 1,
        "code": cache_code,
        "runtime": runtime,
        "weights": history["weights"],
        "h1": old.H1,
        "h2": old.H2,
    }
    ds = old.Features(study, rows, LOCAL, ident, history)
    # Features builds its grid and defaults to teacher_batch=16. Rebind the cache
    # before any extraction so the actual batch=1 path has its own identity.
    ds.limit = ds.liquid_batch = 1
    ds.teacher_spec = ds.spec = dict(ds.spec, teacher_batch=1, liquid_batch=1)
    ds.key = cell.signature(ds.spec)
    ds.teacher_folder = ds.folder = Path(LOCAL) / ds.key
    ds.folder.mkdir(parents=True, exist_ok=True)
    grids = [shard.grid for shard in ds.shards["dev"]]
    require(sha(grids) == GRID, "合成双分词网格与预检不符")
    print(f"H3.1 分词校验通过，{sum(ds.sizes.values()):,} tokens，缓存 {ds.folder}", flush=True)
    return study, ds, ident


def extract(ds):
    # Use one row per encoder forward for both models, with no padding.
    from moss_h23_backend import ieee

    with torch.no_grad(), ieee():
        ds.extract(include_test=False)
    print("H31_FEATURES_READY", ds.key, flush=True)
