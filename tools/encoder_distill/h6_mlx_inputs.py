"""Prepare the independent MLX replication using only deployed weights, frozen prompts and tokenizers."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from liquid_mlx import Encoder, require, sha
from moss_h6_benchmark import heldout

GRID = "ff5eefaca4db2390a7e851e00c462356f650a3b276f9fab4f38d6eb31e8a4c93"
WEIGHT = "6dead6083959b3457304b3c5bec7dc23e0708789644e00eeac445343f33e9d8e"


def evaluate(folder, out):
    begin = time.perf_counter()
    assets = folder / "assets"
    release = assets / "weights"
    model = Encoder(
        release,
        assets / "liquid.safetensors",
        assets / "teacher-tokenizer.json",
        assets / "liquid-tokenizer.json",
    )
    load = time.perf_counter() - begin
    require(sha(release / "decoder.safetensors") == WEIGHT, "H6-key expected")
    rows = heldout()
    require(
        hashlib.sha256(
            json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        == GRID,
        "wrong benchmark",
    )
    out.mkdir(exist_ok=True, parents=True)
    checks = model.check()
    require(
        len(checks) == 6
        and max(c["output"] for c in checks) < 0.02
        and max(c["lex"] for c in checks) < 0.001,
        "Parity failed",
    )
    print(
        "Mac vs A100",
        [(round(c["output"], 6), round(c["lex"], 6)) for c in checks],
        flush=True,
    )
    arrays = {}
    times = []
    for i, row in enumerate(rows):
        start = time.perf_counter()
        value = model.encode(row["prompt"])
        times.append((time.perf_counter() - start) * 1000)
        arrays[row["id"]] = value[0]
    for row in rows:
        q = model.encode(row["prompt"])[0]
        require(mx.array_equal(q, arrays[row["id"]]).item(), "replay mismatch")
    arrays["empty"] = model.encode("")[0]
    output = out / "H6-mlx-B.safetensors"
    meta = dict(
        grid=GRID,
        release=sha(release / "release.json"),
        decoder=WEIGHT,
        script=sha(Path(__file__).with_name("liquid_mlx.py")),
        mlx=mx.__version__,
    )
    mx.save_safetensors(str(output), arrays, metadata=meta)
    metrics = dict(
        **meta,
        device=mx.device_info()["device_name"],
        tokens=sum(len(arrays[r["id"]]) for r in rows),
        examples=len(rows),
        load_s=load,
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        peak_gib=mx.get_peak_memory() / 2**30,
        sha=sha(output),
        replay_equal=len(rows),
    )
    print(metrics)
    (out / "timings.json").write_text(
        json.dumps(
            dict(**metrics, checks=checks, samples_ms=times), allow_nan=False, indent=2
        )
        + "\n"
    )
    print("max per-tap rel-L2", np.max([c["taps"] for c in checks], axis=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    evaluate(**vars(p.parse_args()))
