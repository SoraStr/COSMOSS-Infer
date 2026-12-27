"""Encode a precommitted set locally for exact same-generator parity assessment."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from liquid_mlx import Encoder, require, sha
from moss_h4_benchmark import heldout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("release", type=Path)
    p.add_argument("backbone", type=Path)
    p.add_argument("tokenizers", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    model = Encoder(
        a.release,
        a.backbone,
        a.tokenizers / "teacher/tokenizer.json",
        a.tokenizers / "liquid/tokenizer.json",
    )
    rows = heldout()
    grid = hashlib.sha256(
        json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    require(
        grid == "95a2a2b2703d1d10bbd382817ca830e94634add64588b930fcbfc59d8b796fd2",
        "Unexpected acceptance grid",
    )
    selected = {}
    ms = []
    for row in rows:
        t = time.perf_counter()
        z = model.encode(row["prompt"])
        ms.append((time.perf_counter() - t) * 1e3)
        selected[row["id"]] = z[0]
    selected["empty"] = model.encode("")[0]
    mx.save_safetensors(
        str(a.target),
        selected,
        metadata={
            "grid": grid,
            "mlx": mx.__version__,
            "release": sha(a.release / "release.json"),
            "script": sha(Path(__file__).with_name("liquid_mlx.py")),
        },
    )
    doc = dict(
        data=grid,
        sha=sha(a.target),
        count=len(rows),
        token_lengths=[int(z.shape[0]) for k, z in selected.items() if k != "empty"],
        median_ms=np.median(ms),
        p95_ms=np.percentile(ms, 95),
        device=mx.device_info()["device_name"],
        mlx=mx.__version__,
    )
    a.target.with_suffix(".json").write_text(json.dumps(doc, indent=2))
    print({k: v for k, v in doc.items() if k != "token_lengths"})


if __name__ == "__main__":
    main()
