"""Read 2 vs 3 at noun spans on Mac. Train-only ridge. No generator or teacher required."""

import csv
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from liquid_run import read_model
from moss_h9_grid import grid, spans
from moss_ops4_grid import FAMILIES, FORMS, make, roster


def reversed_cases():
    items = []
    for q in roster():
        for f in ("plain", "pad", "named"):
            v = make(FAMILIES[q["family"]], q["lang"], q["x"], q["y"], reverse=True)
            items.append(dict(q, prompt=v["variants"][f], form=f))
    return items


def go(assets, dst):
    enc = read_model(assets)
    data = []
    for split, rows in [
        ("train", grid(True)),
        ("dev", grid(False)),
        ("reverse", reversed_cases()),
        (
            "ops4",
            [dict(q, prompt=q["variants"][f], form=f) for q in roster() for f in FORMS],
        ),
    ]:
        for q in rows:
            p = q["prompt"]
            x = enc.encode(p, inspect=True)
            tok = enc.grid.encode(
                enc.meta["prefix"] + p + enc.meta["suffix"], add_special_tokens=False
            )
            mask = spans(q, tok.offsets, len(enc.meta["prefix"]))
            for j in (1, 2):
                ids = [i for i, (o, flag, _) in enumerate(mask) if o == j and flag]
                a, b = tok.offsets[ids[0]][0], tok.offsets[ids[-1]][1]
                clean = (enc.meta["prefix"] + p + enc.meta["suffix"])[a:b].strip() == q[
                    "nouns"
                ][j - 1]
                h = [
                    np.array(mx.mean(x[k][mx.array(ids)].astype(mx.float32), axis=0))
                    for k in ("liquid", "output")
                ]
                data.append(
                    (
                        split,
                        q["id"],
                        q["form"],
                        q["lang"],
                        j,
                        clean,
                        q["counts"][j - 1],
                        *h,
                    )
                )
        print(split, len(rows), flush=True)
    clean = [r for r in data if r[5]]
    train = np.array([r[0] == "train" for r in clean])
    y = np.array([2 * r[6] - 5 for r in clean])
    result = [
        dict(
            zip(
                ("split", "id", "form", "lang", "owner", "clean", "truth"),
                r[:7],
                strict=True,
            )
        )
        for r in clean
    ]
    for k in ["embed", "layer2", "layer5", "layer8", "layer11", "last", "h6"]:
        ix = ["embed", "layer2", "layer5", "layer8", "layer11", "last", "h6"].index(k)
        f = np.stack(
            [r[-1] if ix == 6 else r[-2][ix * 1024 : (ix + 1) * 1024] for r in clean]
        ).astype(np.float64)
        f -= f[train].mean(0)
        f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1.0e-8)
        kernel = f @ f[train].T
        pred = kernel @ np.linalg.solve(
            kernel[train] + 0.1 * np.eye(train.sum()), y[train]
        )
        for row, value in zip(result, pred, strict=True):
            row[k] = int(value > 0) + 2
    dst.mkdir(exist_ok=True, parents=True)
    with (dst / "noun_counts.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
    for split in ("dev", "ops4", "reverse"):
        for lang in ("zh", "en"):
            sub = [r for r in result if r["split"] == split and r["lang"] == lang]
            print(
                split,
                lang,
                len(sub),
                {
                    k: round(np.mean([r[k] == r["truth"] for r in sub]).item(), 3)
                    for k in list(result[0])[7:]
                },
            )


if __name__ == "__main__":
    go(*map(Path, sys.argv[1:]))
