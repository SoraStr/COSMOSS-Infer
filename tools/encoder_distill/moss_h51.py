"""Frozen H5 MLX parity and OPS-3.1. No fitting or selection on the locked benchmark."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from safetensors.torch import load_file

import moss_bench as b
import moss_h4_ops as ops
import moss_h5 as h5
import moss_h31 as h
from moss_h4_data import HERE, cell, gd, require, restore, sha
from moss_h4_infer import negative
from moss_h4_render import run, tensor_sha
from moss_h4_score import evaluate

MLX = "b3ff20c1c68c48b65b16d4be563f7252a3ef9ae0c288e7d4ede4f4e08b9d9d49"
PREV = "96c0f3180ffef6f1a1c9"
LABEL = "H5-MLX"
RELEASE = "d60488a447a3399759b5"


def same(study, root, arms, rows):
    require(arms == [LABEL] and sha(rows) == b.DATA, "wrong benchmark")
    path = HERE / "H5-mlx-A.safetensors"
    require(gd._digest(path) == MLX, "Wrong MLX archive")
    samples = load_file(str(path))
    require(torch.equal(samples.pop("empty"), negative(root)), "MLX negative changed")
    require(set(samples) == {r["id"] for r in rows}, "incomplete cases")
    prior = root / "h4-renders-v1" / PREV
    expected = gd._read(prior / "manifest.json")
    require(
        cell.signature(expected) == PREV
        and expected["rows"] == rows
        and expected["arms"][b.ARM]["release"] == RELEASE,
        "CUDA comparison mismatch",
    )
    raw, _ = b.student(study, root, root / "liquid-release-v1" / RELEASE, rows)
    out = {}
    compare = []
    for r in rows:
        k = r["id"]
        value = samples[k]
        ref = raw[k][b.ARM]
        require(
            tensor_sha(ref) == expected["conditions"][k][b.ARM],
            "CUDA reproduction failed",
        )
        require(
            value.shape == ref.shape
            and value.dtype == ref.dtype
            and torch.isfinite(value).all(),
            "bad MLX input",
        )
        err = (value.float() - ref.float()).norm() / ref.float().norm()
        sim = torch.nn.functional.cosine_similarity(value.float(), ref.float(), dim=-1)
        compare.append(
            dict(
                id=k,
                length=len(value),
                rel=float(err),
                min_cos=float(sim.min()),
                mean_cos=float(sim.mean()),
                mac=tensor_sha(value),
                cuda=tensor_sha(ref),
            )
        )
        out[k] = {LABEL: value}
    cell.record(root / "h51-parity" / MLX[:20] / "comparison.json", compare)
    print(
        "MLX deployment comparison",
        np.percentile([x["rel"] for x in compare], [0, 50, 95, 100]).tolist(),
        flush=True,
    )
    return out, {
        LABEL: dict(source=MLX, train=b.TRAINING, weights=b.CHECKPOINT, release=RELEASE)
    }


def bundle(root, images, ratings):
    target = Path("/content") / "H5-MLX-parity.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for f in (
                images / f"H4-test-{images.name[:10]}.zip",
                ratings / f"H4-scores-{ratings.name[:10]}.zip",
                root / "h51-parity" / MLX[:20] / "comparison.json",
            ):
                z.write(f, f.name)
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "damaged parity result")

    cell.atomic(target, write)
    cell.atomic(ratings / target.name, lambda tmp: tmp.write_bytes(target.read_bytes()))
    print(
        "H5_PARITY", target, gd._digest(target), images.name, ratings.name, flush=True
    )


# Compare the two separately trained 4-bit entries and two out-of-distribution substitutions.
# Substitution changes the entire dictionary, including fixed template tokens, with decoder held fixed.
OPS_ARMS = ["start-own", "ctx-own", "start-with-ctx", "ctx-with-start"]


def native(groups, bank, ds, tables, models, reader):
    bins = defaultdict(list)
    for pos, i in enumerate(i for g in groups for i in g):
        bins[ds.sizes[i]].append((pos, i))
    pool = None
    for n, items in sorted(bins.items(), key=lambda k: -len(k[1])):
        width = max(1, 3072 // (5 * n))
        for start in range(0, len(items), width):
            into, ids = zip(*items[start : start + width], strict=True)
            x, a, r, y, t = ops.inputs(ids, bank, ds, tables[0])
            c = tables[1][t]
            s, ctx = models
            pred = torch.stack(
                [y.float(), s(x, a, r), ctx(x, c, r), s(x, c, r), ctx(x, a, r)], 1
            )
            v = reader.same_length(pred.flatten(0, 1), "fp32_raw").reshape(
                len(ids), 5, n, -1
            )
            z = torch.stack([bank.pools[i] for i in ids])[:, None] @ v
            if pool is None:
                pool = z.new_empty((4 * len(groups), *z.shape[1:]))
            pool[list(into)] = z
    require(torch.isfinite(pool).all().item(), "invalid response")
    m = h.measure.scores(pool.unflatten(0, (len(groups), 4)))
    return np.stack(
        [
            np.stack([m[axis][k] for k in h.report.FIELDS], axis=-1)
            for axis in h.report.AXES
        ],
        axis=1,
    )


@torch.no_grad()
def operations(root):
    study, ds, _ = h.data.prepare(root)
    h.data.extract(ds)
    training = root / h5.VERSION / b.TRAINING
    models = []
    weights = {}
    tables = []
    for arm, src in [("start", "first"), ("ctx", "ctx")]:
        net, digest = h5.load_head(training, arm)
        models.append(net)
        weights[arm] = digest
        quant = h5.compression(study, src)
        require(
            {k: tensor_sha(t) for k, t in quant.items()}
            == gd._read(training / (src + "-table.json")),
            "quantization drift",
        )
        tables.append(h5.reconstruct(quant))
        del quant
    ident = dict(
        version="ops31-v1",
        base=b.TRAINING,
        weights=weights,
        design=h.data.DESIGN,
        features=ds.key,
        arms=OPS_ARMS,
        swap=list(ops.METHODS),
        axes=list(h.report.AXES),
        stages=["raw", "refined"],
        fields=list(h.report.FIELDS),
        code={f.name: gd._digest(f) for f in HERE.glob("moss_*.py")},
        precision="FP32 raw refiner, BF16 features, FP32 decoder",
        swap_model="ctx",
    )
    folder = root / "ops31-v1" / cell.signature(ident)
    cell.record(folder / "manifest.json", ident)
    parts = []
    files = []
    with h.backend.ieee():
        reader = h.backend.build(
            study.run_h1.exp,
            auto=True,
            hot=[n for n, _ in Counter(ds.sizes.values()).most_common(18)],
        )
        bank = ds.load("cuda")
        for key, groups in h.blocks(ds):
            path = folder / (key + ".npz")
            meta = path.with_suffix(".json")
            files.extend((path, meta))
            if not meta.exists():
                import time

                start = time.monotonic()
                reader.counts.clear()
                print("OPS3.1", key, flush=True)
                raw = native(groups, bank, ds, tables, models, reader)
                index, changes = ops.swap(
                    groups, bank, ds, tables[1], {"hybrid": models[1]}, reader
                )
                payload = ops.blob(dict(native=raw, index=index, swap=changes))
                cell.atomic(path, lambda tmp: tmp.write_bytes(payload))
                cell.record(
                    meta,
                    dict(
                        part=key,
                        run=folder.name,
                        seconds=time.monotonic() - start,
                        count=len(index),
                        sha=gd._digest(path),
                        reader=dict(reader.counts),
                    ),
                )
            parts.append(ops.validate(path, meta, key, folder.name))
    test = np.stack(parts).reshape(4, 2, 12, 6, 12, 4, 4, 7)[:, 1, 8:, 4:]
    for i, tag in enumerate(OPS_ARMS):
        a = test[..., i, :].reshape(-1, 4, 7).mean(0)
        print(tag, 100 * (1 - a[:, 3] / a[:, 0]), flush=True)
    result = Path("/content") / f"OPS-3.1-{folder.name[:10]}.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for f in [folder / "manifest.json", *files]:
                z.write(f, f.name)

    cell.atomic(result, write)
    cell.atomic(folder / result.name, lambda tmp: tmp.write_bytes(result.read_bytes()))
    print("OPS31", folder.name, gd._digest(result), flush=True)


def main(args, extra):
    p = argparse.ArgumentParser()
    p.add_argument("--ops-only", action="store_true")
    options = p.parse_args(extra)
    if not options.ops_only:
        study = restore(args.root)
        opts = NS(split="test", seeds=b.SEEDS, arms=[LABEL], first=0)
        images = run(study, args.root, opts, prepare_fn=same)
        gd._release(torch)
        ratings, net = evaluate(args.root, images.name, 16)
        del net, study
        gd._release(torch)
        bundle(args.root, images, ratings)
    operations(args.root)
