"""OPS-3. Re-evaluate the exact H3.1 grid, then interchange independent input streams."""

from __future__ import annotations

import argparse
import io
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

import moss_h31 as h
from moss_h4_data import HERE, cell, gd, hc, require, restore, runtime
from moss_h4_infer import RUN, load_models
from moss_h4_model import role_ids
from moss_h4_pack import pack, unpack

ARMS = ("liquid", "lex", "hybrid", "hybrid4")
METHODS = (
    "liquid_change",
    "carrier_change",
    "joint_change",
    "sum_separate",
    "joint_minus_sum",
)


def inputs(ids, bank, ds, table):
    xx = torch.stack([bank.data[i][hc.STUDENT] for i in ids])
    yy = torch.stack([bank.data[i][hc.TEACHER] for i in ids])
    token = torch.tensor([ds.inputs[hc.TEACHER][i] for i in ids], device=xx.device)
    rr = role_ids(token.size(1), xx.device)[None].expand(len(ids), -1)
    return xx, table[token], rr, yy, token


def predict(ids, bank, ds, table, packed, models):
    x, a, r, y, t = inputs(ids, bank, ds, table)
    out = [
        y.float(),
        models["liquid"](x, None, r),
        models["lex"](None, a, r),
        models["hybrid"](x, a, r),
        models["hybrid"](x, unpack(packed, t), r),
    ]
    return torch.stack(out, 1)


def native(groups, bank, ds, table, packed, models, reader):
    buckets = defaultdict(list)
    for pos, i in enumerate(i for g in groups for i in g):
        buckets[ds.sizes[i]].append((pos, i))
    pool = None
    for n, items in sorted(buckets.items(), key=lambda k: -len(k[1])):
        width = max(1, 3072 // (5 * n))
        for start in range(0, len(items), width):
            into, ids = zip(*items[start : start + width], strict=True)
            pred = predict(ids, bank, ds, table, packed, models)
            out = reader.same_length(pred.flatten(0, 1), "fp32_raw").reshape(
                len(ids), 5, n, -1
            )
            z = torch.stack([bank.pools[i] for i in ids])[:, None] @ out
            if pool is None:
                pool = z.new_empty((4 * len(groups), *z.shape[1:]))
            pool[list(into)] = z
    require(torch.isfinite(pool).all().item(), "Invalid scores")
    m = h.measure.scores(pool.unflatten(0, (len(groups), 4)))
    return np.stack(
        [
            np.stack([m[axis][k] for k in h.report.FIELDS], axis=-1)
            for axis in h.report.AXES
        ],
        axis=1,
    )


def matched(ds, g, axis):
    i, j = g[0], g[1 << axis]
    if ds.sizes[i] != ds.sizes[j] or not np.array_equal(ds.regions[i], ds.regions[j]):
        return False
    x, y = [np.asarray(ds.inputs[hc.TEACHER][q]) for q in (i, j)]
    return bool((x != y).any() and np.all((x == y) | ds.regions[i][axis]))


def swap(groups, bank, ds, table, models, reader):
    by_length = defaultdict(list)
    index = []
    out = []
    for pos, g in enumerate(groups):
        for axis in range(2):
            if matched(ds, g, axis):
                by_length[ds.sizes[g[0]]].append((pos, axis, g[0], g[1 << axis]))
    for n, entries in by_length.items():
        for start in range(0, len(entries), 12):
            sub = entries[start : start + 12]
            ii = [j for item in sub for j in item[2:]]
            x, a, r, y, _ = inputs(ii, bank, ds, table)
            model = models["hybrid"]
            # Original, change only Liquid (the full sequence), change only lexical entries, change both.
            q = r[::2]
            e0, e1 = x[::2], x[1::2]
            a0, a1 = a[::2], a[1::2]
            z = torch.stack(
                [
                    y[::2].float(),
                    y[1::2].float(),
                    model(e0, a0, q),
                    model(e1, a0, q),
                    model(e0, a1, q),
                    model(e1, a1, q),
                ],
                1,
            )
            norm = torch.stack([bank.pools[i] for i in ii[::2]])[:, None]
            states = [
                norm @ z,
                norm
                @ reader.same_length(z.flatten(0, 1), "fp32_raw").reshape(
                    len(sub), 6, n, -1
                ),
            ]
            scores = []
            for feat in states:
                u, v, s, l, d, b = feat.double().unbind(1)
                pred = torch.stack(
                    [l - s, d - s, b - s, (l - s) + (d - s), b - l - d + s], 1
                )
                scale = ((u.square().mean(-1) + v.square().mean(-1)) * 0.5).clamp_min(
                    1e-6
                )
                measures = h.measure.measures((v - u)[:, None], pred, scale)
                scores.append(torch.stack([measures[k] for k in h.report.FIELDS], -1))
            out.append(torch.stack(scores, 1).cpu().numpy())
            index.extend(z[:2] for z in sub)
    return np.asarray(index, dtype=np.int32), np.concatenate(out)


def blob(doc):
    f = io.BytesIO()
    np.savez_compressed(f, **doc)
    return f.getvalue()


def validate(path, meta, name, run):
    record = gd._read(meta)
    require(
        record["sha"] == gd._digest(path)
        and record["part"] == name
        and record["run"] == run,
        "checkpoint changed",
    )
    with np.load(path, allow_pickle=False) as z:
        q = z["native"]
        r = z["swap"]
        i = z["index"]
        require(
            q.shape == (1728, 4, 4, 7)
            and r.shape == (len(i), 2, 5, 7)
            and i.shape[1:] == (2,)
            and len(i) > 0,
            "response shape",
        )
        for t in (q, r):
            require(
                np.isfinite(t).all()
                and np.max(np.abs(t[..., 0] + t[..., 1] - 2 * t[..., 2] - t[..., 3]))
                < 1e-10,
                "loss identity",
            )
        return q


@torch.no_grad()
def probe(args, options):
    root = args.root
    study, ds, _ = h.data.prepare(root)
    models, labels, table = load_models(study, root, ARMS[:3])
    if options.export:
        import moss_h4_export as public

        _, packed = public.publish(root, study, models, table)
    else:
        packed = pack(table)
    spec = dict(
        version="ops3-h4-v1",
        base=RUN,
        models=labels,
        arms=list(ARMS),
        swap=list(METHODS),
        axes=list(h.report.AXES),
        stages=["raw", "refined"],
        fields=list(h.report.FIELDS),
        design=h.data.DESIGN,
        features=ds.key,
        params=dict(
            anchor="int4 grouped 64",
            edges="00->10,00->01. Require unchanged Qwen tokens outside edit and identical region masks.",
            direction="Compared with the actual teacher change. joint_minus_sum is a decomposition term, not a candidate model.",
            precision="FP32 raw Refiner and decoder. BF16 source caches. Per-length batching for decoders.",
        ),
        runtime=runtime(),
        code={p.name: gd._digest(p) for p in HERE.glob("moss_*.py")},
    )
    root = root / spec["version"] / cell.signature(spec)
    root.mkdir(exist_ok=True, parents=True)
    cell.record(root / "manifest.json", spec)
    print("OPS3", root, flush=True)
    h.data.extract(ds)
    with h.backend.ieee():
        bank = ds.load("cuda")
        reader = h.backend.build(
            study.run_h1.exp,
            auto=True,
            hot=[n for n, _ in Counter(ds.sizes.values()).most_common(18)],
        )
        allparts = []
        files = []
        for name, groups in h.blocks(ds):
            path = root / (name + ".npz")
            meta = path.with_suffix(".json")
            files.extend((path, meta))
            if not meta.exists():
                start = time.monotonic()
                reader.counts.clear()
                print("OPS3 native", name, flush=True)
                raw = native(groups, bank, ds, table, packed, models, reader)
                print("OPS3 swap", name, flush=True)
                index, changes = swap(groups, bank, ds, table, models, reader)
                payload = blob(dict(native=raw, index=index, swap=changes))
                cell.atomic(path, lambda tmp: tmp.write_bytes(payload))
                cell.record(
                    meta,
                    dict(
                        part=name,
                        run=root.name,
                        seconds=time.monotonic() - start,
                        count=len(index),
                        sha=gd._digest(path),
                        reader=dict(reader.counts),
                    ),
                )
                print(
                    "OPS3 saved",
                    name,
                    len(index),
                    "eligible edges",
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
            allparts.append(validate(path, meta, name, root.name))
        key = np.stack(allparts).reshape(4, 2, 12, 6, 12, 4, 4, 7)[:, 1, 8:, 4:]
        for arm in range(4):
            v = key[..., arm, :].reshape(-1, 4, 7).mean(0)
            print(
                "OPS3", ARMS[arm], (100 * (1 - v[:, 3] / v[:, 0])).round(3), flush=True
            )
    target = Path("/content") / f"OPS-3-{root.name[:10]}.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for p in [root / "manifest.json", *files]:
                z.write(p, p.name)

    cell.atomic(target, write)
    cell.atomic(root / target.name, lambda tmp: tmp.write_bytes(target.read_bytes()))
    print("OPS3_RESULT", target, gd._digest(target), flush=True)


def main(args, extra):
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--context", action="store_true")
    opts = parser.parse_args(extra)
    failed = False
    try:
        probe(args, opts)
    except Exception:
        traceback.print_exc()
        failed = True
    gd._release(torch)
    if opts.context:
        from moss_h5_carrier import prepare

        with h.backend.ieee():
            prepare(restore(args.root))
    if failed:
        raise RuntimeError("OPS3 failed. Check log before interpreting H5.")
