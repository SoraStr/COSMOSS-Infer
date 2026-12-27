"""OPS-3.2. Development-only assay of teacher response in identical and centered scene coordinates."""

import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

import moss_h4_ops as op
import moss_h6 as h6
import moss_h6b as chosen
import moss_h31 as h
from moss_h4_data import HERE, cell, gd

ARMS = ("H5-ref", "H6-base", "H6-joint", "H6-key")


def moments(p):
    """For each operation and region use common teacher scale over scenes, then split quadratic risk."""
    # p: [template * x * y, scene, corner, teacher+arms, region, dim]
    p = p.double().unflatten(0, (-1, 12))
    den = p[:, :, :, 0].square().mean((1, 2, -1)).clamp_min(1e-8)
    results = []
    for value in h.measure.components(p.flatten(0, 1)):
        y = value.unflatten(0, (-1, 12))
        mean = y.mean(1, keepdim=True)
        dif = y - mean

        def dot(t):
            target = t[:, :, :1]
            pred = t[:, :, 1:]
            sub = den[:, None, None, :]
            return torch.stack(
                [
                    b.mean(-1).div(sub).mean((1, 3))
                    for b in (
                        target.square().expand_as(pred),
                        pred.square(),
                        pred * target,
                        (pred - target).square(),
                    )
                ],
                -1,
            )

        z = torch.stack([dot(t) for t in (y, mean, dif)], 1)
        torch.testing.assert_close(z[:, 0], z[:, 1] + z[:, 2], rtol=1e-10, atol=1e-13)
        results.append(z)
    return torch.stack(results, 1).cpu().numpy()


def compute(groups, bank, ds, table, nets, reader):
    bins = defaultdict(list)
    for pos, i in enumerate(i for g in groups for i in g):
        bins[ds.sizes[i]].append((pos, i))
    raw = refined = None
    for n, items in sorted(bins.items(), key=lambda k: -len(k[1])):
        width = max(1, 3072 // (5 * n))
        for start in range(0, len(items), width):
            into, ids = zip(*items[start : start + width], strict=True)
            x, a, r, y, t = op.inputs(ids, bank, ds, table)
            out = torch.stack([y.float()] + [nets[k](x, a, r) for k in ARMS], 1)
            v = reader.same_length(out.flatten(0, 1), "fp32_raw").reshape(
                len(ids), 5, n, -1
            )
            mask = torch.stack([bank.pools[i] for i in ids])[:, None]
            u = mask @ out
            z = mask @ v
            if refined is None:
                refined = z.new_empty((4 * len(groups), *z.shape[1:]))
                raw = u.new_empty((4 * len(groups), *u.shape[1:]))
            refined[list(into)] = z
            raw[list(into)] = u

    def stats(x):
        p = x.unflatten(0, (len(groups), 4))
        m = h.measure.scores(p)
        return np.stack(
            [
                np.stack([m[axis][k] for k in h.report.FIELDS], axis=-1)
                for axis in h.report.AXES
            ],
            axis=1,
        ), moments(p)

    return stats(raw), stats(refined)


@torch.no_grad()
def operations(root):
    study, ds, _ = h.data.prepare(root)
    h.data.extract(ds)
    nets, weights = h6.models_for(root / h6.VERSION / chosen.TRAINING, ARMS, root)
    table = h6.load_table(root)
    ident = dict(
        version="ops32-v1",
        base=chosen.TRAINING,
        weights=weights,
        design=h.data.DESIGN,
        features=ds.key,
        arms=list(ARMS),
        swap=list(op.METHODS),
        axes=list(h.report.AXES),
        stages=["raw", "refined"],
        fields=list(h.report.FIELDS),
        code={f.name: gd._digest(f) for f in HERE.glob("moss_*.py")},
        precision="FP32 raw refiner, BF16 features, FP32 decoder",
        swap_model="H6-key",
        center=dict(
            shape=[144, 3, 3, 4, 4],
            axes=["x", "y", "second"],
            component=["total", "mean", "deviation"],
            fields=["zero", "student", "dot", "loss"],
            denominator="mean teacher squared activation across 12 scenes and 4 corners per task-language-template-x-y-region",
        ),
    )
    folder = root / "ops32-v1" / cell.signature(ident)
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
                start = time.monotonic()
                reader.counts.clear()
                print("OPS3.2", key, flush=True)
                (pre, pre_center), (post, post_center) = compute(
                    groups, bank, ds, table, nets, reader
                )
                index, changes = op.swap(
                    groups, bank, ds, table, {"hybrid": nets["H6-key"]}, reader
                )
                payload = op.blob(
                    dict(
                        native=post,
                        raw=pre,
                        index=index,
                        swap=changes,
                        raw_center=pre_center,
                        refined_center=post_center,
                    )
                )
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
            parts.append(op.validate(path, meta, key, folder.name))
    test = np.stack(parts).reshape(4, 2, 12, 6, 12, 4, 4, 7)[:, 1, 8:, 4:]
    for i, tag in enumerate(ARMS):
        a = test[..., i, :].reshape(-1, 4, 7).mean(0)
        print(tag, 100 * (1 - a[:, 3] / a[:, 0]), flush=True)
    result = Path("/content") / f"OPS-3.2-{folder.name[:10]}.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for f in [folder / "manifest.json", *files]:
                z.write(f, f.name)

    cell.atomic(result, write)
    cell.atomic(folder / result.name, lambda tmp: tmp.write_bytes(result.read_bytes()))
    print("OPS32", folder.name, gd._digest(result), flush=True)
