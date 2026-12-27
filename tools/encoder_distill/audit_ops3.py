"""CPU replay of OPS-3. Match archived H3.1 targets and inspect each intervention separately."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def require(ok, s):
    if not ok:
        raise ValueError(s)


def sha(x):
    return hashlib.sha256(
        x
        if isinstance(x, bytes)
        else json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def measure(x):
    u = x.reshape(-1, 7)
    z, p, d, l = u.mean(0)[:4]
    return dict(
        n=len(u),
        skill_pct=float(100 * (1 - l / z)),
        loss=float(l),
        zero=float(z),
        amp=float((p / z) ** 0.5),
        cosine=float(d / np.sqrt(z * p)),
        projection=float(d / z),
        win=int((u[:, 3] < u[:, 0]).sum()),
    )


def replay(result, runner, previous, out):
    out.mkdir(exist_ok=True, parents=True)
    blocks = [
        "object_position-zh",
        "object_position-en",
        "attribute_count-zh",
        "attribute_count-en",
    ]
    require(
        sha(previous.read_bytes())
        == "821eab9a25f0136c1767bee666a7459dbde749060a280f8fa7fa8b3275c9031b",
        "H3.1 digest",
    )
    with ZipFile(previous) as base:
        q = json.loads(base.read("manifest.json"))
        prev = np.load(io.BytesIO(base.read("measurements.npz")), allow_pickle=False)[
            "native"
        ]
    arrays = []
    swap = []
    inds = []
    runs = []
    cal = []
    count = 0
    with ZipFile(result) as z, ZipFile(runner) as p:
        require(z.testzip() is None and p.testzip() is None, "Bad CRC")
        doc = json.loads(z.read("manifest.json"))
        run = sha(doc)[:20]
        require(
            run in ("79c61cc60c81ba662578", "8f879d9a709dc410f82c")
            and doc["design"] == q["inputs"]["design"]
            and doc["features"] == q["features"],
            "Context changed",
        )
        for k, h in doc["code"].items():
            require(sha(p.read(k)) == h, k)
        for b, key in enumerate(blocks):
            record = json.loads(z.read(key + ".json"))
            a = z.read(key + ".npz")
            runs.append(record)
            require(
                record["sha"] == sha(a)
                and record["part"] == key
                and record["run"] == run,
                "checkpoint mismatch",
            )
            with np.load(io.BytesIO(a), allow_pickle=False) as data:
                x, y, i = [data[k] for k in ("native", "swap", "index")]
            require(
                x.shape == (1728, 4, 4, 7)
                and y.shape == (record["count"], 2, 5, 7)
                and i.shape == (len(y), 2),
                "array shape",
            )
            require(
                len(set(map(tuple, i))) == len(i)
                and (i >= 0).all()
                and (i[:, 0] < 1728).all()
                and (i[:, 1] < 2).all(),
                "invalid matching",
            )
            for v in (x, y):
                require(
                    np.isfinite(v).all()
                    and (v[..., 0:2] >= 0).all()
                    and (v[..., 3:] >= 0).all(),
                    "nonfinite values",
                )
                np.testing.assert_allclose(
                    v[..., 3], v[..., 0] + v[..., 1] - 2 * v[..., 2], atol=2e-13, rtol=0
                )
                np.testing.assert_allclose(
                    v[..., 3], v[..., 4:].mean(-1), atol=2e-13, rtol=0
                )
                require(
                    np.max(v[..., 2] ** 2 - v[..., 0] * v[..., 1]) < 1e-13,
                    "projection geometry",
                )
                require(
                    np.max(abs(v[..., 0] - v[..., :1, 0])) < 1e-13, "target mismatch"
                )
            require(np.array_equal(x[..., 0], prev[b, ..., 0]), "H3.1 target drift")
            require(
                sum(record["reader"].values()) == 1728 * 4 * 5 + len(y) * 6,
                "Reader accounting",
            )
            require(
                np.max(abs(y[:, :, 3, 2] - y[:, :, 0, 2] - y[:, :, 1, 2])) < 1e-13,
                "sum",
            )
            require(
                np.max(abs(y[:, :, 4, 2] - y[:, :, 2, 2] + y[:, :, 3, 2])) < 1e-13,
                "nonadditive",
            )
            arrays.append(x)
            swap.append(y)
            inds.append(np.column_stack([np.full(len(i), b), i]))
            count += len(i)
    A = np.stack(arrays).reshape(4, 2, 12, 6, 12, 4, 4, 7)
    B = prev.reshape(A.shape)
    combined = np.concatenate([B, A], axis=-2)
    tags = q["schema"]["arms"] + doc["arms"]
    names = doc["axes"]
    tables = []
    swapout = []
    interval = []
    for t, template in enumerate(["orig", "rewrite"]):
        for xx, xset in enumerate(["seen", "h3", "fresh"]):
            for yy, yset in enumerate(["seen", "form", "fresh"]):
                a = combined[:, t, xx * 4 : xx * 4 + 4, yy * 2 : yy * 2 + 2]
                for name, ids in [(k, [b]) for b, k in enumerate(blocks)] + [
                    ("all", range(4)),
                    ("object_position", [0, 1]),
                    ("attribute_count", [2, 3]),
                ]:
                    for j, axis in enumerate(names):
                        for k, arm in enumerate(tags):
                            tables.append(
                                dict(
                                    block=name,
                                    template=template,
                                    x=xset,
                                    y=yset,
                                    axis=axis,
                                    arm=arm,
                                    **measure(a[ids, ..., j, k, :]),
                                )
                            )
    primary = combined[:, 1, 8:, 4:].reshape(2, 2, 4, 2, 12, 4, len(tags), 7).mean(1)
    rng = np.random.default_rng(310142)
    sw = []
    for size, kk in [(12, 1), (4, 2), (2, 2)]:
        ids = rng.integers(0, size, (10000, kk, size))
        sw.append((ids[..., None] == np.arange(size)).sum(2))
    s, x, y = sw
    weights = (
        x[:, :, :, None, None]
        * y[:, :, None, :, None]
        * s[:, None, :, :][:, :, :1, None, :]
    ).reshape(10000, -1)
    for arm_i, arm in enumerate(tags):
        for j, axis in enumerate(names):
            t = primary[..., j, arm_i, :].reshape(192, 7)
            v = t[:, 3]
            for ref in (("zero","H2-E","ctx-own","start-own") if "ctx-own" in tags else ("zero", "H2-E", "hybrid", "lex")):
                if ref == arm:
                    continue
                u = (
                    t[:, 0]
                    if ref == "zero"
                    else primary[..., j, tags.index(ref), 3].reshape(-1)
                )
                gain = 100 * (1 - v.mean() / u.mean())
                lo, hi = np.percentile(
                    100 * (1 - (weights @ v) / (weights @ u)), [2.5, 97.5]
                )
                interval.append(
                    dict(
                        arm=arm,
                        axis=axis,
                        ref=ref,
                        gain=gain,
                        cross_low=lo,
                        cross_high=hi,
                    )
                )
    b, idx, axis = np.concatenate(inds).T
    t, x, y, scene = np.unravel_index(idx, (2, 12, 6, 12))
    V = np.concatenate(swap)
    for ax in (0, 1):
        for name, mask in [
            ("all", b >= 0),
            ("fresh", (t == 1) & (x >= 8) & (y >= 4)),
            ("seen", (t == 0) & (x < 4) & (y < 2)),
        ]:
            for block, select in [
                ("all", b >= 0),
                ("object_position", b < 2),
                ("attribute_count", b >= 2),
            ]:
                use = mask & (axis == ax) & select
                if not use.any():
                    continue
                for st, label in enumerate(doc["stages"]):
                    z = V[use, st]
                    for m, method in enumerate(doc["swap"]):
                        swapout.append(
                            dict(
                                block=block,
                                axis="xy"[ax],
                                subset=name,
                                stage=label,
                                method=method,
                                **measure(z[:, m]),
                            )
                        )
                    # Improvement in energy from joint vs. summing both single-stream edits includes a cross term.
                    c = z[:, 3, 3] - z[:, 2, 3]
                    d = z[:, 4, 1]
                    target = z[:, 2, 0]
                    cal.append(
                        dict(
                            block=block,
                            axis="xy"[ax],
                            subset=name,
                            stage=label,
                            n=len(c),
                            benefit=100 * c.mean() / target.mean(),
                            energy=100 * d.mean() / target.mean(),
                            winner=int((c > 0).sum()),
                        )
                    )
    for name, v in [
        ("grid", tables),
        ("swaps", swapout),
        ("paired", interval),
        ("nonadditive", cal),
    ]:
        write(out / (name + ".csv"), v)
    info = dict(
        run=run,
        zip=sha(result.read_bytes()),
        runner=sha(runner.read_bytes()),
        eligible_edges=count,
        possible_edges=13824,
        sec=sum(m["seconds"] for m in runs),
        readouts=sum(sum(m["reader"].values()) for m in runs),
        anchors_verified=6912 * 4,
        previous_matches="all target energies identical",
    )
    text = json.dumps(info, indent=2)
    (out / "audit.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["result", "runner", "previous", "out"]:
        p.add_argument(name, type=Path)
    replay(**vars(p.parse_args()))
