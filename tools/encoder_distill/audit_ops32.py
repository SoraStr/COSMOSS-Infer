"""Recheck all OPS-3.2 response moments, within-A100 effects and scene decompositions."""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_ops3 import measure, require, sha, write

PROGRAM = "6b357e0e1f35aa709863bbf798487d124ea810c2f82f6b5690b6f9c4daa6c55a"
DESIGN = "de823b8fcfae1b82ba37ea224fb05a0a006a21bf37c059214b5d1e6ffdfdfbc6"
ARMS = ["H5-ref", "H6-base", "H6-joint", "H6-key"]
BLOCKS = [
    "object_position-zh",
    "object_position-en",
    "attribute_count-zh",
    "attribute_count-en",
]
AXES = ["first", "x", "y", "second"]
SWAP = [
    "liquid_change",
    "carrier_change",
    "joint_change",
    "sum_separate",
    "joint_minus_sum",
]
PREV = "7a89a2f081399e8788566a2355fc45e43e4a6a08d88aafccee2783388b3a1d4e"
REFS = {
    "H6-base": "4b0204552a3ea09d434d959f619d1927152e1e5afaac8ba6e76d57ad5e91782f",
    "H6-joint": "432ca2beae1f3a3c11d5e1d8c2df15ec7e5480e21afe953bb2a3892c48c62205",
    "H6-key": "6dead6083959b3457304b3c5bec7dc23e0708789644e00eeac445343f33e9d8e",
}


def validate(y, regions=True):
    require(y.dtype == np.float64 and np.isfinite(y).all(), "nonfinite or dtype")
    z, p, d, l = np.moveaxis(y[..., :4], -1, 0)
    require((z >= 0).all() and (p >= 0).all() and (l >= 0).all(), "negative energy")
    require((d * d <= z * p * (1 + 2e-10) + 1e-16).all(), "angle")
    np.testing.assert_allclose(z + p - 2 * d, l, rtol=2e-10, atol=1e-13)
    require(abs(z - z[..., :1]).max() < 1e-12, "teacher differs across arms")
    if regions:
        require((y[..., 4:] >= 0).all(), "negative regional error")
        np.testing.assert_allclose(y[..., 4:].mean(-1), l, rtol=2e-10, atol=1e-13)


def check_moments(m):
    require(m.shape == (144, 3, 3, 4, 4), "scene shape")
    validate(m, False)
    np.testing.assert_allclose(
        m[:, :, 0], m[:, :, 1] + m[:, :, 2], rtol=1e-10, atol=1e-13
    )
    return float(abs(m[:, :, 0] - m[:, :, 1] - m[:, :, 2]).max())


def intervals(first, arms=ARMS):
    # Average translation pairs. Resample X and Y within task and the common scene set.
    v = first.reshape(2, 2, 2, 12, 6, 12, 4, len(arms), 7)[:, :, 1, 8:, 4:].mean(1)
    rng = np.random.default_rng(310142)

    def counts(n, b):
        return (rng.integers(n, size=(10000, b, n))[..., None] == np.arange(n)).sum(2)

    s = counts(12, 1)[:, 0]
    x = counts(4, 2)
    y = counts(2, 2)
    weights = (
        x[:, :, :, None, None] * y[:, :, None, :, None] * s[:, None, None, None, :]
    ).reshape(10000, 192)
    require(np.all(weights.sum(1) == 192), "bad bootstrap size")
    boot = weights @ v.reshape(192, -1)
    boot = boot.reshape(-1, 4, len(arms), 7)
    summary = []
    for j, axis in enumerate(AXES):
        for i, arm in enumerate(arms):
            for ref in ("zero", *arms):
                if arm == ref:
                    continue
                b, f = (i, 0) if ref == "zero" else (arms.index(ref), 3)
                sample = 100 * (1 - boot[:, j, i, 3] / boot[:, j, b, f])
                gain = 100 * (1 - v[..., j, i, 3].mean() / v[..., j, b, f].mean())
                lo, hi = np.percentile(sample, [2.5, 97.5])
                summary.append(
                    dict(arm=arm, axis=axis, ref=ref, improvement=gain, low=lo, high=hi)
                )
    return summary


def tables(arrays):
    summary = []
    center = []
    interval = []
    groups = [
        ("all", slice(None)),
        ("object_position", slice(2)),
        ("attribute_count", slice(2, 4)),
    ] + [(k, slice(i, i + 1)) for i, k in enumerate(BLOCKS)]
    for stage, key in [("raw", "raw"), ("refined", "native")]:
        native = arrays[key]
        cube = native.reshape(4, 2, 12, 6, 12, 4, 4, 7)
        m = arrays[stage + "_center"].reshape(4, 2, 12, 6, 3, 3, 4, 4)
        for entry in intervals(native):
            interval.append(dict(stage=stage, **entry))
        for t, temp in enumerate(("orig", "rewrite")):
            for ix, sx in enumerate(("seen", "h3", "fresh")):
                for iy, sy in enumerate(("seen", "form", "fresh")):
                    for name, idx in groups:
                        pick = (
                            idx,
                            t,
                            slice(ix * 4, ix * 4 + 4),
                            slice(iy * 2, iy * 2 + 2),
                        )
                        a = cube[pick]
                        z = m[pick].reshape(-1, 3, 3, 4, 4)
                        for k, arm in enumerate(ARMS):
                            common = dict(
                                stage=stage,
                                task=name,
                                template=temp,
                                x=sx,
                                y=sy,
                                arm=arm,
                            )
                            for j, axis in enumerate(AXES):
                                summary.append(
                                    dict(
                                        **common, axis=axis, **measure(a[..., j, k, :])
                                    )
                                )
                                if not j:
                                    continue
                                mean = z[:, j - 1, :, k, :].mean(0)
                                for num, term in enumerate(
                                    ("total", "mean", "deviation")
                                ):
                                    target, pred, dot, err = mean[num]
                                    center.append(
                                        dict(
                                            **common,
                                            axis=axis,
                                            term=term,
                                            operations=len(z),
                                            target=target,
                                            estimate=pred,
                                            dot=dot,
                                            loss=err,
                                            skill=100 * (1 - err / target)
                                            if target > 0
                                            else None,
                                            signal_fraction=target / mean[0, 0],
                                            error_fraction=err / mean[0, 3]
                                            if mean[0, 3] > 0
                                            else None,
                                            contribution=100
                                            * (target - err)
                                            / mean[0, 0],
                                        )
                                    )
    return summary, center, interval


def swaps(sets):
    rows = []
    gain = []
    for i, block in enumerate(BLOCKS):
        z = sets[i]["swap"]
        pos, axis = sets[i]["index"].T
        t, x, y, s = np.unravel_index(pos, (2, 12, 6, 12))
        for j, name in enumerate(("x", "y")):
            for cohort, mask in [
                ("all", axis == j),
                ("rewrite_fresh", (axis == j) & (t == 1) & (x >= 8) & (y >= 4)),
                ("orig_seen", (axis == j) & (t == 0) & (x < 4) & (y < 2)),
            ]:
                if not mask.any():
                    continue
                for level, stage in enumerate(("raw", "refined")):
                    a = z[mask, level]
                    base = dict(block=block, axis=name, cohort=cohort, stage=stage)
                    for m, method in enumerate(SWAP):
                        rows.append(dict(**base, method=method, **measure(a[:, m])))
                    # t = teacher change, a = sum of one-stream changes, r = joint - a.
                    # loss(a) - loss(a+r) = 2<t-a,r> - ||r||². All energies use the same paired denominator.
                    error_delta = a[:, 3, 3] - a[:, 2, 3]
                    interaction = a[:, 4, 1]
                    target = a[:, 2, 0]
                    gain.append(
                        dict(
                            **base,
                            n=len(a),
                            joint_benefit_pp=100 * error_delta.mean() / target.mean(),
                            interaction_energy_pct=100
                            * interaction.mean()
                            / target.mean(),
                            benefit_count=int((error_delta > 0).sum()),
                            teacher_projection_pct=100
                            * a[:, 4, 2].mean()
                            / target.mean(),
                        )
                    )
    return rows, gain


def main(result, runner, out, previous=None):
    out.mkdir(exist_ok=True, parents=True)
    require(sha(runner.read_bytes()) == PROGRAM, "wrong A100 runner")
    if previous is not None:
        require(sha(previous.read_bytes()) == PREV, "unexpected prior archive")
    runs = []
    sets = []
    maxerr = 0
    bridge = []
    with ZipFile(result) as z, ZipFile(runner) as src:
        require(
            z.testzip() is None and len(z.namelist()) == len(set(z.namelist())) == 9,
            "invalid zip",
        )
        doc = json.loads(z.read("manifest.json"))
        run = sha(doc)[:20]
        require(
            doc["arms"] == ARMS
            and doc["axes"] == AXES
            and doc["swap"] == SWAP
            and doc["design"] == DESIGN
            and doc["base"] == "2448f82eaa620cc2e682",
            "protocol drift",
        )
        require(
            doc["weights"]["H5-ref"] == dict(arm="ctx", train="1487e9f2fbf90dd32cbc")
            and all(doc["weights"][k]["sha"] == h for k, h in REFS.items()),
            "weight metadata",
        )
        require(
            "A100" in doc["runtime"]["gpu"] and doc["placement"] == "task-language",
            "device",
        )
        for name, h in doc["code"].items():
            require(sha(src.read(name)) == h, name)
        for b, block in enumerate(BLOCKS):
            rec = json.loads(z.read(block + ".json"))
            runs.append(rec)
            buf = z.read(block + ".npz")
            require(
                rec["run"] == run and sha(buf) == rec["sha"] and rec["part"] == block,
                "wrong segment",
            )
            with np.load(io.BytesIO(buf), allow_pickle=False) as data:
                all_data = dict(data)
            sets.append(all_data)
            for stage in ["native", "raw"]:
                v = all_data[stage]
                require(v.shape == (1728, 4, 4, 7), "missing groups")
                validate(v)
            for key in ["raw_center", "refined_center"]:
                maxerr = max(maxerr, check_moments(all_data[key]))
            index = all_data["index"]
            n = len(index)
            swap = all_data["swap"]
            require(
                n == rec["count"] == [3168, 3024, 2160, 2592][b]
                and len(set(map(tuple, index))) == n
                and swap.shape == (n, 2, 5, 7),
                "swap size",
            )
            require(
                (index >= 0).all()
                and index[:, 0].max() < 1728
                and index[:, 1].max() < 2,
                "bad swap index",
            )
            validate(swap)
            np.testing.assert_allclose(
                swap[:, :, 3, 2],
                swap[:, :, 0, 2] + swap[:, :, 1, 2],
                atol=2e-13,
                rtol=1e-10,
            )
            np.testing.assert_allclose(
                swap[:, :, 4, 2],
                swap[:, :, 2, 2] - swap[:, :, 3, 2],
                atol=2e-13,
                rtol=1e-10,
            )
            require(sum(rec["reader"].values()) == 34560 + n * 6, "forward count")
            if previous is not None:
                with (
                    ZipFile(previous) as prev,
                    np.load(
                        io.BytesIO(prev.read(block + ".npz")), allow_pickle=False
                    ) as data,
                ):
                    require(
                        np.array_equal(index, data["index"]), "matched edges changed"
                    )
                    a = data["native"][:, :, 1, :]
                    u = all_data["native"][:, :, 0, :]
                    for i, axis in enumerate(AXES):
                        for field, name in [(0, "teacher_energy"), (3, "H5_loss")]:
                            v0 = a[:, i, field]
                            v1 = u[:, i, field]
                            bridge.append(
                                dict(
                                    block=block,
                                    axis=axis,
                                    field=name,
                                    blackwell=v0.mean(),
                                    a100=v1.mean(),
                                    relative_change=100 * (v1.mean() / v0.mean() - 1),
                                    mean_abs_difference=abs(v0 - v1).mean(),
                                )
                            )
    arrays = {
        k: np.stack([row[k] for row in sets])
        for k in ("native", "raw", "raw_center", "refined_center")
    }
    summary, center, interval = tables(arrays)
    swap_rows, benefit = swaps(sets)
    for file, data in [
        ("grid", summary),
        ("scene", center),
        ("intervals", interval),
        ("swap", swap_rows),
        ("interaction", benefit),
        ("device", bridge),
    ]:
        if data:
            write(out / (file + ".csv"), data)
    calls = Counter()
    for rec in runs:
        calls.update(rec["reader"])
    report = dict(
        run=run,
        runtime=doc["runtime"],
        sha256=sha(result.read_bytes()),
        groups=6912,
        edges=sum(r["count"] for r in runs),
        max_identity_error=maxerr,
        seconds=sum(r["seconds"] for r in runs),
        peak_gib=max(r["peak_gib"] for r in runs),
        calls=dict(calls),
        tuning=runs[-1]["paths"],
        fallbacks=runs[-1]["fallbacks"],
    )
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print({k: v for k, v in report.items() if k not in ("tuning", "fallbacks")})
    for row in interval:
        if (
            row["stage"] == "refined"
            and row["arm"] == "H6-key"
            and row["ref"] in ("zero", "H5-ref")
        ):
            print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("result", "runner", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--previous", type=Path)
    main(**vars(parser.parse_args()))
