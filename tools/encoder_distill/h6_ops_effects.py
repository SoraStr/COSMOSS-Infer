"""Diagnostics for OPS-3.2. Attribute paired error changes to the common mean and scene residual.

Each translation is tied to its counterpart. The 12 scenes define the empirical mean,
so these intervals vary the edit menu while holding these scenes fixed. They do not
estimate uncertainty over unseen scenes or retraining. Also show every task, each
wording and leave-one-factor-out ranges. The scale matches the saved scene moments.
"""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from audit_ops3 import require, sha, write
from audit_ops32 import ARMS, AXES, BLOCKS, check_moments


def multiplicities(rng, n, repetitions=10000):
    arr = rng.integers(n, size=(repetitions, 2, n))
    return (arr[..., None] == np.arange(n)).sum(2)


def changes(values):
    # [task, language, template, X, Y, axis, component, model, statistic]
    require(values.shape == (2, 2, 2, 12, 6, 3, 3, 4, 4), "incomplete moments")
    selected = values[:, :, :, 8:, 4:].mean(1)
    rng = np.random.default_rng(311921)
    counts = multiplicities(rng, 4)[..., None] * multiplicities(rng, 2)[:, :, None, :]
    result = []
    for t, template in enumerate(["orig", "rewrite"]):
        for task, sl in [
            ("all", slice(None)),
            ("object_position", slice(1)),
            ("attribute_count", slice(1, 2)),
        ]:
            v = selected[sl, t]
            weights = counts[:, sl].reshape(len(counts), -1)
            n = weights.shape[1]
            require((weights.sum(1) == n).all(), "draw sizes")
            # Delete one X or Y in one task; preserve equal weighting of tasks.
            leave = []
            for k in range(len(v)):
                for axis in (1, 2):
                    for i in range(v.shape[axis]):
                        w = np.ones(v.shape[:3])
                        if axis == 1:
                            w[k, i, :] = 0
                        else:
                            w[k, :, i] = 0
                        leave.append(
                            (w / w.sum(axis=(1, 2), keepdims=True)).reshape(-1)
                        )
            mat = np.vstack([np.ones(n), weights, *leave])
            cube = (mat @ v.reshape(n, -1)).reshape(len(mat), 3, 3, 4, 4)
            for j, axis in enumerate(AXES[1:]):
                for ref, model in [
                    ("H5-ref", "H6-key"),
                    ("H6-base", "H6-key"),
                    ("H6-joint", "H6-key"),
                ]:
                    base = cube[:, j, :, ARMS.index(ref)]
                    cur = cube[:, j, :, ARMS.index(model)]
                    need = base[:, 0, 0]
                    require((need > 0).all(), "zero denominator")
                    contribution = 100 * (base[:, :, 3] - cur[:, :, 3]) / need[:, None]
                    np.testing.assert_allclose(
                        contribution[:, 0],
                        contribution[:, 1:].sum(1),
                        atol=1e-8,
                        rtol=1e-8,
                    )
                    for c, component in enumerate(["total", "mean", "deviation"]):
                        point = contribution[0, c]
                        draw = contribution[1 : len(weights) + 1, c]
                        loo = contribution[len(weights) + 1 :, c]
                        lo, hi = np.percentile(draw, [2.5, 97.5])
                        signal = base[0, c, 0]
                        result.append(
                            {
                                "task": task,
                                "template": template,
                                "axis": axis,
                                "component": component,
                                "reference": ref,
                                "candidate": model,
                                "paired_edits": n,
                                "teacher_signal_share": signal / need[0],
                                "reference_skill": 100 * (1 - base[0, c, 3] / signal)
                                if signal > 0
                                else None,
                                "candidate_skill": 100 * (1 - cur[0, c, 3] / signal)
                                if signal > 0
                                else None,
                                "contribution_pp": point,
                                "fixed_scene_lo": lo,
                                "fixed_scene_hi": hi,
                                "drop_one_min": loo.min(),
                                "drop_one_max": loo.max(),
                            }
                        )
    return result


def main(src, out):
    record = json.loads((out / "audit.json").read_text())
    require(
        sha(src.read_bytes()) == record["sha256"], "run the primary OPS audit first"
    )
    rows = []
    with ZipFile(src) as z:
        for stage in ["raw", "refined"]:
            vals = []
            for key in BLOCKS:
                with np.load(
                    io.BytesIO(z.read(key + ".npz")), allow_pickle=False
                ) as data:
                    v = data[stage + "_center"]
                    check_moments(v)
                    vals.append(v)
            values = np.array(vals).reshape(2, 2, 2, 12, 6, 3, 3, 4, 4)
            rows.extend({"stage": stage, **r} for r in changes(values))
    write(out / "contributions.csv", rows)
    for r in rows:
        if (
            r["stage"] == "refined"
            and r["template"] == "rewrite"
            and r["task"] == "all"
            and r["reference"] == "H5-ref"
        ):
            print(
                r["axis"],
                r["component"],
                *(
                    round(r[k], 4)
                    for k in (
                        "teacher_signal_share",
                        "reference_skill",
                        "candidate_skill",
                        "contribution_pp",
                        "fixed_scene_lo",
                        "fixed_scene_hi",
                    )
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
