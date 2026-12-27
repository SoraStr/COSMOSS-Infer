"""Summarize within-run input swaps. Inventory repeated lexical items before interpreting the sample size."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from audit_ops3 import require, sha, write
from audit_ops32 import BLOCKS, PREV, SWAP


def summarize(src, ref, out):
    report = json.loads((out / "audit.json").read_text())
    require(
        sha(src.read_bytes()) == report["sha256"] and sha(ref.read_bytes()) == PREV,
        "run audit_ops32 first",
    )
    results = []
    for label, archive in [("H5-Blackwell", ref), ("H6-A100", src)]:
        data = []
        with ZipFile(archive) as z:
            for k, block in enumerate(BLOCKS):
                with np.load(
                    io.BytesIO(z.read(block + ".npz")), allow_pickle=False
                ) as ds:
                    idx, values = ds["index"], ds["swap"][:, 1]
                pos, ax = idx.T
                t, x, y, _ = np.unravel_index(pos, (2, 12, 6, 12))
                for i, axis in enumerate(("x", "y")):
                    sel = (t == 1) & (x >= 8) & (y >= 4) & (ax == i)
                    raw = values[sel]
                    data.append(raw)
                    results.append(
                        record(
                            raw,
                            label,
                            block,
                            axis,
                            ",".join(
                                str(q)
                                for q in sorted(set((x if i == 0 else y)[sel].tolist()))
                            ),
                        )
                    )
        results.append(record(np.concatenate(data), label, "all", "all", ""))
    write(out / "paired_streams.csv", results)
    for r in results:
        if r["block"] == "all" or (
            r["block"] == "attribute_count-zh" and r["axis"] == "y"
        ):
            print(r)


def record(arr, model, block, axis, edits):
    e = arr[:, 0, 0].mean()
    require(e > 0, "weak denominator")
    pred = arr[:, 2, 3]
    additive = arr[:, 3, 3]
    return {
        "model": model,
        "block": block,
        "axis": axis,
        "indices": edits,
        "n": len(arr),
        "teacher_energy": e,
        "joint_beats_sum": int((pred < additive).sum()),
        "improvement_pp": 100 * (additive.mean() - pred.mean()) / e,
        **{
            name: 100 * (1 - arr[:, j, 3].mean() / e) for j, name in enumerate(SWAP[:4])
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("src", "ref", "out"):
        parser.add_argument(key, type=Path)
    summarize(**vars(parser.parse_args()))
