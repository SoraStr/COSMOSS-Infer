"""Exploratory paired counts. Separate baseline offsets from target, spill and mixed effects."""

from itertools import product

import numpy as np

from audit_h4_images import csv_out, need
from moss_h12_grid import ARMS, SEEDS, roster


def operations(by, out):
    rows = roster()
    detail = []
    for arm, seed in product(ARMS, SEEDS):
        for j in range(0, len(rows), 4):
            group = rows[j : j + 4]
            q = [by[f"{r['id']}_{seed}_{arm}"] for r in group]
            values = np.array([[r["observed_a"], r["observed_b"]] for r in q], float)
            valid = all(r["valid"] for r in q)
            # Rows are 22,23,32,33. Only the edited coordinate is supposed to change.
            dA0, dA1 = values[2] - values[0], values[3] - values[1]
            dB0, dB1 = values[1] - values[0], values[3] - values[2]
            mix = dA1 - dA0
            need(np.array_equal(mix, dB1 - dB0), "mixed partial mismatch")
            baseline = values[0] - 2
            entry = {
                "arm": arm,
                "seed": seed,
                "lang": group[0]["lang"],
                "family": group[0]["family"],
                "valid": int(valid),
                "exact": int(all(r["free"] for r in q)),
                "all_placed": int(all(r["placed"] for r in q)),
                "unmixed": int(valid and not mix.any()),
                "translation": int(
                    valid
                    and np.all(
                        values - values[0] == np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
                    )
                ),
            }
            for k, d in [
                ("offset", baseline),
                ("a2", dA0 - [1, 0]),
                ("a3", dA1 - [1, 0]),
                ("b2", dB0 - [0, 1]),
                ("b3", dB1 - [0, 1]),
                ("mixed", mix),
            ]:
                for i in range(2):
                    entry[k + str(i)] = int(d[i]) if valid else None
            detail.append(entry)
    csv_out(out / "corners.csv", detail)
    table = []
    for arm in ARMS:
        group = [r for r in detail if r["arm"] == arm]
        summary = {
            k: sum(r[k] for r in group)
            for k in ("valid", "exact", "all_placed", "unmixed", "translation")
        }
        need(
            summary["exact"] <= summary["translation"] <= summary["unmixed"],
            "inconsistent quartet",
        )
        # Hold language, noise, axis and the other count fixed before centering over item pairs.
        for field, coords in {
            "target": ["a20", "a30", "b21", "b31"],
            "spill": ["a21", "a31", "b20", "b30"],
            "mixed": ["mixed0", "mixed1"],
            "offset": ["offset0", "offset1"],
        }.items():
            common = residual = total = n = 0
            for lang, s, k in product(["zh", "en"], SEEDS, coords):
                x = np.array(
                    [
                        r[k]
                        for r in group
                        if r["valid"] and r["lang"] == lang and r["seed"] == s
                    ],
                    float,
                )
                if len(x):
                    common += float(x.sum() ** 2 / len(x))
                    residual += float(((x - x.mean()) ** 2).sum())
                    total += float((x**2).sum())
                    n += len(x)
            need(abs(common + residual - total) < 1e-8, "variance decomposition")
            table.append(
                dict(
                    arm=arm,
                    field=field,
                    quads=len(group),
                    **summary,
                    n=n,
                    common=common / n if n else None,
                    residual=residual / n if n else None,
                    mse=total / n if n else None,
                )
            )
    csv_out(out / "operations.csv", table)
    return table
