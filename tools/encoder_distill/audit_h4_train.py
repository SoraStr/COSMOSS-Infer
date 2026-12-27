"""Recalculate every selected H4 dev score and paired natural-prompt intervals from row data."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def require(v, msg):
    if not v:
        raise ValueError(msg)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read(z, k):
    return json.loads(z.read(k + ".json"))


def audit(result, runner, out):
    out.mkdir(exist_ok=True, parents=True)
    require(
        digest(result.read_bytes())
        == "af5e8d6055b2a12fb947b234c76d8046a360aa6b6b0ba940472f5e92a77c16bf",
        "download mismatch",
    )
    with ZipFile(result) as z, ZipFile(runner) as p:
        require(z.testzip() is None and p.testzip() is None, "damaged archive")
        config = read(z, "manifest")
        run = digest(json.dumps(config, sort_keys=True, ensure_ascii=False).encode())[
            :20
        ]
        require(run == "9815d1f8e20eb24f8195", "Run mismatch")
        for k, h in config["code"].items():
            require(digest(p.read(k)) == h, k)
        idx = read(z, "dev_ids")
        a = np.array(idx)
        stats = read(z, "stats")
        require(len(idx) == len({(r[0], r[3]) for r in idx}) == 3162, "Eval roster")
        summary = read(z, "baselines")
        arrays = {}
        epochs = {}
        for v in config["options"]["variants"]:
            r = read(z, v + "/report")
            h = read(z, v + "/curve")
            scores = []
            for i, rec in enumerate(h):
                d = rec["dev"]
                s = 0.8 * d["natural"]["all"]["rmse"] + 0.2 * d["joint"]["edit"]["rmse"]
                scores.append(s)
                require(
                    abs(s - rec["score"]) < 1e-12
                    and rec["epoch"] == i + 1
                    and rec["steps"] == sum(k["epoch_steps"] for k in h[: i + 1]),
                    "bad training trajectory",
                )
            require(
                len(h) == 16
                and int(np.argmin(scores)) + 1 == r["best_epoch"]
                and r["dev"] == h[r["best_epoch"] - 1]["dev"],
                "bad selection",
            )
            epochs[v] = dict(
                steps=h[-1]["steps"],
                best=r["best_epoch"],
                params=r["participating_params"],
                weight=r["sha"],
                seconds=sum(row["seconds"] for row in h),
            )
            summary[v] = r["dev"]
        for name in summary:
            k = name + "/dev" if name in epochs else name
            ar = (
                np.load(io.BytesIO(z.read(k + ".npy")), allow_pickle=False)
                .reshape(len(idx), 5, 3)
                .astype(float)
            )
            require(
                np.isfinite(ar).all()
                and (ar[:, :, :2] >= 0).all()
                and (ar[:, :, 0] % 1 == 0).all()
                and (np.abs(ar[:, :, 2]) <= ar[:, :, 0] + 1e-4).all(),
                "invalid row data",
            )
            np.testing.assert_allclose(ar[:, 3:, 0].sum(1), ar[:, 0, 0])
            require((ar[:, 2, 0] <= ar[:, 3, 0]).all(), "unknown count")
            if arrays:
                np.testing.assert_equal(ar[:, :, 0], arrays["H1-A"][:, :, 0])
            arrays[name] = ar
    masks = {}
    for group, n in [("natural", 1626), ("joint", 1536)]:
        s = a[:, 0] == group
        require(s.sum() == n, "wrong roster")
        masks[group] = s
        for j in (1, 2):
            for key in np.unique(a[s, j]):
                masks[group + "_" + key] = s & (a[:, j] == key)
    rows = []
    for model, d in summary.items():
        require(set(masks) == set(d), "missing cohort")
        for group, mask in masks.items():
            require(d[group]["rows"] == mask.sum(), "wrong cohort")
            for k, (n, s, c) in zip(
                ["all", "edit", "unseen", "rare", "freq"],
                arrays[model][mask].sum(0),
                strict=True,
            ):
                if n == 0:
                    require(k not in d[group], k)
                    continue
                m = d[group][k]
                rmse = np.sqrt(s / n)
                require(
                    n == m["n"]
                    and abs(rmse - m["rmse"]) < 1e-12
                    and abs(c / n - m["cos"]) < 1e-12,
                    "dev metric",
                )
                rows.append(
                    dict(
                        group=group, part=k, model=model, n=int(n), rmse=rmse, cos=c / n
                    )
                )
    # Natural rows are singletons. Resample whole prompts. Keep n and sum(sqerr) paired in each draw.
    gains = []
    rng = np.random.default_rng(404204)
    subsets = [
        "natural",
        "natural_zh",
        "natural_en",
        "natural_coco",
        "natural_coco_cn",
        "natural_diffusiondb",
        "natural_wit",
    ]
    for group in subsets:
        mask = masks[group]
        n = int(mask.sum())
        names = list(arrays)
        cols = [0, 2, 3]
        x = np.stack([arrays[k][mask][:, cols, 1] for k in names], -1)
        draws = []
        for _ in range(100):
            ids = rng.integers(n, size=(100, n))
            w = np.zeros((100, n), np.float64)
            np.add.at(w, (np.arange(100)[:, None], ids), 1)
            draws.append((w @ x.reshape(n, -1)).reshape(100, len(cols), -1))
        boot = np.concatenate(draws)
        total = x.sum(0)
        for ref in ("H1-A", "liquid", "lex"):
            i = names.index(ref)
            j = names.index("hybrid")
            for b, field in enumerate(["body", "unseen", "rare"]):
                keep = boot[:, b, i] > 0
                if not keep.any():
                    continue
                ci = np.percentile(
                    100 * (1 - np.sqrt(boot[keep, b, j] / boot[keep, b, i])),
                    [2.5, 97.5],
                )
                gains.append(
                    dict(
                        group=group,
                        field=field,
                        baseline=ref,
                        reduction=100 * (1 - np.sqrt(total[b, j] / total[b, i])),
                        lo=ci[0],
                        hi=ci[1],
                        wins=int((x[:, b, j] < x[:, b, i]).sum()),
                        eligible=int((x[:, b, i] > 0).sum()),
                    )
                )
    for k, data in [("scores", rows), ("paired", gains)]:
        with (out / (k + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0].keys())
            w.writeheader()
            w.writerows(data)
    report = dict(
        run=run,
        rows=len(idx),
        train_tokens=stats["train_tokens"],
        runs=epochs,
        verified=len(rows),
        scores=[r for r in rows if r["group"] == "natural" and r["part"] == "all"],
        gains=[r for r in gains if r["group"] == "natural" and r["field"] == "body"],
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    (out / "audit.json").write_text(text)
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("result", "runner", "out"):
        p.add_argument(k, type=Path)
    audit(**vars(p.parse_args()))
