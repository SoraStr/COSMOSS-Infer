"""Check H5 source, optimizer-step counts, selected epochs and newly computed row errors."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def need(ok, why):
    if not ok:
        raise ValueError(why)


def audit(result, runner, previous, out):
    out.mkdir(exist_ok=True, parents=True)
    need(
        hashlib.sha256(result.read_bytes()).hexdigest()
        == "e518a60852ee3d163662ab4c6e0fc6b979d6af1e4c04b74de5631e473aa903fd",
        "wrong training zip",
    )
    with ZipFile(result) as z, ZipFile(runner) as p, ZipFile(previous) as old:
        m = json.loads(z.read("manifest.json"))
        need(
            hashlib.sha256(
                json.dumps(m, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()[:20]
            == "1487e9f2fbf90dd32cbc",
            "H5 identity",
        )
        need(
            z.testzip() is None
            and all(
                hashlib.sha256(p.read(k)).hexdigest() == v for k, v in m["code"].items()
            ),
            "source mismatch",
        )
        idx = np.array(json.loads(z.read("dev_ids.json")))
        need(
            len(idx) == 3162 and z.read("dev_ids.json") == old.read("dev_ids.json"),
            "evaluation rows changed",
        )
        prior = np.load(
            io.BytesIO(old.read("hybrid/dev.npy")), allow_pickle=False
        ).reshape(-1, 5, 3)
        summaries = []
        names = []
        data = {}
        for name, cfg in m["variants"].items():
            folder = name + "/hybrid/"
            history = json.loads(z.read(folder + "curve.json"))
            r = json.loads(z.read(folder + "report.json"))
            require_keys = ["natural", "joint", "natural_en", "natural_zh"]
            steps = 0
            metric = []
            for i, rec in enumerate(history):
                steps += rec["epoch_steps"]
                d = rec["dev"]
                val = (
                    0.8 * d["natural"]["all"]["rmse"] + 0.2 * d["joint"]["edit"]["rmse"]
                )
                metric.append(val)
                need(
                    all(k in d for k in require_keys)
                    and rec["epoch"] == i + 1
                    and rec["steps"] == steps
                    and abs(rec["score"] - val) < 1e-10,
                    "per-epoch mismatch",
                )
            need(
                len(history) == 16
                and r["best_epoch"] == 1 + np.argmin(metric)
                and r["dev"] == history[r["best_epoch"] - 1]["dev"]
                and r["cfg"] == cfg["model"],
                "selection error",
            )
            ar = (
                np.load(io.BytesIO(z.read(folder + "dev.npy")), allow_pickle=False)
                .astype(float)
                .reshape(-1, 5, 3)
            )
            data[name] = ar
            need(
                np.isfinite(ar).all()
                and (ar[:, :, :2] >= 0).all()
                and np.array_equal(prior[:, :2, 0], ar[:, :2, 0]),
                "rows or edit masks changed",
            )
            masks = {}
            for group in ("natural", "joint"):
                mask = idx[:, 0] == group
                masks[group] = mask
                for j in (1, 2):
                    for field in np.unique(idx[mask, j]):
                        masks[group + "_" + field] = mask & (idx[:, j] == field)
            need(masks.keys() == r["dev"].keys(), "dev subsets changed")
            for key, sel in masks.items():
                for part, (n, s, c) in zip(
                    ["all", "edit", "unseen", "rare", "freq"],
                    ar[sel].sum(0),
                    strict=True,
                ):
                    if n == 0:
                        continue
                    rec = r["dev"][key][part]
                    need(
                        abs(c / n - rec["cos"]) < 1e-12
                        and rec["n"] == n
                        and abs(np.sqrt(s / n) - rec["rmse"]) < 1e-12,
                        "incorrect dev row",
                    )
                    summaries.append(
                        dict(
                            name=name,
                            subset=key,
                            part=part,
                            tokens=int(n),
                            rmse=np.sqrt(s / n),
                            cos=c / n,
                        )
                    )
            names.append(
                dict(
                    name=name,
                    table=cfg["table"],
                    extra=cfg["extra"],
                    depth=cfg["model"]["depth"],
                    epoch=r["best_epoch"],
                    params=r["participating_params"],
                    steps=steps,
                    weight=r["sha"],
                    time=sum(a["seconds"] for a in history),
                )
            )
    rng = np.random.default_rng(5505)
    n = (idx[:, 0] == "natural").sum()
    weights = np.empty((10000, n), np.float32)
    for i in range(100):
        w = np.zeros((100, n), np.float32)
        np.add.at(w, (np.arange(100)[:, None], rng.integers(n, size=(100, n))), 1)
        weights[i * 100 : (i + 1) * 100] = w
    slopes = []
    for k, j in [
        ("ctx", "start"),
        ("ctxPlus", "startPlus"),
        ("startPlus", "start"),
        ("ctxPlus", "ctx"),
        ("ctxDeep", "ctxPlus"),
    ]:
        cols = [data[v][idx[:, 0] == "natural", 0, 1] for v in (k, j)]
        u, v = cols
        est = 100 * (1 - np.sqrt(u.sum() / v.sum()))
        lo, hi = np.percentile(
            100 * (1 - np.sqrt((weights @ u) / (weights @ v))), [2.5, 97.5]
        )
        slopes.append(
            dict(model=k, ref=j, gain=est, low=lo, high=hi, wins=int((u < v).sum()))
        )
    for key, rows in [("models", names), ("summary", summaries), ("paired", slopes)]:
        with (out / (key + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    print(len(summaries), "replayed estimates")
    print(slopes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("result", "runner", "previous", "out"):
        p.add_argument(name, type=Path)
    audit(**vars(p.parse_args()))
