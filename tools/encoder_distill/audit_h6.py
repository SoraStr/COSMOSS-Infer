"""H6 and subsequent equal-budget training and image audit."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import audit_h4_images as im


def verify(path, runner, out):
    out.mkdir(exist_ok=True, parents=True)
    with ZipFile(path) as z, ZipFile(runner) as p:
        im.need(
            z.testzip() is None
            and p.testzip() is None
            and len(z.namelist()) == len(set(z.namelist())),
            "broken inputs",
        )

        def doc(name):
            return json.loads(z.read("training/" + name + ".json"))

        d = doc("manifest")
        run = im.sign(d)
        im.need(
            run[:10] in path.name and d["base"] == "1487e9f2fbf90dd32cbc",
            "wrong training digest",
        )
        for k, h in d["code"].items():
            im.need(hashlib.sha256(p.read(k)).hexdigest() == h, k)
        idx = np.array(doc("dev_ids"))
        im.need(len(idx) == 3162, "Incorrect dev size")
        print(run, d["slots"], d["options"])
        summary = []
        ref = None
        for k in ["H5-ref", *d["variants"]]:
            record = doc(k + "/report")
            if k != "H5-ref":
                aug, r, kv = d["variants"][k]
                history = record["history"]
                im.need(
                    record["plan"] == d["plans"][int(aug > 0)]
                    and history[-1]["step"] == d["options"]["steps"],
                    "wrong exposure",
                )
                for j, v in enumerate(history):
                    losses = v["loss_grad"]
                    im.need(
                        v["step"]
                        == min(
                            d["options"]["steps"], (j + 1) * d["options"]["interval"]
                        )
                        and np.isfinite(losses).all()
                        and (losses[1] > 0) == (r > 0)
                        and (losses[2] > 0) == (kv > 0),
                        "wrong controls",
                    )
            for level in ("raw", "refined"):
                x = (
                    np.load(
                        io.BytesIO(z.read(f"training/{k}/{level}.npy")),
                        allow_pickle=False,
                    )
                    .reshape(len(idx), 5, 3)
                    .astype(float)
                )
                im.need(
                    np.isfinite(x).all() and (x[:, :, :2] >= 0).all(), "invalid stats"
                )
                if ref is None:
                    ref = x[:, :, 0]
                np.testing.assert_array_equal(x[:, :, 0], ref)
                for key, bucket in record[level].items():
                    prefix, _, suffix = key.partition("_")
                    use = idx[:, 0] == prefix
                    if suffix:
                        use &= (idx[:, 1] == suffix) | (idx[:, 2] == suffix)
                    im.need(bucket["rows"] == use.sum(), "wrong cohort")
                    for part, (n, s, c) in zip(
                        ["all", "edit", "unseen", "rare", "freq"],
                        x[use].sum(0),
                        strict=True,
                    ):
                        if not n:
                            continue
                        v = bucket[part]
                        im.need(
                            n == v["n"]
                            and abs((s / n) ** 0.5 - v["rmse"]) < 1e-10
                            and abs(c / n - v["cos"]) < 1e-10,
                            "dev metric",
                        )
                        summary.append(
                            dict(
                                arm=k,
                                stage=level,
                                subset=key,
                                part=part,
                                rmse=v["rmse"],
                                cos=v["cos"],
                                weight=record["weight"],
                            )
                        )
            print(
                k,
                record["weight"],
                [
                    round(record[l][g][q]["rmse"], 5)
                    for l in ("raw", "refined")
                    for g, q in [("natural", "all"), ("joint", "edit")]
                ],
            )
        im.csv_out(out / "dev_scores.csv", summary)
        images = next(k for k in z.namelist() if k.startswith("H4-dev-"))
        score = next(k for k in z.namelist() if k.startswith("H4-scores-"))
        for name in (images, score):
            im.need(Path(name).name == name, "invalid child path")
            (out / name).write_bytes(z.read(name))
        with ZipFile(out / images) as sub:
            envelope = json.loads(sub.read("manifest.json"))
            im.need(envelope["seeds"] == [42, 137], "seeds")
            for k in d["variants"]:
                im.need(
                    envelope["arms"][k]["sha"] == doc(k + "/report")["weight"],
                    "wrong model",
                )
    im.audit([(out / score, out / images)], out / "metrics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("path", "runner", "out"):
        parser.add_argument(key, type=Path)
    verify(**vars(parser.parse_args()))
