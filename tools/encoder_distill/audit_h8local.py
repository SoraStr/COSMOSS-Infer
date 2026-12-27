"""Validate the MLX development sample. This does not contribute to the CUDA trial."""

import argparse
import json
import random
from pathlib import Path

from audit_h8 import FORMS, SPECS, csv_out, digest, integer, need, save, sheets
from h8_local import rows
from PIL import Image


def plan():
    seq = [(SPECS[p["case"]], p["id"]) for p in rows()]
    random.Random(887113).shuffle(seq)
    return seq


def verify_local(folder, out, partial=False):
    cfg = json.loads((folder / "manifest.json").read_text())
    need(
        cfg["rows"] == rows()
        and cfg["release"]
        == "6fbb8ec66f5020331390ad9ba66b4009b5e09f12874babe4f413635bc2832b30"
        and cfg["generator"] == "0ea450f1bcae3bada72f671135e7e28138ed5fa6"
        and cfg["negative"]
        == "fad28c75e696d613f4a542e10042b4dec7466e1ceb188803d4dd0efd44c715e5"
        and cfg["noise"]
        == {"6827": "ad0639c74bb7f3e86ccefe897b338a59f27bea592cf1c9d263c84fe071f0d047"}
        and cfg["cfg"]
        == {
            "width": 512,
            "height": 512,
            "steps": 20,
            "guidance": 3,
            "shift": 5,
            "uncond_skip_layers": [22],
        },
        "wrong manifest",
    )
    images = {}
    stats = []
    for item in rows():
        k = item["id"]
        p = folder / (k + ".png")
        side = p.with_suffix(".json")
        if partial and not side.exists():
            break
        m = json.loads(side.read_text())
        need(
            m["id"] == k
            and m["sha"] == digest(p)
            and m["noise"] == cfg["noise"][str(item["seed"])]
            and 0 < m["sec"] < float("inf")
            and 10 <= m["tokens"] <= 4096,
            "image mismatch " + k,
        )
        with Image.open(p) as img:
            need(
                img.size == (512, 512) and img.mode == "RGB" and img.format == "PNG",
                "format",
            )
            img.verify()
        images[k] = p.read_bytes()
        stats.append(m)
    need(len({s["condition"] for s in stats}) == len(stats), "reused condition")
    if not partial:
        need(
            len(stats) == 48 and set(images) == {p.stem for p in folder.glob("*.png")},
            "missing or additional outputs",
        )
        out.mkdir(exist_ok=True, parents=True)
        csv_out(out / "images.csv", stats)
    return images, stats


def summarise(labels):
    records = []
    for i, ((r, k), line) in enumerate(
        zip(plan(), labels.read_text().splitlines(), strict=True)
    ):
        num, a, b, c, d, order = line.split()
        need(
            int(num) == i
            and order in ("0", "1")
            and all(n.isdigit() or n == "?" for n in (a, b)),
            "invalid marks",
        )
        counts = [integer(a), integer(b)]
        correct = int(counts == r["counts"])
        colours = int(
            [c, d] == [r["checks"][j].removesuffix(".").split()[-1] for j in (2, 3)]
        )
        records.append(
            {
                "index": i,
                "key": k,
                "id": r["id"],
                "form": k.split("_")[1],
                "family": r["family"],
                "lang": r["lang"],
                "seen_a": a,
                "seen_b": b,
                "colour_a": c,
                "colour_b": d,
                "count": correct,
                "colour": colours,
                "strict": correct * colours,
                "order": int(order),
                "five": int(order) * correct * colours,
            }
        )
    summary = []
    for form in FORMS:
        part = [q for q in records if q["form"] == form]
        need(len(part) == 12, "unbalanced")
        summary.append(
            {
                "form": form,
                "n": 12,
                **{
                    k: sum(q[k] for q in part)
                    for k in ("count", "colour", "strict", "order", "five")
                },
            }
        )
    return records, summary


def main(folder, out, labels=None, partial=False):
    images, stats = verify_local(folder, out, partial)
    if partial:
        print(len(stats), "complete image records verified")
        return
    if not labels:
        sheets(images, out, plan())
        print("48 MLX samples, blinded")
        return
    records, summary = summarise(labels)
    csv_out(out / "review.csv", records)
    csv_out(out / "summary.csv", summary)
    save(
        out / "audit.json",
        {
            "manifest": digest(folder / "manifest.json"),
            "labels": digest(labels),
            "seconds": sum(q["sec"] for q in stats),
            "summary": summary,
        },
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("folder", "out"):
        p.add_argument(arg, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--labels", type=Path)
    group.add_argument("--partial", action="store_true")
    main(**vars(p.parse_args()))
