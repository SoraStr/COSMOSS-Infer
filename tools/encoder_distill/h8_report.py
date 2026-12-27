"""Offline H8 gallery generated from audited image archives, score records and independent MLX observations."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_h8 import ARMS, FORMS, SEEDS, digest, material, need, roster
from audit_h8local import verify_local
from h8_diagnostics import classify
from PIL import Image

SOURCE = "b2dcde699666b1d6f69f582feb2f13843f8fb2234327f97f78aa2e41c7563531"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def table(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def jpeg(data):
    with Image.open(io.BytesIO(data)) as img:
        need(img.mode == "RGB" and img.size == (512, 512), "bad image")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=87, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build(root, output):
    base = root / "base"
    mac = root / "mac-review"
    audit = read(base / "audit.json")
    local = read(mac / "audit.json")
    need(
        audit["source"] == SOURCE
        and audit["labels"] == digest(base / "visual.txt")
        and local["labels"] == digest(mac / "visual.txt"),
        "wrong run or labels",
    )
    with ZipFile(next(base.glob("H4-dev-*.zip"))) as z:
        doc, _, images, info = material(z)
    need(
        info["id"] == audit["execution"]["id"] and doc["rows"] == roster(),
        "wrong images",
    )
    ratings = {r["key"]: r for r in table(base / "ratings.csv")}
    reviews = {r["key"]: r for r in table(base / "review.csv")}
    local_labels = {r["key"]: r for r in table(mac / "review.csv")}
    mac_images, _ = verify_local(root / "mac", mac)
    need(
        len(ratings) == 1024 and len(reviews) == len(local_labels) == 48,
        "incomplete scores",
    )
    sets = []
    for q in roster():
        for seed in SEEDS:
            arms = {}
            for arm in ARMS:
                key = f"{q['id']}_{seed}_{arm}"
                r = ratings[key]
                observed = [int(r["observed_a"]), int(r["observed_b"])]
                entry = {
                    "img": jpeg(images[key]),
                    "observed": observed,
                    "flags": r["flags"],
                    "type": classify(*q["counts"], *observed),
                    **{
                        k: int(r[k])
                        for k in ("count", "free", "colour", "order", "strict", "five")
                    },
                }
                if key in reviews:
                    v = reviews[key]
                    entry["review"] = [
                        v[k]
                        for k in (
                            "seen_a",
                            "seen_b",
                            "colour_a",
                            "colour_b",
                            "visual_order",
                        )
                    ]
                arms[arm] = entry
            if seed == 6827 and q["id"] + "_words" in mac_images:
                for f in FORMS:
                    key = q["id"] + "_" + f
                    v = local_labels[key]
                    arms["Mac-" + f] = {
                        "img": jpeg(mac_images[key]),
                        "review": [
                            v[k]
                            for k in (
                                "seen_a",
                                "seen_b",
                                "colour_a",
                                "colour_b",
                                "order",
                            )
                        ],
                        **{
                            k: int(v[k])
                            for k in ("count", "colour", "strict", "order", "five")
                        },
                    }
            sets.append({**q, "seed": seed, "arms": arms})
    need(sum(len(q["arms"]) for q in sets) == 1072, "incomplete gallery")
    payload = {
        "sets": sets,
        "audit": audit,
        "local": local,
        "scores": table(base / "scores.csv"),
        "effects": table(base / "effects.csv"),
        "errors": table(base / "errors.csv"),
        "swaps": table(base / "count-swaps.csv"),
    }
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    data = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", chr(92) + "u003c")
    need(
        html.count("__DATA__") == 1 and str(Path.home()) not in data, "report mismatch"
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".part")
    tmp.write_text(html.replace("__DATA__", data), encoding="utf8")
    tmp.replace(output)
    print(output.name, output.stat().st_size, digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    build(**vars(p.parse_args()))
