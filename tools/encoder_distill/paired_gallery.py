"""Generate offline H11/H12 comparisons from verified results, including the whole paired roster."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from PIL import Image

from audit_h4_images import need
from audit_h6b import digest
from audit_h11 import ARMS as A11
from audit_h11 import ROWS as R11
from audit_h12 import ARMS as A12
from audit_h12 import SEEDS
from audit_h12 import SPECS as R12
from h4_sheets import material
from h12_local import rows as local_rows


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pictures(root):
    (path,) = root.glob("H4-dev-*.zip")
    with ZipFile(path) as z:
        return material(z)[2]


def preview(b):
    with Image.open(io.BytesIO(b)) as im:
        need(im.size == (512, 512) and im.mode == "RGB", "image format")
        buf = io.BytesIO()
        im.save(buf, format="WEBP", quality=88, method=3)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def mac_preview(mac):
    manifest = read(mac / "manifest.json")
    need(
        manifest["rows"] == local_rows()
        and len(local_rows()) == 16
        and manifest["generator"] == "0ea450f1bcae3bada72f671135e7e28138ed5fa6"
        and manifest["release"]
        == "6fbb8ec66f5020331390ad9ba66b4009b5e09f12874babe4f413635bc2832b30",
        "Mac setup",
    )
    result = {}
    times = []
    for r in local_rows():
        key = r["id"]
        pic = (mac / f"{key}.png").read_bytes()
        rec = read(mac / f"{key}.json")
        need(
            rec["id"] == key
            and rec["sha"] == digest(pic)
            and rec["noise"] == manifest["noise"][str(r["seed"])]
            and rec["sec"] > 0,
            "Mac image",
        )
        result.setdefault(r["case"], {})[r["source"]] = preview(pic)
        times.append(rec["sec"])
    need(
        len(result) == 8 and all(set(p) == {"rows", "named"} for p in result.values()),
        "missing Mac pairs",
    )
    return result, round(median(times), 2)


def build(root, output, h):
    info = read(root / "audit.json")
    data = {"h": h, "info": info}
    if h == 11:
        pix = {**pictures(root / "H9"), **pictures(root / "H11")}
        scores = table(root / "paired-scores.csv")
        stages = {
            (r["arm"], r["part"]): float(r["skill"])
            for r in table(root / "stages.csv")
            if r["group"] == "paired" and r["stage"] == "velocity"
        }
        for r in scores:
            name = r["arm"] if r["arm"] in A11[:2] else "toQ/ref/" + r["arm"]
            r.update(
                {part: f"{100 * stages[name, part]:.2f}%" for part in ("edge", "mixed")}
            )
        data.update(
            kernels=table(root / "kernels.csv"),
            scores=scores,
            history=table(root / "h9-scores.csv") + table(root / "h10-scores.csv")[2:],
        )
        values = table(root / "paired-ratings.csv")
        arms, rows, seeds = A11, R11, [9511]
    else:
        pix = pictures(root)
        arms, rows, seeds = A12, R12, SEEDS
        data["mac"], data["mac_s"] = mac_preview(root.parent / "mac")
        scores = table(root / "scores.csv")
        data.update(
            scores=[r for r in scores if r["group"] == "all"],
            pairs=[
                r
                for r in table(root / "pairs.csv")
                if r["model"] == "Liquid" and r["metric"] == "placed"
            ],
        )
        values = table(root / "ratings.csv")
    labels = {r["key"]: r for r in values}
    pages = []
    for row in rows:
        for s in seeds:
            cards = []
            for a in arms:
                k = f"{row['id']}_{s}_{a}"
                r = labels[k]
                cards.append(
                    dict(
                        arm=a,
                        photo=preview(pix[k]),
                        **{
                            t: r[t]
                            for t in [
                                "observed_a",
                                "observed_b",
                                "flags",
                                "strict",
                                "free",
                                "order",
                            ]
                        },
                    )
                )
            pages.append(
                {
                    "id": row["id"],
                    "title": " · ".join(row["phrases"]),
                    "lang": row["lang"],
                    "seed": s,
                    "prompts": list(row["variants"].values())
                    if h == 12
                    else [row["prompt"]],
                    "cards": cards,
                }
            )
    need(
        len(labels) == len(pages) * len(arms) and len(pages) == (32 if h == 11 else 64),
        "gallery coverage",
    )
    data.update(pages=pages)
    template = Path(__file__).with_name("paired_gallery.html").read_text()
    content = template.replace("@ROUND@", str(h)).replace(
        "@DATA@",
        json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", r"\u003c"),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    print(output.name, output.stat().st_size, len(labels), data.get("mac_s"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("h", type=int, choices=[11, 12])
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    build(**vars(p.parse_args()))
