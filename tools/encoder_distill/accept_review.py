"""Blind review of the preselected subset, independent of generator labels and model ratings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from h4_sheets import material


def collect(path, folder):
    folder.mkdir(exist_ok=True, parents=True)
    with ZipFile(path) as a:
        if a.testzip() is not None:
            raise ValueError("bad bundle")
        prov = json.loads(a.read("provenance.json"))
        for name in (
            "H4-test-" + prov["images"][:10] + ".zip",
            "H4-scores-" + prov["ratings"][:10] + ".zip",
            "provenance.json",
            "release.json",
        ):
            (folder / name).write_bytes(a.read(name))
    with ZipFile(folder / ("H4-test-" + prov["images"][:10] + ".zip")) as z:
        d, keys, imgs, info = material(z)
    if len(imgs) != 480 or info["id"] != prov["images"] or d["seeds"] != [811, 2909]:
        raise ValueError("incomplete test")
    selected = [r for i, r in enumerate(d["rows"]) if i % 10 in (1, 7)]
    if len(selected) != 24:
        raise ValueError("bad sample")
    key = {}
    rng = random.Random(125077)
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    for page in range(6):
        canvas = Image.new("RGB", (1490, 1010), "#142a3a")
        draw = ImageDraw.Draw(canvas)
        for i, row in enumerate(selected[page * 4 : (page + 1) * 4]):
            x = (i % 2) * 745
            y = (i // 2) * 504
            labels = list(d["arms"])
            rng.shuffle(labels)
            tag = row["id"]
            key[tag] = labels
            draw.text(
                (x + 10, y + 5),
                tag + "    A                                              B",
                font=font,
                fill="white",
            )
            for k, model in enumerate(labels):
                img = Image.open(io.BytesIO(imgs[f"{tag}_811_{model}"]))
                canvas.paste(
                    img.resize((362, 362), Image.Resampling.LANCZOS),
                    (x + 8 + 369 * k, y + 30),
                )
            for e, question in enumerate(row["checks"]):
                if not e and row["text"]:
                    question = "Exact text = " + row["text"]
                if not e and row["text"] and not row["text"].isascii():
                    import os

                    usefont = ImageFont.truetype(
                        os.getenv(
                            "H31_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc"
                        ),
                        15,
                    )
                else:
                    usefont = small
                draw.text(
                    (x + 10, y + 398 + e * 23),
                    str(e + 1) + ". " + question,
                    font=usefont,
                    fill="#e8f7fa",
                )
        canvas.save(folder / f"blind{page}.jpg", quality=96, subsampling=0)
    (folder / "pairs.json").write_text(json.dumps(key, indent=2))
    print(info)


def unblind(folder, visual):
    key = json.loads((folder / "pairs.json").read_text())
    out = []
    pending = set(key)
    for record in visual.read_text().splitlines():
        name, *values = record.split()
        pending.remove(name)
        for arm, bits in zip(key[name], values, strict=True):
            if len(bits) != 5 or set(bits) - {"0", "1"}:
                raise ValueError("need four claims plus integrity")
            a, b, c, d, q = map(int, bits)
            w = int(int(name[1:]) >= 80)
            out.append(
                dict(
                    key=f"{name}_811_{arm}",
                    checks_and_integrity=bits,
                    score=q * (a + b + c + d + a * w) / (4 + w),
                )
            )
    if pending:
        raise ValueError(pending)
    with (folder / "visual.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0])
        w.writeheader()
        w.writerows(out)
    print("Blind labels SHA-256", hashlib.sha256(visual.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--zip", type=Path)
    p.add_argument("--labels", type=Path)
    a = p.parse_args()
    if a.zip:
        collect(a.zip, a.folder)
    if a.labels:
        unblind(a.folder, a.labels)
