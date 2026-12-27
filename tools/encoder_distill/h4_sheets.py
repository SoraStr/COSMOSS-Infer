"""Validate complete image archive and prepare blinded pages before exposing labels."""

import argparse
import hashlib
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont


def digest(x):
    return hashlib.sha256(x).hexdigest()


def material(z):
    doc = json.loads(z.read("manifest.json"))
    run = digest(json.dumps(doc, ensure_ascii=False, sort_keys=True).encode())[:20]
    need = {"manifest.json"}
    images = {}
    keys = {}
    noise = {}
    elapsed = 0
    for r in doc["rows"]:
        for seed in doc["seeds"]:
            for tag in doc["arms"]:
                k = f"{r['id']}_{seed}_{tag}"
                meta = "images/" + k + ".json"
                pic = "images/" + k + ".png"
                need.update((meta, pic))
                m = json.loads(z.read(meta))
                data = z.read(pic)
                if (m["key"], m["run"], m["seed"], m["arm"], m["id"], m["sha"]) != (
                    k,
                    run,
                    seed,
                    tag,
                    r["id"],
                    digest(data),
                ):
                    raise ValueError(k)
                if noise.setdefault(seed, m["noise"]) != m["noise"]:
                    raise ValueError("noise mismatch")
                if k in keys:
                    raise ValueError("duplicate image")
                keys[k] = m
                images[k] = data
                elapsed += m["seconds"]
    if len(need) != len(z.namelist()) or set(z.namelist()) != need or z.testzip():
        raise ValueError("invalid roster")
    return (
        doc,
        keys,
        images,
        dict(
            id=run,
            rows=len(doc["rows"]),
            images=len(images),
            seconds=elapsed,
            noise=noise,
            unique_images=len(set(m["sha"] for m in keys.values())),
        ),
    )


def sheet(archive, folder, blind=True, size=286, height=4):
    with ZipFile(archive) as z:
        d, keys, imgs, info = material(z)
    folder.mkdir(exist_ok=True, parents=True)
    rng = random.Random(87867)
    tasks = []
    mapping = {}
    for r in d["rows"]:
        for seed in d["seeds"]:
            cells = [f"{r['id']}_{seed}_{k}" for k in d["arms"]]
            if blind:
                rng.shuffle(cells)
            row = f"{r['id']}_{seed}"
            tasks.append((row, cells))
            mapping[row] = cells
    pre = "blind" if blind else "open"
    (folder / (pre + "-key.json")).write_text(json.dumps(mapping, indent=2))
    (folder / "info.json").write_text(json.dumps(info, indent=2))
    for pos in range(0, len(tasks), height):
        part = tasks[pos : pos + height]
        gap = 6
        W = len(d["arms"]) * (size + gap) + gap
        H = len(part) * (size + 36) + gap
        canvas = Image.new("RGB", (W, H), "#112134")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=17)
        for i, (tag, cells) in enumerate(part):
            for j, k in enumerate(cells):
                x, y = gap + j * (size + gap), gap + i * (size + 36)
                with Image.open(io.BytesIO(imgs[k])) as im:
                    if im.mode != "RGB" or im.size != (
                        d["settings"]["width"],
                        d["settings"]["height"],
                    ):
                        raise ValueError("bad PNG")
                    canvas.paste(
                        im.resize((size, size), Image.Resampling.LANCZOS), (x, y + 27)
                    )
                draw.text(
                    (x + 4, y + 3),
                    tag + "    " + (chr(65 + j) if blind else keys[k]["arm"]),
                    font=font,
                    fill="white",
                )
        canvas.save(
            folder / f"{pre}-{pos // height:02d}.jpg", quality=95, subsampling=0
        )
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--open", action="store_true")
    p.add_argument("--size", type=int, default=286)
    p.add_argument("--height", type=int, default=4)
    a = p.parse_args()
    sheet(a.archive, a.folder, not a.open, a.size, a.height)
