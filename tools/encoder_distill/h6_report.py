"""Build the offline H6 report from verified artifacts. No downloads or private paths."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_h4_images import need
from audit_h6b import DATA, digest
from PIL import Image


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def load(p, **eq):
    with p.open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in eq.items())]


def thumb(blob, cache):
    key = digest(blob)
    p = cache / (key + ".jpg")
    if not p.exists():
        with Image.open(io.BytesIO(blob)) as im:
            need(im.size == (512, 512) and im.mode == "RGB", "wrong resolution")
            im.save(p, format="JPEG", quality=86, optimize=True)
    return base64.b64encode(p.read_bytes()).decode("ascii")


def base(source, cache, replay):
    folder = source / "B"
    data = read(folder / "audit.json")
    need(
        data["rows"] == DATA
        and data["execution"]["images"] == 864
        and data["stable_by_protocol"],
        "unverified run",
    )
    folders = [folder] + ([source / "parity"] if replay else [])
    rows = []
    for group in folders:
        (archive,) = group.glob("H4-test-*.zip")
        with ZipFile(archive) as z:
            m = json.loads(z.read("manifest.json"))
            need(
                digest(m["rows"]) == DATA and m["seeds"] == [1709, 5011],
                "incorrect roster",
            )
            if not rows:
                rows = [
                    dict(**q, seed=seed, arms={})
                    for q in m["rows"]
                    for seed in m["seeds"]
                ]
            for r in rows:
                for name in m["arms"]:
                    k = f"{r['id']}_{r['seed']}_{name}"
                    buf = z.read("images/" + k + ".png")
                    need(
                        digest(buf)
                        == json.loads(z.read("images/" + k + ".json"))["sha"],
                        "bad image",
                    )
                    r["arms"][name] = {"img": thumb(buf, cache)}
    meta = folders[-1]
    ratings = {r["key"]: r for r in load(meta / "ratings.csv")}
    blind = {(r["id"], r["arm"]): r for r in load(folder / "blind-comparison.csv")}
    need(len(ratings) == len(rows) * (3 + int(replay)), "incomplete scores")
    for r in rows:
        for name, a in r["arms"].items():
            v = ratings[f"{r['id']}_{r['seed']}_{name}"]
            a.update(
                score=float(v["score"]),
                flags=v["flags"],
                ocr=v["ocr"],
                quality=int(v["quality"]),
            )
            if r["seed"] == 1709 and (r["id"], name) in blind:
                a["visual"] = blind[r["id"], name]["assistant_flags"]
    return {"audit": data, "scores": load(meta / "scores.csv"), "base": rows}


def local(root, cache):
    loc = root / "local-dev"
    audit = read(root / "local-verified/local.json")
    need(
        audit["complete"] and audit["manifest"] == digest(loc / "manifest.json"),
        "incomplete local data",
    )
    cfg = read(loc / "manifest.json")
    rows = []
    for q in cfg["rows"]:
        images = {}
        for arm in cfg["arms"]:
            file = loc / (q["id"] + "_" + arm + ".png")
            buf = file.read_bytes()
            need(
                digest(buf) == read(file.with_suffix(".json"))["sha"],
                "changed dev file",
            )
            images[arm] = {"img": thumb(buf, cache)}
        rows.append(dict(**q, seed=cfg["seed"], arms=images))
    return {"mac": rows, "local": audit}


def main(root, output):
    cache = root / "preview-cache"
    cache.mkdir(exist_ok=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    parity = root / "parity/audit.json"
    replay = parity.exists()
    bundle = base(root, cache, replay)
    bundle.update(local(root, cache))
    bundle["timings"] = {
        k: v
        for k, v in read(root / "mlx/timings.json").items()
        if k not in ("checks", "times") and not isinstance(v, list)
    }
    if replay:
        bundle["replica"] = read(parity)
        need(
            bundle["replica"]["primary_archive"] == bundle["audit"]["archive"],
            "replay source mismatch",
        )
    ops = root / "ops32"
    if (ops / "contributions.csv").exists():
        subset = {"stage": "refined", "template": "rewrite", "x": "fresh", "y": "fresh"}
        bundle["ops"] = {
            "summary": read(ops / "audit.json"),
            "grid": load(ops / "grid.csv", **subset),
            "intervals": load(ops / "intervals.csv", stage="refined"),
            "contributions": load(
                ops / "contributions.csv",
                stage="refined",
                template="rewrite",
                reference="H5-ref",
            ),
        }
    if (root / "field-review/audit.json").exists():
        bundle["field"] = read(root / "field-review/audit.json")
        for r in bundle["field"]["rows"]:
            blob = (root / "field" / (r["id"] + ".png")).read_bytes()
            need(digest(blob) == r["sha"], "changed diagnostic image")
            r["img"] = thumb(blob, cache)
    need(
        replay and "ops" in bundle and "field" in bundle,
        "final report requires all audits",
    )
    need(
        bundle["audit"]["archive"]
        == "61cb4dee08784c9bff9f161a0d5958821c58a63aafe5620a62d5218940525bdf"
        and bundle["replica"]["archive"]
        == "d7a24e44679d3cc35f78a6d7c2de2d7b2de1ac42f362a4c1cfd64adb03e4652c"
        and bundle["ops"]["summary"]["sha256"]
        == "90009544997355b5d22daea8316c016b5f8dae2c80b78cdd8792cd821e551c0b",
        "text and interpretation cover only the frozen releases",
    )
    source = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(
        bundle, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    need(
        str(Path.home()) + "/" not in data
        and "/content/drive/" not in data
        and source.count("__RESULTS__") == 1,
        "unexpected report inputs",
    )
    tmp = output.with_suffix(".part")
    tmp.write_text(source.replace("__RESULTS__", data), encoding="utf-8")
    tmp.replace(output)
    print(output.name, output.stat().st_size, digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    main(**vars(p.parse_args()))
