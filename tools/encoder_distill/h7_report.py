"""Build offline H7 gallery and family-level exploratory diagnostics from audited records."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from audit_h4_images import csv_out, need
from audit_h6b import digest
from h4_sheets import material
from moss_h7_grid import ARMS, BINDINGS, SEEDS, roster
from PIL import Image


def load(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def thumb(b):
    with Image.open(io.BytesIO(b)) as im:
        need(im.size == (512, 512) and im.mode == "RGB", "invalid PNG")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=87, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def explore(root):
    sel = [r for r in load(root / "probe/matches.csv") if r["channel"] == "full"]
    families = [
        r
        for r in load(root / "base/family.csv")
        if r["metric"] == "colour" and r["task"] == "binding" and r["lang"] == "both"
    ]
    obs = []
    for r in families:
        i = int(r["family"])
        a, b = [
            np.mean(
                [
                    float(d["gap"])
                    for d in sel
                    if d["family"] == str(i) and d["format"] == mode
                ]
            )
            for mode in ("prompt", "alternate")
        ]
        obs.append(
            {
                "family": i,
                "pair": BINDINGS[i][0][1:] + " / " + BINDINGS[i][2][1:],
                "before": a,
                "after": b,
                "gap_change": b - a,
                "colour_gain": float(r["H7-fmt"]) - float(r["H6-key"]),
            }
        )
    x = np.array([[r["gap_change"], r["colour_gain"]] for r in obs])
    need(x.shape == (8, 2), "family count")
    for i, r in enumerate(obs):
        r["r_without"] = np.corrcoef(np.delete(x, i, axis=0).T)[0, 1]
    csv_out(root / "association.csv", obs)
    return {"corr": float(np.corrcoef(x.T)[0, 1]), "families": obs}


def build(root, output):
    base = root / "base"
    mac = root / "local-review"
    audit = read(base / "audit.json")
    local = read(mac / "audit.json")
    need(
        audit["src"]
        == "53ca5bfccede845c55a02b803cdbf5e2ec9c3d107f974e744ca243844cbafec9"
        and audit["review"]["sha"] == digest(base / "visual.txt")
        and local["labels"] == digest(mac / "visual.txt"),
        "wrong input data",
    )
    with ZipFile(next(base.glob("H4-dev*.zip"))) as z:
        doc, _, images, info = material(z)
    need(
        info["id"] == audit["meta"]["images"] and doc["rows"] == roster(),
        "unexpected gallery",
    )
    data = {r["key"]: r for r in load(base / "ratings.csv")}
    tags = {(r["id"], r["arm"]): r["review"] for r in load(base / "blind.csv")}
    sets = []
    for q in roster():
        for seed in SEEDS:
            samples = []
            for arm in ARMS:
                k = f"{q['id']}_{seed}_{arm}"
                r = data[k]
                samples.append(
                    {
                        "img": thumb(images[k]),
                        "flags": r["flags"] + r["quality"],
                        "ocr": r["ocr"],
                        "human": tags.get((q["id"], arm)) if seed == 2371 else None,
                    }
                )
            sets.append({**q, "seed": seed, "images": samples})
    local_rows = []
    for r in load(mac / "labels.csv"):
        tag = r["id"] + "_" + r["arm"]
        p = root / "mac" / (tag + ".png")
        need(digest(p) == read(p.with_suffix(".json"))["sha"], "local hash")
        local_rows.append(
            {
                "id": r["id"],
                "arm": r["arm"],
                "img": thumb(p.read_bytes()),
                "flags": r["bits"],
            }
        )
    need(
        len(sets) == 192 and len(local_rows) == 48 and len(tags) == 72,
        "incomplete report",
    )
    bundle = {
        "base": sets,
        "mac": local_rows,
        "audit": audit,
        "local": local,
        "effects": load(base / "effects.csv"),
        "scores": load(base / "scores.csv"),
        "assoc": explore(root),
        "selectivity": read(root / "probe/selectivity.json"),
    }
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    blob = json.dumps(
        bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    need(
        html.count("__DATA__") == 1 and str(Path.home()) not in blob,
        "unexpected contents",
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(html.replace("__DATA__", blob), encoding="utf-8")
    print(output.name, digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    build(**vars(p.parse_args()))
