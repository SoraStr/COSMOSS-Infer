"""Rebuild H12 from pixel archives. Masked review comes before any score export."""

import argparse
import io
import json
import random
import re
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_h4_images import csv_out, need, sign, verify
from audit_h6b import WEIGHT, digest, save
from audit_h8 import GENERATOR, RELEASE, TEACHER, integer
from audit_ops4 import edges
from h4_sheets import material
from moss_h12_grid import ARMS, FAMILIES, FORMS, MODELS, SEEDS, roster

RUNNER = "0fe23b5080b7fe83d324a870d0d01e2b4eaa3b73313f4cb9ae596e896a34a6c1"
GRID = "d0a7bbdab7d3bb8b3b0e153dd50ed7d1564beeb62e95f3646ca2c84089a6e8c1"
SPECS = roster()
GROUPS = [
    "all",
    "zh",
    "en",
    *map(str, SEEDS),
    *["pair" + str(i) for i in range(len(FAMILIES))],
]


def read(path):
    return json.loads(path.read_bytes())


def prepare(src, runner, out):
    need(
        digest(runner) == RUNNER and digest(SPECS) == GRID,
        "pinned runner or grid mismatch",
    )
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(src) as z:
        names = []
        for kind in ("dev", "scores"):
            (name,) = [
                n
                for n in z.namelist()
                if re.fullmatch("H4-" + kind + "-[0-9a-f]{10}.zip", n)
            ]
            names.append(name)
        names += ["extra.json", "provenance.json"]
        need(sorted(z.namelist()) == sorted(names) and z.testzip() is None, "archive")
        for n in names:
            buf = z.read(n)
            target = out / n
            if target.exists():
                need(digest(target) == digest(buf), "archive changed")
            else:
                target.write_bytes(buf)
    image, score, extra, prov = [out / n for n in names]
    with ZipFile(image) as z:
        doc, _meta, imgs, info = material(z)
    need(
        doc["rows"] == SPECS
        and doc["seeds"] == SEEDS
        and set(doc["arms"]) == set(ARMS)
        and doc["split"] == "dev",
        "roster",
    )
    need(
        info["images"] == 256 and len(set(info["noise"].values())) == 2, "paired noise"
    )
    need(
        digest(
            {
                k: doc[k]
                for k in (
                    "settings",
                    "negative",
                    "empty",
                    "revision",
                    "pipeline",
                    "schedule",
                    "code",
                )
            }
        )
        == GENERATOR,
        "historical generator",
    )
    with ZipFile(score) as z:
        judge = json.loads(z.read("manifest.json"))
    need(
        judge["source"] == doc
        and judge["runtime"] == doc["runtime"]
        and judge["batch"] == 16
        and judge["seed"] == 4409,
        "evaluator",
    )
    need(
        read(prov)
        == {
            "images": sign(doc),
            "ratings": sign(judge),
            "weight": WEIGHT,
            "h6": RELEASE,
            "grid": GRID,
        },
        "provenance",
    )
    with ZipFile(runner) as z:
        scripts = {
            n: digest(z.read(n))
            for n in z.namelist()
            if n.startswith("moss_") and n.endswith(".py")
        }
        protocol = json.loads(z.read("h12protocol.json"))
    need(
        digest(protocol["protocol"].encode())
        == digest(Path(__file__).with_name("H12_PROTOCOL.md"))
        == protocol["sha"]
        and protocol["grid"] == GRID,
        "protocol",
    )
    for d in (doc, judge):
        need(all(scripts[k] == v for k, v in d["code"].items()), "code")
    packages = doc["arms"][ARMS[0]]["libraries"]
    need(
        packages
        == {
            "causal-conv1d": "1.7.0",
            "flash-linear-attention": "0.6.2",
            "fla-core": "0.6.2",
            "triton": "3.8.0",
        },
        "kernel environment",
    )
    for arm in ARMS:
        model, form = arm.split("-")
        need(
            doc["arms"][arm]
            == {
                "encoder": TEACHER if model == "Qwen" else RELEASE,
                "version": form,
                "grid": GRID,
                "libraries": packages,
                "program": scripts,
                "protocol": protocol["sha"],
            },
            "condition source",
        )
    need(
        set(doc["conditions"]) == {r["id"] for r in SPECS}
        and all(
            set(v) == set(ARMS) and len(set(v.values())) == 4
            for v in doc["conditions"].values()
        ),
        "condition record",
    )
    for b in imgs.values():
        with Image.open(io.BytesIO(b)) as im:
            need(
                im.size == (512, 512) and im.mode == "RGB" and im.format == "PNG",
                "image",
            )
            im.verify()
    print("Checked", len(imgs), "images", digest(src), flush=True)
    return image, score, extra, imgs, packages, doc


def plan():
    selected = []
    for r in SPECS:
        for j, seed in enumerate(SEEDS):
            if (
                r["x"] != r["y"]
                and r["x"] == (r["family"] + int(r["lang"] == "en") + j) % 2
            ):
                for f in FORMS:
                    selected.append((r, f"{r['id']}_{seed}_Liquid-{f}"))
    random.Random(912).shuffle(selected)
    need(len(selected) == len({k for _, k in selected}) == 32, "review roster")
    return selected


def blind(imgs, out):
    for page in range(4):
        sheet = Image.new("RGB", (1440, 812), "#192d34")
        draw = ImageDraw.Draw(sheet)
        for i, (row, k) in enumerate(plan()[8 * page : 8 * page + 8]):
            x, y = i % 4 * 360, i // 4 * 406
            with Image.open(io.BytesIO(imgs[k])) as im:
                sheet.paste(
                    im.resize((350, 350), Image.Resampling.LANCZOS), (x + 5, y + 5)
                )
            draw.text(
                (x + 7, y + 365),
                f"{8 * page + i:02}   " + " / ".join(row["objects"]),
                font=ImageFont.load_default(size=19),
                fill="white",
            )
        sheet.save(out / f"blind-{page}.jpg", quality=97, subsampling=0)


def annotate(rows, aux):
    ref = {r["id"]: r for r in SPECS}
    keys = {f"{r['id']}_{s}_{a}" for r in SPECS for s in SEEDS for a in ARMS}
    need(
        len(rows) == len(keys) and set(aux) == {r["key"] for r in rows} == keys,
        "incomplete",
    )
    by = {}
    for r in rows:
        k = r["key"]
        need(k == f"{r['id']}_{r['seed']}_{r['arm']}", "key")
        q = ref[r["id"]]
        z = aux[k]
        need(
            set(z) == {"0", "1", "order"}
            and np.isfinite(z["order"]["margin"])
            and 0 <= z["order"]["mass"] <= 1.00001,
            "order",
        )
        a, b = integer(z["0"]), integer(z["1"])
        free = int([a, b] == q["counts"])
        order = int(z["order"]["margin"] > 0)
        colour = int(r["flags"][2:] == "11")
        r.update(
            family=q["family"],
            lang=q["lang"],
            form=r["arm"].split("-")[1],
            observed_a=a,
            observed_b=b,
            expected_a=q["counts"][0],
            expected_b=q["counts"][1],
            valid=int(min(a, b) >= 0),
            free=free,
            count=int(r["flags"][:2] == "11"),
            colour=colour,
            order=order,
            placed=free * colour * order * r["quality"],
        )
        by[k] = r
    links = []
    for s, a in product(SEEDS, ARMS):
        arm = [by[f"{r['id']}_{s}_{a}"] for r in SPECS]
        for i in range(0, len(arm), 4):
            for e in edges(arm[i : i + 4]):
                links.append(dict(seed=s, **e))
    return by, links


def group(r):
    return ["all", r["lang"], str(r["seed"]), "pair" + str(r["family"])]


def compare(by, links):
    scores = []
    pairs = []
    for model in MODELS:
        for g in GROUPS:
            arms = []
            for form in FORMS:
                name = model + "-" + form
                rows = sorted(
                    (r for r in by.values() if r["arm"] == name and g in group(r)),
                    key=lambda r: (r["seed"], r["id"]),
                )
                es = [e for e in links if e["arm"] == name and g in group(e)]
                need(len(rows) == len(es) > 0, "unbalanced")
                vals = {
                    m: [x[m] for x in rows]
                    for m in (
                        "placed",
                        "free",
                        "strict",
                        "count",
                        "colour",
                        "quality",
                        "order",
                        "valid",
                        "foil",
                    )
                }
                vals.update(
                    {m: [x[m] for x in es] for m in ("edit", "ends", "one", "fixed")}
                )
                vals["spill"] = [int(e["valid"] and not e["fixed"]) for e in es]
                scores.append(
                    dict(
                        arm=name,
                        group=g,
                        n=len(rows),
                        **{k: sum(v) for k, v in vals.items()},
                    )
                )
                arms.append(vals)
            for metric in arms[0]:
                a, b = [np.array(r[metric]) for r in arms]
                diff = b - a
                pairs.append(
                    {
                        "model": model,
                        "group": g,
                        "metric": metric,
                        "n": len(a),
                        "rows": int(a.sum()),
                        "named": int(b.sum()),
                        "delta": int(diff.sum()),
                        "win": int((diff > 0).sum()),
                        "loss": int((diff < 0).sum()),
                        "change_pp": 100 * float(diff.mean()),
                    }
                )
    d = {(r["model"], r["group"], r["metric"]): r["delta"] for r in pairs}
    decisions = {}
    for model in MODELS:
        effects = [d[model, g, "placed"] for g in GROUPS[5:]]
        null = [
            sum(i * j for i, j in zip(signs, effects, strict=True))
            for signs in product([-1, 1], repeat=len(effects))
        ]
        observed = d[model, "all", "placed"]
        need(sum(effects) == observed, "groups")
        decisions[model] = {
            "delta": observed,
            "groups": effects,
            "p_two_sided": sum(abs(k) >= abs(observed) for k in null) / len(null),
        }
    decisions["keep_optional"] = bool(
        decisions["Liquid"]["delta"] > 0
        and all(d["Liquid", g, "placed"] >= 0 for g in GROUPS[1:5])
        and d["Liquid", "all", "ends"] >= 0
    )
    return scores, pairs, decisions


def review(by, labels, out):
    records = []
    for i, ((ref, key), line) in enumerate(
        zip(plan(), labels.read_text().splitlines(), strict=True)
    ):
        index, a, b, order = line.split()
        need(
            int(index) == i
            and all(re.fullmatch("[0-9]{1,3}|[?]", v) for v in [a, b])
            and order in ("1", "0", "?"),
            "label",
        )
        row = by[key]
        counts = [integer(a), integer(b)]
        hit = int(counts == ref["counts"])
        clear = int(min(counts) >= 0)
        records.append(
            {
                "index": i,
                "key": key,
                "a": a,
                "b": b,
                "order": order,
                "clear": clear,
                "free": hit,
                "agree": int(hit == row["free"]),
                "same_counts": int(
                    clear and counts == [row["observed_a"], row["observed_b"]]
                ),
                "known_order": int(order != "?"),
                "agree_order": int(order == str(row["order"])),
            }
        )
    csv_out(out / "review.csv", records)
    return {
        m: sum(r[m] for r in records)
        for m in ("free", "agree", "clear", "same_counts", "known_order", "agree_order")
    }


def audit(src, runner, out, labels=None):
    image, score, extra, imgs, packages, doc = prepare(src, runner, out)
    blind(imgs, out)
    if labels is None:
        return
    source, rows, info = verify(score, image)
    need(source == doc, "manifest")
    by, es = annotate(rows, read(extra))
    from h12_operations import operations

    reviewed = review(by, labels, out)
    operations(by, out)
    scores, pairs, decision = compare(by, es)
    for key, items in [
        ("ratings", rows),
        ("edges", es),
        ("scores", scores),
        ("pairs", pairs),
    ]:
        csv_out(out / (key + ".csv"), items)
    save(
        out / "audit.json",
        {
            "source": digest(src),
            "runner": RUNNER,
            "review_sha": digest(labels),
            "review": reviewed,
            "decision": decision,
            "kernels": packages,
            "runtime": doc["runtime"],
            "execution": info,
        },
    )
    print(reviewed, decision)
    for r in scores:
        if r["group"] == "all":
            print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "runner", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--labels", type=Path)
    audit(**vars(p.parse_args()))
