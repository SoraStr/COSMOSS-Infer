"""Reproduce the frozen H8 comparisons on CPU, including unprompted counts and the blind sample."""

import argparse
import io
import itertools
import json
import random
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from audit_h4_images import csv_out, need, sign, verify
from audit_h6b import WEIGHT, digest, save
from h4_sheets import material
from moss_h8_grid import ARMS, FORMS, SEEDS, roster
from PIL import Image, ImageDraw, ImageFont

RUNNER = "5d5d4bcbfe70329d0f2f3e264495a6f0d3eddb50557d0f46aed2dd5d8c46f90e"
GRID = "a08d269abd21c82c9ff5e5557b1b804a057d9d854b95ec8db857f122884dcc7c"
PROTO = "9a72897b7b638eed5099154d2c13c0b122e91eb1c3495e3320ebe246656bb43f"
GENERATOR = "8adf390e654f7553de6614f90d722bedf6bdf537179ac9aea9538a59d67f7b11"
RELEASE = "b3650acdc942fd568547"
TEACHER = {
    "name": "teacher",
    "dim": 4096,
    "repo": "OpenMOSS-Team/MOSS-Image-Base",
    "revision": "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
}
SPECS = {r["id"]: r for r in roster()}
ENGINES = ["Qwen", "Liquid"]
FIELDS = [
    "count",
    "free",
    "colour",
    "strict",
    "free_strict",
    "order",
    "five",
    "free_five",
    "four",
    "free_four",
    "score",
    "agree",
]
WEIGHTS = {
    "digits": [-0.5, 0.5, -0.5, 0.5],
    "rows": [-0.5, -0.5, 0.5, 0.5],
    "interaction": [1, -1, -1, 1],
    "both-vs-words": [-1, 0, 0, 1],
}


def read_archive(src, runner, out):
    need(
        digest(runner) == RUNNER
        and digest(Path(__file__).with_name("H8_PROTOCOL.md")) == PROTO,
        "program changed",
    )
    out.mkdir(exist_ok=True, parents=True)
    with ZipFile(src) as z:
        prov = json.loads(z.read("provenance.json"))
        need(
            prov["grid"] == GRID and prov["weight"] == WEIGHT and prov["h6"] == RELEASE,
            "model identity",
        )
        need(
            all(re.fullmatch("[a-f0-9]{20}", prov[k]) for k in ("images", "ratings")),
            "invalid IDs",
        )
        image = out / f"H4-dev-{prov['images'][:10]}.zip"
        rating = out / f"H4-scores-{prov['ratings'][:10]}.zip"
        need(
            sorted(z.namelist())
            == sorted([image.name, rating.name, "extra.json", "provenance.json"])
            and not z.testzip(),
            "invalid archive",
        )
        for p in (image, rating, out / "extra.json"):
            blob = z.read(p.name)
            if p.exists():
                need(digest(p) == digest(blob), "collision " + p.name)
            else:
                p.write_bytes(blob)
    with ZipFile(image) as z:
        doc, records, images, info = material(z)
    fields = (
        "settings",
        "negative",
        "empty",
        "revision",
        "pipeline",
        "schedule",
        "code",
    )
    need(digest({k: doc[k] for k in fields}) == GENERATOR, "not fixed H7 generator")
    need(
        doc["split"] == "dev"
        and doc["rows"] == roster()
        and digest(doc["rows"]) == GRID
        and doc["seeds"] == SEEDS
        and set(doc["arms"]) == set(ARMS),
        "different grid",
    )
    need(
        info["id"] == prov["images"]
        and len(records) == 1024
        and len(set(info["noise"].values())) == 2
        and "A100-SXM4-80GB" in doc["runtime"]["gpu"],
        "incomplete render",
    )
    need(
        set(doc["conditions"]) == set(SPECS)
        and all(
            set(v) == set(ARMS) and len(set(v.values())) == 8
            for v in doc["conditions"].values()
        ),
        "conditions",
    )
    with ZipFile(rating) as z:
        judge = json.loads(z.read("manifest.json"))
    need(
        sign(judge) == prov["ratings"]
        and judge["source"] == doc
        and judge["runtime"] == doc["runtime"]
        and judge["batch"] == 16
        and judge["seed"] == 4409,
        "judge mismatch",
    )
    with ZipFile(runner) as z:
        code = {k: digest(z.read(k)) for k in z.namelist() if k.startswith("moss_h8")}
        need(
            digest(json.loads(z.read("h8protocol.json"))["protocol"].encode()) == PROTO,
            "protocol mismatch",
        )
        for manifest in (doc["code"], judge["code"]):
            for k, h in manifest.items():
                need(digest(z.read(k)) == h, k)
        for i, a in enumerate(ARMS):
            need(
                doc["arms"][a]
                == {
                    "encoder": TEACHER if i < 4 else RELEASE,
                    "version": FORMS[i % 4],
                    "grid": GRID,
                    "program": code,
                    "protocol": PROTO,
                },
                a,
            )
    for b in images.values():
        with Image.open(io.BytesIO(b)) as im:
            need(
                im.size == (512, 512) and im.format == "PNG" and im.mode == "RGB",
                "format",
            )
            im.verify()
    return image, rating, images


def review_plan():
    rows = [
        (r, a)
        for r in roster()
        if r["family"] in (0, 3, 6) and r["x"] == r["y"]
        for a in ARMS[4:]
    ]
    random.Random(712263).shuffle(rows)
    return [(r, f"{r['id']}_{SEEDS[0]}_{a}") for r, a in rows]


def sheets(images, out, plan=None):
    out.mkdir(exist_ok=True, parents=True)
    plan = review_plan() if plan is None else plan
    need(len(plan) == 48 and len({k for _, k in plan}) == 48, "wrong review plan")
    for pg in range(4):
        pic = Image.new("RGB", (1280, 1092), "#122939")
        draw = ImageDraw.Draw(pic)
        for i, (q, key) in enumerate(plan[pg * 12 : pg * 12 + 12]):
            x, y = 320 * (i % 4), 364 * (i // 4)
            with Image.open(io.BytesIO(images[key])) as im:
                pic.paste(
                    im.resize((312, 312), Image.Resampling.LANCZOS), (x + 4, y + 4)
                )
            draw.text(
                (x + 6, y + 320),
                f"{pg * 12 + i:02}  /  " + "   ·   ".join(q["objects"]),
                fill="white",
                font=ImageFont.load_default(size=17),
            )
        pic.save(out / f"blind-{pg}.jpg", quality=97, subsampling=0)


def integer(v):
    s = v.strip()
    return int(s) if re.fullmatch("[0-9]{1,4}", s) else -1


def enrich(rows, extra):
    need(
        len(rows) == 1024 and {r["key"] for r in rows} == set(extra),
        "missing auxiliary data",
    )
    for r in rows:
        ref = SPECS[r["id"]]
        q = extra[r["key"]]
        need(
            set(q) == {"0", "1", "order"}
            and np.isfinite(q["order"]["margin"])
            and 0 <= q["order"]["mass"] <= 1.00001,
            "order invalid",
        )
        counts = [integer(q[str(i)]) for i in range(2)]
        flags = r["flags"]
        order = int(q["order"]["margin"] > 0)
        colour = int(flags[2:] == "11")
        count = int(flags[:2] == "11")
        free = int(counts == ref["counts"])
        r.update(
            family=ref["family"],
            x=ref["x"],
            y=ref["y"],
            expected_a=ref["counts"][0],
            expected_b=ref["counts"][1],
            observed_a=counts[0],
            observed_b=counts[1],
            free=free,
            colour=colour,
            count=count,
            order=order,
            free_strict=free * colour * r["quality"],
            five=r["strict"] * order,
            free_five=free * colour * order * r["quality"],
            agree=int(free == count),
        )
    return rows


def cube(rows):
    # Same language, seed and factorial corners for both encoders and all four treatments.
    result = {}
    for r in rows:
        k = (r["family"], r["lang"], r["seed"], r["arm"], r["x"], r["y"])
        need(k not in result, "duplicate case")
        result[k] = r
    keys = list(itertools.product(range(8), ("zh", "en"), SEEDS, ARMS, (0, 1), (0, 1)))
    need(set(keys) == set(result), "missing case")
    data = np.array(
        [[result[k].get(v, 0) for v in FIELDS] for k in keys], float
    ).reshape(8, 2, 2, 2, 4, 2, 2, len(FIELDS))
    for field, source in [("four", "strict"), ("free_four", "free_strict")]:
        data[..., FIELDS.index(field)] = data[..., FIELDS.index(source)].prod(
            axis=(-2, -1), keepdims=True
        )
    need(np.isfinite(data).all(), "nonfinite metric")
    return data


def stats(rows):
    data = cube(rows)
    rng = np.random.default_rng(88371)
    draws = rng.integers(8, size=(20000, 8))
    signs = np.array(list(itertools.product((-1, 1), repeat=8)))
    effects = []
    summary = []
    family = []
    primary = []
    for label, langs, seeds in [
        ("all", slice(None), slice(None)),
        ("zh", slice(1), slice(None)),
        ("en", slice(1, 2), slice(None)),
        ("3491", slice(None), slice(1)),
        ("6827", slice(None), slice(1, 2)),
    ]:
        block = data[:, langs, seeds]
        n = block.shape[0] * block.shape[1] * block.shape[2] * 4
        v = block.mean((1, 2, 5, 6))
        for j, model in enumerate(ENGINES):
            for i, form in enumerate(FORMS):
                for a, metric in enumerate(FIELDS):
                    val = v[:, j, i, a].mean()
                    size = n // 4 if metric in ("four", "free_four") else n
                    summary.append(
                        {
                            "part": label,
                            "model": model,
                            "form": form,
                            "metric": metric,
                            "value": float(val),
                            "hits": round(val * size) if metric != "score" else None,
                            "n": size,
                        }
                    )
        for factor, coeff in WEIGHTS.items():
            paired = np.einsum("famk,m->fak", v, coeff)
            for model, diff in zip(
                [*ENGINES, "Liquid-Qwen"],
                [paired[:, 0], paired[:, 1], paired[:, 1] - paired[:, 0]],
                strict=True,
            ):
                avg = diff.mean(0)
                ci = np.percentile(diff[draws].mean(1), [2.5, 97.5], axis=0)
                drop = (diff.sum(0) - diff) / 7
                p = (abs(signs @ diff) >= abs(diff.sum(0)) - 1e-12).mean(0)
                for a, metric in enumerate(FIELDS):
                    entry = {
                        "part": label,
                        "model": model,
                        "factor": factor,
                        "metric": metric,
                        "diff": float(avg[a]),
                        "lo": float(ci[0, a]),
                        "hi": float(ci[1, a]),
                        "wins": int((diff[:, a] > 0).sum()),
                        "losses": int((diff[:, a] < 0).sum()),
                        "drop_low": float(drop[:, a].min()),
                        "drop_high": float(drop[:, a].max()),
                        "p": float(p[a]),
                        "holm": None,
                    }
                    effects.append(entry)
                    if label == "all" and model == "Liquid":
                        if factor in ("digits", "rows") and metric == "count":
                            primary.append(entry)
                        for i in range(8):
                            family.append(
                                {
                                    "family": i,
                                    "metric": metric,
                                    "factor": factor,
                                    "gain": diff[i, a],
                                }
                            )
    low, high = sorted(primary, key=lambda r: r["p"])
    low["holm"] = min(1, 2 * low["p"])
    high["holm"] = max(low["holm"], high["p"])
    verdict = {}
    for r in primary:
        other = {
            v["metric"]: v["diff"]
            for v in effects
            if v["part"] == "all"
            and v["model"] == "Liquid"
            and v["factor"] == r["factor"]
        }
        verdict[r["factor"]] = {
            **r,
            "free": other["free"],
            "strict": other["strict"],
            "advance": r["lo"] > 0 and other["free"] > 0 and other["strict"] >= 0,
        }
    return summary, effects, family, verdict


def review(labels, rows, out):
    lookup = {r["key"]: r for r in rows}
    comparisons = []
    for i, ((q, k), line) in enumerate(
        zip(review_plan(), labels.read_text().splitlines(), strict=True)
    ):
        # idx, count A, count B, colour A, colour B, top/bottom order. '-' is mixed or unclear.
        num, n, m, c, d, pos = line.split()
        need(
            int(num) == i
            and pos in ("0", "1")
            and all(t == "?" or t.isdigit() for t in (n, m)),
            "invalid review",
        )
        r = lookup[k]
        expected = [q["checks"][j].removesuffix(".").split()[-1] for j in (2, 3)]
        observed = [integer(n), integer(m)]
        hit = int(observed == q["counts"])
        colours = int([c, d] == expected)
        comparisons.append(
            {
                "idx": i,
                "key": k,
                "family": q["family"],
                "form": r["arm"].split("-")[1],
                "lang": r["lang"],
                "seen_a": n,
                "seen_b": m,
                "colour_a": c,
                "colour_b": d,
                "visual_count": hit,
                "visual_colour": colours,
                "visual_strict": hit * colours,
                "visual_order": int(pos),
                "count": r["count"],
                "free": r["free"],
                "strict": r["strict"],
                "order": r["order"],
                "colour": r["colour"],
                "free_strict": r["free_strict"],
                "same_count": int(hit == r["count"]),
                "same_free": int(hit == r["free"]),
                "same_order": int(int(pos) == r["order"]),
                "same_colour": int(colours == r["colour"]),
            }
        )
    need(len(comparisons) == 48, "incomplete labels")
    csv_out(out / "review.csv", comparisons)
    keys = list(comparisons[0])[9:]
    summary = []
    for form in [*FORMS, "all"]:
        subset = [r for r in comparisons if form in (r["form"], "all")]
        summary.append(
            {
                "form": form,
                "n": len(subset),
                **{k: sum(r[k] for r in subset) for k in keys},
            }
        )
    csv_out(out / "review-summary.csv", summary)
    return summary


def audit(src, runner, out, review_only=False, labels=None):
    image, rating, images = read_archive(src, runner, out)
    if review_only:
        sheets(images, out)
        print("48 images in four blinded sheets")
        return
    del images
    doc, rows, execution = verify(rating, image)
    enrich(rows, json.loads((out / "extra.json").read_text()))
    summary, effects, family, primary = stats(rows)
    for filename, items in [
        ("ratings", rows),
        ("scores", summary),
        ("effects", effects),
        ("family", family),
    ]:
        csv_out(out / (filename + ".csv"), items)
    audit = {
        "source": digest(src),
        "runtime": doc["runtime"],
        "runner": RUNNER,
        "protocol": PROTO,
        "execution": execution,
        "primary": primary,
        "invalid_counts": sum(
            r[k] < 0 for r in rows for k in ("observed_a", "observed_b")
        ),
    }
    if labels:
        audit["labels"] = digest(labels)
        audit["review"] = review(labels, rows, out)
    save(out / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("src", "runner", "out"):
        p.add_argument(name, type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--review-only", action="store_true")
    choice.add_argument("--labels", type=Path)
    audit(**vars(p.parse_args()))
