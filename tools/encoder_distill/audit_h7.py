"""Offline H7 replay. Keep the visual pass independent of all automatic answers."""

import argparse
import io
import itertools
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from audit_h4_images import csv_out, need, sign, verify
from audit_h6b import WEIGHT, digest, save
from h4_sheets import material
from moss_h4_judge import clean
from moss_h7_grid import ARMS, SEEDS, roster
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
RUNNER = "f1f6b60263adfe921a9e992c2c8bf6ef50b20b05e1268a5a19ee007442dd4c1b"
GRID = "da31e73deda86f7631b84bd0f482bc37f731a50720fb83f41aa0cb12349d62cb"
RELEASE = "b3650acdc942fd568547"
PROTOCOL = "0de9b05e9954944385bfbe2895ecb8340a4589cb9c0b85f6970c07394583b8a6"
BASE = "34a6124af89b46846e67c08f76c588750d240011bf56cee2d7d7b1c0a78009e5"


def unpack(src, runner, out):
    out.mkdir(exist_ok=True, parents=True)
    need(
        digest(runner) == RUNNER and digest(HERE / "H7_PROTOCOL.md") == PROTOCOL,
        "wrong protocol",
    )
    with ZipFile(src) as z:
        meta = json.loads(z.read("provenance.json"))
        need(
            meta["grid"] == GRID and meta["h6"] == RELEASE and meta["weight"] == WEIGHT,
            "wrong run",
        )
        need(
            all(re.fullmatch("[a-f0-9]{20}", meta[k]) for k in ("images", "ratings")),
            "bad ID",
        )
        im = out / f"H4-dev-{meta['images'][:10]}.zip"
        scores = out / f"H4-scores-{meta['ratings'][:10]}.zip"
        need(
            sorted(z.namelist()) == sorted([im.name, scores.name, "provenance.json"])
            and not z.testzip(),
            "unexpected archive",
        )
        for path in (im, scores):
            v = z.read(path.name)
            if path.exists():
                need(digest(path) == digest(v), "collision")
            else:
                path.write_bytes(v)
    with ZipFile(im) as z:
        doc, records, images, info = material(z)
    need(
        meta["images"] == info["id"]
        and len(records) == 768
        and len(set(info["noise"].values())) == 2,
        "missing trials",
    )
    need(
        doc["rows"] == roster()
        and digest(doc["rows"]) == GRID
        and doc["seeds"] == SEEDS
        and doc["split"] == "dev",
        "changed stimuli",
    )
    fields = (
        "settings",
        "negative",
        "empty",
        "revision",
        "pipeline",
        "schedule",
        "code",
        "runtime",
    )
    need(
        digest({k: doc[k] for k in fields}) == BASE, "generator settings differ from B"
    )
    need(
        set(doc["arms"]) == set(ARMS)
        and set(doc["conditions"]) == {r["id"] for r in roster()},
        "different branches",
    )
    need(
        all(
            set(x) == set(ARMS) and len(set(x.values())) == 4
            for x in doc["conditions"].values()
        ),
        "duplicated condition",
    )
    with ZipFile(scores) as z:
        judge = json.loads(z.read("manifest.json"))
    need(
        sign(judge) == meta["ratings"]
        and judge["source"] == doc
        and judge["batch"] == 16
        and judge["seed"] == 4409
        and judge["runtime"] == doc["runtime"],
        "evaluator drift",
    )
    with ZipFile(runner) as p:
        code = {k: digest(p.read(k)) for k in p.namelist() if k.startswith("moss_h7")}
        need(
            digest(json.loads(p.read("h7protocol.json"))["protocol"].encode())
            == PROTOCOL,
            "packaged protocol",
        )
        for k, h in {**doc["code"], **judge["code"], **code}.items():
            need(digest(p.read(k)) == h, k)
        for i, k in enumerate(ARMS):
            spec = doc["arms"][k]
            encoder = (
                {
                    "name": "teacher",
                    "dim": 4096,
                    "repo": "OpenMOSS-Team/MOSS-Image-Base",
                    "revision": doc["revision"],
                }
                if i < 2
                else RELEASE
            )
            need(
                spec
                == {
                    "encoder": encoder,
                    "grid": GRID,
                    "program": code,
                    "protocol": PROTOCOL,
                    "version": "original" if i % 2 == 0 else "rewrite",
                },
                k,
            )
    for blob in images.values():
        with Image.open(io.BytesIO(blob)) as img:
            need(
                img.size == (512, 512) and img.format == "PNG" and img.mode == "RGB",
                "wrong image",
            )
            img.verify()
    return meta, im, scores, images


def review_plan():
    rng = random.Random(277133)
    sample = [r for r in roster() if r["family"] in (0, 3, 6)]
    rng.shuffle(sample)
    rows = []
    for r in sample:
        names = ARMS[2:]
        rng.shuffle(names)
        rows.append((r, names))
    return rows


def blind(out, images, sample=None, seed=SEEDS[0]):
    font = ImageFont.load_default(size=15)
    zh = ImageFont.truetype(
        os.getenv("H7_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc"), 17
    )
    sample = review_plan() if sample is None else sample
    need(len(sample) % 6 == 0, "incomplete review sheet")
    for page in range(len(sample) // 6):
        canvas = Image.new("RGB", (1260, 1218), "#132737")
        d = ImageDraw.Draw(canvas)
        for j, (r, names) in enumerate(sample[page * 6 : page * 6 + 6]):
            x, y = j % 2 * 630, j // 2 * 406
            for i, arm in enumerate(names):
                k = f"{r['id']}_{seed}_{arm}"
                dx = x + 5 + i * 313
                d.text(
                    (dx, y + 2), f"{page * 6 + j:02} {'AB'[i]}", font=font, fill="white"
                )
                with Image.open(io.BytesIO(images[k])) as im:
                    canvas.paste(
                        im.resize((304, 304), Image.Resampling.LANCZOS), (dx, y + 22)
                    )
            for i, c in enumerate(r["checks"]):
                if i == 0 and r["text"]:
                    c = "Exact title = " + r["text"]
                f = font if c.isascii() else zh
                need(d.textlength(c, font=f) < 591, "checklist too wide")
                d.text(
                    (x + 5, y + 327 + 18 * i), f"{i + 1}. " + c, font=f, fill="white"
                )
        canvas.save(out / f"blind-{page}.jpg", quality=97, subsampling=0)


def reveal(labels, rows, out):
    lines = labels.read_text().splitlines()
    need(len(lines) == 36, "36 reviews expected")
    lookup = {r["key"]: r for r in rows}
    matched = []
    for j, ((q, arms), line) in enumerate(zip(review_plan(), lines, strict=True)):
        num, left, right = line.split()
        need(int(num) == j, "review order")
        for arm, bits in zip(arms, [left, right], strict=True):
            need(re.fullmatch("[01]{5}", bits), "4 checks and quality")
            r = lookup[f"{q['id']}_{SEEDS[0]}_{arm}"]
            matched.append(
                {
                    "id": q["id"],
                    "idx": j,
                    "task": q["category"],
                    "lang": q["lang"],
                    "arm": arm,
                    "review": bits,
                    "judge": r["flags"] + str(r["quality"]),
                    "strict_review": int(bits == "11111"),
                    "strict_auto": r["strict"],
                    "same": sum(
                        x == y for x, y in zip(bits[:4], r["flags"], strict=True)
                    ),
                }
            )
    csv_out(out / "blind.csv", matched)
    report = []
    for cat, lang in [
        ("layout", "zh"),
        ("binding", "zh"),
        ("binding", "en"),
        ("binding", "both"),
    ]:
        for arm in ARMS[2:]:
            part = [
                r
                for r in matched
                if r["arm"] == arm and r["task"] == cat and lang in (r["lang"], "both")
            ]
            report.append(
                {
                    "task": cat,
                    "lang": lang,
                    "arm": arm,
                    "n": len(part),
                    "strict_review": sum(r["strict_review"] for r in part),
                    "strict_auto": sum(r["strict_auto"] for r in part),
                    "agreement": sum(r["same"] for r in part) / (4 * len(part)),
                }
            )
    csv_out(out / "review.csv", report)
    return {
        "sha": digest(labels),
        "strict": report,
        "agreement": sum(r["same"] for r in matched) / 288,
    }


def observations(rows):
    groups = defaultdict(dict)
    for r in rows:
        k = (r["category"], r["lang"], r["family"], r["seed"], r["arm"])
        c = (r["x"], r["y"])
        need(c not in groups[k], "duplicate corner")
        groups[k][c] = r
    need(len(rows) == 768 and len(groups) == 192, "wrong size")
    out = []
    for (task, lang, fam, seed, arm), g in groups.items():
        need(set(g) == set(itertools.product(range(2), repeat=2)), "incomplete group")
        ordered = [g[c] for c in sorted(g)]
        strict = np.array([r["strict"] for r in ordered]).reshape(2, 2)

        def avg(f, group=ordered):
            return float(np.mean([f(r) for r in group]))

        item = {
            "task": task,
            "lang": lang,
            "family": fam,
            "seed": seed,
            "arm": arm,
            "score": avg(lambda r: r["score"]),
            "strict": float(strict.mean()),
            "x_both": float(strict.prod(0).mean()),
            "y_both": float(strict.prod(1).mean()),
            "four": int(strict.prod()),
            "exact": None,
            "copy": None,
            "count": None,
            "colour": None,
        }
        if task == "layout":
            item["exact"] = avg(lambda r: r["exact"])
            item["copy"] = avg(
                lambda r: (
                    "单行" in clean(r["ocr"]) or "oneline" in clean(r["ocr"]).lower()
                )
            )
        else:
            item["count"] = avg(lambda r: r["flags"][:2] == "11")
            item["colour"] = avg(lambda r: r["flags"][2:] == "11")
        out.append(item)
    return out


def effect(diff, draws):
    need(diff.shape == (8,), "expected 8 independent subject families")
    sample = diff[draws].mean(1)
    lo, hi = np.percentile(sample, [2.5, 97.5])
    drop = (diff.sum() - diff) / 7
    signs = np.array(list(itertools.product((-1, 1), repeat=8)))
    p = float((np.abs(signs @ diff) >= abs(diff.sum()) - 1e-12).mean())
    return {
        "diff": float(diff.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "drop_low": float(drop.min()),
        "drop_high": float(drop.max()),
        "p": p,
        "holm": None,
    }


def results(groups):
    rng = np.random.default_rng(77119)
    stats = []
    contrast = []
    by_family = []
    mainrows = []
    draws = {k: rng.integers(8, size=(20000, 8)) for k in ("layout", "binding")}
    for task, lang in [
        ("layout", "zh"),
        ("binding", "both"),
        ("binding", "zh"),
        ("binding", "en"),
    ]:
        subset = [
            r for r in groups if task == r["task"] and lang in ("both", r["lang"])
        ]
        for field in (
            "score",
            "strict",
            "x_both",
            "y_both",
            "four",
            "exact",
            "copy",
            "count",
            "colour",
        ):
            if subset[0][field] is None:
                continue
            v = np.zeros((4, 8))
            for i, arm in enumerate(ARMS):
                for fam in range(8):
                    vals = [
                        r[field]
                        for r in subset
                        if r["family"] == fam and r["arm"] == arm
                    ]
                    need(len(vals) == (4 if lang == "both" else 2), "missing family")
                    v[i, fam] = np.mean(vals)
                denom = (len(subset) // 4) * (
                    {"four": 1, "x_both": 2, "y_both": 2}.get(field, 4)
                )
                stats.append(
                    {
                        "task": task,
                        "lang": lang,
                        "metric": field,
                        "arm": arm,
                        "value": float(v[i].mean()),
                        "hits": round(v[i].mean() * denom)
                        if field != "score"
                        else None,
                        "n": denom,
                    }
                )
            for j in range(8):
                by_family.append(
                    {
                        "task": task,
                        "lang": lang,
                        "metric": field,
                        "family": j,
                        **dict(zip(ARMS, v[:, j], strict=True)),
                    }
                )
            teacher = v[1] - v[0]
            student = v[3] - v[2]
            for key, delta in [
                ("student", student),
                ("teacher", teacher),
                ("difference", student - teacher),
            ]:
                rec = {
                    "task": task,
                    "lang": lang,
                    "metric": field,
                    "contrast": key,
                    **effect(delta, draws[task]),
                }
                contrast.append(rec)
                if (
                    key == "student"
                    and field == "strict"
                    and (task == "layout" or lang == "both")
                ):
                    mainrows.append(rec)
    low, high = sorted(mainrows, key=lambda r: r["p"])
    low["holm"] = min(1, 2 * low["p"])
    high["holm"] = max(low["holm"], high["p"])
    primary = {
        r["task"]: {
            **r,
            "advance": bool(r["diff"] >= 0.05 and r["lo"] > 0 and r["drop_low"] > 0),
        }
        for r in mainrows
    }
    averages = {
        a: np.mean(
            [
                r["value"]
                for r in stats
                if r["arm"] == a
                and r["metric"] == "strict"
                and (r["task"] == "layout" or r["lang"] == "both")
            ]
        ).item()
        for a in ARMS
    }
    return stats, contrast, by_family, primary, averages


def audit(src, runner, out, labels=None, review_only=False):
    meta, im, scores, images = unpack(src, runner, out)
    if review_only:
        blind(out, images)
        print("36 blinded pairs, 6 sheets")
        return
    del images
    doc, rows, detail = verify(scores, im)
    idx = {q["id"]: q for q in doc["rows"]}
    for r in rows:
        r.update({k: idx[r["id"]][k] for k in ["family", "x", "y"]})
    groups = observations(rows)
    stats, contrasts, by_family, primary, equal = results(groups)
    for key, values in [
        ("ratings", rows),
        ("groups", groups),
        ("scores", stats),
        ("effects", contrasts),
        ("family", by_family),
    ]:
        csv_out(out / (key + ".csv"), values)
    summary = {
        "src": digest(src),
        "runner": RUNNER,
        "protocol": PROTOCOL,
        "execution": detail,
        "meta": meta,
        "primary": primary,
        "equal_task_strict": equal,
    }
    if labels:
        summary["review"] = reveal(labels, rows, out)
    save(out / "audit.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("src", "runner", "out"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--review-only", action="store_true")
    mode.add_argument("--labels", type=Path)
    audit(**vars(p.parse_args()))
