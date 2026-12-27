"""Verify paired rating provenance, blind pixel scores and paired cluster intervals. Only numpy + Pillow."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import moss_h4_judge as j
from h4_sheets import material

FIELDS = ["score", "detail", "quality", "strict", "usable", "exact", "similarity"]


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sign(d):
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()[:20]


def csv_out(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def verify(rating, images):
    with ZipFile(rating) as z:
        m = json.loads(z.read("manifest.json"))
        results = json.loads(z.read("ratings.json"))
        need(len(z.namelist()) == 2 and z.testzip() is None, "damaged assessment")
    doc = m["source"]
    run = sign(doc)
    need(sign(m)[:10] in rating.name and m["images"] == run, "wrong scores")
    need(
        m["model"] == j.MODEL
        and m["revision"] == j.REV
        and m["code"]["moss_h4_judge.py"]
        == hashlib.sha256(Path(j.__file__).read_bytes()).hexdigest(),
        "judge version changed",
    )
    if images:
        with ZipFile(images) as z:
            source, meta, _, info = material(z)
        need(source == doc and set(meta) == set(results), "image labels")
        for k, r in results.items():
            need(
                r["sha"] == meta[k]["sha"] and r["noise"] == meta[k]["noise"],
                "image substitution",
            )
    else:
        info = dict(id=run, images=len(results), unverified_pixels=True)
    need(set(results) == set(m["records"]), "missing scores")
    roster = {r["id"]: r for r in doc["rows"]}
    expected = {
        f"{r}_{s}_{a}" for r in roster for s in doc["seeds"] for a in doc["arms"]
    }
    need(set(results) == expected, "wrong image count")
    flat = []
    for key, v in results.items():
        row = roster[v["id"]]
        a = v["answers"]
        r = j.metrics(row, a)
        need(all(v[k] == value for k, value in r.items()), key + " scores")
        need(
            all(v[k] == value for k, value in m["records"][key].items()),
            key + " identity",
        )
        need(key == f"{v['id']}_{v['seed']}_{v['arm']}", key + " mismatch")
        conf = [f["mass"] for k, f in a.items() if k != "ocr"]
        need(
            set(a) == {k for k, _ in j.questions(row)} | {"foil"}
            and all(
                np.isfinite(f["margin"]) and 0 <= f["mass"] <= 1.00001
                for k, f in a.items()
                if k != "ocr"
            ),
            "missing/nonfinite answer",
        )
        flat.append(
            dict(
                key=key,
                arm=v["arm"],
                id=v["id"],
                seed=v["seed"],
                category=row["category"],
                lang=row["lang"],
                ref=row["text"],
                ocr=a.get("ocr", ""),
                flags="".join(map(str, v["checks"])),
                foil=int(a["foil"]["margin"] > 0),
                min_mass=min(conf),
                **{k: v[k] for k in FIELDS},
            )
        )
    info.update(
        evaluator=sign(m),
        false_positive=sum(t["foil"] for t in flat),
        min_margin_mass=min(t["min_mass"] for t in flat),
        revision=m["revision"],
    )
    return doc, flat, info


def ci_table(rows, ref, seed=41894, reps=20000):
    arms = sorted({r["arm"] for r in rows})
    q = arms.index(ref)
    result = []
    coupled = []
    by = {(r["id"], r["seed"], r["arm"]): r for r in rows}
    need(len(by) == len(rows), "duplicate observation")
    ids = sorted({r["id"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    need(len(ids) * len(seeds) * len(arms) == len(rows), "unbalanced comparison")
    strata = [by[k, seeds[0], ref]["category"] for k in ids]
    langs = [by[k, seeds[0], ref]["lang"] for k in ids]
    data = np.array(
        [
            [[[by[k, s, a][field] for field in FIELDS] for a in arms] for s in seeds]
            for k in ids
        ],
        float,
    ).mean(1)
    groups = {
        "all": np.ones(len(ids), bool),
        "written": np.isin(strata, ["text", "layout"]),
        "nonwritten": ~np.isin(strata, ["text", "layout"]),
    }
    for key in sorted(set(strata)):
        groups[key] = np.asarray(strata) == key
    for key in sorted(set(langs)):
        groups[key] = np.asarray(langs) == key
    for category, mask in groups.items():
        if not mask.any():
            continue
        labels = [(k, l) for k, l in zip(strata, langs, strict=True)]
        rng = np.random.default_rng(seed)
        parts = [
            np.array([i for i in np.flatnonzero(mask) if labels[i] == pair])
            for pair in sorted(set(labels))
        ]
        parts = [p for p in parts if len(p)]
        # Common resampling indices for every arm and seed. Never resample VQA questions independently.
        draws = np.concatenate([rng.choice(p, (reps, len(p))) for p in parts], axis=1)
        mat = data[mask]
        n = len(mat)
        for k, field in enumerate(FIELDS):
            vals = mat[:, :, k]
            finite = np.isfinite(vals)
            if not finite.any():
                continue
            need((finite == finite[:, :1]).all(), "differential missingness")
            y = vals[finite[:, 0]]
            means = y.mean(0)
            sample = data[draws, :, k]
            counts = np.isfinite(sample[:, :, 0]).sum(1)
            mc = np.nansum(sample, 1) / np.maximum(counts[:, None], 1)
            for i, arm in enumerate(arms):
                available = mc[:, q] > 0
                subset = mc[available]
                ratio = None
                lo = None
                hi = None
                if means[q] > 0 and len(subset):
                    ratio = 100 * means[i] / means[q]
                    lo, hi = np.percentile(
                        100 * subset[:, i] / subset[:, q], [2.5, 97.5]
                    )
                diff = mc[:, i] - 0.80 * mc[:, q]
                low, high = np.percentile(diff, [2.5, 97.5])
                difflo, diffhi = np.percentile(mc[:, i] - mc[:, q], [2.5, 97.5])
                result.append(
                    dict(
                        group=category,
                        field=field,
                        arm=arm,
                        prompts=len(y),
                        seeds=len(seeds),
                        score=means[i],
                        reference=means[q],
                        retained=ratio,
                        low=lo,
                        high=hi,
                        valid_ratio=int(available.sum()),
                        margin=means[i] - 0.80 * means[q],
                        margin_low=low,
                        margin_high=high,
                        wins=int((y[:, i] > y[:, q]).sum()),
                        losses=int((y[:, i] < y[:, q]).sum()),
                        delta_low=difflo,
                        delta_high=diffhi,
                    )
                )
                if field == "score" and category == "all" and arm != ref:
                    print(
                        arm,
                        "vs",
                        ref,
                        round(means[i], 5),
                        round(means[q], 5),
                        "ratio",
                        round(ratio, 2),
                        "CI",
                        round(lo, 2),
                        round(hi, 2),
                        "margin",
                        round(low, 4),
                        round(high, 4),
                        flush=True,
                    )
        for a1 in range(len(arms)):
            for a2 in range(a1):
                diff = data[:, a1, 0] - data[:, a2, 0]
                delta = diff[draws].mean(1)
                lo, hi = np.percentile(delta, [2.5, 97.5])
                coupled.append(
                    dict(
                        group=category,
                        left=arms[a1],
                        right=arms[a2],
                        n=n,
                        diff=diff[mask].mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    return result, coupled


def audit(pairs, out, visual=None, ref="Qwen"):
    out.mkdir(exist_ok=True, parents=True)
    info = []
    records = []
    baseline = None
    for archive, images in pairs:
        doc, flat, report = verify(archive, images)
        info.append(report)
        if baseline is not None:
            for field in [
                "rows",
                "seeds",
                "settings",
                "pipeline",
                "schedule",
                "negative",
                "empty",
                "revision",
                "split",
            ]:
                need(doc[field] == baseline[field], "different " + field)
        else:
            baseline = doc
        records.extend(flat)
    scores, comparisons = ci_table(records, ref)
    csv_out(out / "ratings.csv", records)
    csv_out(out / "summary.csv", scores)
    csv_out(out / "contrasts.csv", comparisons)
    if visual:
        blind = {r["key"]: r for r in csv.DictReader(visual.open())}
        need(set(blind) == {r["key"] for r in records}, "visual rows missing")
        hand = []
        agree = []
        for v in records:
            a, b, c, d, q = map(int, blind[v["key"]]["checks_and_integrity"])
            f = dict(v)
            flags = [a, b, c, d]
            text = bool(f["ref"])
            detail = (sum(flags) + a * text) / (4 + text)
            f.update(
                score=detail * q,
                detail=detail,
                quality=q,
                strict=int(all(flags) and q),
                usable=int(sum(flags) >= 3 and a and q),
                exact=(a if text else None),
                similarity=None,
            )
            need(
                abs(f["score"] - float(blind[v["key"]]["score"])) < 1e-10,
                "visual replay mismatch",
            )
            hand.append(f)
            agree.extend(
                [int(x == int(y)) for x, y in zip(flags, v["flags"], strict=True)]
            )
        print("Visual cross-check, agreement", np.mean(agree))
        s, cc = ci_table(hand, ref)
        csv_out(out / "visual_summary.csv", s)
        csv_out(out / "visual_contrasts.csv", cc)
    (out / "images.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--pair", nargs=2, action="append", type=Path, required=True)
    p.add_argument("--visual", type=Path)
    p.add_argument("--ref", default="Qwen")
    args = p.parse_args()
    audit(args.pair, args.out, args.visual, args.ref)
