"""Audit signed OPS4 / H9 outputs, with a blinded count review before image scoring."""

import argparse
import io
import json
import random
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from audit_h4_images import csv_out, need, sign, verify
from audit_h6b import WEIGHT, digest, save
from audit_h8 import GENERATOR, RELEASE, TEACHER, integer, sheets
from h4_sheets import material
from moss_h9_grid import grid
from moss_ops4_grid import ARMS, FORMS, MODELS, SEEDS, quads, roster

RUN4 = "ef64617987db18edaf3f6c74a3e4282d141c50f1fa166c33995f80c1d1991a97"
RUN9 = "94c8227e493095e17475ef22a19eeca2cdaf6c1ab2b867968765d7d84675245c"
H9ARMS = ["Qwen", "H6-key", "H9-A", "H9-B", "H9-C", "H9-D"]
PAIRS = [(0, 2, 0), (1, 3, 0), (0, 1, 1), (2, 3, 1)]
STAGES = ["raw", "refiner", "key", "value", "v1"]


def read(p):
    return json.loads(p.read_bytes())


def probe(data, out):
    effects = data["effects"]
    need(
        set(effects) == {q[0]["id"] + "-" + f for q in quads() for f in FORMS},
        "probe grid",
    )
    rows = []
    for layer in STAGES:
        for form in ["all", *FORMS]:
            selected = [
                v[layer]
                for k, v in effects.items()
                if form == "all" or k.endswith("-" + form)
            ]
            arr = np.asarray(selected, float)
            need(
                arr.shape == (len(selected), 5, 4) and np.isfinite(arr).all(),
                "probe shape",
            )
            t, s, d, e = arr.transpose(2, 0, 1)
            need(
                np.allclose(e, t + s - 2 * d, rtol=2e-5, atol=1e-9)
                and np.all(t > 0)
                and np.all(s > 0)
                and np.all(e >= 0)
                and np.all(d * d <= s * t * 1.0001),
                "energy",
            )
            for part, x in [("edge", arr[:, :4].mean(1)), ("mixed", arr[:, 4])]:
                te, se, dot, err = x.mean(0)
                rows.append(
                    dict(
                        stage=layer,
                        form=form,
                        part=part,
                        teacher=te,
                        student=se,
                        error=err,
                        skill=1 - err / te,
                        cosine=dot / (te * se) ** 0.5,
                        amplitude=(se / te) ** 0.5,
                        better=sum(x[:, 0] > x[:, 3]),
                        cells=len(x),
                    )
                )
    csv_out(out / "probe-summary.csv", rows)
    for r in rows:
        if r["form"] == "all":
            print(
                r["stage"],
                r["part"],
                round(r["skill"], 4),
                r["better"],
                "/",
                r["cells"],
            )


def h9diag(diag, out):
    need(sign(diag["config"]) == diag["id"], "h9 id")
    cfg = diag["config"]
    rng = random.Random(713)
    plan = [j for _ in range(2) for j in rng.sample(list(range(192)), 192)]
    need(
        cfg["weight"] == WEIGHT
        and cfg["base"] == RELEASE
        and cfg["dev"] == digest(grid(False))
        and cfg["train"] == digest(grid(True))
        and cfg["steps"] == 384
        and cfg["plan"] == digest(plan)
        and cfg["seeds"] == [9511],
        "h9 metadata",
    )
    rows = []
    for a in H9ARMS[1:]:
        q = diag["results"][a]
        need(len(q) == 16, "H9 quads")
        row = {"arm": a}
        for name in ("raw", "refiner"):
            z = np.asarray([t[name] for t in q])
            need(
                z.shape == (16, 5, 2) and np.isfinite(z).all() and np.all(z >= 0),
                "bad H9 probes",
            )
            for title, y in [("edge", z[:, :4]), ("mixed", z[:, 4])]:
                row[name + "_" + title] = 1 - y[..., 1].sum() / y[..., 0].sum()
        row.update(
            owner=None, noun=None, quantity=None, oracle_ratio=None, oracle_skill=None
        )
        if a != "H6-key":
            doc = diag["train"][a]
            need(
                doc["params"] == 509479
                and doc["steps"] == 384
                and doc["id"] == diag["id"]
                and doc["tag"] == a
                and [r["step"] for r in doc["history"]] == [96, 192, 288, 384]
                and np.isfinite([r["loss"] for r in doc["history"]]).all(),
                "history",
            )
            for name, (ok, n) in zip(
                ("owner", "noun", "quantity"),
                np.asarray([t["parse"] for t in q]).sum(0),
                strict=True,
            ):
                need(0 <= ok <= n and n > 0, "parser")
                row[name] = ok / n
        if a == "H9-B":
            te, se, ee = np.asarray([t["oracle_A"] for t in q]).mean(0)
            row.update(oracle_ratio=(se / te) ** 0.5, oracle_skill=1 - ee / te)
        rows.append(row)
        print(
            a, {k: round(v, 4) for k, v in row.items() if k != "arm" and v is not None}
        )
    csv_out(out / "h9-probes.csv", rows)


def plan(h9):
    if h9:
        # One unequal-count corner per object pair, alternating language and count order.
        rows = [
            (r, f"{r['id']}_9511_{a}")
            for r in grid(False)
            if int(r["id"][1:]) % 8
            == 1 + 4 * (r["family"] % 2) + (int(r["id"][1:]) // 8 % 2)
            for a in H9ARMS
        ]
    else:
        rows = [
            (r, f"{r['id']}_{SEEDS[0]}_{m}-{v}")
            for r in roster()
            if r["family"] in (0, 3, 5) and r["x"] != r["y"]
            for m in MODELS
            for v in ("rows", "pad")
        ]
    random.Random(126672).shuffle(rows)
    need(len(rows) == 48, "review count")
    return rows


def archive(src, runner, out, h9):
    arms, seed, rows = (H9ARMS, 9511, grid(False)) if h9 else (ARMS, SEEDS[0], roster())
    need(digest(runner) == (RUN9 if h9 else RUN4), "runner SHA")
    with ZipFile(src) as z:
        members = z.namelist()
        names = [
            next(p for p in members if re.fullmatch("H4-" + t + "-[a-f0-9]{10}.zip", p))
            for t in ("dev", "scores")
        ]
        expect = (
            names
            + ["extra.json"]
            + (
                ["diag.json"] + [a + ".safetensors" for a in arms[2:]]
                if h9
                else ["provenance.json", "probe.json"]
            )
        )
        need(sorted(members) == sorted(expect) and not z.testzip(), "results archive")
        for name in expect:
            path = out / name
            value = z.read(name)
            if path.exists():
                need(digest(path) == digest(value), "collision")
            else:
                path.write_bytes(value)
    image, rating = [out / p for p in names]
    with ZipFile(image) as z:
        doc, meta, images, info = material(z)
    with ZipFile(rating) as z:
        judge = json.loads(z.read("manifest.json"))
    need(
        info["images"] == 384
        and list(info["noise"]) == [seed]
        and doc["rows"] == rows
        and doc["seeds"] == [seed]
        and set(doc["arms"]) == set(arms)
        and doc["split"] == "dev",
        "grid",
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
        "generator",
    )
    need(
        judge["source"] == doc
        and judge["runtime"] == doc["runtime"]
        and judge["batch"] == 16
        and judge["seed"] == 4409,
        "judge",
    )
    with ZipFile(runner) as z:
        scripts = {
            k: digest(z.read(k))
            for k in z.namelist()
            if k.startswith("moss_") and k.endswith(".py")
        }
        for obj in (doc, judge):
            need(all(scripts[k] == v for k, v in obj["code"].items()), "code")
        proto = json.loads(z.read(("h9" if h9 else "ops4") + "protocol.json"))
        need(
            proto["sha"]
            == digest(proto["protocol"].encode())
            == digest(
                Path(__file__).with_name(("H9" if h9 else "OPS4") + "_PROTOCOL.md")
            ),
            "protocol",
        )
    if h9:
        diag = read(out / "diag.json")
        cfg = diag["config"]
        need(
            sign(cfg) == diag["id"]
            and cfg["runtime"] == doc["runtime"]
            and cfg["code"] == scripts
            and cfg["protocol"] == proto["sha"]
            and diag["conditions"] == doc["conditions"],
            "H9 binding",
        )
        need(doc["arms"]["Qwen"] == TEACHER, "teacher")
        for tag in arms[1:]:
            weight = WEIGHT if tag == "H6-key" else digest(out / (tag + ".safetensors"))
            need(
                tag == "H6-key" or weight == diag["train"][tag]["sha"],
                "trained weights",
            )
            need(
                doc["arms"][tag] == dict(run=diag["id"], base=RELEASE, weight=weight),
                "branch",
            )
    else:
        prov = read(out / "provenance.json")
        need(
            prov
            == dict(
                images=sign(doc),
                ratings=sign(judge),
                weight=WEIGHT,
                h6=RELEASE,
                grid=digest(rows),
            ),
            "provenance",
        )
        identities = read(out / "probe.json")["info"]
        need(
            identities
            == dict(
                noise=info["noise"][seed],
                spec=dict(
                    labels=doc["arms"],
                    states=doc["conditions"],
                    seeds=SEEDS,
                    runtime=doc["runtime"],
                ),
            ),
            "probe mismatch",
        )
        for i, tag in enumerate(arms):
            need(
                doc["arms"][tag]
                == dict(
                    encoder=TEACHER if i < 4 else RELEASE,
                    version=FORMS[i % 4],
                    grid=digest(rows),
                    program={
                        k: v for k, v in scripts.items() if k.startswith("moss_ops4")
                    },
                    protocol=proto["sha"],
                ),
                "arm",
            )
    need(
        set(doc["conditions"]) == {r["id"] for r in rows}
        and all(
            set(v) == set(arms) and len(set(v.values())) == len(arms)
            for v in doc["conditions"].values()
        ),
        "conditions",
    )
    for data in images.values():
        with Image.open(io.BytesIO(data)) as im:
            need(
                im.size == (512, 512) and im.format == "PNG" and im.mode == "RGB",
                "pixels",
            )
            im.verify()
    return rating, image, images


def enrich(rows, extra, grid_rows):
    need(len(rows) == 384 and set(extra) == {r["key"] for r in rows}, "missing counts")
    lookup = {r["id"]: r for r in grid_rows}
    for r in rows:
        q = lookup[r["id"]]
        s = extra[r["key"]]
        need(
            set(s) == {"0", "1", "order"}
            and np.isfinite(s["order"]["margin"])
            and 0 <= s["order"]["mass"] <= 1.00001,
            "order",
        )
        a, b = [integer(s[str(i)]) for i in range(2)]
        free = int([a, b] == q["counts"])
        count = int(r["flags"][:2] == "11")
        color = int(r["flags"][2:] == "11")
        order = int(s["order"]["margin"] > 0)
        form = q.get("form", r["arm"].split("-")[-1])
        r.update(
            family=q["family"],
            x=q["x"],
            y=q["y"],
            form=form,
            expected_a=q["counts"][0],
            expected_b=q["counts"][1],
            observed_a=a,
            observed_b=b,
            valid=int(min(a, b) >= 0),
            free=free,
            count=count,
            colour=color,
            order=order,
            full=free * color * r["quality"],
            placed=free * color * order * r["quality"],
        )
    return {r["key"]: r for r in rows}


def review(path, lookup, h9, out):
    rows = []
    labels = path.read_text().strip().splitlines()
    for ix, ((_, k), s) in enumerate(zip(plan(h9), labels, strict=True)):
        j, a, b = s.split()
        need(int(j) == ix and all(i == "?" or i.isdecimal() for i in (a, b)), "review")
        r = lookup[k]
        pair = [integer(a), integer(b)]
        hit = int(pair == [r["expected_a"], r["expected_b"]])
        rows.append(
            dict(
                ix=ix,
                key=k,
                a=a,
                b=b,
                blind=hit,
                free=r["free"],
                count=r["count"],
                agree_free=int(hit == r["free"]),
                agree_main=int(hit == r["count"]),
                agree_exact=int(
                    pair == [r["observed_a"], r["observed_b"]] and min(pair) >= 0
                ),
            )
        )
    csv_out(out / "review.csv", rows)
    return {
        f: sum(q[f] for q in rows)
        for f in ["blind", "free", "count", "agree_free", "agree_main", "agree_exact"]
    }


def edges(q):
    result = []
    for i, j, k in PAIRS:
        r, t = q[i], q[j]
        val = r["valid"] and t["valid"]
        delta = [t["observed_" + a] - r["observed_" + a] for a in "ab"]
        effect = delta[k]
        other = delta[1 - k]
        result.append(
            dict(
                arm=r["arm"],
                family=r["family"],
                lang=r["lang"],
                form=r["form"],
                src=r["id"],
                dst=t["id"],
                axis="AB"[k],
                valid=int(val),
                target=effect if val else None,
                spill=other if val else None,
                one=int(val and effect == 1),
                fixed=int(val and other == 0),
                edit=int(val and effect == 1 and other == 0),
                ends=r["free"] * t["free"],
            )
        )
    return result


def metrics(doc, lookup, out):
    items = list(lookup.values())
    es = []
    table = []
    for arm in doc["arms"]:
        subset = sorted(
            [x for x in items if x["arm"] == arm], key=lambda r: int(r["id"][1:])
        )
        part = []
        for i in range(0, len(subset), 4):
            q = subset[i : i + 4]
            need(
                [r["x"] * 2 + r["y"] for r in q] == [0, 1, 2, 3]
                and len({(r["lang"], r["form"], r["family"]) for r in q}) == 1,
                "quad mismatch",
            )
            part.extend(edges(q))
        es += part
        sums = {
            k: sum(r[k] for r in subset)
            for k in (
                "free",
                "count",
                "colour",
                "quality",
                "strict",
                "full",
                "order",
                "placed",
                "valid",
            )
        }
        sums.update(
            {k: sum(r[k] for r in part) for k in ("one", "fixed", "edit", "ends")}
        )
        req = [r for r in subset if r["form"] in ("rows", "named")]
        sums.update(
            ordered_n=len(req),
            ordered_ok=sum(r["order"] for r in req),
            ordered_full=sum(r["placed"] for r in req),
        )
        table.append(dict(arm=arm, n=len(subset), **sums))
        print(
            arm,
            *(
                str(k) + "=" + str(sums[k])
                for k in (
                    "free",
                    "count",
                    "strict",
                    "edit",
                    "ends",
                    "ordered_ok",
                    "ordered_full",
                )
            ),
        )
    csv_out(out / "scores.csv", table)
    csv_out(out / "edges.csv", es)
    decomp = []
    for arm in doc["arms"]:
        for axis in "AB":
            for key, goal in [("target", 1), ("spill", 0)]:
                xs = np.array(
                    [
                        r[key] - goal
                        for r in es
                        if r["arm"] == arm and r["axis"] == axis and r["valid"]
                    ]
                )
                if len(xs):
                    need(
                        np.isclose((xs**2).mean(), xs.mean() ** 2 + xs.var()),
                        "decomposition",
                    )
                    decomp.append(
                        dict(
                            arm=arm,
                            axis=axis,
                            field=key,
                            n=len(xs),
                            bias=xs.mean(),
                            common=xs.mean() ** 2,
                            residual=xs.var(),
                            mse=(xs**2).mean(),
                            mae=np.abs(xs).mean(),
                        )
                    )
                else:
                    decomp.append(
                        dict(
                            arm=arm,
                            axis=axis,
                            field=key,
                            n=0,
                            bias=None,
                            common=None,
                            residual=None,
                            mse=None,
                            mae=None,
                        )
                    )
    csv_out(out / "decomposition.csv", decomp)
    compare = []
    pairs = (
        (
            [("H9-C", "H9-A"), ("H9-B", "H9-C"), ("H9-A", "H9-D")]
            + [(t, "H6-key") for t in H9ARMS[2:]]
        )
        if "H6-key" in doc["arms"]
        else [
            (m + "-" + f, m + "-" + g)
            for m in MODELS
            for f, g in [
                ("rows", "pad"),
                ("pad", "plain"),
                ("named", "rows"),
                ("named", "pad"),
            ]
        ]
    )
    for t, b in pairs:
        for group in ["all", *sorted({r["family"] for r in items})]:

            def col(data, arm, group=group):
                return sorted(
                    [
                        r
                        for r in data
                        if r["arm"] == arm and (group == "all" or r["family"] == group)
                    ],
                    key=lambda rec: (
                        (rec["id"],) if "id" in rec else (rec["src"], rec["dst"])
                    ),
                )

            row = {"treatment": t, "baseline": b, "group": group}
            for data, fields in [
                (items, ["free", "count", "strict", "order", "full", "placed"]),
                (es, ["edit", "ends"]),
            ]:
                p, q = col(data, t), col(data, b)
                need(
                    len(p) == len(q)
                    and all(
                        [
                            a.get(k) == z.get(k)
                            for a, z in zip(p, q, strict=True)
                            for k in ("id", "src", "dst")
                        ]
                    ),
                    "pairing",
                )
                for k in fields:
                    row[k] = sum(a[k] - z[k] for a, z in zip(p, q, strict=True)) / len(
                        p
                    )
                if data is items:
                    change = [
                        a["observed_a"]
                        + a["observed_b"]
                        - z["observed_a"]
                        - z["observed_b"]
                        for a, z in zip(p, q, strict=True)
                        if a["valid"] and z["valid"]
                    ]
                    row.update(
                        n=len(p),
                        valid=len(change),
                        up=sum(x > 0 for x in change),
                        down=sum(x < 0 for x in change),
                        median=float(np.median(change)) if change else None,
                    )
            compare.append(row)
    csv_out(out / "pairs.csv", compare)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("runner", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--labels", type=Path)
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    h9 = digest(args.runner) == RUN9
    rate, img, pics = archive(args.src, args.runner, out, h9)
    if not args.labels:
        sheets(pics, out, plan(h9))
        print("Blinded pages ready")
        return
    doc, rows, info = verify(rate, img)
    lookup = enrich(rows, read(out / "extra.json"), doc["rows"])
    result = review(args.labels, lookup, h9, out)
    print(result)
    csv_out(out / "ratings.csv", rows)
    metrics(doc, lookup, out)
    save(
        out / "audit.json",
        dict(
            runtime=doc["runtime"],
            execution=info,
            source=digest(args.src),
            runner=digest(args.runner),
            review=result,
        ),
    )
    if h9:
        h9diag(read(out / "diag.json"), out)
    else:
        probe(read(out / "probe.json"), out)


if __name__ == "__main__":
    main()
