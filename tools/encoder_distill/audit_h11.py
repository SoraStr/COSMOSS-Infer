"""Offline H11 validation, masked count review and matched H9/H10 comparison."""

import argparse
import io
import json
import random
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_h4_images import csv_out, need, sign, verify
from audit_h6b import WEIGHT, digest, save
from audit_h8 import GENERATOR, integer, sheets
from audit_ops4 import edges
from build_h11 import ARCHIVES, locks
from h4_sheets import material
from moss_h9_grid import grid

RUNNER = "0621f481dc04663ad3f953b76e702d46584ca97a6f6661fb61ea5c400e1e3a22"
RESULT = "e002f2196d5be9d16f0504eb942a53f70db9119e8b324918d0d25fa1a5eef444"
PROBE = "3a7e7a28edaebbf339492277866f38b44f0e12f4269e3ac145e0c42cccaa88cf"
STARTS = [0, 12, 16, 28, 32, 44, 48, 60]
ARMS = ["Qwen", "H6-key", "number", "noun", "tail", "prefix"]
H10 = ["H10-0", "H10-raw", "H10-ref", "H10-joint"]
ALL = grid(False)
ROWS = [ALL[i + j] for i in STARTS for j in range(4)]


def plan():
    cases = []
    for j, i in enumerate(STARTS):
        r = ALL[i + 1 + j % 2]
        for a in ARMS:
            cases.append((r, f"{r['id']}_9511_{a}"))
    random.Random(4116).shuffle(cases)
    return cases


def unpack(path, out, which):
    need(
        digest(path) == (RESULT if which == "H11" else ARCHIVES[which]),
        "archive checksum " + which,
    )
    out.mkdir(exist_ok=True, parents=True)
    with ZipFile(path) as z:
        need(not z.testzip() and len(z.namelist()) == len(set(z.namelist())), "zip CRC")
        parts = []
        for prefix in ("H4-scores", "H4-dev"):
            (name,) = [
                k for k in z.namelist() if re.fullmatch(prefix + "-[0-9a-f]{10}.zip", k)
            ]
            parts.append(name)
        parts += ["extra.json", "probe.json" if which == "H11" else "diag.json"]
        for name in parts:
            p = out / name
            if p.exists():
                need(digest(p) == digest(z.read(name)), name)
            else:
                p.write_bytes(z.read(name))
    with ZipFile(out / parts[1]) as img:
        doc, meta, pics, info = material(img)
    need(
        doc["seeds"] == [9511] and doc["rows"] == (ROWS if which == "H11" else ALL),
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
    need(info["images"] == (128 if which == "H11" else 384), "roster")
    print(which, info)
    return doc, meta, pics, out / parts[0], out / parts[1]


def prepare(raw, out):
    new = unpack(raw / "H11-execution.zip", out / "H11", "H11")
    old = unpack(raw / "H9-pilot.zip", out / "H9", "H9")
    need(set(new[0]["arms"]) == set(ARMS[2:]), "arms")
    need(digest(out / "H11/probe.json") == PROBE, "probe checksum")
    sheets({**old[2], **new[2]}, out, plan())
    return new, old


def audit_probes(data, runner, raw, out, doc):
    spec = data["spec"]
    need(digest(runner) == RUNNER, "runner")
    with ZipFile(runner) as z:
        proto = json.loads(z.read("h11protocol.json"))
        need(
            spec["code"]
            == {
                n: digest(z.read(n))
                for n in z.namelist()
                if n.startswith("moss_") and n.endswith(".py")
            },
            "program",
        )
    need(
        spec["checkpoint"] == WEIGHT
        and proto["locks"] == locks(raw)
        and digest(proto["locks"]) == spec["locks"],
        "reference",
    )
    need(
        digest(proto["protocol"].encode())
        == proto["sha"]
        == spec["protocol"]
        == digest(Path(__file__).with_name("H11_PROTOCOL.md")),
        "protocol",
    )
    for field in ["schedule", "empty", "noise"]:
        need(spec[field] == proto["locks"][field], field)
    need(
        doc["runtime"] == spec["runtime"]
        and doc["pipeline"] == spec["pipeline"]
        and spec["seed"] == 9511,
        "runtime",
    )
    for a in ARMS[2:]:
        need(
            doc["arms"][a]
            == dict(experiment=sign(spec), probe=PROBE, interface="refiner", region=a),
            "labels",
        )
    base = set(ARMS[:2] + H10)
    names = ARMS[2:] + ["phrases", "suffix"]
    patches = {
        f"{d}/{l}/{m}"
        for d in ["toQ", "toH"]
        for l in ["raw", "ref", "kv"]
        for m in names
    }
    records = data["records"]
    need(len(records) == 16 and len(data["scene"]) == 24, "probe size")
    for r, q in zip(records, ALL[::4], strict=True):
        need(all(r[f] == q[f] for f in ["id", "lang", "form"]), "quad id")
        masks = r["masks"]
        need(
            set(masks) == set(names)
            and len(set(i for k in ARMS[2:] for i in masks[k])) == 8,
            "mask",
        )
        need(set(r["measure"]) == {"raw", "ref", "k", "v", "velocity"}, "layers")
        for k, m in r["measure"].items():
            need(set(m) == (base | patches if k == "velocity" else base), "paths")
            for a, y in m.items():
                b = np.asarray(y)
                need(b.shape == (5, 4) and np.isfinite(b).all(), "shape")
                t, s, d, e = b.T
                need(
                    (t > 0).all()
                    and (s >= 0).all()
                    and (e >= 0).all()
                    and np.allclose(t + s - 2 * d, e, rtol=1e-7, atol=1e-12),
                    "energy identity",
                )
                need(
                    np.array_equal(t, np.asarray(m["Qwen"])[:, 0]), "shared denominator"
                )
                if a == "Qwen":
                    need(np.all(e == 0), "self")
    tab = []
    for k, m in records[0]["measure"].items():
        for a in m:
            for group, subset in [
                ("all", records),
                ("paired", [r for r in records if int(r["id"][1:]) in STARTS]),
            ]:
                v = np.array([r["measure"][k][a] for r in subset])
                h = np.array([r["measure"][k]["H6-key"] for r in subset])
                for part, sel in [("edge", slice(0, 4)), ("mixed", slice(4, 5))]:
                    t, s, d, e = v[:, sel].mean((0, 1))
                    winners = int((v[:, sel, 3].sum(1) < h[:, sel, 3].sum(1)).sum())
                    tab.append(
                        dict(
                            stage=k,
                            arm=a,
                            group=group,
                            part=part,
                            teacher=t,
                            student=s,
                            dot=d,
                            mse=e,
                            skill=1 - e / t,
                            better_than_h6=winners,
                            n=len(subset),
                        )
                    )
    csv_out(out / "stages.csv", tab)
    sc = []
    seen = set()
    for r in data["scene"]:
        a = r["arm"]
        seen.add((a, r["lang"]))
        allv = np.asarray(
            [v["measure"]["velocity"][a] for v in records if v["lang"] == r["lang"]]
        )
        t, c, d, e = [
            np.asarray(r[k]) for k in ["target", "common", "residual", "total"]
        ]
        need(
            r["n"] == len(allv) == 8
            and np.allclose(c + d, e, rtol=1e-9, atol=1e-13)
            and np.allclose(e, allv[:, :, 3].mean(0), rtol=1e-9, atol=1e-13)
            and np.allclose(t, allv[:, :, 0].mean(0), rtol=1e-9, atol=1e-13),
            "scene decomposition",
        )
        for j, part in enumerate(["A|B2", "A|B3", "B|A2", "B|A3", "mixed"]):
            sc.append(
                dict(
                    arm=a,
                    lang=r["lang"],
                    part=part,
                    teacher=t[j],
                    common=c[j],
                    residual=d[j],
                    mse=e[j],
                )
            )
    need(len(seen) == 24, "scene keys")
    csv_out(out / "scene.csv", sc)


def audit_images(pack):
    doc, meta, _, rating, image = pack
    source, flat, info = verify(rating, image)
    need(source == doc, "source")
    extra = json.loads((rating.parent / "extra.json").read_bytes())
    need(set(meta) == set(extra), "extra")
    from PIL import Image

    for b in pack[2].values():
        with Image.open(io.BytesIO(b)) as im:
            need(
                im.size == (512, 512) and im.format == "PNG" and im.mode == "RGB",
                "pixel format",
            )
            im.verify()
    byid = {r["id"]: r for r in source["rows"]}
    for r in flat:
        q = byid[r["id"]]
        s = extra[r["key"]]
        need(
            set(s) == {"0", "1", "order"}
            and np.isfinite(s["order"]["margin"])
            and 0 <= s["order"]["mass"] <= 1.00001,
            "auxiliary",
        )
        a, b = [integer(s[str(i)]) for i in range(2)]
        r.update(
            family=q["family"],
            form=q["form"],
            observed_a=a,
            observed_b=b,
            expected_a=q["counts"][0],
            expected_b=q["counts"][1],
            valid=int(min(a, b) >= 0),
            free=int([a, b] == q["counts"]),
            count=int(r["flags"][:2] == "11"),
            colour=int(r["flags"][2:] == "11"),
            order=int(s["order"]["margin"] > 0),
        )
    return {r["key"]: r for r in flat}, info


def table(lookup, rows, arms, out, label):
    vals = []
    links = []
    summary = []
    for a in arms:
        x = [lookup[f"{q['id']}_9511_{a}"] for q in rows]
        vals.extend(x)
        groups = [x[i : i + 4] for i in range(0, len(x), 4)]
        e = [v for g in groups for v in edges(g)]
        links.extend(e)
        scores = {
            k: sum(r[k] for r in x)
            for k in ["valid", "free", "count", "strict", "quality", "colour", "foil"]
        }
        scores.update(
            {k: sum(r[k] for r in e) for k in ["one", "fixed", "edit", "ends"]}
        )
        layout = [r for r in x if r["form"] in ("named", "rows")]
        scores.update(
            n_layout=len(layout),
            placed=sum(r["order"] for r in layout),
            all4=sum(all(r["free"] for r in g) for g in groups),
        )
        summary.append(
            dict(arm=a, n=len(x), score=sum(r["score"] for r in x) / len(x), **scores)
        )
    for kind, items in [("scores", summary), ("edges", links), ("ratings", vals)]:
        csv_out(out / (label + "-" + kind + ".csv"), items)
    return summary


def finish(raw, runner, out, labels):
    new, old = prepare(raw, out)
    more = unpack(raw / "H10-pilot.zip", out / "H10", "H10")
    probes = json.loads((out / "H11/probe.json").read_bytes())
    audit_probes(probes, runner, raw, out, new[0])
    v, vi = audit_images(new)
    b, bi = audit_images(old)
    h, hi = audit_images(more)
    for info in (vi, bi, hi):
        need(info["noise"] == {9511: probes["spec"]["noise"]}, "noise")
    for a, c in [("Qwen", "Qwen"), ("H6-key", "H6-key"), ("H9-A", "H10-0")]:
        for r in ALL:
            k = r["id"] + "_9511_"
            need(
                old[1][k + a]["sha"] == more[1][k + c]["sha"],
                "historical image changed",
            )
    combined = {**b, **v}
    table(combined, ROWS, ARMS, out, "paired")
    table(b, ALL, list(old[0]["arms"]), out, "h9")
    table(h, ALL, list(more[0]["arms"]), out, "h10")
    records = []
    for i, ((_, key), s) in enumerate(
        zip(plan(), labels.read_text().splitlines(), strict=True)
    ):
        idx, x, y = s.split()
        need(
            int(idx) == i and all(t.isdigit() or t == "?" for t in [x, y]),
            "review label",
        )
        r = combined[key]
        pair = [integer(x), integer(y)]
        ok = int(pair == [r["expected_a"], r["expected_b"]])
        records.append(
            dict(
                index=i,
                key=key,
                a=x,
                b=y,
                clear=int(min(pair) >= 0),
                blind=ok,
                free=r["free"],
                match=int(ok == r["free"]),
                same_counts=int(
                    pair == [r["observed_a"], r["observed_b"]] and min(pair) >= 0
                ),
            )
        )
    csv_out(out / "review.csv", records)
    review = {
        k: sum(r[k] for r in records)
        for k in ["blind", "free", "match", "clear", "same_counts"]
    }
    review["clear_match"] = sum(r["match"] * r["clear"] for r in records)
    print(review)
    save(
        out / "audit.json",
        dict(
            result=RESULT,
            runner=RUNNER,
            probe=PROBE,
            labels=digest(labels),
            review=review,
            archives=ARCHIVES,
            runs=[vi, bi, hi],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for s in ("raw", "runner", "out"):
        p.add_argument(s, type=Path)
    p.add_argument("--labels", type=Path)
    a = p.parse_args()
    if a.labels:
        finish(a.raw, a.runner, a.out, a.labels)
    else:
        prepare(a.raw, a.out)
