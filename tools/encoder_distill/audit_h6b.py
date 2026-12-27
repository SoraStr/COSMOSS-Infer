"""Independent checks on B provenance, blinded 36-pair review and predeclared intervals."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_h4_images import ci_table, csv_out, need, sign, verify
from h4_sheets import material
from moss_h6_benchmark import heldout

PROTOCOL = "5a2e0b9decbd51564bd6fe8c6f817f939d54fe5e34c962b877898934450aacd7"
DATA = "ff5eefaca4db2390a7e851e00c462356f650a3b276f9fab4f38d6eb31e8a4c93"
WEIGHT = "6dead6083959b3457304b3c5bec7dc23e0708789644e00eeac445343f33e9d8e"
RUNNER = "6b357e0e1f35aa709863bbf798487d124ea810c2f82f6b5690b6f9c4daa6c55a"
H5 = "8b8345d8cbd3b738f4a8d409438042cd75c365029ef3cfe3c9f4124a34265875"
ARMS = ["Qwen", "H5-ctx", "H6-key"]
SEEDS = [1709, 5011]
ROOT = Path(__file__).resolve().parent


def digest(v):
    if isinstance(v, Path):
        with v.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    if not isinstance(v, bytes):
        v = json.dumps(v, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(v).hexdigest()


def save(path, doc):
    path.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


def unpack(src, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(src) as z:
        prov = json.loads(z.read("provenance.json"))
        need(
            prov["protocol"] == PROTOCOL
            and prov["rows"] == DATA
            and prov["checkpoint"] == WEIGHT
            and prov["seeds"] == SEEDS,
            "Protocol drift",
        )
        need(
            all(
                len(prov[k]) == 20 and all(c in "0123456789abcdef" for c in prov[k])
                for k in ("images", "ratings", "release")
            ),
            "Invalid run",
        )
        names = [
            "provenance.json",
            "release.json",
            f"H4-test-{prov['images'][:10]}.zip",
            f"H4-scores-{prov['ratings'][:10]}.zip",
        ]
        need(
            sorted(z.namelist()) == sorted(names) and z.testzip() is None,
            "unexpected files",
        )
        for name in names:
            path = folder / name
            value = z.read(name)
            if path.exists():
                need(digest(path) == digest(value), "file collision: " + name)
            else:
                path.write_bytes(value)
    return prov, folder / names[2], folder / names[3]


def blind_ids(rows):
    grouped = defaultdict(list)
    for q in rows:
        grouped[(q["category"], q["lang"])].append(q)
    need(
        len(grouped) == 12 and all(len(v) == 12 for v in grouped.values()),
        "bad stratum",
    )
    return [v[i] for v in grouped.values() for i in (0, 4, 9)]


def blind(folder, rows, images):
    sample = blind_ids(rows)
    key = {}
    rng = random.Random(650311)
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=16)
    zh_font = os.getenv("H6_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")
    for page in range(9):
        canvas = Image.new("RGB", (1680, 1120), "#10263a")
        draw = ImageDraw.Draw(canvas)
        for i, row in enumerate(sample[4 * page : 4 * page + 4]):
            x, y = 840 * (i % 2), 560 * (i // 2)
            labels = ["Qwen", "H6-key"]
            rng.shuffle(labels)
            tag = row["id"]
            key[tag] = labels
            for j, label in enumerate(labels):
                pos = x + 8 + j * 415
                draw.text(
                    (pos, y + 4), tag + "  /  " + "AB"[j], fill="#f1f4ee", font=font
                )
                with Image.open(io.BytesIO(images[f"{tag}_1709_{label}"])) as im:
                    canvas.paste(
                        im.resize((407, 407), Image.Resampling.LANCZOS), (pos, y + 32)
                    )
            for k, statement in enumerate(row["checks"]):
                f = small
                if not k and row["text"]:
                    statement = "Exact text = " + row["text"]
                    if not row["text"].isascii():
                        f = ImageFont.truetype(zh_font, 17)
                line = f"{k + 1}. " + statement
                need(draw.textlength(line, font=f) < 817, "Review line overflow " + tag)
                draw.text((x + 9, y + 445 + k * 26), line, font=f, fill="#f3f8fc")
        canvas.save(folder / f"blind-{page}.jpg", quality=97, subsampling=0)
    save(folder / "mapping.json", key)
    print("Rendered 36 blind pairs, 9 sheets")


def validate_provenance(prov, folder, impath, scorepath, runner):
    need(
        digest(ROOT / "ACCEPTANCE_B.md") == PROTOCOL and digest(runner) == RUNNER,
        "wrong runner",
    )
    rel = json.loads((folder / "release.json").read_text())
    need(
        sign(rel["identity"]) == prov["release"]
        and rel["files"]["decoder.safetensors"] == WEIGHT
        and rel["shared_from"] == "d60488a447a3399759b5",
        "release changed",
    )
    with ZipFile(impath) as z:
        spec, items, images, info = material(z)
    need(
        spec["rows"] == heldout()
        and digest(spec["rows"]) == DATA
        and spec["split"] == "test"
        and spec["seeds"] == SEEDS
        and len(images) == 864
        and info["id"] == prov["images"],
        "test identity",
    )
    need(
        set(spec["arms"]) == set(ARMS)
        and spec["arms"]["H6-key"]["checkpoint"] == WEIGHT
        and spec["arms"]["H5-ctx"]["checkpoint"] == H5,
        "arm mismatch",
    )
    need(
        spec["arms"]["H6-key"]["files"] == rel["files"]
        and spec["arms"]["H6-key"]["release"] == prov["release"],
        "export mismatch",
    )
    for f in ("empty.safetensors", "lex4.safetensors"):
        need(spec["arms"]["H5-ctx"]["files"][f] == rel["files"][f], f)
    need(
        spec["revision"] == "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3"
        and spec["pipeline"]
        == "1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31",
        "wrong generation model",
    )
    need(
        spec["empty"]
        == "fad28c75e696d613f4a542e10042b4dec7466e1ceb188803d4dd0efd44c715e5",
        "empty tensor",
    )
    need(
        spec["settings"]
        == dict(
            width=512,
            height=512,
            steps=20,
            seed=None,
            cfg=3.0,
            shift=5.0,
            skip_negative=[22],
            probes=[1, 10, 20],
            noise="torch-cpu-fp32",
        ),
        "generation settings",
    )
    need(
        len(set(info["noise"].values())) == 2
        and len(spec["conditions"]) == 144
        and all(
            set(q) == set(ARMS) and len(set(q.values())) == 3
            for q in spec["conditions"].values()
        ),
        "duplicated noise or missing conditions",
    )
    need(
        len(spec["schedule"]["timesteps"]) == 20
        and len(spec["schedule"]["sigmas"]) == 21
        and spec["schedule"]["sigmas"][-1] == 0
        and np.all(np.diff(spec["schedule"]["sigmas"]) < 0),
        "wrong schedule",
    )
    need(len({v["latent"] for v in items.values()}) == len(items), "repeated latent")
    with ZipFile(scorepath) as z:
        judge = json.loads(z.read("manifest.json"))
    need(
        sign(judge) == prov["ratings"]
        and judge["source"] == spec
        and judge["batch"] == 16
        and judge["seed"] == 4409,
        "wrong ratings",
    )
    with ZipFile(runner) as run:
        for d in (rel["identity"]["code"], spec["code"], judge["code"]):
            for k, h in d.items():
                need(digest(run.read(k)) == h, k)
    for data in images.values():
        with Image.open(io.BytesIO(data)) as img:
            need(
                img.format == "PNG" and img.mode == "RGB" and img.size == (512, 512),
                "invalid image",
            )
            img.verify()
    return spec, images, info


def compare(rows, reference="Qwen", model="H6-key"):
    # A second implementation of paired resampling, aggregating the two seeds first.
    pairs = defaultdict(lambda: defaultdict(list))
    for r in rows:
        pairs[(r["category"], r["lang"], r["id"])][r["arm"]].append(float(r["score"]))
    groups = defaultdict(list)
    for key, v in sorted(pairs.items()):
        need(len(v[model]) == len(v[reference]) and len(v[model]) > 0, "missing values")
        groups[key[:2]].append([np.mean(v[a]) for a in (model, reference)])
    rng = np.random.default_rng(41894)
    total = np.zeros((20000, 2))
    for group in sorted(groups):
        p = np.array(groups[group])
        indices = rng.integers(len(p), size=(20000, len(p)))
        total += p[indices].sum(1)
    total /= len(pairs)
    a, b = np.mean([x for rows in groups.values() for x in rows], axis=0)
    need(b > 0 and (total[:, 1] > 0).all(), "empty reference")
    summary = dict(
        n=len(pairs),
        model=model,
        reference=reference,
        mean=float(a),
        reference_mean=float(b),
    )
    for key, fn in [
        ("ratio", lambda x, y: 100 * x / y),
        ("margin", lambda x, y: x - 0.8 * y),
        ("delta", lambda x, y: x - y),
    ]:
        draws = fn(*total.T)
        summary[key] = dict(
            value=float(fn(a, b)),
            ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
            ci975=np.percentile(draws, [1.25, 98.75]).tolist(),
        )
    return summary


def reveal(folder, rows, labels):
    key = json.loads((folder / "mapping.json").read_text())
    expected = {r["id"] for r in blind_ids(heldout())}
    need(set(key) == expected, "blind sample changed")
    lookup = {r["key"]: r for r in rows}
    out = []
    auto = []
    comparisons = []
    for line in labels.read_text(encoding="utf8").splitlines():
        tag, left, right = line.split()
        expected.remove(tag)
        need(set(key[tag]) == {"Qwen", "H6-key"}, "bad key")
        for bits, arm in zip((left, right), key[tag], strict=True):
            need(len(bits) == 5 and set(bits) <= {"0", "1"}, "4 claims + integrity")
            r = lookup[f"{tag}_1709_{arm}"]
            auto.append(r)
            a, b, c, d, q = map(int, bits)
            w = int(bool(r["ref"]))
            score = q * (a + b + c + d + a * w) / (4 + w)
            out.append(
                dict(
                    arm=arm,
                    id=tag,
                    seed=1709,
                    category=r["category"],
                    lang=r["lang"],
                    score=score,
                    marks=bits,
                )
            )
            comparisons.append(
                dict(
                    id=tag,
                    arm=arm,
                    assistant=score,
                    judge=r["score"],
                    assistant_flags=bits[:4],
                    judge_flags=r["flags"],
                    matching=sum(
                        s == v for s, v in zip(bits[:4], r["flags"], strict=True)
                    ),
                    quality_agrees=q == r["quality"],
                )
            )
    need(not expected and len(out) == 72, "missing blind rows")
    csv_out(folder / "blind-comparison.csv", comparisons)
    return dict(
        assistant=compare(out),
        model_on_subset=compare(auto),
        agreement=sum(r["matching"] for r in comparisons) / 288,
        labels_sha256=digest(labels),
    )


def audit(src, folder, runner, review_only=False, labels=None):
    prov, impath, scorepath = unpack(src, folder)
    spec, images, info = validate_provenance(prov, folder, impath, scorepath, runner)
    if review_only:
        blind(folder, spec["rows"], images)
        return
    del images
    doc, rows, detail = verify(scorepath, impath)
    need(doc == spec, "source mismatch")
    summary, contrasts = ci_table(rows, "Qwen")
    for field, table in [("scores", summary), ("paired", contrasts), ("ratings", rows)]:
        csv_out(folder / (field + ".csv"), table)
    primary = compare(rows)
    delta = compare(rows, "H5-ctx")
    check = next(
        r
        for r in summary
        if r["arm"] == "H6-key" and r["field"] == "score" and r["group"] == "all"
    )
    np.testing.assert_allclose(
        [check["low"], check["high"]], primary["ratio"]["ci95"], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        [check["margin_low"], check["margin_high"]],
        primary["margin"]["ci95"],
        atol=1e-10,
        rtol=0,
    )
    extra = [
        r
        for r in rows
        if r["id"]
        in {
            s["id"]
            for s in spec["rows"]
            if "No other visible writing anywhere." in s["checks"]
        }
    ]
    need(len(extra) == 48, "additional writing negative control count")
    extra_ok = {
        name: sum(int(r["flags"][3]) for r in extra if r["arm"] == name)
        for name in ARMS
    }
    report = dict(
        archive=digest(src),
        runner=digest(runner),
        **prov,
        primary=primary,
        vs_h5=delta["delta"],
        stable_by_protocol=primary["margin"]["ci95"][0] > 0,
        conservative=primary["margin"]["ci975"][0] > 0,
        execution=detail,
        runtime=spec["runtime"],
        extra_text_without_other_writing_of_16=extra_ok,
        seed_specific={
            seed: compare([v for v in rows if v["seed"] == seed])["ratio"]["value"]
            for seed in SEEDS
        },
    )
    if labels:
        report["visual"] = reveal(folder, rows, labels)
    save(folder / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("src", "folder", "runner"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--review-only", action="store_true")
    parser.add_argument("--labels", type=Path)
    audit(**vars(parser.parse_args()))
