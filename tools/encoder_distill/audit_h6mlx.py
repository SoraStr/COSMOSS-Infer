"""Verify same-generator B replay, including the bytes emitted on Apple Silicon."""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from audit_h4_images import ci_table, csv_out, need, verify
from audit_h6b import DATA, SEEDS, WEIGHT, compare, digest, save
from PIL import Image

REPLAY = "0af9df22159c0b7298bb740eb13c34b108bba5453e950a4a8f5ae358120ec1d2"
BUFFER = "4925ba410e01c4b890adf50dfc3d9cfc4b28801a81e9dceeddfcab593724d98f"
ARM = "H6-MLX"


def buffers(blob):
    # Already authenticated, no torch dependency required to hash serialized bfloat16.
    need(digest(blob) == BUFFER, "wrong MLX tensors")
    first = int.from_bytes(blob[:8], "little") + 8
    header = json.loads(blob[8:first])
    meta = header.pop("__metadata__")
    need(meta["decoder"] == WEIGHT and meta["grid"] == DATA, "unexpected MLX source")
    out = {}
    cursor = 0
    for k, item in sorted(header.items(), key=lambda p: p[1]["data_offsets"]):
        start, end = item["data_offsets"]
        n, width = item["shape"]
        need(
            start == cursor
            and item["dtype"] == "BF16"
            and width == 4096
            and 0 < n <= 4096
            and end - start == n * 8192,
            "invalid MLX shape",
        )
        out[k] = (n, digest(blob[first + start : first + end]))
        cursor = end
    need(cursor + first == len(blob), "unconsumed bytes")
    return out


def unpack(src, out):
    out.mkdir(exist_ok=True, parents=True)
    files = []
    with ZipFile(src) as z:
        names = z.namelist()
        need(
            len(names) == 3 and "comparison.json" in names and not z.testzip(),
            "bad archive",
        )
        for pattern in [
            r"H4-scores-[a-f0-9]{10}\.zip",
            r"H4-test-[a-f0-9]{10}\.zip",
            r"comparison\.json",
        ]:
            (name,) = [k for k in names if re.fullmatch(pattern, k)]
            dst = out / name
            data = z.read(name)
            if dst.exists():
                need(digest(dst) == digest(data), "changed result " + name)
            else:
                dst.write_bytes(data)
            files.append(dst)
    return files


def audit(src, primary, runner, out):
    need(digest(runner) == REPLAY, "wrong replay program")
    reference = json.loads((primary / "audit.json").read_text())
    need(
        reference["checkpoint"] == WEIGHT
        and reference["rows"] == DATA
        and reference["seeds"] == SEEDS,
        "wrong reference",
    )
    orig_scores = primary / ("H4-scores-" + reference["ratings"][:10] + ".zip")
    orig_images = primary / ("H4-test-" + reference["images"][:10] + ".zip")
    original, raw, main_info = verify(orig_scores, orig_images)
    need(
        main_info["id"] == reference["images"]
        and main_info["evaluator"] == reference["ratings"]
        and digest(original["rows"]) == DATA,
        "unverified B run",
    )
    scores, images, comparison = unpack(src, out)
    current, mac, info = verify(scores, images)
    need(info["noise"] == main_info["noise"], "different initial noise")
    need(
        len(mac) == 288
        and current["arms"]
        == {
            ARM: {
                "reference": main_info["id"],
                "checkpoint": WEIGHT,
                "source": BUFFER,
                "release": reference["release"],
            }
        },
        "unexpected MLX arm",
    )
    for key in original:
        if key not in ("arms", "conditions"):
            need(original[key] == current[key], "different " + key)
    with ZipFile(orig_scores) as z, ZipFile(scores) as other, ZipFile(runner) as p:
        first = json.loads(z.read("manifest.json"))
        second = json.loads(other.read("manifest.json"))
        for k in ("batch", "runtime", "model", "revision", "code", "seed"):
            need(first[k] == second[k], "different evaluator " + k)
        for k, h in {**second["code"], **current["code"]}.items():
            need(digest(p.read(k)) == h, "unexpected code " + k)
        tensors = buffers(p.read("H6-mlx-B.safetensors"))
    need(tensors.pop("empty") == (10, original["empty"]), "negative input mismatch")
    stats = json.loads(comparison.read_text())
    need(
        len(stats) == len(tensors) == 144
        and set(tensors) == set(current["conditions"]) == {t["id"] for t in stats},
        "missing prompt",
    )
    for r in stats:
        k = r["id"]
        need(
            tensors[k] == (r["length"], r["mac"])
            and current["conditions"][k] == {ARM: r["mac"]}
            and original["conditions"][k]["H6-key"] == r["cuda"],
            k + " input hashes",
        )
        need(
            0 <= r["rel"] < np.inf
            and -1.00001 <= r["min_cos"] <= r["mean_cos"] <= 1.00001,
            k + " invalid stats",
        )
    with ZipFile(images) as z:
        for row in mac:
            with Image.open(io.BytesIO(z.read("images/" + row["key"] + ".png"))) as im:
                need(
                    im.format == "PNG" and im.mode == "RGB" and im.size == (512, 512),
                    "format",
                )
                im.verify()
    all_rows = raw + mac
    summary, contrasts = ci_table(all_rows, "Qwen")
    for name, records in [
        ("ratings", all_rows),
        ("scores", summary),
        ("paired", contrasts),
        ("conditions", stats),
    ]:
        csv_out(out / (name + ".csv"), records)
    base = {(r["id"], r["seed"]): r for r in raw if r["arm"] == "H6-key"}
    diff = np.array([r["score"] - base[r["id"], r["seed"]]["score"] for r in mac])
    report = {
        "archive": digest(src),
        "runner": REPLAY,
        "primary_archive": reference["archive"],
        "primary_run": main_info["id"],
        "execution": info,
        "runtime": current["runtime"],
        "tokens": sum(t["length"] for t in stats),
        "condition_rel_p50_p95_max": np.percentile(
            [t["rel"] for t in stats], [50, 95, 100]
        ).tolist(),
        "min_token_cos": min(t["min_cos"] for t in stats),
        "vs_teacher": compare(all_rows, "Qwen", ARM),
        "vs_cuda": compare(all_rows, "H6-key", ARM)["delta"],
        "higher": int((diff > 0).sum()),
        "lower": int((diff < 0).sum()),
        "tied": int((diff == 0).sum()),
        "mean_abs_score_shift": float(abs(diff).mean()),
    }
    with ZipFile(scores) as z, ZipFile(orig_scores) as other:
        hashes = json.loads(z.read("ratings.json"))
        prior = json.loads(other.read("ratings.json"))
        report["identical_png"] = sum(
            v["sha"] == prior[k.replace(ARM, "H6-key")]["sha"]
            for k, v in hashes.items()
        )
    save(out / "audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("src", "primary", "runner", "out"):
        p.add_argument(arg, type=Path)
    audit(**vars(p.parse_args()))
