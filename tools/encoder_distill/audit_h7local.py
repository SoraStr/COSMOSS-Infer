"""Verify local H7 input pairings, then prepare a blinded image review."""

import argparse
import json
import random
from pathlib import Path

from audit_h4_images import csv_out, need
from audit_h6b import digest, save
from audit_h7 import blind
from h7_local import rows
from moss_h7_grid import roster


def plan():
    rng = random.Random(74117)
    selected = [r for r in roster() if r["family"] in (1, 4)]
    rng.shuffle(selected)
    ans = []
    for r in selected:
        arms = ["prompt", "alternate"]
        rng.shuffle(arms)
        ans.append((r, arms))
    return ans


def main(root, out, labels=None):
    out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((root / "manifest.json").read_text())
    need(
        cfg["rows"] == rows()
        and cfg["generator"] == "0ea450f1bcae3bada72f671135e7e28138ed5fa6"
        and cfg["release"]
        == "6fbb8ec66f5020331390ad9ba66b4009b5e09f12874babe4f413635bc2832b30"
        and cfg["negative"]
        == "fad28c75e696d613f4a542e10042b4dec7466e1ceb188803d4dd0efd44c715e5"
        and cfg["cfg"]
        == {
            "width": 512,
            "height": 512,
            "steps": 20,
            "guidance": 3,
            "shift": 5,
            "uncond_skip_layers": [22],
        },
        "changed local grid",
    )
    pics = {}
    cond = set()
    stats = []
    for r in rows():
        tag = r["id"]
        p = root / (tag + ".png")
        m = json.loads(p.with_suffix(".json").read_text())
        need(
            m["noise"] == cfg["noise"]["8179"]
            and digest(p) == m["sha"]
            and m["id"] == tag
            and m["sec"] > 0,
            tag,
        )
        pics[f"{r['case']}_8179_{r['source']}"] = p.read_bytes()
        cond.add(m["condition"])
        stats.append(m)
    need(len(pics) == len(cond) == len(stats) == 48, "invalid pairs")
    if labels is None:
        blind(out, pics, plan(), 8179)
        print("24 blinded local pairs")
        return
    marks = labels.read_text().splitlines()
    results = []
    for i, ((r, arms), line) in enumerate(zip(plan(), marks, strict=True)):
        tag, a, b = line.split()
        need(int(tag) == i, "order")
        for arm, bits in zip(arms, (a, b), strict=True):
            need(len(bits) == 5 and set(bits) <= {"1", "0"}, "label format")
            results.append(
                {
                    "index": i,
                    "id": r["id"],
                    "category": r["category"],
                    "lang": r["lang"],
                    "family": r["family"],
                    "arm": arm,
                    "bits": bits,
                    "strict": int(bits == "11111"),
                }
            )
    summary = []
    for task, lang in [("layout", "zh"), ("binding", "zh"), ("binding", "en")]:
        for arm in ("prompt", "alternate"):
            part = [
                r
                for r in results
                if r["category"] == task and r["lang"] == lang and r["arm"] == arm
            ]
            need(len(part) == 8, "unbalanced review")
            summary.append(
                {
                    "task": task,
                    "lang": lang,
                    "arm": arm,
                    "n": len(part),
                    "strict": sum(r["strict"] for r in part),
                    "first": sum(int(r["bits"][0]) for r in part),
                }
            )
    csv_out(out / "labels.csv", results)
    csv_out(out / "images.csv", stats)
    csv_out(out / "summary.csv", summary)
    save(
        out / "audit.json",
        {
            "n": 48,
            "seconds": sum(r["sec"] for r in stats),
            "manifest": digest(root / "manifest.json"),
            "labels": digest(labels),
            "summary": summary,
        },
    )
    for row in summary:
        print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--labels", type=Path)
    main(**vars(p.parse_args()))
