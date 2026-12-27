"""Check MLX SFT development artifacts without folding them into Base acceptance."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_h4_images import csv_out, need
from audit_h6b import digest, save
from moss_h4_prompts import development
from PIL import Image, ImageDraw, ImageFont

ARMS = ["H5-ctx", "H6-key", "Qwen-8bit"]
RELEASES = [
    "2ea9338745e8ea3c14e172df4d225aa581ef090aff4a67399f176bcf10095e09",
    "6fbb8ec66f5020331390ad9ba66b4009b5e09f12874babe4f413635bc2832b30",
]


def audit(folder, out, partial=False):
    cfg = json.loads((folder / "manifest.json").read_text())
    expected = {
        "generator": "VisualInference/MOSS-Image-SFT-MLX-8bit",
        "revision": "0ea450f1bcae3bada72f671135e7e28138ed5fa6",
        "weights": RELEASES,
        "rows": development(),
        "arms": ARMS,
        "noise": "064db060993e3ccc3adcd082199cf3ea86cbcece18857b47d510e49e4ce13348",
        "seed": 42,
        "width": 512,
        "height": 512,
        "steps": 20,
        "shift": 5.0,
        "guidance": 3.0,
        "skip": [22],
        "negative": "frozen ten-token empty",
    }
    for key, value in expected.items():
        need(cfg[key] == value, "wrong " + key)
    files = {p.stem for p in folder.glob("*.png")}
    tags = [(r["id"], a) for r in cfg["rows"] for a in ARMS]
    need(
        0 < len(files) <= len(tags)
        and {f"{i}_{a}" for i, a in tags[: len(files)]} == files,
        "noncontiguous rendering",
    )
    if not partial:
        need(len(files) == 72, "incomplete local generation")
    out.mkdir(exist_ok=True, parents=True)
    lines = []
    for name, arm in tags[: len(files)]:
        p = folder / f"{name}_{arm}.png"
        d = json.loads(p.with_suffix(".json").read_text())
        need(
            d["id"] == name
            and d["arm"] == arm
            and d["noise"] == cfg["noise"]
            and d["sha"] == digest(p),
            "mismatched " + p.name,
        )
        need(all(0 < d[k] < np.inf for k in ("sec", "peak_gib")), "timings")
        with Image.open(p) as im:
            need(
                im.size == (512, 512) and im.mode == "RGB" and im.format == "PNG",
                "invalid " + p.name,
            )
            im.verify()
        lines.append(d)
    csv_out(out / "images.csv", lines)
    stats = {a: [d["sec"] for d in lines if d["arm"] == a] for a in ARMS}
    report = {
        "images": len(files),
        "complete": len(files) == 72,
        "generator": cfg["generator"],
        "manifest": digest(folder / "manifest.json"),
        "duration_s": sum(v["sec"] for v in lines),
        "medians_s": {a: float(np.median(v)) for a, v in stats.items() if v},
        "peak_gib": max(v["peak_gib"] for v in lines),
        "unique": len({v["sha"] for v in lines}),
        "device": cfg["device"],
    }
    save(out / "local.json", report)
    print(report)
    for k in range(len(files) // 12):
        panel = Image.new("RGB", (960, 1420), "#14283c")
        draw = ImageDraw.Draw(panel)
        for i in range(4):
            tag = cfg["rows"][4 * k + i]["id"]
            for j, arm in enumerate(ARMS):
                x, y = 320 * j, 355 * i
                draw.text(
                    (x + 7, y + 6),
                    tag + "  /  " + arm,
                    fill="#f1f8fe",
                    font=ImageFont.load_default(size=17),
                )
                with Image.open(folder / (tag + "_" + arm + ".png")) as im:
                    panel.paste(
                        im.resize((312, 312), Image.Resampling.LANCZOS), (x + 4, y + 33)
                    )
        panel.save(out / f"local-{k}.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--partial", action="store_true")
    audit(**vars(p.parse_args()))
