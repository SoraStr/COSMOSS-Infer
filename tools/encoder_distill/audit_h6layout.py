"""Randomly order the follow-up images before transcription, then verify matched conditions."""

import argparse
import json
import random
from pathlib import Path

from audit_h4_images import csv_out, need
from audit_h6b import digest, save
from h6_layout_probe import CASES, VARIANTS, rows
from moss_h4_judge import clean
from PIL import Image, ImageDraw, ImageFont


def ordered(folder, page):
    cfg = json.loads((folder / "manifest.json").read_text())
    need(
        cfg["rows"] == rows()
        and cfg["release"]
        == "6fbb8ec66f5020331390ad9ba66b4009b5e09f12874babe4f413635bc2832b30",
        "wrong inventory",
    )
    need(
        cfg["negative"]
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
        "wrong settings",
    )
    roster = rows()[page * 16 : page * 16 + 16]
    need(len(roster) == 16, "wrong page")
    random.Random(138557 + page).shuffle(roster)
    for i, r in enumerate(roster, 16 * page):
        tag = r["id"]
        p = folder / (tag + ".png")
        meta = json.loads(p.with_suffix(".json").read_text())
        need(
            meta["id"] == tag
            and meta["sha"] == digest(p)
            and meta["noise"] == cfg["noise"][str(r["seed"])],
            tag,
        )
        yield i, p, r, meta


def blind(folder, out, page):
    canvas = Image.new("RGB", (1280, 1392), "#19313b")
    dr = ImageDraw.Draw(canvas)
    for i, p, r, _ in ordered(folder, page):
        x, y = (i % 4) * 320, ((i % 16) // 4) * 348
        dr.text(
            (x + 4, y + 2),
            f"{i:02d}",
            fill="white",
            font=ImageFont.load_default(size=20),
        )
        with Image.open(p) as im:
            need(im.size == (512, 512) and im.mode == "RGB", "invalid PNG")
            canvas.paste(
                im.resize((316, 316), Image.Resampling.LANCZOS), (x + 2, y + 28)
            )
    canvas.save(out / f"blind-{page}.jpg", quality=97, subsampling=0)


def audit(folder, out, labels):
    data = []
    marks = labels.read_text().splitlines()
    need(len(marks) == 32, "32 labels required")
    for page in [0, 1]:
        for i, p, r, meta in ordered(folder, page):
            num, transcript, line, placement, object_ok = marks[i].split("|")
            need(
                int(num) == i
                and placement in ("up", "down", "other")
                and line in ("0", "1")
                and object_ok in ("0", "1"),
                "expected index|transcript|one_line|up/down/other|object_intact",
            )
            text = clean(transcript)
            pos = placement == ("up" if r["above"] else "down")
            v = json.loads(r["prompt"])["items"][0]["caption"]
            data.append(
                {
                    "index": i,
                    **meta,
                    "word": r["word"],
                    "variant": r["variant"],
                    "caption": v,
                    "transcript": transcript,
                    "line": int(line),
                    "position": int(pos),
                    "object": int(object_ok),
                    "exact": int(text == r["word"]),
                    "title_only": int(text.strip("《》〈〉") == r["word"]),
                    "copy": int(
                        ("单" in text and "行" in text) or "oneline" in text.lower()
                    ),
                    "colour_copy": int(r["colour"] in text),
                    "expected_position": "up" if r["above"] else "down",
                    "actual_position": placement,
                    "expected_object": r["object"],
                }
            )
    data.sort(key=lambda t: (t["id"][:3], VARIANTS.index(t["variant"])))
    need(len({r["condition"] for r in data}) == 32, "duplicate inputs")
    for i in range(8):
        group = data[4 * i : 4 * i + 4]
        need(
            len({q["noise"] for q in group}) == 1
            and len({q["word"] for q in group}) == 1,
            "not matched",
        )
    summary = []
    for v in VARIANTS:
        sel = [r for r in data if r["variant"] == v]
        summary.append(
            {
                "variant": v,
                "example": sel[0]["caption"],
                **{
                    k: sum(r[k] for r in sel)
                    for k in (
                        "exact",
                        "title_only",
                        "copy",
                        "colour_copy",
                        "line",
                        "position",
                        "object",
                    )
                },
            }
        )
    csv_out(out / "result.csv", data)
    csv_out(out / "summary.csv", summary)
    save(
        out / "audit.json",
        {
            "labels": digest(labels),
            "manifest": digest(folder / "manifest.json"),
            "rows": data,
            "words": [r[0] for r in CASES],
            "summary": summary,
        },
    )
    for s in summary:
        print(s)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--page", type=int, choices=(0, 1))
    mode.add_argument("--labels", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.labels:
        audit(args.folder, args.out, args.labels)
    else:
        blind(args.folder, args.out, args.page)
