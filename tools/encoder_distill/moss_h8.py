"""Frozen H6 and Qwen, both crossed with the same deterministic semantic rewrite."""

import functools
import json
import operator
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import moss_h6b as b
import torch
from moss_h4_data import HERE, cell, gd, mc, require, restore, sha
from moss_h4_infer import negative, student_conditions, teacher_conditions
from moss_h4_prompts import prompts
from moss_h4_render import checks, run
from moss_h4_score import evaluate
from moss_h7_grid import roster as previous
from moss_h8_grid import ARMS, FORMS, SEEDS, roster
from safetensors.torch import load_file

RELEASE = "b3650acdc942fd568547"
GRID = "a08d269abd21c82c9ff5e5557b1b804a057d9d854b95ec8db857f122884dcc7c"


def inputs(study, root, arms, rows):
    require(arms == ARMS and sha(rows) == GRID, "H8 grid changed")
    flat = [
        {"id": q["id"] + k, "prompt": q["variants"][k]} for q in rows for k in FORMS
    ]
    checks(flat, study, root)
    old = (
        b.h6.h5.generate()
        + b.benchmark.heldout()
        + functools.reduce(
            operator.iadd, (prompts(s) for s in ("test", "dev", "legacy")), []
        )
    )
    seen = {mc._fingerprint(r["prompt"]) for r in old}
    seen.update(
        mc._fingerprint(r[k]) for r in previous() for k in ("prompt", "alternate")
    )
    require(
        seen.isdisjoint(mc._fingerprint(r["prompt"]) for r in flat),
        "old prompt overlap",
    )
    folder = root / "liquid-release-v1" / RELEASE
    shared = folder.parent / b.h6.RELEASE
    config = gd._read(folder / "release.json")
    meta = config["identity"]
    require(
        cell.signature(meta) == RELEASE
        and meta["arm"] == b.ARM
        and config["files"]["decoder.safetensors"] == b.CHECKPOINT,
        "unexpected H6 version",
    )
    for fname, h in config["files"].items():
        src = shared if fname in ("lex4.safetensors", "empty.safetensors") else folder
        require(gd._digest(src / fname) == h, "changed asset " + fname)
    require(
        torch.equal(
            load_file(str(shared / "empty.safetensors"))["text"], negative(root)
        ),
        "negative",
    )
    print("H8 256 inputs, student first", flush=True)
    with gd._stage(torch):
        model = b.Decoder(b.Config(**meta["cfg"]))
        model.load_state_dict(load_file(str(folder / "decoder.safetensors")))
        model.requires_grad_(False).eval().cuda()
        table = b.h6.load_table(root)
        original = study.ctx.load_encoder

        def isolated(name):
            require(name == "liquid230", "positive teacher in student")
            return original(name)

        study.ctx.load_encoder = isolated
        try:
            h = student_conditions(study, {b.ARM: model}, table, flat)
        finally:
            study.ctx.load_encoder = original
        del model, table
    gd._release(torch)
    print("H8 Liquid complete, encoding Qwen controls", flush=True)
    with gd._stage(torch):
        q = teacher_conditions(study, flat)
    states = {}
    for row in rows:
        k = row["id"]
        vals = [q[k + f] for f in FORMS] + [h[k + f][b.ARM] for f in FORMS]
        require(
            all(
                v.ndim == 2 and v.shape[1] == 4096 and torch.isfinite(v).all()
                for v in vals
            ),
            "bad condition",
        )
        require(all(vals[j].shape == vals[j + 4].shape for j in range(4)), "unaligned")
        states[k] = dict(zip(arms, vals, strict=True))
    code = {p.name: gd._digest(p) for p in HERE.glob("moss_h8*.py")}
    labels = {
        a: {
            "encoder": cell.model_spec("teacher") if j < 4 else RELEASE,
            "version": FORMS[j % 4],
            "grid": GRID,
            "program": code,
            "protocol": gd._read(HERE / "h8protocol.json")["sha"],
        }
        for j, a in enumerate(arms)
    }
    return states, labels


def main(args, extra):
    require(not extra, "unexpected arguments")
    print("H8 starting", GRID, flush=True)
    study = restore(args.root)
    opts = NS(split="dev", seeds=SEEDS, arms=ARMS, first=0)
    imgs = run(study, args.root, opts, prepare_fn=inputs, prompt_fn=lambda _: roster())
    gd._release(torch)
    scores, net = evaluate(args.root, imgs.name, 16)
    extra_path = extra_counts(imgs, scores, net)
    del net
    gd._release(torch)
    dest = Path("/content/H8-count.zip")

    def package(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            z.writestr(
                "provenance.json",
                json.dumps(
                    {
                        "images": imgs.name,
                        "ratings": scores.name,
                        "grid": GRID,
                        "h6": RELEASE,
                        "weight": b.CHECKPOINT,
                    },
                    indent=2,
                ),
            )
            z.write(extra_path, "extra.json")
            for path in [
                imgs / f"H4-dev-{imgs.name[:10]}.zip",
                scores / f"H4-scores-{scores.name[:10]}.zip",
            ]:
                z.write(path, path.name)
        with ZipFile(tmp) as z:
            require(not z.testzip(), "CRC error")

    cell.atomic(dest, package)
    cell.atomic(scores / dest.name, lambda p: p.write_bytes(dest.read_bytes()))
    print("H8_RESULT", gd._digest(dest), imgs.name, scores.name, flush=True)


def extra_counts(imgs, scores, net):
    import random

    from moss_h4_render import jobs
    from moss_h4_score import Judge, judge

    dest = scores / "extra.json"
    saved = gd._read(dest) if dest.exists() else {}
    tasks = [[], []]
    grid = roster()
    lookup = {r["id"]: r for r in grid}
    for k, tag, _, _ in jobs(grid, ARMS, SEEDS):
        a, b = lookup[tag]["objects"]
        row = saved.setdefault(k, {})
        path = imgs / "images" / (k + ".png")
        for idx, noun in enumerate((a, b)):
            name = str(idx)
            if name not in row:
                tasks[1].append(
                    (
                        k,
                        name,
                        path,
                        f"How many {noun} are visible in this picture? Count each distinct object once. Respond with only a nonnegative integer in digits.",
                    )
                )
        if "order" not in row:
            tasks[0].append(
                (
                    k,
                    "order",
                    path,
                    judge.ASK
                    + f"There are two distinct rows. All {a} occupy the top row, and all {b} occupy the bottom row.",
                )
            )
    for mode, pending in enumerate(tasks):
        if pending and net is None:
            net = Judge()
        random.Random(88372 + mode).shuffle(pending)
        n = 32
        for start in range(0, len(pending), n):
            batch = pending[start : start + n]
            ans = net.batch([(p, t) for _, _, p, t in batch], ocr=bool(mode))
            for (k, name, _, _), a in zip(batch, ans, strict=True):
                saved[k][name] = a
            if start % (4 * n) == 0 or start + n >= len(pending):
                cell.record(dest, saved)
                print(
                    "FREE" if mode else "ROWS",
                    min(start + n, len(pending)),
                    "/",
                    len(pending),
                    flush=True,
                )
    require(
        len(saved) == 1024
        and all(set(r) == {"0", "1", "order"} for r in saved.values()),
        "missing extra",
    )
    return dest
