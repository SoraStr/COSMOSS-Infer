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
from moss_h7_grid import ARMS, SEEDS, roster
from safetensors.torch import load_file

RELEASE = "b3650acdc942fd568547"
GRID = "da31e73deda86f7631b84bd0f482bc37f731a50720fb83f41aa0cb12349d62cb"


def inputs(study, root, arms, rows):
    require(arms == ARMS and sha(rows) == GRID, "H7 grid changed")
    flat = [
        {"id": q["id"] + suffix, "prompt": q[k]}
        for q in rows
        for k, suffix in [("prompt", "a"), ("alternate", "b")]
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
    print("H7 192 inputs, student first", flush=True)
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
    print("H7 Liquid complete, encoding Qwen controls", flush=True)
    with gd._stage(torch):
        q = teacher_conditions(study, flat)
    states = {}
    for row in rows:
        k = row["id"]
        vals = [q[k + "a"], q[k + "b"], h[k + "a"][b.ARM], h[k + "b"][b.ARM]]
        require(
            all(
                v.ndim == 2 and v.shape[1] == 4096 and torch.isfinite(v).all()
                for v in vals
            ),
            "bad condition",
        )
        require(all(vals[j].shape == vals[j + 2].shape for j in (0, 1)), "unaligned")
        states[k] = dict(zip(arms, vals, strict=True))
    code = {p.name: gd._digest(p) for p in HERE.glob("moss_h7*.py")}
    labels = {
        a: {
            "encoder": cell.model_spec("teacher") if j < 2 else RELEASE,
            "version": "original" if j % 2 == 0 else "rewrite",
            "grid": GRID,
            "program": code,
            "protocol": gd._read(HERE / "h7protocol.json")["sha"],
        }
        for j, a in enumerate(arms)
    }
    return states, labels


def main(args, extra):
    require(not extra, "unexpected arguments")
    print("H7 starting", GRID, flush=True)
    study = restore(args.root)
    opts = NS(split="dev", seeds=SEEDS, arms=ARMS, first=0)
    imgs = run(study, args.root, opts, prepare_fn=inputs, prompt_fn=lambda _: roster())
    gd._release(torch)
    scores, net = evaluate(args.root, imgs.name, 16)
    del net
    gd._release(torch)
    dest = Path("/content/H7-format.zip")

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
            for path in [
                imgs / f"H4-dev-{imgs.name[:10]}.zip",
                scores / f"H4-scores-{scores.name[:10]}.zip",
            ]:
                z.write(path, path.name)
        with ZipFile(tmp) as z:
            require(not z.testzip(), "CRC error")

    cell.atomic(dest, package)
    cell.atomic(scores / dest.name, lambda p: p.write_bytes(dest.read_bytes()))
    print("H7_RESULT", gd._digest(dest), imgs.name, scores.name, flush=True)
