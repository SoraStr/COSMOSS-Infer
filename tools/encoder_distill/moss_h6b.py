"""Locked B evaluation. Use exported weights, with an explicit ban on a positive teacher call in the student path."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from safetensors.torch import load_file

import moss_h4_render as render
import moss_h6 as h6
import moss_h6_benchmark as benchmark
from moss_h4_data import HERE, cell, gd, mc, require, restore, sha
from moss_h4_export import parity
from moss_h4_infer import negative, student_conditions, teacher_conditions
from moss_h4_model import Config, Decoder
from moss_h4_prompts import prompts
from moss_h4_score import evaluate

TRAINING = "2448f82eaa620cc2e682"
CHECKPOINT = "6dead6083959b3457304b3c5bec7dc23e0708789644e00eeac445343f33e9d8e"
DATA = "ff5eefaca4db2390a7e851e00c462356f650a3b276f9fab4f38d6eb31e8a4c93"
PROTOCOL = "5a2e0b9decbd51564bd6fe8c6f817f939d54fe5e34c962b877898934450aacd7"
SEEDS = [1709, 5011]
ARM = "H6-key"
H5 = "H5-ctx"


def export(study, root):
    training = root / h6.VERSION / TRAINING
    doc = gd._read(training / "manifest.json")
    require(
        cell.signature(doc) == TRAINING
        and all(gd._digest(HERE / name) == h for name, h in doc["code"].items()),
        "H6 source changed",
    )
    net, source = h6.models_for(training, [ARM], root)
    model = net[ARM]
    require(source[ARM]["sha"] == CHECKPOINT, "frozen candidate changed")
    base = root / "liquid-release-v1" / h6.RELEASE
    prior = gd._read(base / "release.json")
    meta = prior["identity"]
    require(
        cell.signature(meta) == h6.RELEASE
        and all(gd._digest(base / f) == v for f, v in prior["files"].items()),
        "H5 export changed",
    )
    packed = load_file(str(base / "lex4.safetensors"), device="cuda:0")
    table = h6.h5.context_table(study).cuda()
    require(
        meta["training"]["table"]
        == {k: render.tensor_sha(t) for k, t in packed.items()},
        "quantization mismatch",
    )
    values, logs = parity(study, model, packed, table)
    ident = dict(
        meta,
        training=dict(
            run=TRAINING,
            arm=ARM,
            checkpoint=CHECKPOINT,
            table=meta["training"]["table"],
            carrier=meta["training"]["carrier"],
            acceptance=PROTOCOL,
            grid=DATA,
        ),
        arm=ARM,
        cfg=asdict(model.c),
        quant_delta=logs,
        carrier=meta["training"]["carrier"],
        code=dict(
            meta["code"],
            **{
                "moss_h6b.py": gd._digest(HERE / "moss_h6b.py"),
                "moss_h6.py": gd._digest(HERE / "moss_h6.py"),
            },
        ),
    )
    folder = root / "liquid-release-v1" / cell.signature(ident)
    folder.mkdir(exist_ok=True, parents=True)
    hashes = {k: prior["files"][k] for k in ("lex4.safetensors", "empty.safetensors")}
    for sub, items in [("decoder", model.state_dict()), ("parity", values)]:
        f = folder / (sub + ".safetensors")
        items = {k: t.detach().cpu().contiguous() for k, t in items.items()}
        if not f.exists():
            cell.dump_tensors(f, items)
        back = load_file(str(f))
        require(
            back.keys() == items.keys()
            and all(torch.equal(back[k], t) for k, t in items.items()),
            "changed weight",
        )
        hashes[f.name] = gd._digest(f)
    render.record(
        folder / "release.json",
        dict(identity=ident, files=hashes, shared_from=h6.RELEASE),
    )
    target = Path("/content") / f"H6-delta-{folder.name[:10]}.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for k in ("decoder.safetensors", "parity.safetensors", "release.json"):
                z.write(folder / k, k)

    cell.atomic(target, write)
    print("H6_EXPORT", target, gd._digest(target), folder.name, flush=True)
    return folder


def conditions(folder):
    def prep(study, root, arms, rows):
        require(arms == ["Qwen", H5, ARM] and sha(rows) == DATA, "incorrect selection")
        base = root / "liquid-release-v1" / h6.RELEASE
        networks = {}
        labels = {}
        for name, path in [(H5, base), (ARM, folder)]:
            spec = gd._read(path / "release.json")
            m = spec["identity"]
            require(
                cell.signature(m) == path.name and m["arm"] == name, "invalid release"
            )
            for f, h in spec["files"].items():
                require(
                    gd._digest(
                        (
                            base
                            if f in ("lex4.safetensors", "empty.safetensors")
                            else path
                        )
                        / f
                    )
                    == h,
                    "changed asset",
                )
            model = Decoder(Config(**m["cfg"]))
            model.load_state_dict(load_file(str(path / "decoder.safetensors")))
            networks[name] = model.eval().requires_grad_(False).cuda()
            labels[name] = dict(
                release=path.name,
                arm=name,
                checkpoint=m["training"]["checkpoint"],
                files=spec["files"],
            )
        require(
            torch.equal(
                load_file(str(base / "empty.safetensors"))["text"], negative(root)
            ),
            "negative mismatch",
        )
        table = h6.load_table(root)
        load = study.ctx.load_encoder

        def isolated(name):
            require(name == "liquid230", "Qwen not allowed for students")
            return load(name)

        study.ctx.load_encoder = isolated
        try:
            states = student_conditions(study, networks, table, rows)
        finally:
            study.ctx.load_encoder = load
        del model, networks, table
        gd._release(torch)
        print("B both students encoded independently. Loading reference.", flush=True)
        with gd._stage(torch):
            targets = teacher_conditions(study, rows)
        for k, r in states.items():
            require(
                set(r) == set(arms[1:])
                and all(
                    v.shape == targets[k].shape and torch.isfinite(v).all()
                    for v in r.values()
                ),
                "bad student features",
            )
            r["Qwen"] = targets[k]
        return states, {"Qwen": cell.model_spec("teacher"), **labels}

    return prep


def run(study, root, folder):
    rows = benchmark.heldout()
    require(sha(rows) == DATA and len(rows) == 144, "acceptance B changed")
    require(
        gd._digest(HERE / "moss_h4_judge.py")
        == "2ce1b67f5406a82faed6520847a4e85d5b1f7fe5b6053a1c514aeea734acdb07"
        and gd._digest(HERE / "moss_h4_score.py")
        == "a4de4c4878296910d06dbc1e62d083978ff8248494ebbc115688a4a2cfbefdea",
        "judge changed",
    )
    used = {
        mc._fingerprint(i["prompt"])
        for i in h6.h5.generate() + prompts("test") + prompts("dev") + prompts("legacy")
    }
    require(used.isdisjoint(mc._fingerprint(i["prompt"]) for i in rows), "overlap")
    opts = NS(split="test", seeds=SEEDS, arms=["Qwen", H5, ARM], first=0)
    images = render.run(
        study, root, opts, prepare_fn=conditions(folder), prompt_fn=lambda _: rows
    )
    gd._release(torch)
    ratings, network = evaluate(root, images.name, 16)
    del network
    gd._release(torch)
    target = Path("/content") / "H6-acceptance-B.zip"
    prov = dict(
        release=folder.name,
        images=images.name,
        ratings=ratings.name,
        protocol=PROTOCOL,
        rows=DATA,
        seeds=SEEDS,
        checkpoint=CHECKPOINT,
    )

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            z.writestr("provenance.json", json.dumps(prov, indent=2))
            z.write(folder / "release.json", "release.json")
            for p in (
                images / f"H4-test-{images.name[:10]}.zip",
                ratings / f"H4-scores-{ratings.name[:10]}.zip",
            ):
                z.write(p, p.name)
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "damaged submission")

    cell.atomic(target, write)
    cell.atomic(ratings / target.name, lambda p: p.write_bytes(target.read_bytes()))
    print(
        "H6_ACCEPTANCE",
        target,
        gd._digest(target),
        folder.name,
        images.name,
        ratings.name,
        flush=True,
    )


def main(args, extra):
    p = argparse.ArgumentParser()
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--operations", action="store_true")
    opts = p.parse_args(extra)
    study = restore(args.root)
    with gd._stage(torch):
        folder = export(study, args.root)
    if not opts.export_only:
        run(study, args.root, folder)
    if opts.operations:
        import moss_ops32

        moss_ops32.operations(args.root)
