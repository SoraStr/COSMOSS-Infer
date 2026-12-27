"""Frozen acceptance A. One exported H5 candidate, approved checkpoint and fixed Qwen path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from safetensors.torch import load_file

import moss_h4_render as render
import moss_h5 as h5
from moss_h4_data import HERE, cell, gd, mc, require, restore, sha
from moss_h4_export import publish
from moss_h4_infer import negative, student_conditions, teacher_conditions
from moss_h4_model import Config, Decoder
from moss_h4_pack import unpack
from moss_h4_prompts import prompts
from moss_h4_score import evaluate

TRAINING = "1487e9f2fbf90dd32cbc"
CHECKPOINT = "8b8345d8cbd3b738f4a8d409438042cd75c365029ef3cfe3c9f4124a34265875"
DATA = "95a2a2b2703d1d10bbd382817ca830e94634add64588b930fcbfc59d8b796fd2"
PROTOCOL = "cfcd771d3c98641617461ee0b899909209be9a217c12d99ac5573e3667f3e77b"
SEEDS = [811, 2909]
ARM = "H5-ctx"


def export(study, root):
    training = root / h5.VERSION / TRAINING
    doc = h5.config(training)
    require(
        all(gd._digest(HERE / name) == h for name, h in doc["code"].items()),
        "H5 module changed",
    )
    model, digest = h5.load_head(training, "ctx")
    require(digest == CHECKPOINT, "Frozen selection mismatch")
    table = h5.context_table(study).cuda()
    hashes = gd._read(training / "ctx-table.json")
    meta = dict(
        run=TRAINING,
        arm="ctx",
        checkpoint=CHECKPOINT,
        table=hashes,
        carrier=doc["ctx"],
        acceptance=PROTOCOL,
        grid=DATA,
    )
    release, q = publish(
        root, study, {ARM: model}, table, label=ARM, release="H5", edition=meta
    )
    require(
        {k: render.tensor_sha(t) for k, t in q.items()} == hashes,
        "Deployment table differs from training",
    )
    return release


def student(study, root, folder, rows):
    # Use only the exported static files and student to construct deployment conditions.
    doc = gd._read(folder / "release.json")
    meta = doc["identity"]
    require(
        cell.signature(meta) == folder.name
        and meta["training"]["checkpoint"] == CHECKPOINT
        and meta["training"]["grid"] == DATA,
        "export identity",
    )
    require(
        all(gd._digest(folder / name) == h for name, h in doc["files"].items()),
        "release weight tampered",
    )
    require(
        torch.equal(
            load_file(str(folder / "empty.safetensors"))["text"], negative(root)
        ),
        "negative drift",
    )
    decoder = Decoder(Config(**meta["cfg"]))
    decoder.load_state_dict(load_file(str(folder / "decoder.safetensors")))
    decoder.requires_grad_(False).eval().cuda()
    training = root / h5.VERSION / TRAINING
    original, _ = h5.load_head(training, "ctx")
    require(
        all(
            torch.equal(t, decoder.state_dict()[k])
            for k, t in original.state_dict().items()
        ),
        "decoder changed at export",
    )
    del original
    pack = load_file(str(folder / "lex4.safetensors"), device="cuda:0")
    require(
        {k: render.tensor_sha(t) for k, t in pack.items()} == meta["training"]["table"],
        "carrier file drift",
    )

    class Dictionary:
        @staticmethod
        def __getitem__(ids):
            return unpack(pack, ids)

    load = study.ctx.load_encoder

    def isolated(name):
        require(name == "liquid230", "Qwen unavailable in deployed student")
        return load(name)

    study.ctx.load_encoder = isolated
    try:
        out = student_conditions(study, {ARM: decoder}, Dictionary(), rows)
    finally:
        study.ctx.load_encoder = load
    return out, dict(
        release=folder.name,
        training=TRAINING,
        arm=ARM,
        sha=CHECKPOINT,
        files=doc["files"],
    )


def prepare_fn(folder):
    def prepare(study, root, arms, rows):
        require(
            arms == ["Qwen", ARM] and sha(rows) == DATA, "Acceptance selection changed"
        )
        with gd._stage(torch):
            states, spec = student(study, root, folder, rows)
        print("Student completed, loading reference only now", flush=True)
        with gd._stage(torch):
            target = teacher_conditions(study, rows)
        for k, r in states.items():
            require(
                set(r) == {ARM}
                and r[ARM].shape == target[k].shape
                and torch.isfinite(r[ARM]).all(),
                "invalid student condition",
            )
            r["Qwen"] = target[k]
        return states, {"Qwen": cell.model_spec("teacher"), ARM: spec}

    return prepare


def main(args, extra):
    p = argparse.ArgumentParser()
    p.add_argument("--export-only", action="store_true")
    opts = p.parse_args(extra)
    rows = prompts("test")
    require(sha(rows) == DATA and len(rows) == 120, "Acceptance digest")
    require(
        gd._digest(HERE / "moss_h4_judge.py")
        == "2ce1b67f5406a82faed6520847a4e85d5b1f7fe5b6053a1c514aeea734acdb07"
        and gd._digest(HERE / "moss_h4_score.py")
        == "a4de4c4878296910d06dbc1e62d083978ff8248494ebbc115688a4a2cfbefdea",
        "Protocol mismatch",
    )
    study = restore(args.root)
    render.checks(rows, study, args.root)
    used = {
        mc._fingerprint(r["prompt"])
        for r in h5.generate() + prompts("dev") + prompts("legacy")
    }
    require(used.isdisjoint(mc._fingerprint(r["prompt"]) for r in rows), "overlap")
    with gd._stage(torch):
        folder = export(study, args.root)
    if opts.export_only:
        return
    print("ACCEPT_A", folder.name, DATA, SEEDS, flush=True)
    r = NS(split="test", seeds=SEEDS, arms=["Qwen", ARM], first=0)
    images = render.run(study, args.root, r, prepare_fn=prepare_fn(folder))
    gd._release(torch)
    ratings, net = evaluate(args.root, images.name, 16)
    del net
    gd._release(torch)
    target = Path("/content") / "H5-acceptance-A.zip"
    rec = dict(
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
            z.writestr("provenance.json", json.dumps(rec, indent=2))
            z.write(folder / "release.json", "release.json")
            z.write(
                ratings / f"H4-scores-{ratings.name[:10]}.zip",
                f"H4-scores-{ratings.name[:10]}.zip",
            )
            z.write(
                images / f"H4-test-{images.name[:10]}.zip",
                f"H4-test-{images.name[:10]}.zip",
            )
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "damaged result bundle")

    cell.atomic(target, write)
    cell.atomic(ratings / target.name, lambda tmp: tmp.write_bytes(target.read_bytes()))
    print("ACCEPT_RESULT", target, gd._digest(target), flush=True)
    print("ACCEPT_IDS", folder.name, images.name, ratings.name, flush=True)
