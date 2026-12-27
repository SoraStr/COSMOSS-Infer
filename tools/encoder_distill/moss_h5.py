"""H5. Cross 4-bit lexical carriers with an additional source of supervised context examples."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from safetensors.torch import load_file

import moss_h4_render as render
import moss_h4_train as training
from moss_h4_data import (
    HERE,
    Features,
    cell,
    data,
    gd,
    lex_table,
    mc,
    require,
    restore,
    runtime,
    sha,
)
from moss_h4_infer import student_conditions
from moss_h4_model import Config, Decoder, fit_prior
from moss_h4_pack import pack, unpack
from moss_h4_prompts import development
from moss_h5_carrier import info as context_info
from moss_h5_carrier import load as context_table
from moss_h5_extra import generate
from moss_h23_backend import ieee

EXTRA = "bfd0493b2ba3dddb9abd3da341c379000bc5487afb422a16a83d066237d9c34a"
VERSION = "h5-context-v1"
ARM = {
    "start": ("first", False, 3),
    "ctx": ("ctx", False, 3),
    "startPlus": ("first", True, 3),
    "ctxPlus": ("ctx", True, 3),
    "ctxDeep": ("ctx", True, 6),
}


def extra(study, batch):
    rows = generate()
    require(sha(rows) == EXTRA, "Extra corpus changed")
    return Features(study, rows, "h5-extra", batch)


def compression(study, key):
    if key == "first":
        src = lex_table(study)
    elif key == "ctx":
        src = context_table(study)
    else:
        raise ValueError(key)
    packed = pack(src.cuda())
    return packed


def reconstruct(packed):
    return torch.cat(
        [
            unpack(packed, ix)
            for ix in torch.arange(len(packed["q"]), device=packed["q"].device).split(
                4096
            )
        ]
    )


def config(root):
    m = gd._read(root / "manifest.json")
    require(
        cell.signature(m) == root.name and m["version"] == VERSION, "H5 config mismatch"
    )
    return m


def load_head(root, arm):
    meta = config(root)
    folder = root / arm / "hybrid"
    doc = gd._read(folder / "report.json")
    require(
        doc["cfg"] == meta["variants"][arm]["model"]
        and doc["sha"] == gd._digest(folder / "best.safetensors"),
        "H5 weight mismatch",
    )
    net = Decoder(Config(**doc["cfg"]))
    net.load_state_dict(load_file(str(folder / "best.safetensors")))
    return net.requires_grad_(False).eval().cuda(), doc["sha"]


def protect(dev, datasets):
    active = {mc._fingerprint(r["prompt"]) for r in dev}
    for ds in datasets:
        require(
            not active.intersection(mc._fingerprint(r["prompt"]) for r in ds.rows),
            "Development image overlaps supervision",
        )


def train(args, study, opts):
    dsets = [data(study, k, args.root, args.batch) for k in ("natural", "joint")]
    aug = extra(study, args.batch)
    protect(development(), [*dsets, aug])
    print("H5 additional supervision, disjoint from all developer images", flush=True)
    with torch.no_grad(), ieee():
        aug.extract(include_test=False)
    v = {
        k: dict(table=src, extra=more, model=asdict(Config(depth=depth)))
        for k, (src, more, depth) in ARM.items()
    }
    ident = dict(
        version=VERSION,
        variants=v,
        ctx=context_info(study)[1],
        options=vars(opts),
        source=[d.key for d in [*dsets, aug]],
        extra=EXTRA,
        quant="int4-u8-per64-v1",
        code={f.name: gd._digest(f) for f in HERE.glob("moss_*.py")},
        runtime=runtime(),
        metric="80% natural dev + 20% editing dev, token rel RMSE",
    )
    root = args.root / VERSION / cell.signature(ident)
    root.mkdir(exist_ok=True, parents=True)
    render.record(root / "manifest.json", ident)
    print("H5_RUN", root, flush=True)
    for more in (False, True):
        ds = dsets + [aug] if more else dsets
        bank = training.Bank(ds, "cuda")
        render.record(
            root / "dev_ids.json", [list(bank.info[i]) for i in bank.splits["dev"]]
        )
        for table_name in ("first", "ctx"):
            packed = compression(study, table_name)
            table = reconstruct(packed)
            render.record(
                root / (table_name + "-table.json"),
                {k: render.tensor_sha(t) for k, t in packed.items()},
            )
            del packed
            for arm, cfg in v.items():
                if cfg["extra"] != more or cfg["table"] != table_name:
                    continue
                model = Config(**cfg["model"])
                net = Decoder(model).cuda()
                folder = root / arm
                folder.mkdir(exist_ok=True, parents=True)
                prior_info = fit_prior(
                    net, bank.y, bank.role, bank.token, table, bank.train
                )
                priors = {k: v.detach().clone() for k, v in net.named_buffers()}
                del net
                print("H5_TRAIN", arm, prior_info["slope_quantiles"], flush=True)
                cell.record(folder / "prior.json", prior_info)
                report = training.fit(
                    folder, bank, table, model, opts, opts.seed, priors
                )
                training.show("H5 best " + arm, report["dev"])
            del table
        del bank
        gd._release(torch)
    target = Path("/content") / f"H5-train-{root.name[:10]}.zip"

    def archive(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for k in sorted(root.glob("**/*")):
                if k.suffix in (".npy", ".json") and k.is_file():
                    z.write(k, k.relative_to(root))

    cell.atomic(target, archive)
    cell.atomic(root / target.name, lambda tmp: tmp.write_bytes(target.read_bytes()))
    print("H5_TRAIN_RESULT", target, gd._digest(target), flush=True)
    return root


def prepare_fn(folder):
    def prepare(study, root, arms, rows):
        identity = {}
        states = {r["id"]: {} for r in rows}
        for source in ("first", "ctx"):
            models = {}
            for k in arms:
                if ARM[k][0] != source:
                    continue
                net, h = load_head(folder, k)
                models[k] = net
                identity[k] = dict(run=folder.name, arm=k, digest=h)
            if models:
                q = compression(study, source)
                require(
                    gd._read(folder / (source + "-table.json"))
                    == {k: render.tensor_sha(t) for k, t in q.items()},
                    "quantization changed",
                )
                table = reconstruct(q)
                pred = student_conditions(study, models, table, rows)
                for key in states:
                    states[key].update(pred[key])
                del net, table, q, models
                gd._release(torch)
        for val in states.values():
            require(set(val) == set(arms), "missing conditions")
        return states, identity

    return prepare


def main(args, extra_args):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--seed", type=int, default=4042)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--lr", type=float, default=0.00065)
    p.add_argument("--interval", type=int, default=4)
    opts = p.parse_args(extra_args)
    study = restore(args.root)
    folder = train(args, study, opts)
    gd._release(torch)
    r = NS(split="dev", seeds=[42], arms=list(ARM), first=0)
    images = render.run(study, args.root, r, prepare_fn=prepare_fn(folder))
    gd._release(torch)
    from moss_h4_score import evaluate

    report, _ = evaluate(args.root, images.name, 16)
    print("H5_ALL", folder.name, images.name, report.name, flush=True)
