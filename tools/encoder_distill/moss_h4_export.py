"""Save a teacher-free runtime package and independent parity examples."""

import argparse
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import torch
from safetensors.torch import load_file

from moss_h4_data import HERE, cell, gd, lex_info, require, restore
from moss_h4_infer import EMPTY, RUN, load_models, negative
from moss_h4_model import role_ids
from moss_h4_pack import pack, unpack

PARITY = [
    "一杯温热的牛奶和两个红苹果，柔和的窗光。",
    "A red folding chair on a balcony at dawn.",
    "一只蓝色纸鹤 perched on a white box",
    "A tiny ticket printed with “EAST 14” in navy letters.",
    "红蓝绿，甲乙丙。ABC - 123!",
    "A portrait of a fox in the snow.",
]


@torch.no_grad()
def parity(study, model, packed, table):
    ctx = study.ctx
    exp = study.run_h1.exp
    net = ctx.load_encoder("liquid230")
    data = {}
    logs = []
    with exp.mf._capture(net) as taps:
        for i, prompt in enumerate(PARITY):
            text = ctx.moss_text(prompt)
            ids, _ = ctx.tokenize(exp.grid, "teacher", text)
            source, _ = ctx.tokenize(study.run_h1.cache.tokenizer, "liquid230", text)
            x = exp.mf._encode(
                ctx, net, taps, study.run_h1.cache.tokenizer, exp.grid, text
            ).to(ctx.DEVICE)
            q = torch.tensor(ids, device=x.device)
            r = role_ids(len(ids), x.device)[None]
            a = table[q]
            b = unpack(packed, q)
            pred = model(x[None], b[None], r)[0].bfloat16()
            ref = model(x[None], a[None], r)[0].bfloat16()
            for k, t in [
                ("ids", q),
                ("source", torch.tensor(source)),
                ("liquid", x),
                ("lex", b),
                ("output", pred),
            ]:
                data[f"{i}_{k}"] = t.contiguous().cpu()
            delta = (pred.float() - ref.float()).norm() / ref.float().norm()
            logs.append(float(delta))
    return data, logs


def publish(root, study, models, table, label="hybrid", release="H4", edition=None):
    model = models[label]
    print("Quantizing", tuple(table.shape), "INT4 group 64", flush=True)
    packed = pack(table)
    values, logs = parity(study, model, packed, table)
    identity = dict(
        version="liquid-carrier-4-v1",
        training=RUN if edition is None else edition,
        arm=label,
        cfg=asdict(model.c),
        vocab=list(table.shape),
        carrier=lex_info(study)[1] if edition is None else edition,
        empty=EMPTY,
        prompts=PARITY,
        quant="per-channel standardization then symmetric int4/64 fp16 scales, even token channels in low nibble",
        model=cell.model_spec("liquid230"),
        tokenizer=cell.model_spec("teacher"),
        prefix=cell.PREFIX,
        suffix=cell.SUFFIX,
        taps=list(study.run_h1.exp.mf.TAPS),
        quant_delta=logs,
        code={
            p: gd._digest(HERE / p)
            for p in ("moss_h4_pack.py", "moss_h4_export.py", "moss_h4_model.py")
        },
    )
    folder = root / "liquid-release-v1" / cell.signature(identity)
    folder.mkdir(parents=True, exist_ok=True)
    sets = {
        "lex4": packed,
        "decoder": model.state_dict(),
        "empty": {"text": negative(root)},
        "parity": values,
    }
    files = {}
    for tag, items in sets.items():
        path = folder / (tag + ".safetensors")
        if not path.is_file():
            cell.dump_tensors(
                path, {k: v.detach().contiguous().cpu() for k, v in items.items()}
            )
        saved = load_file(str(path))
        require(
            set(saved) == set(items)
            and all(torch.equal(saved[k], v.detach().cpu()) for k, v in items.items()),
            "export error",
        )
        files[path.name] = gd._digest(path)
        del saved
    cell.record(folder / "release.json", dict(identity=identity, files=files))
    target = Path("/content") / f"{release}-Liquid-{folder.name[:10]}.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_STORED) as z:
            for k in ["release.json", *files]:
                z.write(folder / k, k)

    cell.atomic(target, write)
    with ZipFile(target) as z:
        require(z.testzip() is None, "damaged release")
    print("H4_EXPORT", target, gd._digest(target), folder.name, logs, flush=True)
    return folder, packed


def main(args, extra):
    p = argparse.ArgumentParser()
    p.parse_args(extra)
    study = restore(args.root)
    models, _, table = load_models(study, args.root, ["hybrid"])
    publish(args.root, study, models, table)
