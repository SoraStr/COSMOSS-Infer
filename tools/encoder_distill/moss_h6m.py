"""H6 recovery and locked acceptance on a fresh CUDA runtime, with no training."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from safetensors.torch import load_file

import moss_h6b as b
from moss_h2_response import masks
from moss_h4_data import HERE, cell, gd, hc, require, restore, runtime
from moss_h4_export import PARITY
from moss_h4_model import role_ids
from moss_h4_pack import unpack

H5_MANIFEST = "2ea9338745e8ea3c14e172df4d225aa581ef090aff4a67399f176bcf10095e09"


def block_bank(ds, groups, device="cuda"):
    """Load only one task/language at a time. Read and verify full intersecting shards."""
    selected = {i for group in groups for i in group}
    require(len(selected) == 4 * len(groups), "invalid group")
    values = {i: {} for i in selected}
    for shard in ds.shards["dev"]:
        if selected.isdisjoint(shard.ids):
            continue
        offsets = [ds.sizes[i] for i in shard.ids]
        for stream in hc.WIDTHS:
            rows = ds._read(stream, shard).to(device).split(offsets)
            for idx, tensor in zip(shard.ids, rows, strict=True):
                if idx in selected:
                    values[idx][stream] = tensor
    require(
        all(set(row) == set(hc.WIDTHS) for row in values.values()), "missing features"
    )
    pools = {
        i: masks(torch, ds.meta[i].body, ds.regions[i], device)[1] for i in selected
    }
    return NS(data=values, pools=pools)


@torch.no_grad()
def calibration(study, model, packed):
    """Create real A100 parity samples without re-querying a dense teacher table."""
    ctx = study.ctx
    exp = study.run_h1.exp
    net = ctx.load_encoder("liquid230")
    values = {}
    with exp.mf._capture(net) as taps:
        for i, prompt in enumerate(PARITY):
            text = ctx.moss_text(prompt)
            ids, _ = ctx.tokenize(exp.grid, "teacher", text)
            source, _ = ctx.tokenize(study.run_h1.cache.tokenizer, "liquid230", text)
            x = exp.mf._encode(
                ctx, net, taps, study.run_h1.cache.tokenizer, exp.grid, text
            ).to(ctx.DEVICE)
            q = torch.tensor(ids, device=x.device)
            a = unpack(packed, q)
            y = model(x[None], a[None], role_ids(len(ids), x.device)[None])[
                0
            ].bfloat16()
            gd._validate(torch, y, (len(ids), 4096), "parity")
            for name, value in [
                ("ids", q),
                ("source", torch.tensor(source)),
                ("liquid", x),
                ("lex", a),
                ("output", y),
            ]:
                values[f"{i}_{name}"] = value.cpu().contiguous()
    return values


def asset_check(root):
    h6 = b.h6
    training = root / h6.VERSION / b.TRAINING
    spec = gd._read(training / "manifest.json")
    require(
        cell.signature(spec) == b.TRAINING
        and all(gd._digest(HERE / f) == h for f, h in spec["code"].items()),
        "H6 training source changed",
    )
    ck = training / b.ARM / "final.safetensors"
    require(
        gd._digest(ck) == gd._read(ck.parent / "report.json")["weight"] == b.CHECKPOINT,
        "H6 checkpoint mismatch",
    )
    base = root / "liquid-release-v1" / h6.RELEASE
    require(gd._digest(base / "release.json") == H5_MANIFEST, "H5 manifest mismatch")
    shared = gd._read(base / "release.json")
    require(
        cell.signature(shared["identity"]) == h6.RELEASE
        and all(gd._digest(base / f) == v for f, v in shared["files"].items()),
        "H5 files changed",
    )
    return ck, base, shared


@torch.no_grad()
def export(study, root):
    ck, base, prior = asset_check(root)
    print("H6 key and shared assets OK. Reusing signed INT4 table.", flush=True)
    meta = prior["identity"]
    net = b.Decoder(b.Config(**meta["cfg"]))
    net.load_state_dict(load_file(str(ck)))
    net.requires_grad_(False).eval().cuda()
    packed = load_file(str(base / "lex4.safetensors"), device="cuda:0")
    require(
        meta["training"]["table"]
        == {k: b.render.tensor_sha(t) for k, t in packed.items()},
        "table mismatch",
    )
    values = calibration(study, net, packed)
    identity = dict(
        meta,
        training=dict(
            run=b.TRAINING,
            arm=b.ARM,
            checkpoint=b.CHECKPOINT,
            table=meta["training"]["table"],
            carrier=meta["training"]["carrier"],
            acceptance=b.PROTOCOL,
            grid=b.DATA,
        ),
        arm=b.ARM,
        cfg=asdict(net.c),
        quant_delta=None,
        parity_source="native Liquid + frozen INT4. Pre-quantization carrier unavailable on new VM",
        runtime=runtime(),
        carrier=meta["training"]["carrier"],
        code={
            **meta["code"],
            **{
                p: gd._digest(HERE / p)
                for p in ("moss_h6b.py", "moss_h6.py", "moss_h6m.py")
            },
        },
    )
    folder = root / "liquid-release-v1" / cell.signature(identity)
    folder.mkdir(exist_ok=True, parents=True)
    digests = {k: prior["files"][k] for k in ("lex4.safetensors", "empty.safetensors")}
    dst = folder / "decoder.safetensors"
    if not dst.exists():
        cell.atomic(dst, lambda tmp: tmp.write_bytes(ck.read_bytes()))
    require(gd._digest(dst) == b.CHECKPOINT, "not the selected trained weights")
    digests[dst.name] = b.CHECKPOINT
    fp = folder / "parity.safetensors"
    if not fp.exists():
        cell.dump_tensors(fp, values)
    back = load_file(str(fp))
    require(
        values.keys() == back.keys()
        and all(torch.equal(back[k], v) for k, v in values.items()),
        "parity drift",
    )
    digests[fp.name] = gd._digest(fp)
    b.render.record(
        folder / "release.json",
        dict(identity=identity, files=digests, shared_from=b.h6.RELEASE),
    )
    target = Path("/content") / "H6-A100-parity.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for k in ("parity.safetensors", "release.json"):
                z.write(folder / k, k)

    cell.atomic(target, write)
    print("H6_RELEASE", folder.name, gd._digest(target), flush=True)
    return folder


def main(args, extra):
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["all", "accept", "ops", "export"], default="all")
    opts = p.parse_args(extra)
    print("H6 recovery", runtime(), torch.cuda.mem_get_info(), flush=True)
    if opts.stage != "ops":
        study = restore(args.root)
        with gd._stage(torch):
            folder = export(study, args.root)
        if opts.stage != "export":
            b.run(study, args.root, folder)
        del study
        gd._release(torch)
    if opts.stage in ("all", "ops"):
        import moss_ops32

        print("OPS-3.2 starts with fresh per-device feature cache", flush=True)
        moss_ops32.operations(args.root)
