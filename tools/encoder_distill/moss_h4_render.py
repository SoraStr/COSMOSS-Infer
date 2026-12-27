"""Render equal-budget, independent trajectories. Persist exact PNGs, noise and condition digests."""

import argparse
import hashlib
import time
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import torch
from PIL import Image

from moss_h4_data import HERE, cell, gd, joint, mc, natural, require, restore, runtime
from moss_h4_infer import (
    EMPTY,
    load_models,
    negative,
    student_conditions,
    teacher_conditions,
)
from moss_h4_prompts import prompts


def tensor_sha(t):
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def record(path, value):
    if path.exists():
        require(gd._read(path) == value, "Cache mismatch " + path.name)
    else:
        cell.record(path, value)


def prepare(study, root, arms, rows):
    # Student forward finishes before loading the positive reference encoder.
    with gd._stage(torch):
        models, identity, table = load_models(study, root, arms)
        states = student_conditions(study, models, table, rows)
        del models, table
    if "Qwen" in arms:
        with gd._stage(torch):
            targets = teacher_conditions(study, rows)
            for k, v in targets.items():
                states[k]["Qwen"] = v
    for data in states.values():
        require(
            set(data) == set(arms) and len({v.shape for v in data.values()}) == 1,
            "wrong grid",
        )
    return states, identity


def checks(rows, study, root):
    q = {mc._fingerprint(r["prompt"]) for r in rows}
    require(
        len(q) == len(rows) == len({r["id"] for r in rows}),
        "duplicate test prompts or IDs",
    )
    excluded = {mc._fingerprint(r["prompt"]) for r in natural(root) + joint(study.cfg)}
    require(q.isdisjoint(excluded), "Prompt overlap")


def spec_for(exp, rows, labels, states, neg, opts):
    scheduler = exp.api.MOSSImageScheduler(shift=gd.SETTINGS["shift"])
    scheduler.set_timesteps(gd.SETTINGS["steps"], device=exp.ctx.DEVICE)
    exp.manifest = dict(
        timesteps=[float(t) for t in scheduler.timesteps],
        sigmas=[float(t) for t in scheduler.sigmas],
    )
    gd._schedule(exp)
    return dict(
        version="h4-renders-v1",
        settings=dict(gd.SETTINGS, seed=None),
        seeds=opts.seeds,
        split=opts.split,
        arms=labels,
        rows=rows,
        pipeline=gd.PIPELINE_SHA256,
        revision=gd.REVISION,
        runtime=runtime(),
        schedule=exp.manifest,
        negative=EMPTY,
        empty=tensor_sha(neg),
        conditions={
            k: {g: tensor_sha(t) for g, t in z.items()} for k, z in states.items()
        },
        code={f.name: gd._digest(f) for f in HERE.glob("moss_h4*.py")},
    )


def check_job(folder, key, run, nonce):
    path = folder / (key + ".json")
    png = folder / (key + ".png")
    if not path.exists():
        return False
    rec = gd._read(path)
    require(
        rec["run"] == run
        and rec["key"] == key
        and rec["noise"] == nonce
        and rec["sha"] == gd._digest(png),
        "image record invalid",
    )
    with Image.open(png) as im:
        require(
            im.size == (gd.SETTINGS["width"], gd.SETTINGS["height"])
            and im.mode == "RGB",
            "bad PNG",
        )
        im.verify()
    return True


def jobs(rows, arms, seeds):
    return [
        (f"{r['id']}_{seed}_{arm}", r["id"], seed, arm)
        for r in rows
        for seed in seeds
        for arm in arms
    ]


def archive(folder, files, path):
    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_STORED) as z:
            for p in [
                folder / "manifest.json",
                *[
                    folder / "images" / (j[0] + ext)
                    for j in files
                    for ext in (".png", ".json")
                ],
            ]:
                z.write(p, p.relative_to(folder))
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "damaged images")

    cell.atomic(path, write)


@torch.no_grad()
def run(study, root, opts, *, prepare_fn=prepare, prompt_fn=prompts):
    rows = prompt_fn(opts.split)
    arms = opts.arms
    if opts.first:
        rows = rows[: opts.first]
    if opts.split != "legacy":
        checks(rows, study, root)
    require(
        len(set(opts.seeds)) == len(opts.seeds) and len(set(arms)) == len(arms),
        "duplicate seeds/arms",
    )
    exp = study.run_h1.exp
    states, labels = prepare_fn(study, root, arms, rows)
    neg = negative(root)[None].to(cell.DEVICE)
    spec = spec_for(exp, rows, labels, states, neg, opts)
    name = cell.signature(spec)
    folder = root / spec["version"] / name
    imgs = folder / "images"
    imgs.mkdir(exist_ok=True, parents=True)
    record(folder / "manifest.json", spec)
    todo = jobs(rows, arms, opts.seeds)
    print("H4_RENDER", folder, len(todo), "images", flush=True)
    noise = {
        seed: torch.randn(
            gd._shape(),
            generator=torch.Generator(device="cpu").manual_seed(seed),
            dtype=torch.float32,
            device="cpu",
        )
        for seed in opts.seeds
    }
    digests = {k: tensor_sha(t) for k, t in noise.items()}
    pending = [j for j in todo if not check_job(imgs, j[0], name, digests[j[2]])]
    if pending:
        dit = gd._component(exp, "transformer")
        vae = gd._component(exp, "vae")
        start = time.monotonic()
        for i, (key, k, seed, arm) in enumerate(pending, 1):
            now = time.monotonic()
            pos = states[k][arm][None].to(cell.DEVICE)
            exp.noise = noise[seed]
            z, _ = gd._sample(exp, dit, {arm: pos}, {arm: neg}, arm)
            im = gd._decode(exp, vae, z).convert("RGB")
            path = imgs / (key + ".png")
            cell.atomic(path, lambda p: im.save(p, format="PNG", compress_level=2))
            rec = dict(
                key=key,
                run=name,
                id=k,
                seed=seed,
                arm=arm,
                noise=digests[seed],
                latent=tensor_sha(z),
                sha=gd._digest(path),
                seconds=time.monotonic() - now,
            )
            cell.record(imgs / (key + ".json"), rec)
            if i == 1 or i % 4 == 0 or i == len(pending):
                print(
                    "H4 image",
                    i,
                    "/",
                    len(pending),
                    key,
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
        del dit, vae
    require(
        all(check_job(imgs, k, name, digests[s]) for k, _, s, _ in todo),
        "missing image",
    )
    filename = f"H4-{opts.split}-{name[:10]}.zip"
    target = Path("/content") / filename
    archive(folder, todo, target)
    cell.atomic(folder / filename, lambda tmp: tmp.write_bytes(target.read_bytes()))
    require(gd._digest(folder / filename) == gd._digest(target), "transfer failed")
    print("H4_RENDER_RESULT", target, gd._digest(target), flush=True)
    return folder


def main(args, extra):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "legacy", "test"], default="dev")
    p.add_argument(
        "--arms", nargs="+", default=["Qwen", "H1-A", "liquid", "lex", "hybrid"]
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--first", type=int, default=0)
    opts = p.parse_args(extra)
    run(restore(args.root), args.root, opts)
