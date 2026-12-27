"""H6 frozen downstream supervision and fixed-update ablations. No training on images or benchmark prompts."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from safetensors.torch import load_file

import moss_h4_render as render
import moss_h4_train as training
import moss_h5 as h5
from moss_h4_data import HERE, cell, data, gd, require, restore, runtime, sha
from moss_h4_infer import student_conditions, teacher_conditions
from moss_h4_model import objective, statistics
from moss_h4_score import evaluate

INITIAL = "1487e9f2fbf90dd32cbc"
RELEASE = "d60488a447a3399759b5"
VERSION = "h6-readout-v1"
# (share from extra data, Refiner coefficient, K/V coefficient)
ARMS = {
    "H6-base": (0.0, 0.0, 0.0),
    "H6-mix": (0.25, 0.0, 0.0),
    "H6-read": (0.0, 1.4, 0.0),
    "H6-joint": (0.25, 1.4, 0.0),
    "H6-key": (0.25, 1.0, 1.0),
}


def load_table(root):
    p = root / "liquid-release-v1" / RELEASE
    spec = gd._read(p / "release.json")
    f = p / "lex4.safetensors"
    require(
        cell.signature(spec["identity"]) == RELEASE
        and gd._digest(f) == spec["files"][f.name],
        "Pre-quantized carrier mismatch",
    )
    return h5.reconstruct(load_file(str(f), device="cuda:0"))


def initialize(root):
    model, digest = h5.load_head(root / h5.VERSION / INITIAL, "ctx")
    require(
        digest == "8b8345d8cbd3b738f4a8d409438042cd75c365029ef3cfe3c9f4124a34265875",
        "wrong H5",
    )
    return model


class Readout:
    def __init__(self, dit):
        self.text = dit.text_embedder.requires_grad_(False).eval()
        self.rope = dit.rope
        self.block = dit.layers[0].requires_grad_(False).eval()
        self.pos = {}
        self.mod = []
        with torch.no_grad():
            device = self.text.proj.weight.device
            for timepoint in (1000.0, 920.0, 740.0, 450.0):
                half = dit.config.freq_dim // 2
                phase = timepoint * 10000 ** (
                    -torch.arange(half, device=device, dtype=torch.float64) / half
                )
                emb = torch.cat([phase.cos(), phase.sin()])[None].float()
                t = dit.time_embedding(emb.to(dit.time_embedding[0].weight.dtype))
                m = dit.shared_block_modulation(
                    t.to(dit.shared_block_modulation.weight.dtype)
                ).reshape(6, -1)
                self.mod.append((m[0].clone(), m[1].clone()))

    def refine(self, x):
        n = x.shape[1]
        if n not in self.pos:
            with torch.no_grad():
                self.pos[n] = (
                    self.rope(32, 32, n, x.device)[:, 1024:]
                    .to(self.text.proj.weight.dtype)
                    .clone()
                )
        return self.text(x.to(self.text.proj.weight.dtype), self.pos[n])

    def kv(self, z, step):
        block = self.block
        bias, scale = self.mod[step % len(self.mod)]
        h = (block.norm1(z) * (1 + scale) + bias).to(block.proj["k"].weight.dtype)
        k = block.k_norm(block.proj["k"](h).unflatten(-1, (block.heads, -1))).flatten(2)
        return k, block.proj["v"](h)


def plan(bank, steps, tokens, seed, aug):
    # Draw a complete same-length minibatch. Most source batches use real examples.
    shards = [defaultdict(list) for _ in range(3)]
    for i in bank.splits["train"]:
        group = ["natural", "joint", "h5-extra"].index(bank.info[i][0])
        shards[group][int(bank.seq[i, 1])].append(i)
    bins = []
    for dictionary in shards:
        lengths = sorted(dictionary)
        freq = np.array([len(dictionary[n]) * n for n in lengths], dtype=np.float64)
        bins.append((lengths, freq / freq.sum()))
    rng = np.random.default_rng(seed)
    strata = np.arange(steps) % 4
    rng.shuffle(strata)
    plans = []
    for j in range(steps):
        group = int(strata[j] == 1)
        # The same indices, optimizer budget and time schedule for each matched control.
        if aug and strata[j] == 3:
            group = 2
        pick = np.random.default_rng(seed + 100003 + j)
        lengths, prob = bins[group]
        n = int(pick.choice(lengths, p=prob))
        rows = shards[group][n]
        m = max(1, tokens // n)
        ids = pick.choice(rows, size=min(len(rows), m), replace=False).tolist()
        plans.append((group, ids))
    return plans


def losses(pred, y, r, v, e, head, step, cfg):
    raw = objective(pred, y, v, r, e)
    one = raw.new_zeros(())
    kv = raw.new_zeros(())
    if cfg[1]:

        def measure(u, t):
            err, cos = statistics(u, t)
            weight = (1.0 + e.float() * 0.4) * torch.where(r == 0, 1.0, 0.55)
            return ((err + 0.25 * (1 - cos)) * weight).sum() / weight.sum()

        with torch.no_grad():
            t = head.refine(y)
        s = head.refine(pred)
        one = measure(s, t)
        if cfg[2]:
            with torch.no_grad():
                targets = head.kv(t, step)
            kv = (
                sum(
                    measure(a, b)
                    for a, b in zip(head.kv(s, step), targets, strict=True)
                )
                * 0.5
            )
    return raw + cfg[1] * one + cfg[2] * kv, torch.stack(
        [raw.detach(), one.detach(), kv.detach()]
    )


def fit(root, bank, table, head, folder, model, tag, plans, opts):
    dest = folder / tag
    dest.mkdir(exist_ok=True, parents=True)
    resume = dest / "resume.pt"
    weights = dest / "final.safetensors"
    report = dest / "report.json"
    if report.is_file():
        require(
            gd._read(report)["weight"] == gd._digest(weights),
            "published weight changed",
        )
        print("Reused", tag, flush=True)
        return
    net = initialize(root).train().requires_grad_(True)
    config = ARMS[tag]
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=opts.lr, betas=(0.9, 0.97), weight_decay=0.015, fused=True
    )
    history = []
    begin = 0
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        require(state["id"] == folder.name and state["arm"] == tag, "resume mismatch")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        begin = history[-1]["step"]
        del state
    values = torch.zeros(4, dtype=torch.float64, device=bank.device)
    start = last = time.monotonic()
    print(
        tag,
        "starting from step",
        begin,
        "target",
        opts.steps,
        "token slots",
        sum(len(g) * int(bank.seq[g[0], 1]) for _, g in plans),
        flush=True,
    )
    completed = begin
    for step in range(begin, opts.steps):
        if step % opts.interval == 0:
            torch.manual_seed(opts.seed + step)
        _, g = plans[step]
        x, a, r, v, y, e, _ = bank.batch(g, table, "hybrid")
        if step == 0:
            require(v.all().item(), "Readout requires exact-length batches")
        for param in optimizer.param_groups:
            param["lr"] = training.schedule(step, opts.steps, opts.lr)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(x, a, r, v)
        total, rec = losses(p, y, r, v, e, head, step, config)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 0.5, error_if_nonfinite=True
        )
        optimizer.step()
        values[:3] += rec
        values[3] += norm.detach()
        if step == 0 or time.monotonic() - last > 25:
            last = time.monotonic()
            print(
                tag,
                step + 1,
                "/",
                opts.steps,
                "raw/read/kv",
                rec.tolist(),
                "elapsed",
                round(last - start, 1),
                flush=True,
            )
        if (step + 1) % opts.interval == 0 or step + 1 == opts.steps:
            row = dict(
                step=step + 1,
                loss_grad=(values / (step + 1 - completed)).tolist(),
                elapsed=time.monotonic() - last
                if step == 0
                else time.monotonic() - start,
            )
            history.append(row)
            completed = step + 1
            values.zero_()
            start = time.monotonic()
            if completed < opts.steps:
                state = dict(
                    id=folder.name,
                    arm=tag,
                    history=history,
                    model=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                )
                cell.atomic(resume, lambda tmp: torch.save(state, tmp))
                del state
            print(
                tag, "saved", completed, "/", opts.steps, row["loss_grad"], flush=True
            )
    cell.dump_tensors(
        weights,
        {k: v.detach().contiguous().cpu() for k, v in net.state_dict().items()},
        {"id": folder.name, "arm": tag, "steps": str(opts.steps)},
    )
    net.load_state_dict(load_file(str(weights)))
    net.eval()
    score(
        root,
        bank,
        table,
        head,
        folder,
        net,
        tag,
        dict(history=history, weight=gd._digest(weights), plan=sha(plans)),
    )


def score(root, bank, table, head, folder, net, tag, meta):
    dest = folder / tag
    dest.mkdir(exist_ok=True, parents=True)
    for name, q in [("raw", None), ("refined", head.refine)]:
        dev, individual = training.evaluate(net, bank, table, budget=2048, refiner=q)
        meta[name] = dev
        training.show(tag + " " + name, dev)

        def write(tmp):
            with tmp.open("wb") as f:
                np.save(f, individual, allow_pickle=False)

        cell.atomic(dest / (name + ".npy"), write)
    cell.record(dest / "report.json", meta)


def train(args, study, opts):
    root = args.root
    ds = [data(study, k, root, args.batch) for k in ("natural", "joint")] + [
        h5.extra(study, args.batch)
    ]
    h5.protect(h5.development(), ds)
    require(
        [d.key for d in ds] == h5.config(root / h5.VERSION / INITIAL)["source"],
        "Feature mismatch",
    )
    table = load_table(root)
    initial = initialize(root)
    dit = gd._component(study.run_h1.exp, "transformer")
    head = Readout(dit)
    del dit
    gd._release(torch)
    bank = training.Bank(ds, "cuda")
    plans = [
        plan(bank, opts.steps, opts.tokens, opts.seed, more) for more in (False, True)
    ]
    for data_plan in plans:
        for _, g in data_plan:
            require(
                len(set(bank.seq[g, 1])) == 1 and min(bank.seq[g, 1]) > 10, "padding"
            )
        require(
            set(i for _, g in data_plan for i in g).isdisjoint(bank.dev), "dev leak"
        )
    doc = dict(
        version=VERSION,
        base=INITIAL,
        carrier=RELEASE,
        features=bank.datasets,
        seed=opts.seed,
        plans=[sha(p) for p in plans],
        slots=[sum(len(g) * int(bank.seq[g[0], 1]) for _, g in p) for p in plans],
        options=vars(opts),
        variants={k: list(v) for k, v in ARMS.items()},
        runtime=runtime(),
        selection="fixed last step per arm, no image updates",
        code={p.name: gd._digest(p) for p in HERE.glob("moss_*.py")},
    )
    folder = root / VERSION / cell.signature(doc)
    render.record(folder / "manifest.json", doc)
    print("H6_RUN", folder, doc["slots"], flush=True)
    render.record(
        folder / "dev_ids.json", [list(bank.info[i]) for i in bank.splits["dev"]]
    )
    score(
        root,
        bank,
        table,
        head,
        folder,
        initial,
        "H5-ref",
        dict(weight="8b8345d8cbd3b738f4a8d409438042cd75c365029ef3cfe3c9f4124a34265875"),
    )
    for tag, cfg in ARMS.items():
        fit(root, bank, table, head, folder, initial, tag, plans[int(cfg[0] > 0)], opts)
    return folder


def models_for(folder, arms, root):
    out = {}
    ids = {}
    for k in arms:
        if k == "Qwen":
            continue
        net = initialize(root)
        if k != "H5-ref":
            file = folder / k / "final.safetensors"
            weight = gd._digest(file)
            require(
                gd._read(folder / k / "report.json")["weight"] == weight,
                "checkpoint digest",
            )
            net.load_state_dict(load_file(str(file)))
            ids[k] = dict(arm=k, sha=weight, train=folder.name)
        else:
            ids[k] = dict(arm="ctx", train=INITIAL)
        out[k] = net
    return out, ids


def conditions(folder):
    def prep(study, root, arms, rows):
        with gd._stage(torch):
            table = load_table(root)
            nets, ids = models_for(folder, arms, root)
            states = student_conditions(study, nets, table, rows)
            del table, nets
        if "Qwen" in arms:
            with gd._stage(torch):
                targets = teacher_conditions(study, rows)
            for k, y in targets.items():
                states[k]["Qwen"] = y
            ids["Qwen"] = cell.model_spec("teacher")
        return states, ids

    return prep


def bundle(folder, images, ratings):
    dst = Path("/content") / f"H6-dev-{folder.name[:10]}.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for p in folder.glob("**/*"):
                if p.suffix in (".json", ".npy") and p.is_file():
                    z.write(p, Path("training") / p.relative_to(folder))
            for p in (
                images / f"H4-dev-{images.name[:10]}.zip",
                ratings / f"H4-scores-{ratings.name[:10]}.zip",
            ):
                z.write(p, p.name)
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "damaged bundle")

    cell.atomic(dst, write)
    cell.atomic(folder / dst.name, lambda tmp: tmp.write_bytes(dst.read_bytes()))
    print(
        "H6_RESULT",
        dst,
        gd._digest(dst),
        folder.name,
        images.name,
        ratings.name,
        flush=True,
    )


def main(args, extra):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--interval", type=int, default=600)
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=6404)
    opts = p.parse_args(extra)
    study = restore(args.root)
    folder = train(args, study, opts)
    gd._release(torch)
    evaluation = NS(
        split="dev", seeds=[42, 137], arms=["Qwen", "H5-ref", *ARMS], first=0
    )
    images = render.run(study, args.root, evaluation, prepare_fn=conditions(folder))
    gd._release(torch)
    ratings, network = evaluate(args.root, images.name, 16)
    del network
    gd._release(torch)
    bundle(folder, images, ratings)
