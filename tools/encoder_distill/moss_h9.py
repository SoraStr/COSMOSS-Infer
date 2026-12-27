"""H9 pilot on fixed H6 features. The student inference interface never receives teacher tensors."""

import functools
import operator
import random
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from safetensors.torch import load_file

import moss_h6b as b
from moss_h4_data import HERE, cell, gd, mc, require, restore, runtime, sha
from moss_h4_infer import negative, teacher_conditions
from moss_h4_model import nparams, role_ids
from moss_h4_render import checks, record, run, tensor_sha
from moss_h4_score import evaluate
from moss_h8 import RELEASE
from moss_h9_grid import grid, spans
from moss_h9_model import TAGS, Controller, label_loss
from moss_ops4_grid import roster
from moss_ops4_probe import differences

STEPS = 384
SEEDS = [9511]
ARMS = ["Qwen", "H6-key", *TAGS]


@torch.no_grad()
def base(study, root, rows):
    dst = root / "liquid-release-v1" / RELEASE
    cfg = gd._read(dst / "release.json")
    require(
        cell.signature(cfg["identity"]) == RELEASE
        and gd._digest(dst / "decoder.safetensors")
        == cfg["files"]["decoder.safetensors"]
        == b.CHECKPOINT,
        "H6 checkpoint",
    )
    model = b.Decoder(b.Config(**cfg["identity"]["cfg"]))
    model.load_state_dict(load_file(str(dst / "decoder.safetensors")))
    model.requires_grad_(False).eval().cuda()
    table = b.h6.load_table(root)
    ctx = study.ctx
    exp = study.run_h1.exp
    enc = ctx.load_encoder("liquid230")
    bank = {}
    hidden = []
    handle = model.norm.register_forward_hook(
        lambda m, args, y: hidden.append(y.detach())
    )
    try:
        with exp.mf._capture(enc) as taps:
            for i, r in enumerate(rows):
                text = ctx.moss_text(r["prompt"])
                ids, offsets = ctx.tokenize(exp.grid, "teacher", text)
                x = exp.mf._encode(
                    ctx, enc, taps, study.run_h1.cache.tokenizer, exp.grid, text
                ).cuda()
                role = role_ids(len(ids), "cuda")
                out = model(
                    x[None], table[torch.tensor(ids, device="cuda")][None], role[None]
                )[0]
                require(
                    len(hidden) == 1 and torch.isfinite(out).all().item(), "H6 forward"
                )
                labels = torch.tensor(spans(r, offsets, len(ctx.PREFIX)), device="cuda")
                bank[r["id"]] = (
                    hidden.pop()[0],
                    out,
                    model.magnitude[role],
                    role,
                    labels,
                )
                if (i + 1) % 128 == 0:
                    print("H9 Liquid", i + 1, "/", len(rows), flush=True)
    finally:
        handle.remove()
    return bank


def batch(bank, quad):
    return tuple(
        torch.stack(x) for x in zip(*(bank[r["id"]] for r in quad), strict=True)
    )


def apply(model, inputs, swap=False):
    h, y, s, _, labels = inputs
    oracle = None
    if model.tag == "H9-B":
        oracle = labels
        if swap:
            oracle = oracle.clone()
            select = oracle[..., 0] == 1
            oracle[..., 2] = torch.where(select, 3 - oracle[..., 2], oracle[..., 2])
    elif swap:
        raise ValueError("oracle-only")
    return model(h, y, s, oracle)


def train(folder, tag, batches, head, plan):
    torch.manual_seed(716)
    net = Controller(tag).cuda()
    dest = folder / tag
    dest.mkdir(exist_ok=True, parents=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    resume = dest / "resume.pt"
    weights = dest / "final.safetensors"
    info = dest / "train.json"
    history = []
    start = 0
    if info.exists():
        require(gd._read(info)["sha"] == gd._digest(weights), "changed weights")
        net.load_state_dict(load_file(str(weights)))
        return net.eval()
    if resume.exists():
        ck = torch.load(resume, weights_only=True, map_location="cpu")
        require(ck["id"] == folder.name and ck["tag"] == tag, "resume mismatch")
        start = ck["step"]
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        history = ck["history"]
    accum = torch.zeros(4, device="cuda")
    for step in range(start, STEPS):
        inputs, target = batches[plan[step]]
        _, _, _, role, lab = inputs
        opt.param_groups[0]["lr"] = b.h6.training.schedule(step, STEPS, 0.001)
        opt.zero_grad(set_to_none=True)
        p, z = apply(net, inputs)
        loss, rec = b.h6.losses(
            p, target, role, role >= 0, role < 0, head, step, (0, 1.0, 1.0)
        )
        aux = label_loss(z, lab)
        (loss + 0.1 * aux).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        accum[:3] += rec
        accum[3] += aux.detach()
        if (step + 1) % 96 == 0:
            history.append({"step": step + 1, "loss": (accum / 96).tolist()})
            accum.zero_()
            print("H9", tag, history[-1], flush=True)
            cell.atomic(
                resume,
                lambda p, step=step: torch.save(
                    {
                        "id": folder.name,
                        "tag": tag,
                        "net": net.state_dict(),
                        "opt": opt.state_dict(),
                        "step": step + 1,
                        "history": history,
                    },
                    p,
                ),
            )
    cell.dump_tensors(
        weights,
        {k: t.cpu().contiguous() for k, t in net.state_dict().items()},
        {"id": folder.name, "tag": tag},
    )
    cell.record(
        info,
        {
            "id": folder.name,
            "tag": tag,
            "steps": STEPS,
            "history": history,
            "params": nparams(net),
            "sha": gd._digest(weights),
        },
    )
    net.load_state_dict(load_file(str(weights)))
    return net.eval()


@torch.no_grad()
def diagnostic(net, inputs, tgt, read):
    _, base, _, _, lab = inputs
    y, z = apply(net, inputs) if net is not None else (base, None)
    item = {}
    if z is not None:
        item["parse"] = []
        for j, p in enumerate(z.split((3, 2, 2), -1)):
            mask = lab[..., 1] == 1 if j == 2 else lab[..., 0] >= 0
            truth = lab[..., j] - int(j == 2)
            item["parse"].append(
                [int(((p.argmax(-1) == truth) & mask).sum()), int(mask.sum())]
            )

    def effect(u, v):
        d = differences(u.flatten(1).float())
        q = differences(v.flatten(1).float())
        return (
            torch.stack([q.square().mean(1), (q - d).square().mean(1)], 1)
            .cpu()
            .tolist()
        )

    y = y.bfloat16()
    item["raw"] = effect(y, tgt)
    item["refiner"] = effect(read.refine(y), read.refine(tgt))
    if net is not None and net.tag == "H9-B":
        other = apply(net, inputs, swap=True)[0].bfloat16().float()
        u = y.float()
        a = other - u
        delta = u[[2, 3, 0, 1]] - u
        item["oracle_A"] = [float(v.square().mean()) for v in (delta, a, a - delta)]
    return y, item


def main(args, extra):
    require(not extra, "unexpected args")
    study = restore(args.root)
    tr, dev = grid(True), grid(False)
    checks(dev, study, args.root)
    require(
        sha(dev) == gd._read(HERE / "h9protocol.json")["dev"]
        and sha(tr) == gd._read(HERE / "h9protocol.json")["train"],
        "pilot grid changed",
    )
    from moss_h4_prompts import prompts

    seen = {
        mc._fingerprint(r["prompt"])
        for r in dev + b.benchmark.heldout() + prompts("test")
    }
    seen.update(mc._fingerprint(p) for r in roster() for p in r["variants"].values())
    require(seen.isdisjoint(mc._fingerprint(r["prompt"]) for r in tr), "overlap")
    ix = list(range(len(tr) // 4))
    rng = random.Random(713)
    plan = functools.reduce(
        operator.iadd, [rng.sample(ix, len(ix)) for _ in range(2)], []
    )
    require(len(plan) == STEPS, "plan")
    spec = {
        "version": "h9-v1",
        "code": {p.name: gd._digest(p) for p in HERE.glob("moss_*.py")},
        "protocol": gd._read(HERE / "h9protocol.json")["sha"],
        "base": RELEASE,
        "weight": b.CHECKPOINT,
        "train": sha(tr),
        "dev": sha(dev),
        "plan": sha(plan),
        "steps": STEPS,
        "runtime": runtime(),
        "seeds": SEEDS,
    }
    folder = args.root / spec["version"] / cell.signature(spec)
    folder.mkdir(exist_ok=True, parents=True)
    record(folder / "manifest.json", spec)
    if not torch.equal(
        negative(args.root),
        load_file(
            str(args.root / "liquid-release-v1" / b.h6.RELEASE / "empty.safetensors")
        )["text"],
    ):
        raise ValueError("empty condition")
    print("H9 frozen", folder.name, "train", len(tr), "dev", len(dev), flush=True)
    bank = base(study, args.root, tr + dev)
    gd._release(torch)
    print("H9 reference", flush=True)
    targets = teacher_conditions(study, tr + dev)
    gd._release(torch)

    def batches(rows, bank, targets):
        for i in range(0, len(rows), 4):
            q = rows[i : i + 4]
            yield batch(bank, q), torch.stack([targets[r["id"]] for r in q]).cuda()

    trainset = list(batches(tr, bank, targets))
    devset = list(batches(dev, bank, targets))
    del bank, targets
    dit = gd._component(study.run_h1.exp, "transformer")
    read = b.h6.Readout(dit)
    del dit
    gd._release(torch)
    states = {
        r["id"]: {"Qwen": devset[i // 4][1][i % 4].cpu().contiguous()}
        for i, r in enumerate(dev)
    }
    results = {}
    labels = {"Qwen": cell.model_spec("teacher")}
    for tag in ARMS[1:]:
        net = None if tag == b.ARM else train(folder, tag, trainset, read, plan)
        labels[tag] = {
            "run": folder.name,
            "base": RELEASE,
            "weight": b.CHECKPOINT
            if net is None
            else gd._digest(folder / tag / "final.safetensors"),
        }
        results[tag] = []
        for i, (inputs, tgt) in enumerate(devset):
            y, item = diagnostic(net, inputs, tgt, read)
            for j in range(4):
                states[dev[4 * i + j]["id"]][tag] = y[j].cpu().contiguous()
            results[tag].append(item)
    del read, trainset, devset, net
    gd._release(torch)
    require(
        all(torch.isfinite(y).all() for z in states.values() for y in z.values()),
        "nonfinite",
    )
    diag = {
        "id": folder.name,
        "config": spec,
        "results": results,
        "train": {t: gd._read(folder / t / "train.json") for t in TAGS},
        "conditions": {
            k: {a: tensor_sha(y) for a, y in v.items()} for k, v in states.items()
        },
    }
    cell.record(folder / "diag.json", diag)
    cell.record(Path("/content/H9-diag.json"), diag)
    print("H9 trained", gd._digest(folder / "diag.json"), flush=True)
    opts = NS(split="dev", seeds=SEEDS, arms=ARMS, first=0)
    imgs = run(
        study,
        args.root,
        opts,
        prepare_fn=lambda *unused: (states, labels),
        prompt_fn=lambda _: dev,
    )
    gd._release(torch)
    scores, net = evaluate(args.root, imgs.name, 16)
    counts = extra_counts(imgs, scores, net)
    dest = Path("/content/H9-pilot.zip")

    def package(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            z.write(folder / "diag.json", "diag.json")
            z.write(counts, "extra.json")
            for a in TAGS:
                z.write(folder / a / "final.safetensors", a + ".safetensors")
            for p in (
                imgs / f"H4-dev-{imgs.name[:10]}.zip",
                scores / f"H4-scores-{scores.name[:10]}.zip",
            ):
                z.write(p, p.name)
        with ZipFile(tmp) as z:
            require(not z.testzip(), "damaged archive")

    cell.atomic(dest, package)
    cell.atomic(folder / dest.name, lambda tmp: tmp.write_bytes(dest.read_bytes()))
    print("H9_RESULT", gd._digest(dest), imgs.name, scores.name, flush=True)


def extra_counts(imgs, scores, net):
    import random

    from moss_h4_render import jobs
    from moss_h4_score import Judge, judge

    dest = scores / "extra.json"
    saved = gd._read(dest) if dest.exists() else {}
    tasks = [[], []]
    items = grid(False)
    lookup = {r["id"]: r for r in items}
    for k, tag, _, _ in jobs(items, ARMS, SEEDS):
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
        len(saved) == len(ARMS) * len(items) * len(SEEDS)
        and all(set(r) == {"0", "1", "order"} for r in saved.values()),
        "missing extra",
    )
    return dest
