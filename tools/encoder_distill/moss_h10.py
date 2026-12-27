"""H10 COMB-SEFT loss ablation on the frozen H6-key interface."""

from __future__ import annotations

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
from moss_h4_model import nparams
from moss_h4_render import checks, record, run, tensor_sha
from moss_h4_score import evaluate
from moss_h8 import RELEASE
from moss_h9 import base as h9_base
from moss_h9 import batch as h9_batch
from moss_h9_grid import grid
from moss_h9_model import label_loss
from moss_h10_model import TAGS, Controller
from moss_ops4_grid import roster
from moss_ops4_probe import differences

STEPS = 384
SEEDS = [9511]
ARMS = ["Qwen", "H6-key", *TAGS]
WEIGHT = "6dead6083959b3457304b3c5bec7dc23e0708789644e00eeac445343f33e9d8e"


def normalized_mse(a, b):
    return (a - b).square().mean() / b.square().mean().clamp_min(1e-6)


def comb_seft_loss(pred, target, read, mode):
    """Match four-corner operation responses and split shared vs scene-specific signal."""
    dp = differences(pred.float().flatten(1))
    dt = differences(target.float().flatten(1))
    losses = {}
    if mode in ("raw", "joint"):
        losses["raw_edge"] = normalized_mse(dp[:4], dt[:4])
        losses["raw_mixed"] = normalized_mse(dp[4], dt[4])
        losses["raw_common"] = normalized_mse(dp[:4].mean(0), dt[:4].mean(0))
        losses["raw_center"] = normalized_mse(
            dp[:4] - dp[:4].mean(0), dt[:4] - dt[:4].mean(0)
        )
    if mode in ("ref", "joint"):
        rp = read.refine(pred)
        rt = read.refine(target)
        dr = differences(rp.float().flatten(1))
        tr = differences(rt.float().flatten(1))
        losses["ref_edge"] = normalized_mse(dr[:4], tr[:4])
        losses["ref_mixed"] = normalized_mse(dr[4], tr[4])
        losses["ref_common"] = normalized_mse(dr[:4].mean(0), tr[:4].mean(0))
        losses["ref_center"] = normalized_mse(
            dr[:4] - dr[:4].mean(0), tr[:4] - tr[:4].mean(0)
        )
    if not losses:
        return pred.new_zeros(()), {}
    # The centered term is the SEFT-specific response. Interaction is the COMB term.
    total = pred.new_zeros(())
    if mode in ("raw", "joint"):
        total = total + 0.35 * losses["raw_edge"] + 0.25 * losses["raw_mixed"]
        total = total + 0.20 * losses["raw_common"] + 0.20 * losses["raw_center"]
    if mode in ("ref", "joint"):
        total = total + 0.35 * losses["ref_edge"] + 0.25 * losses["ref_mixed"]
        total = total + 0.20 * losses["ref_common"] + 0.20 * losses["ref_center"]
    return total, {k: float(v.detach()) for k, v in losses.items()}


@torch.no_grad()
def load_h6_bank(study, root, rows):
    # Reuses the signed H9 feature construction but never loads H9 weights.
    return h9_base(study, root, rows)


def make_batches(bank, rows, targets):
    for i in range(0, len(rows), 4):
        q = rows[i : i + 4]
        yield h9_batch(bank, q), torch.stack([targets[r["id"]] for r in q]).cuda()


def train(folder, tag, batches, read, plan):
    torch.manual_seed(716)
    net = Controller(tag).cuda()
    dest = folder / tag
    dest.mkdir(exist_ok=True, parents=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    resume, weights, info = (
        dest / "resume.pt",
        dest / "final.safetensors",
        dest / "train.json",
    )
    history, start = [], 0
    if info.exists():
        require(gd._read(info)["sha"] == gd._digest(weights), "changed weights")
        net.load_state_dict(load_file(str(weights)))
        return net.eval()
    if resume.exists():
        ck = torch.load(resume, weights_only=True, map_location="cpu")
        require(ck["id"] == folder.name and ck["tag"] == tag, "resume mismatch")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        history, start = ck["history"], ck["step"]
    accum = torch.zeros(6, device="cuda")
    mode = {"H10-0": None, "H10-raw": "raw", "H10-ref": "ref", "H10-joint": "joint"}[
        tag
    ]
    for step in range(start, STEPS):
        inputs, target = batches[plan[step]]
        _, _, _, role, lab = inputs
        opt.param_groups[0]["lr"] = b.h6.training.schedule(step, STEPS, 0.001)
        opt.zero_grad(set_to_none=True)
        p, z = net(*inputs[:3])
        base_loss, rec = b.h6.losses(
            p, target, role, role >= 0, role < 0, read, step, (0, 1.0, 1.0)
        )
        aux = label_loss(z, lab)
        op_loss, terms = (
            comb_seft_loss(p, target, read, mode) if mode else (p.new_zeros(()), {})
        )
        total = base_loss + 0.1 * aux + (0.35 * op_loss if mode else 0.0)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        accum[:3] += rec
        accum[3] += aux.detach()
        accum[4] += op_loss.detach()
        accum[5] += total.detach()
        if (step + 1) % 96 == 0:
            row = {"step": step + 1, "loss": (accum / 96).tolist(), "mode": mode}
            history.append(row)
            accum.zero_()
            print("H10", tag, row, flush=True)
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
        {k: v.cpu().contiguous() for k, v in net.state_dict().items()},
        {"id": folder.name, "tag": tag},
    )
    cell.record(
        info,
        {
            "id": folder.name,
            "tag": tag,
            "steps": STEPS,
            "mode": mode,
            "history": history,
            "params": nparams(net),
            "sha": gd._digest(weights),
        },
    )
    net.load_state_dict(load_file(str(weights)))
    return net.eval()


@torch.no_grad()
def diagnostic(net, inputs, target, read):
    _, base, _, _, _ = inputs
    y, z = net(*inputs[:3])
    item = {"raw": [], "refiner": []}
    for u, v, out in [
        (y, target, item["raw"]),
        (read.refine(y), read.refine(target), item["refiner"]),
    ]:
        d = differences(u.float().flatten(1))
        t = differences(v.float().flatten(1))
        out.extend(
            torch.stack([d.square().mean(1), (d - t).square().mean(1)], 1)
            .cpu()
            .tolist()
        )
    return y.bfloat16(), item


def main(args, extra):
    require(not extra, "unexpected args")
    study = restore(args.root)
    tr, dev = grid(True), grid(False)
    checks(dev, study, args.root)
    proto = gd._read(HERE / "h9protocol.json")
    require(sha(dev) == proto["dev"] and sha(tr) == proto["train"], "grid")
    from moss_h4_prompts import prompts

    seen = {
        mc._fingerprint(r["prompt"])
        for r in dev + b.benchmark.heldout() + prompts("test")
    }
    seen.update(mc._fingerprint(p) for r in roster() for p in r["variants"].values())
    require(seen.isdisjoint(mc._fingerprint(r["prompt"]) for r in tr), "overlap")
    rng = random.Random(713)
    ix = list(range(len(tr) // 4))
    plan = functools.reduce(
        operator.iadd, [rng.sample(ix, len(ix)) for _ in range(2)], []
    )
    spec = {
        "version": "h10-v1",
        "base": RELEASE,
        "weight": WEIGHT,
        "train": sha(tr),
        "dev": sha(dev),
        "plan": sha(plan),
        "steps": STEPS,
        "seeds": SEEDS,
        "runtime": runtime(),
        "code": {p.name: gd._digest(p) for p in HERE.glob("moss_h10*.py")},
        "protocol": gd._read(HERE / "h10protocol.json")["sha"],
    }
    folder = args.root / spec["version"] / cell.signature(spec)
    folder.mkdir(exist_ok=True, parents=True)
    record(folder / "manifest.json", spec)
    require(
        torch.equal(
            negative(args.root),
            load_file(
                str(
                    args.root / "liquid-release-v1" / b.h6.RELEASE / "empty.safetensors"
                )
            )["text"],
        ),
        "empty",
    )
    print("H10 frozen", folder.name, "train", len(tr), "dev", len(dev), flush=True)
    bank = load_h6_bank(study, args.root, tr + dev)
    gd._release(torch)
    targets = teacher_conditions(study, tr + dev)
    gd._release(torch)
    h6_dev = [bank[r["id"]][1].cpu().contiguous() for r in dev]
    trainset = list(make_batches(bank, tr, targets))
    devset = list(make_batches(bank, dev, targets))
    del bank, targets
    dit = gd._component(study.run_h1.exp, "transformer")
    read = b.h6.Readout(dit)
    del dit
    gd._release(torch)
    states = {
        r["id"]: {
            "Qwen": devset[i // 4][1][i % 4].cpu().contiguous(),
            "H6-key": h6_dev[i],
        }
        for i, r in enumerate(dev)
    }
    labels = {
        "Qwen": cell.model_spec("teacher"),
        "H6-key": {"encoder": RELEASE, "weight": WEIGHT, "base": RELEASE},
    }
    results = {}
    for tag in TAGS:
        net = train(folder, tag, trainset, read, plan)
        labels[tag] = {
            "run": folder.name,
            "base": RELEASE,
            "weight": gd._digest(folder / tag / "final.safetensors"),
        }
        results[tag] = []
        for i, (inputs, tgt) in enumerate(devset):
            y, item = diagnostic(net, inputs, tgt, read)
            for j in range(4):
                states[dev[4 * i + j]["id"]][tag] = y[j].cpu().contiguous()
            results[tag].append(item)
    del read, trainset, devset, net
    gd._release(torch)
    diag = {
        "id": folder.name,
        "config": spec,
        "train": {t: gd._read(folder / t / "train.json") for t in TAGS},
        "results": results,
        "conditions": {
            k: {a: tensor_sha(y) for a, y in v.items()} for k, v in states.items()
        },
    }
    cell.record(folder / "diag.json", diag)
    cell.record(Path("/content/H10-diag.json"), diag)
    print("H10 trained", gd._digest(folder / "diag.json"), flush=True)
    opts = NS(split="dev", seeds=SEEDS, arms=ARMS, first=0)
    imgs = run(
        study,
        args.root,
        opts,
        prepare_fn=lambda *unused: (states, labels),
        prompt_fn=lambda _: dev,
    )
    gd._release(torch)
    scores, judge_net = evaluate(args.root, imgs.name, 16)
    counts = extra_counts_h10(imgs, scores, judge_net)
    dest = Path("/content/H10-pilot.zip")

    def package(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            z.write(folder / "diag.json", "diag.json")
            z.write(counts, "extra.json")
            for tag in TAGS:
                z.write(folder / tag / "final.safetensors", tag + ".safetensors")
            for p in (
                imgs / f"H4-dev-{imgs.name[:10]}.zip",
                scores / f"H4-scores-{scores.name[:10]}.zip",
            ):
                z.write(p, p.name)

    cell.atomic(dest, package)
    cell.atomic(folder / dest.name, lambda p: p.write_bytes(dest.read_bytes()))
    print("H10_RESULT", gd._digest(dest), imgs.name, scores.name, flush=True)


def extra_counts_h10(imgs, scores, net):
    import random

    from moss_h4_render import jobs
    from moss_h4_score import Judge, judge

    dest = scores / "extra.json"
    saved = gd._read(dest) if dest.exists() else {}
    tasks = [[], []]
    items = grid(False)
    lookup = {r["id"]: r for r in items}
    for k, _tag, _, _ in jobs(items, ARMS, SEEDS):
        rid = k.split("_")[0]
        a, b = lookup[rid]["objects"]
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
        for start in range(0, len(pending), 32):
            batch = pending[start : start + 32]
            ans = net.batch([(p, t) for _, _, p, t in batch], ocr=bool(mode))
            for (k, name, _, _), value in zip(batch, ans, strict=True):
                saved[k][name] = value
            if start % 128 == 0 or start + 32 >= len(pending):
                cell.record(dest, saved)
                print(
                    "FREE" if mode else "ROWS",
                    min(start + 32, len(pending)),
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
