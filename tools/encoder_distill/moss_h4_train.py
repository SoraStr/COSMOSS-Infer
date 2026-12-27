"""MOSS H4. Fit three causal decoders on the same natural and synthetic training rows."""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from safetensors.torch import load_file

from moss_h4_data import (
    HERE,
    cell,
    data,
    gd,
    hc,
    lex_info,
    lex_table,
    mc,
    require,
    restore,
    runtime,
)
from moss_h4_model import Config, Decoder, fit_prior, nparams, objective, statistics

VERSION = "h4-carrier-v1"
SUFFIX = [248046, 198, 248045, 74455, 198, 248068, 198]
PREFIX = [248045, 846, 198]


class Bank:
    def __init__(self, datasets, device):
        self.device = device
        self.total = count = sum(sum(d.sizes.values()) for d in datasets)
        size = count * sum(hc.WIDTHS.values()) * 2 / 2**30
        print("H4 bank", count, "tokens, %.2f GiB" % size, flush=True)
        self.x = torch.empty(count, 6144, dtype=torch.bfloat16, device=device)
        self.y = torch.empty(count, 4096, dtype=torch.bfloat16, device=device)
        token = np.empty(count, dtype=np.int64)
        role = np.zeros(count, dtype=np.int64)
        edit = np.zeros(count, dtype=bool)
        train = np.zeros(count, dtype=bool)
        self.seqs = []
        self.info = []
        self.splits = {"train": [], "dev": []}
        self.datasets = {}
        off = 0
        fingerprints = {s: set() for s in self.splits}
        for ds in datasets:
            name = ds.spec["group"]
            self.datasets[name] = ds.key
            for split in self.splits:
                for shard in ds.shards[split]:
                    end = off + shard.total
                    self.x[off:end].copy_(ds._read(hc.STUDENT, shard))
                    self.y[off:end].copy_(ds._read(hc.TEACHER, shard))
                    for i in shard.ids:
                        row = ds.rows[i]
                        n = ds.sizes[i]
                        sl = slice(off, off + n)
                        body, changed = ds.positions[i]
                        ids = ds.inputs[hc.TEACHER][i]
                        require(
                            ids[:3] == PREFIX
                            and ids[-7:] == SUFFIX
                            and body[3:-7].all()
                            and int(body.sum()) == n - 10,
                            "Unexpected body boundary",
                        )
                        require(row["split"] == split, "split mismatch")
                        self.splits[split].append(len(self.seqs))
                        self.seqs.append((off, n))
                        self.info.append(
                            (name, row["language"], row["source"], row["idx"])
                        )
                        fingerprints[split].add(mc._fingerprint(row["prompt"]))
                        token[sl] = ids
                        role[off : off + 3] = [1, 2, 3]
                        role[off + n - 7 : off + n] = range(4, 11)
                        edit[sl] = changed
                        train[sl] = split == "train"
                        off += n
                    require(off == end, "shard size")
                print("Loaded", name, split, off, flush=True)
        require(
            off == count and fingerprints["train"].isdisjoint(fingerprints["dev"]),
            "train/dev overlap",
        )
        self.seq = np.array(self.seqs, dtype="int64")
        self.token, self.role, self.edit, self.train = [
            torch.as_tensor(a, device=device) for a in (token, role, edit, train)
        ]
        self.freq = torch.bincount(self.token[self.train], minlength=250000)
        self.dev = {i: pos for pos, i in enumerate(self.splits["dev"])}

    def plan(self, split, budget, seed=None, exact=False):
        return plan(self.seq[:, 1], self.splits[split], budget, seed, exact)

    def batch(self, members, table, variant):
        start, n = self.seq[members].T
        shift = np.arange(n.max())[None, :]
        ok = shift < n[:, None]
        src = torch.as_tensor(
            np.where(ok, start[:, None] + shift, 0), device=self.device
        )
        valid = torch.as_tensor(ok, device=self.device)
        ids = self.token[src]
        x = None if variant == "lex" else self.x[src]
        anchor = None if variant == "liquid" else table[ids]
        return x, anchor, self.role[src], valid, self.y[src], self.edit[src], ids


def plan(lengths, indices, budget, seed=None, exact=False):
    rng = random.Random(seed)
    order = sorted(indices, key=lambda i: int(lengths[i]))
    if seed is not None and not exact:
        for i in range(0, len(order), 384):
            part = order[i : i + 384]
            rng.shuffle(part)
            order[i : i + 384] = part
    out = []
    group = []
    limit = 0
    for i in order:
        n = int(lengths[i])
        if group and (
            (exact and n != limit) or max(limit, n) * (len(group) + 1) > budget
        ):
            out.append(group)
            group = []
            limit = 0
        group.append(i)
        limit = max(n, limit)
    if group:
        out.append(group)
    if seed is not None:
        rng.shuffle(out)
    return out


def totals(mse, cos, mask, edit, freq):
    items = []
    for used in (
        mask,
        mask & edit,
        mask & (freq == 0),
        mask & (freq <= 5),
        mask & (freq > 5),
    ):
        items.extend([used.sum(-1), (used * mse).sum(-1), (used * cos).sum(-1)])
    return torch.stack(items, -1)


def summary(bank, scores):
    rec = {}
    scores = np.asarray(scores, dtype=np.float64)
    info = np.array([bank.info[i][:3] for i in bank.splits["dev"]])
    need = {}
    for key in ("natural", "joint"):
        mask = info[:, 0] == key
        need[key] = mask
        for lang in ("zh", "en"):
            need[key + "_" + lang] = mask & (info[:, 1] == lang)
        for src in np.unique(info[mask, 2]):
            need[key + "_" + src] = mask & (info[:, 2] == src)
    for name, select in need.items():
        if not select.any():
            continue
        rr = scores[select].sum(0).reshape(-1, 3)
        rec[name] = {"rows": int(select.sum())}
        for key, (n, se, c) in zip(
            ("all", "edit", "unseen", "rare", "freq"), rr, strict=True
        ):
            if n > 0:
                rec[name][key] = dict(
                    n=int(n), rmse=math.sqrt(float(se / n)), cos=float(c / n)
                )
    return rec


@torch.no_grad()
def evaluate(
    net, bank, table, budget=4096, *, baseline=False, prior=False, refiner=None
):
    net.eval()
    values = torch.empty(len(bank.dev), 15, device=bank.device)
    for members in bank.plan("dev", budget, exact=refiner is not None):
        kind = "liquid" if baseline else net.c.variant
        x, a, r, v, y, edit, ids = bank.batch(members, table, kind)
        if baseline:
            p = net(x.flatten(0, 1), None)[0].view(*y.shape)
        else:
            p = net(x, a, r, v, return_prior=prior)
            if prior:
                p = p[1]
        if refiner is not None:
            p, y = refiner(p), refiner(y)
        mse, c = statistics(p, y)
        include = v & (r == 0)
        values[[bank.dev[i] for i in members]] = totals(
            mse, c, include, edit, bank.freq[ids]
        )
    arr = values.cpu().numpy()
    require(np.isfinite(arr).all() and (arr[:, 0] > 0).all(), "Invalid dev evaluation")
    return summary(bank, arr), arr


def metric(dev):
    # Natural text dominates selection. Grouped edits retain a fixed weight.
    return 0.8 * dev["natural"]["all"]["rmse"] + 0.2 * dev["joint"]["edit"]["rmse"]


def show(tag, dev):
    print(
        tag
        + " "
        + " ".join(
            k + "=%.4f" % dev[group][key]["rmse"]
            for k, group, key in [
                ("natural", "natural", "all"),
                ("zh", "natural_zh", "all"),
                ("en", "natural_en", "all"),
                ("rare", "natural", "rare"),
                ("edits", "joint", "edit"),
            ]
        ),
        flush=True,
    )


def schedule(step, count, peak):
    warmup = max(1, int(count * 0.04))
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (
        0.06 + 0.94 * (1 + math.cos(math.pi * (step - warmup) / (count - warmup))) / 2
    )


def fit(root, bank, table, model_cfg, options, seed, prior):
    torch.manual_seed(seed)
    net = Decoder(model_cfg).to(bank.device)
    missing = net.load_state_dict(prior, strict=False)
    require(
        not missing.unexpected_keys and set(dict(net.named_buffers())) == set(prior),
        "Incompatible prior",
    )
    tag = model_cfg.variant
    folder = root / tag
    folder.mkdir(parents=True, exist_ok=True)
    optim = torch.optim.AdamW(
        net.parameters(),
        lr=options.lr,
        betas=(0.9, 0.97),
        weight_decay=0.03,
        fused=bank.device == "cuda",
    )
    state = folder / "resume.pt"
    weights = folder / "best.safetensors"
    history = []
    best = math.inf
    best_epoch = -1
    best_model, best_rows = None, None
    if state.exists():
        ck = torch.load(state, map_location="cpu", weights_only=True)
        require(
            ck["run"] == root.name and ck["variant"] == tag,
            "resume mismatch",
        )
        best_model, best_rows = ck["best_model"], ck["best_rows"]
        history = ck["history"]
        best = ck["best"]
        best_epoch = ck["best_epoch"]
        net.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        del ck
    print(
        "H4",
        tag,
        nparams(net),
        "parameters, from epoch",
        len(history),
        "to",
        options.epochs,
        flush=True,
    )
    plans = [
        bank.plan("train", options.tokens, seed + epoch)
        for epoch in range(options.epochs)
    ]
    count = sum(map(len, plans))
    step = sum(map(len, plans[: len(history)]))
    for epoch in range(len(history), options.epochs):
        plan_e = plans[epoch]
        start = last = time.monotonic()
        torch.manual_seed(seed + 100 + epoch)
        net.train()
        stats = torch.zeros(2, dtype=torch.float64, device=bank.device)
        for b, members in enumerate(plan_e):
            lr = schedule(step, count, options.lr)
            for g in optim.param_groups:
                g["lr"] = lr
            x, a, r, v, y, edit, _ = bank.batch(members, table, tag)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=bank.device == "cuda"
            ):
                p = net(x, a, r, v)
            loss = objective(p, y, v, r, edit)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optim.step()
            step += 1
            stats += torch.stack([loss.detach(), norm.detach()]).double()
            if step == 1 or time.monotonic() - last > 25:
                last = time.monotonic()
                print(
                    tag,
                    epoch + 1,
                    b + 1,
                    "/",
                    len(plan_e),
                    "loss",
                    round(float(loss.detach()), 5),
                    "step",
                    step,
                    flush=True,
                )
        dev, individual = evaluate(net, bank, table)
        score = metric(dev)
        elapsed = time.monotonic() - start
        row = dict(
            epoch=epoch + 1,
            steps=step,
            epoch_steps=len(plan_e),
            objective=float(stats[0]) / len(plan_e),
            grad=float(stats[1]) / len(plan_e),
            lr=lr,
            seconds=elapsed,
            dev=dev,
            score=score,
        )
        history.append(row)
        if score < best:
            best = score
            best_epoch = epoch + 1
            best_model = {
                k: t.detach().cpu().contiguous().clone()
                for k, t in net.state_dict().items()
            }
            best_rows = torch.from_numpy(individual.copy())
        show(
            f"{tag} {epoch + 1}/{options.epochs} {elapsed:.1f}s obj={row['objective']:.4f} best={best_epoch}",
            dev,
        )
        cell.record(folder / "curve.json", history)
        if (epoch + 1) % options.interval == 0 or epoch + 1 == options.epochs:
            ck = dict(
                run=root.name,
                variant=tag,
                history=history,
                best=best,
                best_epoch=best_epoch,
                model=net.state_dict(),
                optim=optim.state_dict(),
                best_model=best_model,
                best_rows=best_rows,
            )
            cell.atomic(state, lambda tmp: torch.save(ck, tmp))
    require(best_epoch > 0 and best_model is not None, "no checkpoint")
    if not (folder / "report.json").exists():
        cell.dump_tensors(
            weights, best_model, dict(run=root.name, arm=tag, epoch=str(best_epoch))
        )

        def write(tmp):
            with tmp.open("wb") as f:
                np.save(f, best_rows.numpy(), allow_pickle=False)

        cell.atomic(folder / "dev.npy", write)
    else:
        require(
            gd._read(folder / "report.json")["sha"] == gd._digest(weights),
            "published weight changed",
        )
    net.load_state_dict(load_file(str(weights)))
    report = dict(
        cfg=asdict(model_cfg),
        best_epoch=best_epoch,
        best=best,
        dev=history[best_epoch - 1]["dev"],
        steps=step,
        params=nparams(net),
        participating_params=sum(
            p.numel()
            for k, p in net.named_parameters()
            if not (
                (tag == "liquid" and k.startswith(("fixed.", "gate.")))
                or (tag == "lex" and k.startswith(("student.", "taps")))
            )
        ),
        sha=gd._digest(weights),
    )
    rep, arr = evaluate(net, bank, table)
    require(abs(metric(rep) - best) < 1e-5, "best model reload mismatch")
    np.testing.assert_allclose(
        arr, np.load(folder / "dev.npy", allow_pickle=False), atol=2e-5, rtol=2e-5
    )
    cell.record(folder / "report.json", report)
    return report


def main(args, extra):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--seed", type=int, default=4042)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--lr", type=float, default=0.00065)
    p.add_argument("--interval", type=int, default=4)
    p.add_argument(
        "--variants",
        nargs="+",
        choices=["hybrid", "liquid", "lex"],
        default=["hybrid", "liquid", "lex"],
    )
    p.add_argument("--depth", type=int, default=3)
    opts = p.parse_args(extra)
    study = restore(args.root)
    datasets = [data(study, g, args.root, args.batch) for g in ("natural", "joint")]
    bank = Bank(datasets, "cuda")
    del datasets
    table = lex_table(study).cuda() if set(opts.variants) != {"liquid"} else None
    if table is not None:
        require(bank.token.max().item() < len(table), "Uncovered vocabulary")
    base, base_info = study.run_h1._best()
    model_cfgs = [Config(variant=v, depth=opts.depth) for v in opts.variants]
    ident = dict(
        version=VERSION,
        options=vars(opts),
        models=[asdict(c) for c in model_cfgs],
        features=bank.datasets,
        lex=lex_info(study)[1] if table is not None else None,
        runtime=runtime(),
        h1=base_info["weights"],
        criterion="0.8*natural_all_rmse + 0.2*joint_edit_rmse",
        code={
            f.name: gd._digest(f)
            for f in HERE.glob("moss_h4*.py")
            if f.stem in ("moss_h4_model", "moss_h4_data", "moss_h4_train")
        },
    )
    root = args.root / VERSION / cell.signature(ident)
    root.mkdir(exist_ok=True, parents=True)
    if (root / "manifest.json").exists():
        require(gd._read(root / "manifest.json") == ident, "Run collision")
    cell.record(root / "manifest.json", ident)
    print("H4_RUN", root, flush=True)
    cell.record(root / "dev_ids.json", [bank.info[i] for i in bank.splits["dev"]])
    prior_net = Decoder(model_cfgs[0]).cuda()
    stats = fit_prior(prior_net, bank.y, bank.role, bank.token, table, bank.train)
    print("H4 prior", stats, flush=True)
    cell.record(root / "stats.json", stats)
    prior = {k: v.detach().clone() for k, v in prior_net.named_buffers()}
    baselines = {}
    for name, net in [("H1-A", base), ("prior", prior_net)]:
        dev, arr = evaluate(
            net, bank, table, baseline=name == "H1-A", prior=name == "prior"
        )
        baselines[name] = dev
        show(name, dev)
        np.save(root / (name + ".npy"), arr, allow_pickle=False)
    require(
        abs(
            baselines["H1-A"]["natural"]["all"]["rmse"]
            - base_info["scores"]["token_rmse"]
        )
        < 0.015,
        "Historical baseline drifted",
    )
    cell.record(root / "baselines.json", baselines)
    del base, prior_net
    for cfg in model_cfgs:
        rep = fit(root, bank, table, cfg, opts, opts.seed, prior)
        print("H4_BEST", cfg.variant, rep["best_epoch"], rep["sha"], flush=True)

    def archive(target):
        with ZipFile(target, "w", compression=ZIP_DEFLATED) as z:
            for f in sorted(root.glob("**/*")):
                if f.suffix in (".json", ".npy") and f.is_file():
                    z.write(f, f.relative_to(root))

    target = Path("/content") / f"H4-train-{root.name[:10]}.zip"
    cell.atomic(target, archive)
    cell.atomic(root / target.name, lambda tmp: tmp.write_bytes(target.read_bytes()))
    print("H4_RESULT", target, gd._digest(target), flush=True)
