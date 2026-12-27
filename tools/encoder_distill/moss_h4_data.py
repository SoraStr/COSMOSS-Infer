"""H4 feature bank. The dictionary queries use a fixed prefix, never evaluation texts."""

import json
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from safetensors.torch import load_file

import moss_h23_data as old
from moss_h23_backend import ieee
from moss_h23_data import cell, gd, hc, hp, hq, mc, require, sha

HERE = Path(__file__).resolve().parent
LOCAL = Path("/content/moss-h4-features")
ROOT = Path("/content/drive/MyDrive/moss-distill")
CORPUS = "23dca6cd6024b5d45614de0e6cafa5f0d7da5760a79102095ca1e7263898d92c"


def progress(items, desc="", **kw):
    start = last = time.monotonic()
    print(f"{desc} · {len(items)}", flush=True)
    for i, item in enumerate(items, 1):
        yield item
        if i in (1, len(items)) or time.monotonic() - last > 15:
            last = time.monotonic()
            print(f"{desc} {i}/{len(items)} · {last - start:.1f}s", flush=True)


def runtime():
    return dict(
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        **{
            k: version(k)
            for k in ("transformers", "diffusers", "safetensors", "tokenizers")
        },
    )


def restore(root=ROOT):
    require(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "CUDA + BF16 required",
    )
    print(
        "H4",
        runtime(),
        "free %.2f GiB" % (torch.cuda.mem_get_info()[0] / 2**30),
        flush=True,
    )
    hist = json.loads((HERE / "historical.json").read_bytes())
    study = old.restore(root, hist)
    require(study.run_h1.cfg["source"] == CORPUS, "H1 corpus changed")
    old.activate(study)
    study.ctx.tqdm = progress
    return study


def natural(root):
    paths = [
        p.parent / "corpus.jsonl"
        for p in (root / "h1a-corpus").glob("*/manifest.json")
        if gd._read(p).get("corpus_sha256") == CORPUS
    ]
    require(paths and gd._digest(paths[0]) == CORPUS, "H1-A corpus missing or modified")
    with paths[0].open(encoding="utf-8") as stream:
        rows = [
            dict(r, idx=i)
            for i, line in enumerate(stream)
            if (r := json.loads(line))["split"] in ("train", "dev")
        ]
    require(
        len(rows) == 32836 and sum(r["split"] == "dev" for r in rows) == 1626,
        "Unexpected corpus size",
    )
    return rows


def joint(cfg):
    p = hp._generate(dict(per_cell=dict(train=256, dev=48), seed=42), set())
    q = hq._generate(
        dict(train=64, dev=12), 42, {mc._fingerprint(r["prompt"]) for r in p}
    )
    for k, rows in [("pairs", p), ("quads", q)]:
        require(
            mc._sha("".join(mc._json(r) + "\n" for r in rows).encode())
            == cfg["source"][k],
            k + " source changed",
        )
    return [dict(r, idx=i) for i, r in enumerate(p + q)]


class Features(hc.Features):
    def __init__(self, study, rows, group, batch=16, base=LOCAL):
        self.ctx, self.exp = ctx, exp = study.ctx, study.run_h1.exp
        self.tokenizer = study.run_h1.cache.tokenizer
        self.limit, self.liquid_batch = batch, 1
        self.rows = rows
        self.inputs = {k: [] for k in hc.WIDTHS}
        self.positions, self.sizes, self.links = {}, {}, []
        self.groups = {s: defaultdict(list) for s in ("train", "dev")}
        for i, r in enumerate(progress(rows, desc=group + " 双分词")):
            require(r["split"] in self.groups, "test rows are not permitted")
            text = ctx.moss_text(r["prompt"])
            target, offsets = ctx.tokenize(exp.grid, hc.TEACHER, text)
            ids, src = ctx.tokenize(self.tokenizer, hc.STUDENT, text)
            self.inputs[hc.TEACHER].append(target)
            self.inputs[hc.STUDENT].append(ids)
            self.links.append(ctx.token_links(text, offsets, src))
            lo, hi = len(ctx.PREFIX), len(text) - len(ctx.SUFFIX)
            body = np.array([max(lo, a) < min(hi, b) for a, b in offsets], bool)
            edits = r.get("spans", []) or (
                [r["span"]] if r.get("span") is not None else []
            )
            changed = np.zeros(len(body), bool)
            for left, right in edits:
                changed |= np.array(
                    [max(lo + left, a) < min(lo + right, b) for a, b in offsets], bool
                )
            require(
                body.any()
                and (not edits or changed.any())
                and not (changed & ~body).any(),
                "span mismatch",
            )
            self.positions[i] = body, changed
            self.sizes[i] = len(target)
            self.groups[r["split"]][r["group"]].append(i)
        self.groups = {k: list(g.values()) for k, g in self.groups.items()}
        self.shards = {}
        for split, groups in self.groups.items():
            self.shards[split] = []
            for j, (ids, n) in enumerate(
                hc._chunks((i for g in groups for i in g), self.sizes)
            ):
                grid = ctx.signature(
                    [
                        (
                            rows[i]["idx"],
                            self.inputs[hc.TEACHER][i],
                            self.inputs[hc.STUDENT][i],
                            self.links[i],
                            self.positions[i][0].tolist(),
                            self.positions[i][1].tolist(),
                        )
                        for i in ids
                    ]
                )
                self.shards[split].append(
                    NS(key=f"{split}-{j:04d}", ids=ids, total=n, grid=grid)
                )
        grids = [s.grid for shards in self.shards.values() for s in shards]
        if group == "natural":
            orig = gd._read(study.run_h1.root / "run.json")["features"]["grids"]
            require(
                grids == orig[: len(grids)], "Original H1 train and dev grids changed"
            )
        self.spec = self.teacher_spec = dict(
            version="h4-grid-v1",
            group=group,
            teacher_batch=batch,
            liquid_batch=1,
            rows=sha(rows),
            runtime=runtime(),
            grids=grids,
            teacher=ctx.model_spec(hc.TEACHER),
            student=ctx.model_spec(hc.STUDENT),
            taps=list(exp.mf.TAPS),
            source={
                f: gd._digest(HERE / f)
                for f in (
                    "moss_h1_cache.py",
                    "moss_fusion.py",
                    "moss_ops22_cell.py",
                    "moss_h4_data.py",
                )
            },
        )
        self.key = ctx.signature(self.spec)
        self.folder = self.teacher_folder = base / self.key
        self.folder.mkdir(parents=True, exist_ok=True)
        print(
            group,
            self.key,
            len(rows),
            sum(self.sizes.values()),
            "tokens, shards",
            len(grids),
            flush=True,
        )


def data(study, group, root=ROOT, batch=16):
    if group == "natural":
        rows = natural(root)
    elif group == "joint":
        rows = joint(study.cfg)
    else:
        raise ValueError(group)
    return Features(study, rows, group, batch)


def lex_info(study):
    t = study.run_h1.exp.grid
    ids = t(cell.PREFIX, add_special_tokens=False)["input_ids"]
    n = max(t.get_vocab().values()) + 1
    require(
        ids == [248045, 846, 198] and 248044 <= n <= 249000,
        "Unexpected teacher token space",
    )
    meta = dict(
        version="h4-carrier-1",
        teacher=cell.model_spec("teacher"),
        prefix=ids,
        vocab=n,
        block=8192,
        batch=256,
        dtype="bf16",
        runtime=runtime(),
        source=gd._digest(HERE / "moss_h4_data.py"),
    )
    return LOCAL / ("lex-" + cell.signature(meta)), meta


def read_lex(folder, meta, start):
    path = folder / f"{start:06d}.safetensors"
    rec = gd._read(path.with_suffix(".json"))
    require(
        rec["meta"] == cell.signature(meta)
        and rec["start"] == start
        and rec["sha"] == gd._digest(path),
        "Lex block mismatch",
    )
    z = load_file(str(path))["y"]
    require(
        z.dtype == torch.bfloat16
        and z.shape == (min(meta["block"], meta["vocab"] - start), 4096),
        "Invalid lex tensor",
    )
    return z


def lex_table(study):
    folder, meta = lex_info(study)
    return torch.cat(
        [
            read_lex(folder, meta, start)
            for start in range(0, meta["vocab"], meta["block"])
        ]
    )


@torch.no_grad()
def lexicon(study):
    folder, meta = lex_info(study)
    folder.mkdir(exist_ok=True, parents=True)
    cell.record(folder / "lex.json", meta)
    net = None
    prefix = torch.tensor(meta["prefix"], device="cuda")

    def encode(ids):
        q = torch.cat([prefix.expand(len(ids), -1), ids[:, None]], 1)
        out = net(
            input_ids=q,
            attention_mask=torch.ones_like(q),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        return out[:, -1].clone().to(torch.bfloat16)

    for start in progress(range(0, meta["vocab"], meta["block"]), desc="H4 离线词表"):
        path = folder / f"{start:06d}.safetensors"
        if path.with_suffix(".json").is_file():
            read_lex(folder, meta, start)
            continue
        if net is None:
            net = cell.load_encoder("teacher")
            checks = torch.tensor(
                [0, 31, 175, 3096, 5645, 127541, 226333, 248043], device="cuda"
            )
            b = encode(checks.repeat(32))[:8].float()
            ref = torch.cat([encode(c) for c in checks.split(1)]).float()
            diff = (b - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-8)
            print("Lex B256 vs B1 eight checks", diff.tolist(), flush=True)
            require(diff.max().item() < 0.06, "lexicon batch mismatch")
            cell.record(
                folder / "check.json",
                dict(tokens=checks.tolist(), relative=diff.tolist()),
            )
        ids = torch.arange(
            start, min(start + meta["block"], meta["vocab"]), device="cuda"
        )
        y = torch.cat([encode(sub) for sub in ids.split(meta["batch"])]).cpu()
        require(torch.isfinite(y).all().item(), "nonfinite lexical feature")
        cell.dump_tensors(path, {"y": y.contiguous()})
        cell.record(
            path.with_suffix(".json"),
            dict(start=start, sha=gd._digest(path), meta=cell.signature(meta)),
        )
    print("H4_LEX_READY", folder, flush=True)


def prepare(study, root, batch, stages):
    with ieee(), torch.no_grad():
        for item in stages:
            if item == "lex":
                lexicon(study)
            else:
                ds = data(study, item, root, batch)
                ds.extract(include_test=False)
                print("H4_CACHE_READY", item, ds.key, flush=True)
            gd._release(torch)
