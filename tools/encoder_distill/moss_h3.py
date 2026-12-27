"""Read-only H3 experiment on frozen H1-A/H2 checkpoints. Each statistical block is resumable."""

from __future__ import annotations

import copy
import gzip
import json
import time
from collections import Counter, defaultdict
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

import moss_h3_data as data
import moss_h3_math as math3
import moss_h3_report as report
import moss_h23_backend as backend
from moss_h3_design import CELLS, EDITS, N
from moss_h23_data import ALL, ARMS, cell, gd, hc, require, sha, token_error
from moss_h23_measure import predictions

MODE = "fp32_raw"
FIELDS = ("group", "kind", "language", "scene", "edit", "cell", "fmt")


def tags(row):
    return {k: row.get(k) for k in FIELDS}


def selected(r):
    return r.get("fmt") in ("json", "plain") and r["edit"] == r["scene"] % EDITS


def solo_teacher(ds, todo):
    src = copy.copy(ds)
    src.limit = 1
    src.teacher_folder = ds.folder.parent / cell.signature(
        {"cache": ds.key, "teacher_limit": 1, "sample": "scene-mod-4"}
    )
    parts = []
    for name, gs in todo:
        ids = [i for g in gs for i in g if selected(ds.rows[i])]
        if ids:
            parts.append(
                NS(
                    key=name + "-solo",
                    ids=ids,
                    total=sum(ds.sizes[i] for i in ids),
                    grid=cell.signature([ds.key, ids]),
                )
            )
    pending = [part for part in parts if not src._path(hc.TEACHER, part).is_file()]
    if pending:
        print("教师逐句复测", sum(len(p.ids) for p in pending), "句，单独缓存。", flush=True)
        with gd._stage(torch):
            src._extract_source(hc.TEACHER, pending)
    out = {}
    for part in parts:
        v = src._read(hc.TEACHER, part)
        out.update(zip(part.ids, v.split([ds.sizes[i] for i in part.ids]), strict=True))
    return out


def read_batch(reader, ds, bank, models, solo, ids):
    v, active = zip(*(predictions(models, bank, ds, i) for i in ids), strict=True)
    v = torch.stack(v)
    b, a, n, _ = v.shape
    body = torch.stack([bank.meta[i].body for i in ids])[:, None]
    raw_cos, raw_err = token_error(v[:, 1:], v[:, :1])
    ref = reader.same_length(v.flatten(0, 1), MODE).reshape(b, a, n, -1)
    ref_cos, ref_err = token_error(ref[:, 1:], ref[:, :1])
    pools = alt = None
    picks = [i for i in ids if i in solo]
    edit_mse = torch.zeros_like(raw_err[..., 0])
    if bank.pools[ids[0]] is not None:
        w = torch.stack([bank.pools[i] for i in ids])
        pools = w[:, None] @ ref
        mask = torch.as_tensor(np.stack([ds.regions[i].any(0) for i in ids]), device=v.device)
        edit_mse = (raw_err * mask[:, None]).sum(-1) / mask.sum(-1, keepdim=True)
        if picks:
            alt = torch.stack([solo[i] for i in picks]).to(v.device).float()
            alt = torch.stack([bank.pools[i] for i in picks]) @ reader.same_length(alt, MODE)
    stats = torch.stack(
        [(t * body).sum(-1) for t in (raw_err, raw_cos, ref_err, ref_cos)] + [edit_mse], -1
    )
    return stats, active, pools, picks, alt


def evaluate_block(reader, ds, bank, models, solo, groups):
    buckets = defaultdict(list)
    ids = [i for group in groups for i in group]
    for i in ids:
        buckets[ds.sizes[i]].append(i)
    samples, events, sens = [], [], []
    pools, alt, stats, active = {}, {}, {}, {}
    for n, items in buckets.items():
        step = max(1, 2048 // (n * (len(ALL) + 1)))
        for pos in range(0, len(items), step):
            take = items[pos : pos + step]
            tensors, act, picked, which, extra = read_batch(reader, ds, bank, models, solo, take)
            stats.update(zip(take, tensors, strict=True))
            active.update(zip(take, act, strict=True))
            if picked is not None:
                pools.update(zip(take, picked, strict=True))
            if which:
                alt.update(zip(which, extra, strict=True))
    out = torch.stack([stats[i] for i in ids]).cpu().numpy()
    require(np.isfinite(out).all(), "Nonfinite sample")
    for i, measures in zip(ids, out, strict=True):
        row = ds.rows[i]
        for j, arm in enumerate(ALL):
            raw, cos, ref, rc, edit = measures[j].tolist()
            samples.append(
                dict(
                    **tags(row),
                    cohort=row["cohort"],
                    idx=row["idx"],
                    side=row["side"],
                    arm=arm,
                    tokens=int(ds.meta[i].body.sum()),
                    active=active[i][j],
                    raw_sse=raw,
                    raw_cos=cos,
                    refined_sse=ref,
                    refined_cos=rc,
                    edit_mse=edit if pools else None,
                )
            )
    if pools:
        meta = [ds.rows[g[0]] for g in groups]
        require(
            [(v["cell"], v["edit"], v["scene"]) for v in meta]
            == [(c, e, s) for c in CELLS for e in range(EDITS) for s in range(N)],
            "Calibration ordering",
        )
        pool = torch.stack([torch.stack([pools[i] for i in g]) for g in groups])
        pooled = math3.statistics(pool)
        for idx, row in enumerate(meta):
            for order, d in pooled.items():
                for j, arm in enumerate(ALL):
                    events.append(
                        dict(
                            **tags(row),
                            arm=arm,
                            order=order,
                            **{k: float(v[idx, j]) for k, v in d.items()},
                        )
                    )
        if alt:
            sel = [idx for idx, row in enumerate(meta) if selected(row)]
            other = pool[sel].clone()
            other[:, :, 0] = torch.stack([torch.stack([alt[i] for i in groups[idx]]) for idx in sel])
            # The solo path replaces only the teacher, not student outputs or the pooling masks.
            p = other.double()
            scale = p[:, :, 0].square().mean(-1)
            second = math3.vector_stats(
                (p[:, 3] - p[:, 1]) + (p[:, 0] - p[:, 2]), scale.mean(1).clamp_min(1e-6), False
            )
            edges = [
                math3.vector_stats(
                    p[:, j] - p[:, i], ((scale[:, i] + scale[:, j]) * 0.5).clamp_min(1e-6), False
                )
                for i, j in math3.EDGES
            ]
            for order, d in [
                ("first", {k: sum(t[k] for t in edges) / 4 for k in edges[0]}),
                ("second", second),
            ]:
                loss = d["loss"].cpu().numpy()
                zero = d["zero"].cpu().numpy()
                require(np.isfinite(loss).all() and np.isfinite(zero).all(), "Nonfinite solo loss")
                for l, idx in enumerate(sel):
                    for j, arm in enumerate(ALL):
                        sens.append(
                            dict(
                                **tags(meta[idx]),
                                order=order,
                                arm=arm,
                                batch_loss=float(pooled[order]["loss"][idx, j]),
                                solo_loss=float(loss[l, j]),
                                solo_zero=float(zero[l, j]),
                            )
                        )
    return {"samples": samples, "events": events, "sensitivity": sens}


def parts(ds):
    for key, groups in ds.groups.items():
        if key != "real":
            yield key, groups
        else:
            for k in range(0, len(groups), 384):
                yield f"real-{k // 384:02d}", groups[k : k + 384]


def validate(doc, key, run, ds, groups):
    require(doc["key"] == key and doc["run"] == run, "Part ID mismatch " + key)
    need = {(ds.rows[i]["group"], ds.rows[i]["side"], arm) for g in groups for i in g for arm in ALL}
    found = [(r["group"], r["side"], r["arm"]) for r in doc["samples"]]
    require(len(found) == len(need) and set(found) == need, "Sample keys " + key)
    for fld, orders in [
        ("events", ("first", "x", "y", "second")),
        ("sensitivity", ("first", "second")),
    ]:
        need = {
            (ds.rows[g[0]]["group"], o, arm)
            for g in groups
            if len(g) == 4 and (fld == "events" or selected(ds.rows[g[0]]))
            for o in orders
            for arm in ALL
        }
        found = [(r["group"], r["order"], r["arm"]) for r in doc[fld]]
        require(len(found) == len(need) and set(found) == need, "Event keys " + key)
    require(
        sum(doc["execution"]["counts"].values())
        == len(doc["samples"]) // len(ALL) * (len(ALL) + 1)
        + sum(selected(ds.rows[i]) for g in groups for i in g),
        "Forward count " + key,
    )


def read_part(path, *args):
    rec = json.loads(gzip.decompress(path.read_bytes()))
    check = rec.pop("sha256")
    require(check == sha(rec), "Corrupt checkpoint " + path.name)
    validate(rec, *args)
    return rec


def write_part(path, doc, *args):
    require(not path.exists(), "Existing checkpoint")
    validate(doc, *args)
    packed = gzip.compress(
        json.dumps(
            dict(doc, sha256=sha(doc)), ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode(),
        compresslevel=3,
    )

    def write(tmp):
        tmp.write_bytes(packed)
        read_part(tmp, *args)

    cell.atomic(path, write)


def output(folder, ds):
    samples, events, sens, logs = [], [], [], []
    for key, gs in parts(ds):
        doc = read_part(folder / "parts" / (key + ".json.gz"), key, folder.name, ds, gs)
        samples.extend(doc["samples"])
        events.extend(doc["events"])
        sens.extend(doc["sensitivity"])
        logs.append(doc["execution"])
    require(
        (len(samples), len(events), len(sens)) == (10842 * 9, 2304 * 9 * 4, 384 * 9 * 2),
        "Export counts",
    )
    result, tables = report.report(samples, events, sens)
    result.update(
        run=folder.name,
        segments=len(logs),
        samples=len(samples),
        events=len(events),
        sensitivity=len(sens),
        peak_gib=max(r["peak_gib"] for r in logs),
        measured_seconds=sum(r["seconds"] for r in logs),
    )
    tables.update(samples=samples, responses=events, sensitivity=sens)
    path = folder / "H3-Blackwell-all.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
            z.write(folder / "manifest.json", "manifest.json")
            for name, rows in tables.items():
                z.writestr(name + ".csv", report.csv_bytes(rows))
            for key, doc in [
                ("result", result),
                ("execution", logs),
                ("design", [r for r in ds.rows if r["cohort"] != "real"]),
            ]:
                z.writestr(key + ".json", json.dumps(doc, ensure_ascii=False, allow_nan=False))
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "Report CRC failure")

    cell.atomic(path, write)
    p = result["primary"]
    print(
        f"H3 D · E−F={p['delta']:.9g} · 95% CI [{p['scene_low']:.9g}, {p['scene_high']:.9g}] · {result['verdict']}",
        flush=True,
    )
    for x in tables["teacher_check"]:
        if x["order"] == "second":
            print("教师复核", x, flush=True)
    print("Drive", path, gd._digest(path), flush=True)
    return path


def run(root, study, ds, ident, auto=True):
    require(tuple(ALL) == report.ARMS, "Unexpected H2 arms")
    spec = {
        "inputs": ident,
        "features": ds.key,
        "auto": auto,
        "arms": list(ALL),
        "protocol": report.PROTOCOL,
        "code": {p.name: gd._digest(p) for p in sorted(data.HERE.glob("moss_*.py"))},
    }
    folder = root / data.VERSION / cell.signature(spec)
    manifest = folder / "manifest.json"
    if manifest.exists():
        require(gd._read(manifest) == spec, "Manifest mismatch")
    else:
        cell.record(manifest, spec)
    print("H3 评测目录", folder, flush=True)
    todo = []
    for key, groups in parts(ds):
        path = folder / "parts" / (key + ".json.gz")
        if path.exists():
            read_part(path, key, folder.name, ds, groups)
        else:
            todo.append((key, groups))
    total = len(list(parts(ds)))
    print(f"完整性校验通过，余 {len(todo)}/{total} 段。", flush=True)
    if todo:
        data.extract(ds)
        with torch.no_grad(), backend.ieee():
            solo = solo_teacher(ds, todo)
            print("逐句教师已就绪，加载两层 Refiner 和冻结头。", flush=True)
            reader = backend.build(
                study.run_h1.exp,
                auto=auto,
                hot=[n for n, _ in Counter(ds.sizes.values()).most_common(18)],
            )
            models = {a: study.best(a)[0].eval() for a in ARMS}
            bank = ds.load("cuda")
            print("特征已常驻 GPU，空闲 %.2f GiB" % (torch.cuda.mem_get_info()[0] / 2**30), flush=True)
            for number, (key, groups) in enumerate(todo, total - len(todo) + 1):
                print(f"[{number}/{total}] {key} · 开始", flush=True)
                reader.counts.clear()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                doc = evaluate_block(reader, ds, bank, models, solo, groups)
                torch.cuda.synchronize()
                seconds = time.monotonic() - start
                doc.update(
                    run=folder.name,
                    key=key,
                    execution={
                        "part": key,
                        "seconds": seconds,
                        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                        "counts": dict(reader.counts),
                        "paths": reader.stats[:],
                        "fallbacks": reader.rejections[:],
                    },
                )
                reader.stats.clear()
                reader.rejections.clear()
                write_part(folder / "parts" / (key + ".json.gz"), doc, key, folder.name, ds, groups)
                print(
                    f"[{number}/{total}] {key} · 已校验保存 {seconds:.1f}s · {dict(reader.counts)}",
                    flush=True,
                )
                del doc
        del reader, models, bank, solo
        gd._release(torch)
    print("H3 复核并汇总配对区间。", flush=True)
    return output(folder, ds)
