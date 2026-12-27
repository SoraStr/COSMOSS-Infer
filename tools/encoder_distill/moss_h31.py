"""Frozen H3.1 evaluation. Unit of resumption = one task and language, both wordings."""

from __future__ import annotations

import hashlib
import io
import json
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

import moss_h22_gates as gates
import moss_h23_backend as backend
import moss_h31_data as data
import moss_h31_design as design
import moss_h31_math as measure
import moss_h31_report as report
from moss_h23_data import cell, gd, hc, require, sha

MODE = "fp32_raw"


def blocks(ds):
    for kind, lang in product(design.TASKS, design.LANGS):
        key = f"{kind}-{lang}"
        groups = [g for t in design.TEMPLATES for g in ds.groups[f"{key}-{t}"]]
        expected = list(product(design.TEMPLATES, range(design.NX), range(design.NY), range(design.NS)))
        for g, coord in zip(groups, expected, strict=True):
            for i, side in zip(g, range(4), strict=True):
                row = ds.rows[i]
                require(
                    tuple(row[k] for k in ("kind", "language", "template", "x", "y", "scene", "side"))
                    == (kind, lang, *coord, side),
                    "Reordered corners",
                )
        yield key, groups


def gate_stats(ds, i):
    m = ds.meta[i]
    local = gates.masks(ds.rows[i]["prompt"], m)["local"]
    x, y = ds.regions[i]
    require(not (local & ~m.body).any(), "Gate outside prompt")
    counts = [
        ds.sizes[i],
        m.body.sum(),
        x.sum(),
        y.sum(),
        local.sum(),
        (local & x).sum(),
        (local & y).sum(),
        (local & ~(x | y)).sum(),
    ]
    return local, counts


def read_batch(reader, ds, bank, models, ids):
    values, stats = [], []
    for i in ids:
        row = bank.data[i]
        x = row[hc.STUDENT]
        base, e, f = [models[a](x, bank.meta[i]) for a in measure.ARMS[:3]]
        local, counts = gate_stats(ds, i)
        stats.append(counts)
        gated = torch.where(torch.as_tensor(local, device=x.device)[:, None], e, base)
        values.append(torch.stack([row[hc.TEACHER].float(), base, e, f, gated]))
    v = torch.stack(values)
    b, a, n, _ = v.shape
    refined = reader.same_length(v.flatten(0, 1), MODE).reshape(b, a, n, -1)
    weights = torch.stack([bank.pools[i] for i in ids])
    return weights[:, None] @ refined, np.asarray(stats, dtype=np.int32)


def read_pool(reader, ds, bank, models, groups):
    ids = [i for g in groups for i in g]
    require(len(ids) == len(set(ids)) == 4 * len(groups), "Duplicate prompts")
    buckets = defaultdict(list)
    for j, i in enumerate(ids):
        buckets[ds.sizes[i]].append((j, i))
    gate = np.empty((len(ids), len(report.GATES)), np.int32)
    pool = None
    done = 0
    start = last = time.monotonic()
    for n, items in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        step = max(1, 3072 // (n * (len(measure.ARMS) + 1)))
        for pos in range(0, len(items), step):
            order, take = zip(*items[pos : pos + step], strict=True)
            result, stats = read_batch(reader, ds, bank, models, take)
            if pool is None:
                pool = result.new_empty((len(ids), *result.shape[1:]))
            pool.index_copy_(0, torch.as_tensor(order, device=result.device), result)
            gate[list(order)] = stats
            done += len(take)
            if time.monotonic() - last > 12 or done == len(ids):
                if result.is_cuda:
                    torch.cuda.synchronize()
                last = time.monotonic()
                print(f"  Refiner {done}/{len(ids)} 句 · {last - start:.1f}s", flush=True)
    require(done == len(ids) and bool(torch.isfinite(pool).all()), "Incomplete or nonfinite Refiner")
    inactive = torch.as_tensor(gate[:, 4] == 0, device=pool.device)
    require(torch.equal(pool[inactive, 1], pool[inactive, -1]), "Inactive gate changed base")
    return pool.unflatten(0, (len(groups), 4)), gate.reshape(len(groups), 4, -1)


def evaluate(reader, ds, bank, models, groups):
    pool, gate = read_pool(reader, ds, bank, models, groups)
    print("  四角差分与交叉拟合，16 折", flush=True)
    native = measure.scores(pool)
    evidence = {}
    probes, fold = measure.probes(pool, evidence=evidence)

    def stack(d):
        return np.stack([d[k] for k in report.FIELDS], axis=-1)

    out = {
        "native": np.stack([stack(native[k]) for k in measure.AXES], axis=1),
        "probe": np.stack([stack(probes[k]) for k in measure.PROBES], axis=1),
        "fold": fold,
        "gate": gate,
    }
    out.update({"proof_" + k: v for k, v in evidence.items()})
    return out


def digest_arrays(arrays):
    return {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in arrays.items()}


def load(path, key, run, groups):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["header"].tobytes())
        arrays = {k: archive[k] for k in archive.files if k != "header"}
    require(meta.pop("checksum") == sha(meta), "Header digest mismatch")
    require((meta["part"], meta["run"], meta["order"]) == (key, run, sha(groups)), "Checkpoint mismatch")
    require(meta["arrays"] == digest_arrays(arrays), "Array digest mismatch")
    require(sum(meta["counts"].values()) == len(groups) * 4 * 5, "Refiner count")
    report.validate_block(arrays)
    return arrays, meta


def save(path, key, run, groups, arrays, execution):
    require(not path.exists(), "Refusing to overwrite an existing checkpoint")
    meta = dict(execution, part=key, run=run, order=sha(groups), arrays=digest_arrays(arrays))
    meta["checksum"] = sha(meta)

    def write(tmp):
        with tmp.open("wb") as f:
            np.savez_compressed(f, header=np.frombuffer(report.json_bytes(meta), dtype="u1"), **arrays)
        load(tmp, key, run, groups)

    cell.atomic(path, write)


def output(folder, ds):
    logs, rows, proof = [], [], {}
    for b, (key, groups) in enumerate(blocks(ds)):
        arr, meta = load(folder / "parts" / (key + ".npz"), key, folder.name, groups)
        logs.append(meta)
        rows.append(arr)
        proof.update({f"b{b}_{k}": v for k, v in arr.items() if k.startswith("proof_")})
    packed = {k: np.stack([r[k] for r in rows]) for k in ("native", "probe", "fold", "gate")}
    result, tables = report.report(packed)
    result.update(
        run=folder.name,
        segments=len(logs),
        seconds=sum(m["seconds"] for m in logs),
        peak_gib=max(m["peak_gib"] for m in logs),
        refiner_sentences=sum(sum(m["counts"].values()) for m in logs),
    )
    path = folder / "H3.1-Blackwell-all.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
            z.write(folder / "manifest.json", "manifest.json")
            for name, doc in [
                ("design", ds.rows),
                ("result", result),
                ("execution", logs),
                ("schema", report.SCHEMA),
            ]:
                z.writestr(name + ".json", report.json_bytes(doc))
            for name, doc in [("measurements", packed), ("evidence", proof)]:
                f = io.BytesIO()
                np.savez(f, **doc)
                z.writestr(name + ".npz", f.getvalue())
            for name, table in tables.items():
                z.writestr(name + ".csv", report.csv_bytes(table))
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "ZIP CRC failure")
            with np.load(io.BytesIO(z.read("measurements.npz")), allow_pickle=False) as checks:
                require(
                    all(np.array_equal(v, checks[k]) for k, v in packed.items()),
                    "Output readback mismatch",
                )

    cell.atomic(path, write)
    print("H3.1 主检验", result["primary"], flush=True)
    print("Drive", path, gd._digest(path), flush=True)
    return path


def run(root, study, ds, ident, auto=True):
    require(
        measure.ARMS == report.ARMS
        and measure.AXES == report.AXES
        and measure.PROBES == report.PROBES
        and (design.TASKS, design.LANGS, design.TEMPLATES)
        == (report.TASKS, report.LANGS, report.TEMPLATES),
        "Schema mismatch",
    )
    require(
        (measure.RIDGE, measure.SIGN_SEED) == (report.PROTOCOL["ridge"], report.PROTOCOL["sign_seed"]),
        "Probe mismatch",
    )
    spec = {
        "inputs": ident,
        "features": ds.key,
        "grid": data.GRID,
        "auto": auto,
        "mode": MODE,
        "protocol": report.PROTOCOL,
        "schema": report.SCHEMA,
        "code": {p.name: gd._digest(p) for p in sorted(data.HERE.glob("moss_*.py"))},
    }
    folder = Path(root) / data.VERSION / cell.signature(spec)
    manifest = folder / "manifest.json"
    if manifest.exists():
        require(gd._read(manifest) == spec, "Manifest changed")
    else:
        cell.record(manifest, spec)
    print("H3.1 评测目录", folder, flush=True)
    pending = []
    for key, gs in blocks(ds):
        path = folder / "parts" / (key + ".npz")
        if path.exists():
            load(path, key, folder.name, gs)
        else:
            pending.append((key, gs, path))
    print(f"剩余 {len(pending)}/4 段。", flush=True)
    if pending:
        data.extract(ds)
        with torch.no_grad(), backend.ieee():
            print("正在加载冻结头与两层 Text Refiner。", flush=True)
            reader = backend.build(
                study.run_h1.exp,
                auto=auto,
                hot=[n for n, _ in Counter(ds.sizes.values()).most_common(18)],
            )
            models = {a: study.best(a)[0].eval() for a in measure.ARMS[:3]}
            bank = ds.load("cuda")
            print("特征常驻，空闲 %.2f GiB" % (torch.cuda.mem_get_info()[0] / 2**30), flush=True)
            for idx, (key, gs, path) in enumerate(pending, 5 - len(pending)):
                print(f"[{idx}/4] {key} · 开始", flush=True)
                reader.counts.clear()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                arr = evaluate(reader, ds, bank, models, gs)
                torch.cuda.synchronize()
                meta = {
                    "seconds": time.monotonic() - start,
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "counts": dict(reader.counts),
                    "paths": reader.stats[:],
                    "fallbacks": reader.rejections[:],
                }
                save(path, key, folder.name, gs, arr, meta)
                print(f"[{idx}/4] {key} 已校验保存 {meta['seconds']:.1f}s · {meta['counts']}", flush=True)
                reader.stats.clear()
                reader.rejections.clear()
                del arr
        del reader, models, bank
        gd._release(torch)
    print("H3.1 汇总逐组统计和配对区间。", flush=True)
    return output(folder, ds)
