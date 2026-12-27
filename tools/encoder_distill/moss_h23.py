"""H2.3 · matched precision audit of functional losses. Read-only frozen inputs."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

import moss_h23_backend as backend
import moss_h23_lowp as lowp
import moss_h23_measure as measure
import moss_h23_scores as score
from moss_h23_data import (
    ALL,
    ARMS,
    H1,
    H2,
    ROOT,
    Features,
    activate,
    cell,
    datasets,
    gd,
    hc,
    require,
    restore,
    sha,
)

VERSION = "h2.3-refiner-v1"
HERE = Path(__file__).resolve().parent
PROTOCOL = dict(
    primary="fresh: paired E minus F second-order native H2 loss in fp32_raw. Positive favors F.",
    blocks="12 distinct new contexts; average bilingual tasks in each before 10000 paired bootstrap draws, seed 230042. Conditional on these edits, template family and one training seed.",
    secondary="H2 original dev is selection data. Gates and other contrasts are exploratory. No re-selection or parameter updates.",
    reference="fp32_same promotes frozen BF16 text module, same BF16-rounded conditions and text RoPE. fp32_raw keeps original FP32 adapter output and RoPE. Stored teacher features remain BF16.",
    modes=list(backend.MODES),
    rounded="BF16 rounding fp32_same output BEFORE region pooling",
    other="fp16_same uses matching BF16-rounded inputs, changing only text module arithmetic. Whole group excluded on nonfinite half endpoints.",
    drift="fixed = reference + drift + cross on a common fp32_same target scale. teacher_only and student_only vary one side each.",
    transfer="fresh fp32_raw only: leave-one-scene-out shared residual on two averaged first effects per task and language. Calibration needs teachers. Not a deployable intervention.",
    real="unpaired H1-A real dev for token guard, no held-out test scoring. No raw real prompts in report.",
    speed="Resident text copies. Optional bucketed exact-sentinel and CUDA graph tuning; low precision projections always separate.",
    weights="H2 original best epoch 18 for A-F; H2-0 = frozen H1-A. All H2 heads run individually in FP32.",
)


def _csv(rows):
    s = io.StringIO()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(s, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode()


def _sign(header, extra):
    h = hashlib.sha256(sha(header).encode())
    for key, a in sorted(extra.items()):
        h.update(str((key, a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def validate(doc, extra, ds, groups):
    names = [ds.rows[g[0]]["group"] for g in groups]
    bad = set(doc["missing_fp16"])
    require(bad.issubset(names), "无效的 FP16 缺失记录")
    methods = [
        (k, arm, m)
        for k in names
        for arm in ALL
        for m in backend.MODES
        if not (k in bad and m == "fp16_same")
    ]
    sizes = {k: len(g) for k, g in zip(names, groups, strict=True)}
    expect = {(k, arm, m): sizes[k] for k, arm, m in methods}
    key = lambda v: (v["group"], v["arm"], v["mode"])
    require(Counter(map(key, doc["samples"])) == expect, "分段样本数、组别或路径不符")
    expected_events = Counter(
        (k, arm, m, order)
        for k, arm, m in methods
        for order in ("first", "second")
        if sizes[k] >= (4 if order == "second" else 2)
    )
    require(Counter((*key(v), v["order"]) for v in doc["events"]) == expected_events, "缺少响应记录")
    if ds.rows[groups[0][0]]["cohort"] == "fresh":
        require(
            set(extra) == {"pooled"}
            and extra["pooled"].shape == (len(groups), 4, len(ALL) + 1, 3, 3072)
            and np.isfinite(extra["pooled"]).all(),
            "新场景池化数据错误",
        )
    else:
        require(not extra, "未预期的特征数据")


def load(path, ds, groups, run):
    with np.load(path, allow_pickle=False) as z:
        doc = json.loads(z["header"].item())
        extra = {k: z[k] for k in z.files if k != "header"}
    digest = doc.pop("sha256")
    require(
        doc["run"] == run and doc["key"] == path.stem and digest == _sign(doc, extra),
        "断点签名不一致，未覆盖 " + path.name,
    )
    validate(doc, extra, ds, groups)
    return doc, extra


def save(path, doc, extra, ds, groups, run):
    if path.exists():
        raise FileExistsError(path)
    record = dict(doc, run=run, key=path.stem)
    header = json.dumps(dict(record, sha256=_sign(record, extra)), ensure_ascii=False, allow_nan=False)

    def write(tmp):
        with tmp.open("wb") as f:
            np.savez_compressed(f, header=header, **extra)
        # Verify before replacing, binding the final basename, not the temp suffix.
        with np.load(tmp, allow_pickle=False) as z:
            obj = json.loads(z["header"].item())
            values = {k: z[k] for k in z.files if k != "header"}
        require(obj.pop("sha256") == _sign(obj, values), "断点写入校验失败")
        validate(obj, values, ds, groups)

    cell.atomic(path, write)


def _historical(table, baseline):
    rows = []
    for r in table:
        if r["mode"] != "bf16" or r["subset"] != "all":
            continue
        if r["cohort"] == "legacy" and r["arm"] in ARMS:
            origin = baseline["dev"][r["arm"]]
            require(r["tokens"] == origin["tokens"] and r["rows"] == origin["rows"], "历史计数不符")
            for k in ("token_rmse", "local_rmse", "first", "second"):
                rows.append(
                    dict(
                        cohort="legacy",
                        arm=r["arm"],
                        metric=k,
                        old=origin[k],
                        new=r[k],
                        delta=r[k] - origin[k],
                    )
                )
        if r["cohort"] == "real" and r["arm"] in baseline["real"]:
            for k in ("token_rmse", "refined_rmse"):
                old = baseline["real"][r["arm"]][k]
                rows.append(
                    dict(cohort="real", arm=r["arm"], metric=k, old=old, new=r[k], delta=r[k] - old)
                )
    return rows


def export(root, ds, baseline):
    samples, events, logs, missing = [], [], [], []
    pooled = defaultdict(dict)
    for key, groups in measure.chunks(ds):
        rec, extra = load(root / "parts" / (key + ".npz"), ds, groups, root.name)
        logs.append(rec["execution"])
        samples.extend(rec["samples"])
        events.extend(rec["events"])
        missing.extend(rec["missing_fp16"])
        if extra:
            for g, y in zip(groups, extra["pooled"], strict=True):
                row = ds.rows[g[0]]
                pooled[row["language"], row["kind"]][row["scene"]] = y
    table = score.summary(samples, events)
    contrasts = score.contrasts(events)
    primary = next(
        r
        for r in contrasts
        if (r["cohort"], r["mode"], r["order"], r["candidate"]) == ("fresh", "fp32_raw", "second", "H2-F")
    )
    require(primary["groups"] == 96 and primary["scene_low"] is not None, "新场景主检验配对不完整")
    verdict = (
        "F_lower"
        if primary["scene_low"] > 0
        else "E_lower"
        if primary["scene_high"] < 0
        else "inconclusive"
    )
    summary = dict(
        run=root.name,
        arms=list(ALL),
        segments=len(logs),
        samples=len(samples),
        events=len(events),
        missing_fp16=missing,
        primary=primary,
        paired_outcome=verdict,
        scope="Fixed checkpoint comparison. Cannot identify a training cause without retraining.",
        peak_gib=max(x["peak_gib"] for x in logs),
        block_seconds=sum(x["seconds"] for x in logs),
    )
    tables = {
        "summary": table,
        "contrasts": contrasts,
        "decomposition": score.attribution(events),
        "shared_loo": score.shared_summary(pooled),
        "historical": _historical(table, baseline),
        "precision_gap": score.precision_gap(events),
        "responses": events,
        "samples": samples,
    }
    if "real" in ds.groups:
        tables["guard"] = score.json_gain(samples)

    def pack(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for name, rows in tables.items():
                z.writestr(name + ".csv", _csv(rows))
            z.writestr("result.json", json.dumps(summary, indent=2, allow_nan=False))
            z.writestr("execution.json", json.dumps(logs, indent=2, allow_nan=False))
            z.write(root / "manifest.json", "manifest.json")
            z.write(root / "lowp.json", "lowp.json")
            z.writestr("historical.json", json.dumps(baseline, indent=2))
            z.writestr(
                "fresh.json", json.dumps([r for r in ds.rows if r["cohort"] == "fresh"], ensure_ascii=False)
            )
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "归档 CRC 失败")

    path = root / ("H2.3-Blackwell-" + ("all" if "real" in ds.groups else "core") + ".zip")
    cell.atomic(path, pack)
    print(
        "新题二阶误差 E−F = %.8g，场景区间 [%.8g, %.8g]，%s"
        % (primary["improvement"], primary["scene_low"], primary["scene_high"], verdict),
        flush=True,
    )
    print("原开发集和新题的二阶误差，每列为 96 组平均", flush=True)
    for r in table:
        if r["subset"] == "all" and r["cohort"] != "real" and r["arm"] in ("H2-D", "H2-E", "H2-F"):
            print(
                "%-8s %-5s %-10s %.8g  n=%d"
                % (r["cohort"], r["arm"], r["mode"], r["second"], r["second_n"]),
                flush=True,
            )
    return path


def _evaluate(study, ds, root, todo, auto):
    # Encoders were unloaded by the cache. Keep 3 copies of only the text module.
    bank = ds.load("cuda")
    models = {arm: study.best(arm)[0] for arm in ARMS}
    freq = Counter(ds.sizes.values())
    reader = backend.build(study.run_h1.exp, auto=auto, hot=[n for n, f in freq.most_common(8) if f >= 12])
    if not auto:
        cell.record(root / "lowp.json", {"status": "disabled"})
    elif not (root / "lowp.json").exists():
        sample = torch.cat([bank.data[i][hc.TEACHER] for i in range(64)])[:512]
        low = lowp.benchmark(reader, sample)
        cell.record(root / "lowp.json", low)
    nblocks = sum(1 for _ in measure.chunks(ds))
    for pos, (key, groups) in enumerate(todo, 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        reader.counts.clear()
        rec, extra = measure.measure_block(reader, ds, bank, models, groups)
        torch.cuda.synchronize()
        seconds = time.monotonic() - t
        rec["execution"] = dict(
            part=key,
            seconds=seconds,
            counts=dict(reader.counts),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            paths=reader.stats[:],
            fallbacks=reader.rejections[:],
        )
        reader.stats.clear()
        reader.rejections.clear()
        save(root / "parts" / (key + ".npz"), rec, extra, ds, groups, root.name)
        print(
            f"[{nblocks - len(todo) + pos}/{nblocks}] 已保存 {key} · {seconds:.1f}s · "
            f"{dict(reader.counts)} · FP16 缺失 {len(rec['missing_fp16'])} 组",
            flush=True,
        )


def run(root=ROOT, profile="all", auto=True):
    require(profile in ("all", "core"), "profile 必须是 all 或 core")
    require(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
        "需要已连接的 BF16 CUDA GPU",
    )
    gpu = torch.cuda.get_device_name()
    runtime = dict(
        gpu=gpu,
        capability=list(torch.cuda.get_device_capability()),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        **{p: version(p) for p in ("transformers", "diffusers", "safetensors", "tokenizers", "numpy")},
    )
    print("H2.3 ·", runtime, "空闲 %.1f GiB" % (torch.cuda.mem_get_info()[0] / 2**30), flush=True)
    require("Blackwell" in gpu and runtime["capability"][0] >= 10, "请确认连接的是原 Blackwell 运行时")
    baseline = gd._read(HERE / "historical.json")
    study = restore(root, baseline)
    print("H1-A 与 H2-A…F 权重、代码和开发集来源通过，准备核对分词。", flush=True)
    data = datasets(study, profile, root)
    code = {p.name: gd._digest(p) for p in sorted(HERE.glob("moss_*.py"))}
    spec = dict(
        version=VERSION,
        profile=profile,
        h1=H1,
        h2=H2,
        weights=baseline["weights"],
        runtime=runtime,
        input_sha={key: sha(rows) for key, rows in data.items()},
        historical=sha(baseline),
        code=code,
        protocol=PROTOCOL,
        auto=auto,
    )
    study_root = Path(root) / VERSION / cell.signature(spec)
    path = study_root / "manifest.json"
    if path.exists():
        require(gd._read(path) == spec, "同目录历史运行配置不一致")
    else:
        cell.record(path, spec)
    print("结果目录", study_root, flush=True)
    activate(study)
    cache_id = dict(
        input_sha=spec["input_sha"],
        runtime=runtime,
        source=H2,
        files={
            n: code[n]
            for n in ("moss_h1_cache.py", "moss_fusion.py", "moss_ops22_cell.py", "moss_h23_data.py")
        },
    )
    ds = Features(study, data, "/content/h23-features", cache_id, baseline)
    todo = []
    for k, g in measure.chunks(ds):
        p = study_root / "parts" / (k + ".npz")
        if not p.is_file():
            todo.append((k, g))
        else:
            load(p, ds, g, study_root.name)
    print("待计算分段", len(todo), "，旧分段已校验。", flush=True)
    if todo:
        with torch.no_grad(), backend.ieee():
            ds.extract(include_test=False)
            _evaluate(study, ds, study_root, todo, auto)
    return export(study_root, ds, baseline)
