"""Fixed paired contrasts at the actual frozen H2 readout. No optimizer."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

import moss_h22_gates as gates
from moss_h23_backend import MODES
from moss_h23_data import ALL, ARMS, hc, ht, require, token_error
from moss_h23_scores import RAW, response_stats


def predictions(models, bank, ds, i):
    x = bank.data[i][hc.STUDENT]
    z = bank.meta[i]
    pred = [models[k](x, z) for k in ARMS]
    base, full = pred[0], pred[ARMS.index("H2-E")]
    masks = gates.masks(ds.rows[i]["prompt"], ds.meta[i])
    active = [0] + [int(ds.meta[i].body.sum())] * (len(ARMS) - 1)
    for key in ("json-frame", "local"):
        m = torch.as_tensor(masks[key], device=x.device)
        pred.append(torch.where(m[:, None], full, base))
        active.append(int(masks[key].sum()))
    return torch.stack([bank.data[i][hc.TEACHER].float(), *pred]), active


def info(record):
    return {k: record[k] for k in ("cohort", "scene", "group", "kind", "language")}


def chunks(ds):
    # No group split across checkpoints. Sort by size inside each forward only.
    for cohort, groups in ds.groups.items():
        width = 128 if cohort == "real" else 32
        for start in range(0, len(groups), width):
            yield f"{cohort}-{start // width:03d}", groups[start : start + width]


def _stats(x, y, mask):
    c, r = token_error(x, y)
    return torch.stack([(mask * r).sum(-1), (mask * c).sum(-1)], -1)


def _measure_equal(reader, ds, bank, models, ids, stats, pools, active, finite):
    n = ds.sizes[ids[0]]
    outputs = []
    for i in ids:
        y, active[i] = predictions(models, bank, ds, i)
        outputs.append(y)
    v = torch.stack(outputs)
    b, a, _, _ = v.shape
    mask = torch.stack([bank.meta[i].body for i in ids])[:, None, :]
    raw = _stats(v[:, 1:], v[:, :1], mask)
    region = bank.pools[ids[0]] is not None
    if region:
        edit = torch.as_tensor(np.stack([ds.regions[i].any(0) for i in ids]), device=v.device)
        _, se = token_error(v[:, 1:], v[:, :1])
        edits = (se * edit[:, None, :]).sum(-1) / edit.sum(-1, keepdim=True)
        w = torch.stack([bank.pools[i] for i in ids])
    else:
        edits = torch.zeros_like(raw[..., 0])
    readouts = reader.execute(v.flatten(0, 1))
    metrics, pooled = [], []
    half_good = torch.isfinite(readouts["fp16_same"]).reshape(b, -1).all(1)
    # Only FP16 is optional. Do not silently sanitize any primary measurement.
    for mode in MODES:
        y = readouts[mode].reshape(b, a, n, -1)
        if mode == "fp16_same":
            y = torch.where(half_good[:, None, None, None], y, 0.0)
        ref = _stats(y[:, 1:], y[:, :1], mask)
        metrics.append(torch.cat((raw, edits[..., None], ref), dim=-1))
        if region:
            pooled.append(w[:, None] @ y)
    measured = torch.stack(metrics, 1)
    if region:
        p = torch.stack(pooled, 1)
    for j, i in enumerate(ids):
        stats[i] = measured[j]
        finite[i] = half_good[j]
        if region:
            pools[i] = p[j]


def measure_block(reader, ds, bank, models, groups):
    by_shape = defaultdict(list)
    ids = [i for g in groups for i in g]
    for i in ids:
        by_shape[ds.sizes[i], len(ds.regions[i]) if bank.pools[i] is not None else 0].append(i)
    stats, pools, active, finite = {}, {}, {}, {}
    for (n, _), items in by_shape.items():
        step = max(1, 2048 // ((len(ALL) + 1) * n))
        for start in range(0, len(items), step):
            _measure_equal(
                reader, ds, bank, models, items[start : start + step], stats, pools, active, finite
            )
    rows = torch.stack([stats[i] for i in ids]).cpu().numpy()
    require(np.isfinite(rows).all(), "主精度（BF16/FP32）存在非有限值，拒绝写入")
    good = dict(zip(ids, torch.stack([finite[i] for i in ids]).cpu().tolist(), strict=True))
    bad_groups = {ds.rows[i]["group"] for i in ids if not good[i]}
    samples, events, shared = [], [], {}
    for index, i in enumerate(ids):
        doc = info(ds.rows[i])
        doc.update(idx=ds.rows[i]["idx"], tokens=int(ds.meta[i].body.sum()))
        for j, mode in enumerate(MODES):
            if mode == "fp16_same" and doc["group"] in bad_groups:
                continue
            for k, arm in enumerate(ALL):
                a, b, c, d, e = rows[index, j, k].tolist()
                samples.append(
                    dict(
                        **doc,
                        mode=mode,
                        arm=arm,
                        active=active[i][k],
                        raw_sse=a,
                        raw_cos=b,
                        edit_mse=c if doc["cohort"] != "real" else None,
                        refined_sse=d,
                        refined_cos=e,
                    )
                )
    for size in (2, 4):
        gs = [g for g in groups if len(g) == size]
        if not gs:
            continue
        tensor = torch.stack([torch.stack([pools[i] for i in g]) for g in gs])
        data = response_stats(tensor)
        # Independent check against the literal original H2 loss per corner size and block.
        for mode_j in (0, RAW):
            p = tensor[0, :, mode_j]
            for j in (1, 7):
                ref = ht.response.differences(p[:, j], p[:, 0])
                for d, x in zip(data.values(), ref):
                    require(
                        np.isclose(float(x), d["loss"][0, mode_j, j - 1], rtol=2e-5, atol=2e-8),
                        "与原 H2 一阶或二阶损失计算不一致",
                    )
        if ds.rows[gs[0][0]]["cohort"] == "fresh":
            shared["pooled"] = tensor[:, :, RAW].float().cpu().numpy()
        for idx, g in enumerate(gs):
            doc = info(ds.rows[g[0]])
            for order, scores in data.items():
                for j, mode in enumerate(MODES):
                    if mode == "fp16_same" and doc["group"] in bad_groups:
                        continue
                    for k, arm in enumerate(ALL):
                        row = {name: float(v[idx, j, k]) for name, v in scores.items()}
                        events.append(dict(**doc, order=order, mode=mode, arm=arm, **row))
    return dict(samples=samples, events=events, missing_fp16=sorted(bad_groups)), shared
