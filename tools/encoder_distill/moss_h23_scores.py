"""Metrics at the original H2 supervision site and matched-input precision contrasts."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from moss_h2_response import EDGES
from moss_h23_backend import MODES
from moss_h23_data import ALL, require

REF = MODES.index("fp32_same")
RAW = MODES.index("fp32_raw")
CONTRASTS = [
    ("H2-E", "H2-F"),
    ("H2-A", "H2-C"),
    ("H2-B", "H2-D"),
    ("H2-D", "H2-E"),
    ("H2-A", "H2-B"),
    ("H2-C", "H2-D"),
    ("H2-E", "E-local"),
    ("H2-0", "E-local"),
    ("H2-E", "E-json"),
    ("H2-0", "E-json"),
]


def response_stats(pool):
    """pool [groups,corners,modes,teacher+arms,regions,width].
    Native scores use exactly the H2 ordering and teacher-normalized metric.
    The precision decomposition keeps the denominator fixed at fp32_same.
    """
    g, n, n_modes, arms, _, width = pool.shape
    assert n in (2, 4) and n_modes == len(MODES)
    y = pool[:, :, :, 0]  # G,C,M,R,D
    p = pool[:, :, :, 1:]  # G,C,M,A,R,D
    residual = p - y.unsqueeze(3)
    scale = y.square().mean(-1)

    def contract(x, w):
        return sum(x[:, j] * a for j, a in enumerate(w) if a)

    def one(w):
        refs = [i for i, a in enumerate(w) if a]
        norm = scale[:, refs].mean(1).clamp_min(1e-6)
        t = contract(y, w).unsqueeze(2).double()
        s = contract(p, w).double()
        r = s - t
        reference = r[:, REF : REF + 1]
        drift = r - reference
        num = contract(residual, w).square().mean(-1)
        original = (num / norm.unsqueeze(2)).mean(-1)
        fixed = norm[:, REF : REF + 1].double().unsqueeze(2)

        def weighted(z):
            return (z.mean(-1) / fixed).mean(-1).expand_as(original)

        def power(z):
            return z.square().mean((-1, -2)).expand_as(original)

        return dict(
            loss=original.double(),
            fixed=weighted(r * r),
            reference=weighted(reference.square()),
            drift=weighted(drift.square()),
            cross=weighted(2 * reference * drift),
            teacher_only=weighted((s[:, REF : REF + 1] - t).square()),
            student_only=weighted((s - t[:, REF : REF + 1]).square()),
            teacher_signal=power(t[:, REF : REF + 1]),
            teacher_noise=power(t - t[:, REF : REF + 1]),
            student_signal=power(s[:, REF : REF + 1]),
            student_noise=power(s - s[:, REF : REF + 1]),
        )

    edges = EDGES if n == 4 else [(0, 1)]
    values = [one([int(i == b) - int(i == a) for i in range(n)]) for a, b in edges]
    first = {k: sum(d[k] for d in values) / len(edges) for k in values[0]}
    out = {"first": first}
    if n == 4:
        out["second"] = one((1, -1, -1, 1))
    for key, d in out.items():
        bad = (d["reference"] + d["drift"] + d["cross"] - d["fixed"]).abs()
        require((bad <= 1e-8 * (1 + d["fixed"].abs())).all().item(), "误差分解不守恒 " + key)
    # A nonfinite half-precision corner invalidates its entire group for all arms.
    return {name: {k: v.cpu().numpy() for k, v in d.items()} for name, d in out.items()}


def rowwise(sample):
    # The first three fields aggregate over tokens. Edit uses a per-sentence mean.
    n = sum(s["tokens"] for s in sample)
    return dict(
        tokens=n,
        rows=len(sample),
        token_rmse=math.sqrt(sum(s["raw_sse"] for s in sample) / n),
        token_cosine=sum(s["raw_cos"] for s in sample) / n,
        local_rmse=math.sqrt(sum(s["edit_mse"] for s in sample) / len(sample))
        if sample[0]["edit_mse"] is not None
        else None,
        refined_rmse=math.sqrt(sum(s["refined_sse"] for s in sample) / n),
        refined_cosine=sum(s["refined_cos"] for s in sample) / n,
        active_tokens=sum(s["active"] for s in sample),
    )


def aggregate(rows, fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return out


def summary(tokens, events):
    tables = []
    for (cohort, arm, mode), s in aggregate(tokens, ["cohort", "arm", "mode"]).items():
        e = [v for v in events if (v["cohort"], v["arm"], v["mode"]) == (cohort, arm, mode)]
        for by in (None, "kind", "language"):
            subsets = {("all",): s} if by is None else aggregate(s, [by])
            for (key,), part in subsets.items():
                data = [v for v in e if by is None or v[by] == key]
                d = dict(
                    cohort=cohort,
                    arm=arm,
                    mode=mode,
                    subset=(by + ":" + key if by else "all"),
                    **rowwise(part),
                )
                for order in ("first", "second"):
                    group = [v for v in data if v["order"] == order]
                    d[order] = float(np.mean([v["loss"] for v in group])) if group else None
                    d[order + "_n"] = len(group)
                tables.append(d)
    return tables


def contrasts(rows):
    """Average over both languages and all four cells within a scene before resampling."""
    out = []
    rng = np.random.default_rng(230042)
    indices = rng.integers(0, 12, (10000, 12))
    for (cohort, mode, order), sub in aggregate(rows, ["cohort", "mode", "order"]).items():
        arms = aggregate(sub, ["arm"])
        for a, b in CONTRASTS:
            left, right = ({x["group"]: x for x in arms[(k,)]} for k in (a, b))
            require(set(left) == set(right) and left, "配对组不一致")
            ids = sorted(left)

            def diff(k):
                return np.array([left[i][k] - right[i][k] for i in ids])

            base = float(np.mean([s["loss"] for s in left.values()]))
            delta = diff("loss")
            cells = [delta[[left[i]["scene"] == j for i in ids]] for j in range(12)]
            ci = [None, None]
            wins = None
            if cohort == "fresh" and all(len(c) == 8 for c in cells):
                blocks = np.array([c.mean() for c in cells])
                ci = np.quantile(blocks[indices].mean(1), [0.025, 0.975]).tolist()
                wins = int((blocks > 0).sum())
            row = dict(
                cohort=cohort,
                mode=mode,
                order=order,
                baseline=a,
                candidate=b,
                groups=len(ids),
                improvement=float(delta.mean()),
                relative_pct=100 * float(delta.mean()) / base if base else None,
                scene_low=ci[0],
                scene_high=ci[1],
                scene_wins=wins,
            )
            for k in ("fixed", "reference", "drift", "cross", "teacher_only", "student_only"):
                row["gain_" + k] = float(diff(k).mean())
            out.append(row)
    return out


def json_gain(records):
    # Pair every natural sentence with its own frozen H1-A control. No raw text exported.
    real = [r for r in records if r["cohort"] == "real"]
    idx = {(r["group"], r["mode"]): r for r in real if r["arm"] == "H2-0"}
    out = []
    for (arm, mode), group in aggregate(real, ["arm", "mode"]).items():
        ref = [idx[r["group"], mode] for r in group]
        for stage in ("raw", "refined"):

            def vals(items):
                return np.array([r[stage + "_sse"] for r in items])

            current, original = vals(group), vals(ref)
            before, after = original.sum(), current.sum()
            out.append(
                dict(
                    arm=arm,
                    mode=mode,
                    stage=stage,
                    samples=len(group),
                    active_rows=sum(r["active"] > 0 for r in group),
                    active_tokens=sum(r["active"] for r in group),
                    wins=int((current < original).sum()),
                    ties=int((current == original).sum()),
                    relative_rmse_change_pct=100 * (math.sqrt(after / before) - 1) if before else None,
                )
            )
    return out


def attribution(events):
    out = []
    for keys, records in aggregate(events, ["cohort", "arm", "mode", "order"]).items():
        row = dict(zip(("cohort", "arm", "mode", "order"), keys))
        for k in (
            "loss",
            "fixed",
            "reference",
            "drift",
            "cross",
            "teacher_only",
            "student_only",
            "teacher_signal",
            "teacher_noise",
            "student_signal",
            "student_noise",
        ):
            row[k] = float(np.mean([r[k] for r in records]))
        for endpoint in ["teacher", "student"]:
            s, n = row[endpoint + "_signal"], row[endpoint + "_noise"]
            row[endpoint + "_snr_db"] = 10 * math.log10(s / n) if n > 0 and s > 0 else None
        out.append(row)
    return out


def shared_summary(chunks):
    """For one named operation, estimate a shared residual only on OTHER scenes.
    This is a readout correction using teacher calibration, not a deployable editor.
    """
    out = []
    for (lang, kind), by_scene in chunks.items():
        require(set(by_scene) == set(range(12)), "跨语境诊断缺少场景")
        # First-order displacement averaged over the other factor. Never mix axes.
        y = np.stack([by_scene[j] for j in range(12)]).astype(np.float64)
        # [scene, 4, T + arms, regions, width]
        for key, (one, two, three, four) in [("x", (1, 0, 3, 2)), ("y", (2, 0, 3, 1))]:
            changes = (y[:, one] - y[:, two] + y[:, three] - y[:, four]) * 0.5
            e = changes[:, 1:] - changes[:, :1]
            for j, arm in enumerate(ALL):
                r = e[:, j]
                mean = r.mean(axis=0)
                correction = (r.sum(axis=0) - r) / 11
                mse = float(np.mean(r * r))
                shared = float(np.mean(mean * mean))
                residual = float(np.mean((r - mean) ** 2))
                held = float(np.mean((r - correction) ** 2))
                require(abs(shared + residual - mse) < 1e-9 * (1 + mse), "共同响应分解失败")
                out.append(
                    dict(
                        language=lang,
                        kind=kind,
                        axis=key,
                        arm=arm,
                        mse=mse,
                        shared=shared,
                        context=residual,
                        loo_corrected_mse=held,
                        loo_skill=1 - held / mse if mse else None,
                    )
                )
    return out


def precision_gap(rows):
    """Use the SAME paired scenes for the observed F advantage and its change of precision."""
    out = []
    for (cohort,), part in aggregate(
        [r for r in rows if r["order"] == "second" and r["arm"] in ("H2-E", "H2-F")], ["cohort"]
    ).items():
        idx = {(r["group"], r["arm"], r["mode"]): r for r in part}
        entries = sorted({(r["group"], r["scene"]) for r in part})
        groups = [key for key, _ in entries]

        def gain(mode, field="loss"):
            return np.array([idx[k, "H2-E", mode][field] - idx[k, "H2-F", mode][field] for k in groups])

        measures = {
            "gain_bf16": gain("bf16"),
            "gain_fp32_same": gain("fp32_same"),
            "gain_fp32_raw": gain("fp32_raw"),
            "gain_change_bf16_minus_same": gain("bf16") - gain("fp32_same"),
            "gain_change_same_minus_raw": gain("fp32_same") - gain("fp32_raw"),
            "gain_change_final_rounding": gain("rounded") - gain("fp32_same"),
            "teacher_rounding_contrast_fixed_scale": gain("bf16", "teacher_only")
            - gain("bf16", "reference"),
            "student_rounding_contrast_fixed_scale": gain("bf16", "student_only")
            - gain("bf16", "reference"),
        }
        for key, v in measures.items():
            ci = [None, None]
            if cohort == "fresh":
                blocks = np.array([v[[s == j for _, s in entries]].mean() for j in range(12)])
                boot = np.random.default_rng(230042).integers(0, 12, (10000, 12))
                ci = np.quantile(blocks[boot].mean(1), [0.025, 0.975]).tolist()
            out.append(dict(cohort=cohort, endpoint=key, value=float(v.mean()), low=ci[0], high=ci[1]))
    return out
