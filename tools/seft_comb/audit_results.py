"""Reusable Forensic Audit CLI for SEFT-COMB MOSS-Image Experiment Archives (v1 / v2 / v3 / 2B).

Ingests one or more `seft-comb-*.zip` archives (eval zips and/or train-logs zips) or unpacked
directories and computes:
  1. Master arm comparison table (factorial strict, binding_strict, soft, sub-metrics, ZH/EN split,
     rows/named layout split, wild strict/soft, foils, INT4 footprint) with deltas vs Qwen-9B & v1.
  2. Exact paired statistical tests across every arm pair on shared (row_id, seed) items:
     - Exact two-sided McNemar test on binary `strict` and `binding_strict`
     - Two-sided paired t-test on continuous `soft_score` (overall, ZH-only, EN-only)
  3. Exact SEFT 12-13 Walsh-Fourier gap spectra (`Qwen - arm` and pairwise `A - B`) via
     `factorial_eval.analyze_factorial_coset`, including 1st/2nd/3rd+ order variance splits and
     key binding interactions (`layout_form x order_flip`, `lang x layout_form`, etc.).
  4. COMB slot health (`sink_mass`, `active_mass`, `alpha`, `slot_div`, `salience`), automatic
     `do(slot=0)` causal intervention drop tests, `T`-scaling OLS slope analysis, and automatic
     INT4 `seft_jacobian` vs `rtn` rescue statistics.
  5. Training log audit (`best_score`, dev body/suffix/refiner RMSE, dev T-scaling curve, params).

Usage:
    PYTHONPATH=tools .tmp/h23-env/bin/python -m seft_comb.audit_results \\
        /Users/hexiguan/Downloads/seft-comb-eval_main.zip \\
        /Users/hexiguan/Downloads/seft-comb-eval_arm13.zip \\
        /Users/hexiguan/Downloads/seft-comb-train-logs.zip
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

from .factorial_eval import analyze_factorial_coset


# ---------------------------------------------------------------------------
# Zero-Dependency Exact Statistical Tests (Paired t-test & Exact McNemar)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-12) -> float:
    """Lentz continued fraction for incomplete beta function (Numerical Recipes 6.4)."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for x in [0, 1], a > 0, b > 0."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for Student's t distribution with `df` degrees of freedom."""
    if df <= 0:
        return 1.0
    if math.isnan(t_stat):
        return 1.0
    if math.isinf(t_stat):
        return 0.0
    x = df / (df + t_stat * t_stat)
    return float(min(1.0, max(0.0, regularized_incomplete_beta(x, 0.5 * df, 0.5))))


def paired_t_test(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> dict[str, Any]:
    """Two-sided paired t-test for (a - b)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or xa.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {xa.shape} vs {xb.shape}")
    n = int(xa.size)
    if n < 2:
        diff = float(np.mean(xa - xb)) if n == 1 else 0.0
        return {"n": n, "mean_diff": diff, "std_diff": 0.0, "se": 0.0, "t": 0.0, "p": 1.0}
    d = xa - xb
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1))
    se = std_d / math.sqrt(n)
    if se <= 1e-15:
        t_val = 0.0 if abs(mean_d) <= 1e-15 else math.copysign(float("inf"), mean_d)
        p_val = 1.0 if abs(mean_d) <= 1e-15 else 0.0
    else:
        t_val = mean_d / se
        p_val = student_t_two_sided_p(t_val, n - 1)
    return {
        "n": n,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "se": se,
        "t": t_val,
        "p": p_val,
    }


def mcnemar_exact_test(a_bin: np.ndarray | list[int], b_bin: np.ndarray | list[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes (a vs b).

    n10 = count(a==1 and b==0) [a wins], n01 = count(a==0 and b==1) [b wins].
    """
    xa = np.asarray(a_bin, dtype=np.int32)
    xb = np.asarray(b_bin, dtype=np.int32)
    if xa.shape != xb.shape or xa.ndim != 1:
        raise ValueError(f"Expected matching 1D binary arrays, got {xa.shape} vs {xb.shape}")
    n = int(xa.size)
    n11 = int(np.sum((xa == 1) & (xb == 1)))
    n10 = int(np.sum((xa == 1) & (xb == 0)))
    n01 = int(np.sum((xa == 0) & (xb == 1)))
    n00 = int(np.sum((xa == 0) & (xb == 0)))
    disc = n10 + n01
    if disc == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        k = min(n10, n01)
        # Exact two-sided binomial p = 2 * sum_{i=0..k} C(disc, i) * 0.5^disc
        log_half = -disc * math.log(2.0)
        tail = sum(math.exp(math.lgamma(disc + 1) - math.lgamma(i + 1) - math.lgamma(disc - i + 1) + log_half) for i in range(k + 1))
        p_exact = min(1.0, 2.0 * tail)
        chi2_cc = (max(abs(n10 - n01) - 1.0, 0.0) ** 2) / disc
    return {
        "n": n,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "delta": (n10 - n01) / max(n, 1),
        "chi2_cc": chi2_cc,
        "p_exact": p_exact,
    }


def ols_slope(xs: list[float], ys: list[float]) -> dict[str, float]:
    """Simple OLS linear regression y = intercept + slope * x."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 2 or np.allclose(x, x[0]):
        return {"slope": 0.0, "intercept": float(np.mean(y)) if y.size else 0.0, "r2": 0.0}
    xm, ym = float(np.mean(x)), float(np.mean(y))
    dx, dy = x - xm, y - ym
    denom = float(np.sum(dx * dx))
    slope = float(np.sum(dx * dy) / denom)
    intercept = ym - slope * xm
    ss_tot = float(np.sum(dy * dy))
    ss_res = float(np.sum((y - (intercept + slope * x)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0
    return {"slope": slope, "intercept": intercept, "r2": r2}


# ---------------------------------------------------------------------------
# Archive Loader (supports .zip files or unpacked directories, eval & train)
# ---------------------------------------------------------------------------


def _read_json_member(src: Path, member: str) -> Any | None:
    if src.is_dir():
        fp = src / member
        return json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else None
    with ZipFile(src) as z:
        if member in z.namelist():
            return json.loads(z.read(member).decode("utf-8"))
    return None


def _list_members(src: Path) -> list[str]:
    if src.is_dir():
        return [str(p.relative_to(src)) for p in sorted(src.rglob("*")) if p.is_file()]
    with ZipFile(src) as z:
        return z.namelist()


def load_archive(path: Path) -> dict[str, Any]:
    """Load an eval or train-logs zip/dir into a normalized bundle dict."""
    members = set(_list_members(path))
    label = path.stem if path.is_file() else path.name

    # Train logs archive
    if "all_train_summaries.json" in members or any(m.endswith("/summary.json") for m in members):
        summaries: dict[str, Any] = {}
        histories: dict[str, Any] = {}
        configs: dict[str, Any] = {}
        all_sum = _read_json_member(path, "all_train_summaries.json")
        if isinstance(all_sum, dict):
            summaries.update(all_sum)
        for m in sorted(members):
            if m.endswith("/summary.json"):
                arm = m.split("/")[0]
                summaries[arm] = _read_json_member(path, m)
            elif m.endswith("/history.json"):
                arm = m.split("/")[0]
                histories[arm] = _read_json_member(path, m)
            elif m.endswith("/config.json"):
                arm = m.split("/")[0]
                configs[arm] = _read_json_member(path, m)
        return {
            "kind": "train_logs",
            "label": label,
            "path": str(path),
            "summaries": summaries,
            "histories": histories,
            "configs": configs,
        }

    # Eval archive
    if "ratings.json" not in members or "rows.json" not in members:
        raise ValueError(f"Unrecognized SEFT-COMB archive (missing ratings.json/rows.json): {path}")

    rows = _read_json_member(path, "rows.json")
    ratings = _read_json_member(path, "ratings.json")
    arm_meta = _read_json_member(path, "arm_meta.json") or {}
    report = _read_json_member(path, "seft_report.json") or {}
    render_stats = _read_json_member(path, "render_stats.json") or {}
    arms = report.get("arms") or sorted({v["arm"] for v in ratings.values()})
    seeds = report.get("seeds") or sorted({int(v["seed"]) for v in ratings.values()})

    return {
        "kind": "eval",
        "label": label,
        "path": str(path),
        "rows": rows,
        "ratings": ratings,
        "arm_meta": arm_meta,
        "report": report,
        "render_stats": render_stats,
        "arms": arms,
        "seeds": seeds,
    }


def merge_eval_archives(
    eval_bundles: list[dict[str, Any]],
    *,
    disambiguate_duplicates: bool = False,
) -> dict[str, Any]:
    """Merge multiple eval archives into one unified arm/rating table for cross-archive comparisons."""
    rows_by_id: dict[str, dict[str, Any]] = {}
    arm_order: list[str] = []
    ratings_by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    meta_by_arm: dict[str, dict[str, Any]] = {}
    source_by_arm: dict[str, str] = {}

    for bundle in eval_bundles:
        for r in bundle["rows"]:
            rows_by_id.setdefault(r["id"], r)
        for arm in bundle["arms"]:
            target_arm = arm
            if target_arm in ratings_by_arm:
                if not disambiguate_duplicates:
                    # Keep first occurrence (e.g., canonical Qwen from eval_main) unless asked
                    continue
                target_arm = f"{bundle['label']}::{arm}"
            arm_order.append(target_arm)
            ratings_by_arm[target_arm] = {}
            meta_by_arm[target_arm] = dict(bundle["arm_meta"].get(arm, {}))
            source_by_arm[target_arm] = bundle["label"]
            for rec in bundle["ratings"].values():
                if rec["arm"] == arm:
                    ratings_by_arm[target_arm][(rec["id"], int(rec["seed"]))] = rec

    return {
        "rows_by_id": rows_by_id,
        "rows": list(rows_by_id.values()),
        "arms": arm_order,
        "ratings_by_arm": ratings_by_arm,
        "meta_by_arm": meta_by_arm,
        "source_by_arm": source_by_arm,
    }


# ---------------------------------------------------------------------------
# Metric Aggregation, Pairwise Tests, Walsh-Fourier Gaps, COMB Health
# ---------------------------------------------------------------------------


def compute_arm_metrics(merged: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows_by_id = merged["rows_by_id"]
    out: dict[str, dict[str, Any]] = {}

    for arm in merged["arms"]:
        recs = list(merged["ratings_by_arm"][arm].values())
        fact = [x for x in recs if x["kind"] == "factorial"]
        wild = [x for x in recs if x["kind"] == "wild"]

        def avg(items: list[dict[str, Any]], key: str) -> float:
            return float(np.mean([x[key] for x in items])) if items else 0.0

        zh_f = [x for x in fact if rows_by_id[x["id"]]["lang"] == "zh"]
        en_f = [x for x in fact if rows_by_id[x["id"]]["lang"] == "en"]
        rows_f = [x for x in fact if rows_by_id[x["id"]]["layout_form"] == "rows"]
        named_f = [x for x in fact if rows_by_id[x["id"]]["layout_form"] == "named"]
        meta = merged["meta_by_arm"].get(arm, {})
        qstats = meta.get("quant_stats") or {}

        out[arm] = {
            "source": merged["source_by_arm"][arm],
            "factorial_n": len(fact),
            "strict": avg(fact, "strict"),
            "strict_hits": int(sum(x["strict"] for x in fact)),
            "binding_strict": avg(fact, "binding_strict"),
            "soft": avg(fact, "soft_score"),
            "count_ok": avg(fact, "count_ok"),
            "color_ok": avg(fact, "color_ok"),
            "placement_ok": avg(fact, "placement_ok"),
            "banner_ok": avg(fact, "banner_ok"),
            "bg_ok": avg(fact, "bg_ok"),
            "zh_strict": avg(zh_f, "strict"),
            "en_strict": avg(en_f, "strict"),
            "zh_soft": avg(zh_f, "soft_score"),
            "en_soft": avg(en_f, "soft_score"),
            "rows_placement": avg(rows_f, "placement_ok"),
            "named_placement": avg(named_f, "placement_ok"),
            "wild_n": len(wild),
            "wild_strict": avg(wild, "strict"),
            "wild_hits": int(sum(x["strict"] for x in wild)),
            "wild_soft": avg(wild, "soft_score"),
            "foil_hits": int(sum(x["foil_hit"] for x in fact + wild)),
            "int4_gb": qstats.get("packed_int4_gb"),
            "weight_rel_l2": qstats.get("mean_weight_rel_l2"),
        }
    return out


def compare_arm_pair(
    merged: dict[str, Any], arm_a: str, arm_b: str, *, kind: str = "factorial"
) -> dict[str, Any]:
    """Paired McNemar (strict, binding_strict) + paired t-test (soft, ZH soft, EN soft) for (arm_a - arm_b)."""
    rows_by_id = merged["rows_by_id"]
    ra = merged["ratings_by_arm"][arm_a]
    rb = merged["ratings_by_arm"][arm_b]
    keys = sorted(k for k in (set(ra) & set(rb)) if ra[k]["kind"] == kind)
    if not keys:
        return {"arm_a": arm_a, "arm_b": arm_b, "n": 0}

    a_soft = [float(ra[k]["soft_score"]) for k in keys]
    b_soft = [float(rb[k]["soft_score"]) for k in keys]
    a_strict = [int(ra[k]["strict"]) for k in keys]
    b_strict = [int(rb[k]["strict"]) for k in keys]

    res: dict[str, Any] = {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n": len(keys),
        "soft_t": paired_t_test(a_soft, b_soft),
        "strict_mcnemar": mcnemar_exact_test(a_strict, b_strict),
    }
    if kind == "factorial":
        a_bind = [int(ra[k]["binding_strict"]) for k in keys]
        b_bind = [int(rb[k]["binding_strict"]) for k in keys]
        res["binding_mcnemar"] = mcnemar_exact_test(a_bind, b_bind)
        for lang in ("zh", "en"):
            lkeys = [k for k in keys if rows_by_id[k[0]]["lang"] == lang]
            if lkeys:
                res[f"{lang}_soft_t"] = paired_t_test(
                    [float(ra[k]["soft_score"]) for k in lkeys],
                    [float(rb[k]["soft_score"]) for k in lkeys],
                )
                res[f"{lang}_strict_mcnemar"] = mcnemar_exact_test(
                    [int(ra[k]["strict"]) for k in lkeys],
                    [int(rb[k]["strict"]) for k in lkeys],
                )
        for lf in ("rows", "named"):
            fkeys = [k for k in keys if rows_by_id[k[0]]["layout_form"] == lf]
            if fkeys:
                res[f"{lf}_placement_mcnemar"] = mcnemar_exact_test(
                    [int(ra[k]["placement_ok"]) for k in fkeys],
                    [int(rb[k]["placement_ok"]) for k in fkeys],
                )
    return res


def compute_walsh_gap_spectra(
    merged: dict[str, Any],
    *,
    reference_arm: str = "Qwen",
    metric: str = "soft_score",
) -> dict[str, Any]:
    """Compute exact SEFT 12-13 Walsh-Fourier spectrum of `Qwen - arm` (positive = teacher advantage)
    for every arm sharing a complete 64-run or 256-run factorial family with `reference_arm`.
    """
    if reference_arm not in merged["ratings_by_arm"]:
        return {}
    rows_by_id = merged["rows_by_id"]
    ref_map = merged["ratings_by_arm"][reference_arm]

    # Group factorial rows by family
    by_family: dict[int, list[dict[str, Any]]] = {}
    for r in merged["rows"]:
        if r.get("kind") == "factorial":
            by_family.setdefault(int(r["family"]), []).append(r)

    def _per_row_mean(arm_map: dict[tuple[str, int], dict[str, Any]], row_id: str) -> float | None:
        vals = [float(v[metric]) for (rid, _s), v in arm_map.items() if rid == row_id]
        return float(np.mean(vals)) if vals else None

    spectra: dict[str, Any] = {}
    # Reference arm self-spectrum
    ref_self: dict[str, Any] = {}
    for fam, frows in sorted(by_family.items()):
        pairs = [(r["state_idx"], _per_row_mean(ref_map, r["id"])) for r in frows]
        valid = [(s, v) for s, v in pairs if v is not None]
        if len(valid) in (64, 256):
            ref_self[str(fam)] = analyze_factorial_coset([s for s, _ in valid], [v for _, v in valid])
    spectra[f"__ref__:{reference_arm}"] = ref_self

    for arm in merged["arms"]:
        if arm == reference_arm:
            continue
        arm_map = merged["ratings_by_arm"][arm]
        fam_gaps: dict[str, Any] = {}
        for fam, frows in sorted(by_family.items()):
            s_idx: list[int] = []
            gaps: list[float] = []
            for r in frows:
                vr = _per_row_mean(ref_map, r["id"])
                va = _per_row_mean(arm_map, r["id"])
                if vr is not None and va is not None:
                    s_idx.append(r["state_idx"])
                    # Gap = Qwen - arm (positive means student trails teacher)
                    gaps.append(vr - va)
            if len(s_idx) in (64, 256):
                fam_gaps[str(fam)] = analyze_factorial_coset(s_idx, gaps)
        if fam_gaps:
            spectra[f"{reference_arm}_minus_{arm}"] = fam_gaps
    return spectra


def analyze_comb_and_special_pairs(merged: dict[str, Any]) -> dict[str, Any]:
    """Extract COMB slot health, do(slot=0) causal drops, T-scaling slopes, and INT4 rescue stats."""
    arms = merged["arms"]
    arm_set = set(arms)
    meta_by_arm = merged["meta_by_arm"]
    metrics = compute_arm_metrics(merged)

    # 1. Slot health per COMB / looped arm
    slot_health: dict[str, dict[str, Any]] = {}
    for arm in arms:
        m = meta_by_arm.get(arm, {})
        keys_of_interest = (
            "num_loops",
            "mean_sink_mass",
            "mean_active_mass",
            "mean_alpha",
            "mean_alpha_body",
            "mean_alpha_suffix",
            "mean_slot_div",
            "mean_salience",
            "mean_last_rel_delta",
            "ablate_slots",
        )
        present = {k: m[k] for k in keys_of_interest if k in m}
        if any(k in present for k in ("mean_sink_mass", "mean_salience", "mean_alpha", "mean_last_rel_delta")):
            slot_health[arm] = present

    # 2. do(slot=0) causal intervention pairs
    do_slot_checks: list[dict[str, Any]] = []
    for arm in arms:
        if arm.endswith("_doSlot0"):
            base = arm[: -len("_doSlot0")]
            if base in arm_set:
                # drop = ablated - base (negative means ablating slots HURT performance -> causal!)
                cmp = compare_arm_pair(merged, arm, base, kind="factorial")
                drop_soft = cmp["soft_t"]["mean_diff"]
                drop_p = cmp["soft_t"]["p"]
                if abs(drop_soft) < 0.015 and drop_p > 0.10:
                    verdict = "BYPASS_COLLAPSE"
                elif drop_soft < -0.015 and drop_p < 0.05:
                    verdict = "CAUSAL_SLOT_RELIANCE"
                elif drop_soft < 0:
                    verdict = "WEAK_CAUSAL_SIGNAL"
                else:
                    verdict = "NEGATIVE_SLOT_EFFECT"
                do_slot_checks.append(
                    {
                        "base_arm": base,
                        "ablated_arm": arm,
                        "base_soft": metrics[base]["soft"],
                        "ablated_soft": metrics[arm]["soft"],
                        "drop_soft": drop_soft,
                        "drop_soft_t": cmp["soft_t"]["t"],
                        "drop_soft_p": drop_p,
                        "drop_strict": cmp["strict_mcnemar"]["delta"],
                        "drop_strict_p": cmp["strict_mcnemar"]["p_exact"],
                        "drop_zh_soft": cmp.get("zh_soft_t", {}).get("mean_diff", 0.0),
                        "drop_en_soft": cmp.get("en_soft_t", {}).get("mean_diff", 0.0),
                        "drop_rows_plc": metrics[arm]["rows_placement"] - metrics[base]["rows_placement"],
                        "drop_named_plc": metrics[arm]["named_placement"] - metrics[base]["named_placement"],
                        "verdict": verdict,
                    }
                )

    # 3. T-scaling sweeps (group `<base>` + `<base>_T<k>`)
    t_groups: dict[str, list[tuple[int, str]]] = {}
    t_pat = re.compile(r"^(.+)_T(\d+)$")
    for arm in arms:
        mo = t_pat.match(arm)
        if mo:
            base, t_str = mo.group(1), mo.group(2)
            t_groups.setdefault(base, []).append((int(t_str), arm))
    t_scaling: list[dict[str, Any]] = []
    for base, items in sorted(t_groups.items()):
        pts = list(items)
        if base in arm_set:
            t_base = int(meta_by_arm.get(base, {}).get("num_loops", 4))
            if all(t != t_base for t, _ in pts):
                pts.append((t_base, base))
        pts.sort(key=lambda x: x[0])
        if len(pts) >= 2:
            ts = [float(t) for t, _ in pts]
            softs = [metrics[a]["soft"] for _, a in pts]
            stricts = [metrics[a]["strict"] for _, a in pts]
            plcs = [metrics[a]["placement_ok"] for _, a in pts]
            end_cmp = compare_arm_pair(merged, pts[-1][1], pts[0][1], kind="factorial")
            t_scaling.append(
                {
                    "base_arm": base,
                    "points": [
                        {
                            "T": t,
                            "arm": a,
                            "soft": metrics[a]["soft"],
                            "strict": metrics[a]["strict"],
                            "placement": metrics[a]["placement_ok"],
                            "rel_delta": meta_by_arm.get(a, {}).get("mean_last_rel_delta"),
                        }
                        for t, a in pts
                    ],
                    "soft_slope": ols_slope(ts, softs),
                    "strict_slope": ols_slope(ts, stricts),
                    "placement_slope": ols_slope(ts, plcs),
                    "monotonic_soft": all(softs[i] <= softs[i + 1] + 1e-12 for i in range(len(softs) - 1)),
                    "high_vs_low_t": end_cmp["soft_t"],
                }
            )

    # 4. INT4 quantization rescue (`seft_jacobian` / `seft_gn` vs `rtn` vs FP/BF16 base)
    int4_checks: list[dict[str, Any]] = []
    for arm in arms:
        for suffix, method_tag in (
            ("_int4_seft_jacobian", "seft_jacobian"),
            ("_int4_seft_gn", "seft_gn"),
        ):
            if arm.endswith(suffix):
                base = arm[: -len(suffix)]
                rtn_arm = f"{base}_int4_rtn"
                entry: dict[str, Any] = {
                    "base_arm": base,
                    "method": method_tag,
                    "seft_arm": arm,
                    "int4_gb": metrics[arm]["int4_gb"],
                    "seft_soft": metrics[arm]["soft"],
                    "seft_strict": metrics[arm]["strict"],
                    "seft_zh_soft": metrics[arm]["zh_soft"],
                    "seft_en_soft": metrics[arm]["en_soft"],
                }
                if base in arm_set:
                    vs_fp = compare_arm_pair(merged, arm, base, kind="factorial")
                    entry["seft_vs_fp_soft"] = vs_fp["soft_t"]
                    entry["seft_vs_fp_strict"] = vs_fp["strict_mcnemar"]
                    entry["seft_vs_fp_zh"] = vs_fp.get("zh_soft_t")
                    entry["seft_vs_fp_en"] = vs_fp.get("en_soft_t")
                if rtn_arm in arm_set:
                    vs_rtn = compare_arm_pair(merged, arm, rtn_arm, kind="factorial")
                    entry["rtn_arm"] = rtn_arm
                    entry["rtn_soft"] = metrics[rtn_arm]["soft"]
                    entry["rtn_strict"] = metrics[rtn_arm]["strict"]
                    entry["seft_vs_rtn_soft"] = vs_rtn["soft_t"]
                    entry["seft_vs_rtn_strict"] = vs_rtn["strict_mcnemar"]
                    if base in arm_set:
                        rtn_vs_fp = compare_arm_pair(merged, rtn_arm, base, kind="factorial")
                        entry["rtn_vs_fp_soft"] = rtn_vs_fp["soft_t"]
                int4_checks.append(entry)

    return {
        "slot_health": slot_health,
        "do_slot_checks": do_slot_checks,
        "t_scaling": t_scaling,
        "int4_checks": int4_checks,
    }


def summarize_train_logs(train_bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bundle in train_bundles:
        for arm, s in bundle["summaries"].items():
            t_dev = s.get("t_scaling_dev") or {}
            t_pts = sorted(
                ((int(k[1:]), v) for k, v in t_dev.items() if k.startswith("T") and k[1:].isdigit()),
                key=lambda x: x[0],
            )
            t_slope = None
            if len(t_pts) >= 2:
                t_slope = ols_slope(
                    [float(t) for t, _ in t_pts],
                    [float(v["body_rmse"]) for _, v in t_pts],
                )["slope"]
            hist = bundle["histories"].get(arm) or []
            last_train = hist[-1].get("train_metrics", {}) if hist else {}
            best_key = "T4" if "T4" in t_dev else (next(iter(t_dev)) if t_dev else None)
            dev_main = t_dev.get(best_key, {}) if best_key else {}
            params = s.get("params") or {}
            rows.append(
                {
                    "source": bundle["label"],
                    "arm": arm,
                    "best_step": s.get("best_step"),
                    "best_score": s.get("best_score"),
                    "elapsed_min": (s.get("elapsed_seconds") or 0.0) / 60.0,
                    "total_params_m": (params.get("total_params") or 0) / 1e6,
                    "head_params_m": (params.get("head_params") or 0) / 1e6,
                    "trainable_params_m": (params.get("trainable_params") or 0) / 1e6,
                    "body_rmse": dev_main.get("body_rmse"),
                    "suffix_rmse": dev_main.get("suffix_rmse"),
                    "refiner_rmse": dev_main.get("refiner_rmse"),
                    "body_cos": dev_main.get("body_cos"),
                    "dev_t_rmse_slope": t_slope,
                    "t_dev_body": {f"T{t}": round(float(v["body_rmse"]), 4) for t, v in t_pts},
                    "last_sink_mass": last_train.get("sink_mass"),
                    "last_alpha_mean": last_train.get("alpha_mean"),
                    "last_alpha_body": last_train.get("alpha_body"),
                    "last_alpha_suffix": last_train.get("alpha_suffix"),
                    "last_slot_div": last_train.get("slot_div"),
                    "last_salience": last_train.get("salience"),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Full Audit Runner & Crisp Report Formatter
# ---------------------------------------------------------------------------


def run_audit(
    paths: list[Path],
    *,
    reference_arm: str = "Qwen",
    v1_anchor_arm: str = "arm0_full24",
    disambiguate_duplicates: bool = False,
) -> dict[str, Any]:
    eval_bundles = []
    train_bundles = []
    for p in paths:
        b = load_archive(p)
        if b["kind"] == "eval":
            eval_bundles.append(b)
        else:
            train_bundles.append(b)

    result: dict[str, Any] = {
        "inputs": [str(p) for p in paths],
        "reference_arm": reference_arm,
        "v1_anchor_arm": v1_anchor_arm,
        "train_audit": summarize_train_logs(train_bundles),
    }
    if not eval_bundles:
        return result

    merged = merge_eval_archives(eval_bundles, disambiguate_duplicates=disambiguate_duplicates)
    arm_metrics = compute_arm_metrics(merged)
    ref = reference_arm if reference_arm in arm_metrics else merged["arms"][0]

    # All pairwise tests across every arm pair
    pairwise: list[dict[str, Any]] = []
    arms = merged["arms"]
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            pairwise.append(compare_arm_pair(merged, arms[i], arms[j], kind="factorial"))

    walsh_gaps = compute_walsh_gap_spectra(merged, reference_arm=ref, metric="soft_score")
    walsh_strict_gaps = compute_walsh_gap_spectra(merged, reference_arm=ref, metric="strict")
    special = analyze_comb_and_special_pairs(merged)

    result.update(
        {
            "resolved_reference": ref,
            "arms": arms,
            "arm_metrics": arm_metrics,
            "pairwise_tests": pairwise,
            "walsh_soft_gaps": walsh_gaps,
            "walsh_strict_gaps": walsh_strict_gaps,
            **special,
        }
    )
    return result


def _sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def format_audit_report(audit: dict[str, Any], *, all_pairs: bool = False) -> str:
    lines: list[str] = []

    if audit.get("train_audit"):
        lines.append("=== 1. TRAINING LOG AUDIT ===")
        lines.append(
            f"{'Arm':26s} | {'Params(H/T)':13s} | {'Best@Step':12s} | {'Body':6s} {'Suf':6s} {'Ref':6s} {'Cos':6s} | {'T-slope':8s} | {'COMB Health'}"
        )
        lines.append("-" * 114)
        for r in audit["train_audit"]:
            ref_s = f"{r['refiner_rmse']:.4f}" if r["refiner_rmse"] is not None else "   n/a"
            sl_s = f"{r['dev_t_rmse_slope']:+.5f}" if r["dev_t_rmse_slope"] is not None else "     n/a"
            h_parts = []
            if r["last_sink_mass"]:
                h_parts.append(f"sink={r['last_sink_mass']:.2f}")
            if r.get("last_alpha_body") or r.get("last_alpha_suffix"):
                h_parts.append(f"ab={r['last_alpha_body']:.2f}/as={r['last_alpha_suffix']:.2f}")
            elif r["last_alpha_mean"]:
                h_parts.append(f"a={r['last_alpha_mean']:.2f}")
            if r["last_slot_div"]:
                h_parts.append(f"div={r['last_slot_div']:.3f}")
            if r["last_salience"]:
                h_parts.append(f"sal={r['last_salience']:.4f}")
            lines.append(
                f"{r['arm']:26s} | {r['head_params_m']:5.1f}/{r['total_params_m']:5.1f}M | "
                f"{r['best_score']:.4f}@{r['best_step']:4d} | "
                f"{(r['body_rmse'] or 0):.4f} {(r['suffix_rmse'] or 0):.4f} {ref_s} {(r['body_cos'] or 0):.4f} | "
                f"{sl_s:8s} | {' '.join(h_parts) or '-'}"
            )
        lines.append("")

    if "arm_metrics" not in audit:
        return "\n".join(lines)

    ref = audit["resolved_reference"]
    anchor = audit["v1_anchor_arm"] if audit["v1_anchor_arm"] in audit["arm_metrics"] else None
    am = audit["arm_metrics"]

    lines.append(f"=== 2. MASTER COMPARISON TABLE (ref={ref}" + (f", v1_anchor={anchor}" if anchor else "") + ") ===")
    lines.append(
        f"{'Arm':38s} | {'Strict':6s} {'Bind':6s} {'Soft':6s} | {'ΔRef':7s} | "
        f"{'Cnt':4s} {'Col':4s} {'Plc':4s} {'Ban':4s} | {'ZH/EN str':9s} {'ZH/EN sft':11s} | {'Row/Nam':9s} | {'Wild':8s} {'GB':5s}"
    )
    lines.append("-" * 144)
    for arm in audit["arms"]:
        m = am[arm]
        d_ref = m["soft"] - am[ref]["soft"]
        gb_s = f"{m['int4_gb']:.3f}" if m["int4_gb"] is not None else "  -  "
        wild_s = f"{m['wild_hits']:2d}/{m['wild_n']:<2d}" if m["wild_n"] else "  -  "
        lines.append(
            f"{arm:38s} | {m['strict']:.3f}  {m['binding_strict']:.3f}  {m['soft']:.3f}  | {d_ref:+.4f} | "
            f"{m['count_ok']:.2f} {m['color_ok']:.2f} {m['placement_ok']:.2f} {m['banner_ok']:.2f} | "
            f"{m['zh_strict']:.2f}/{m['en_strict']:.2f} | {m['zh_soft']:.3f}/{m['en_soft']:.3f} | "
            f"{m['rows_placement']:.2f}/{m['named_placement']:.2f} | {wild_s:8s} {gb_s}"
        )
    lines.append("")

    # 3. COMB Slot Health + do(slot=0) + T-scaling + INT4 Rescue
    if audit["slot_health"] or audit["do_slot_checks"] or audit["t_scaling"] or audit["int4_checks"]:
        lines.append("=== 3. COMB SLOT HEALTH, CAUSAL ABLATION, T-SCALING & INT4 RESCUE ===")
        for arm, h in audit["slot_health"].items():
            parts = []
            for k in ("num_loops", "mean_sink_mass", "mean_active_mass", "mean_alpha", "mean_alpha_body", "mean_alpha_suffix", "mean_slot_div", "mean_salience", "mean_last_rel_delta"):
                if k in h:
                    v = h[k]
                    parts.append(f"{k.replace('mean_', '')}={v:.4f}" if isinstance(v, float) else f"{k}={v}")
            lines.append(f"  [Health] {arm:38s}: " + "  ".join(parts))

        for d in audit["do_slot_checks"]:
            lines.append(
                f"  [do(slot=0)] {d['base_arm']} -> {d['ablated_arm']}: "
                f"Δsoft={d['drop_soft']:+.4f} (t={d['drop_soft_t']:+.2f}, p={d['drop_soft_p']:.4g}{_sig_stars(d['drop_soft_p'])}) | "
                f"Δstrict={d['drop_strict']:+.3f} (McNemar p={d['drop_strict_p']:.4g}) | "
                f"ΔZH/EN={d['drop_zh_soft']:+.3f}/{d['drop_en_soft']:+.3f} | "
                f"Δrow/nam={d['drop_rows_plc']:+.2f}/{d['drop_named_plc']:+.2f} | VERDICT={d['verdict']}"
            )

        for ts in audit["t_scaling"]:
            pts_s = ", ".join(f"T{p['T']}:{p['soft']:.3f}(plc={p['placement']:.2f})" for p in ts["points"])
            hl = ts["high_vs_low_t"]
            lines.append(
                f"  [T-scaling] {ts['base_arm']}: {pts_s} | "
                f"slope(soft/T)={ts['soft_slope']['slope']:+.4f} (R2={ts['soft_slope']['r2']:.2f}), "
                f"slope(plc/T)={ts['placement_slope']['slope']:+.4f}, mono={ts['monotonic_soft']} | "
                f"T_hi-T_lo={hl['mean_diff']:+.4f} (t={hl['t']:+.2f}, p={hl['p']:.4g}{_sig_stars(hl['p'])})"
            )

        for q in audit["int4_checks"]:
            gb = f"{q['int4_gb']:.3f}GB" if q["int4_gb"] is not None else "?GB"
            mtag = q.get("method", "seft")
            s = f"  [INT4 {gb} {mtag}] {q['base_arm']}: soft={q['seft_soft']:.3f} (strict={q['seft_strict']:.3f}, ZH/EN={q['seft_zh_soft']:.3f}/{q['seft_en_soft']:.3f})"
            if "rtn_soft" in q:
                vr = q["seft_vs_rtn_soft"]
                vm = q["seft_vs_rtn_strict"]
                s += (
                    f" vs rtn={q['rtn_soft']:.3f} (strict={q['rtn_strict']:.3f}) -> "
                    f"RESCUE Δsoft={vr['mean_diff']:+.4f} (t={vr['t']:+.2f}, p={vr['p']:.4g}{_sig_stars(vr['p'])}), "
                    f"Δstrict={vm['delta']:+.3f} (McNemar {vm['n10']}:{vm['n01']}, p={vm['p_exact']:.4g})"
                )
            if "seft_vs_fp_soft" in q:
                vf = q["seft_vs_fp_soft"]
                dz = (q.get("seft_vs_fp_zh") or {}).get("mean_diff", 0.0)
                de = (q.get("seft_vs_fp_en") or {}).get("mean_diff", 0.0)
                s += f" | vs FP Δsoft={vf['mean_diff']:+.4f} (ZH/EN={dz:+.3f}/{de:+.3f}, p={vf['p']:.4g})"
            lines.append(s)
        lines.append("")

    # 4. SEFT 12-13 Walsh-Fourier Gap Spectra (Qwen - arm)
    lines.append(f"=== 4. SEFT 12-13 WALSH-FOURIER GAP SPECTRA ({ref} - arm, Soft Score, Fam 0) ===")
    for gap_name, fam_map in audit["walsh_soft_gaps"].items():
        f0 = fam_map.get("0")
        if not f0:
            continue
        fr = f0["order_fraction"]
        top_me = ", ".join(
            f"{d['name']}={d['effect_diff']:+.3f}({100*d['frac']:.0f}%)" for d in f0["main_effects"][:3]
        )
        top_in = ", ".join(
            f"{d['name']}={d['coef']:+.3f}({100*d['frac']:.0f}%)" for d in f0["interactions"][:3]
        )
        # Highlight canonical layout x order interaction explicitly
        lo_int = next((d for d in f0["interactions"] if d["name"] == "layout_form x order_flip"), None)
        lo_str = f" | lay×ord={lo_int['coef']:+.3f}({100*lo_int['frac']:.0f}%)" if lo_int else ""
        lines.append(
            f"  {gap_name:44s} | mean={f0['mean']:+.4f} rms={f0['total_rms']:.3f} "
            f"O1/O2/O3+={100*fr['1']:4.1f}/{100*fr['2']:4.1f}/{100*fr['3plus_resid']:4.1f}%"
        )
        lines.append(f"      ME: {top_me} | INT: {top_in}{lo_str}")
    lines.append("")

    # 5. Paired Significance Tests
    lines.append("=== 5. PAIRED SIGNIFICANCE TESTS (McNemar strict & Paired t-test soft, A - B) ===")
    shown = 0
    for pw in audit["pairwise_tests"]:
        if pw["n"] == 0:
            continue
        st = pw["soft_t"]
        mc = pw["strict_mcnemar"]
        interesting = (
            all_pairs
            or st["p"] < 0.05
            or mc["p_exact"] < 0.05
            or pw["arm_a"] in (ref, anchor)
            or pw["arm_b"] in (ref, anchor)
            or pw["arm_a"].split("_")[0] == pw["arm_b"].split("_")[0]
        )
        if not interesting:
            continue
        shown += 1
        zh_d = pw.get("zh_soft_t", {}).get("mean_diff", 0.0)
        en_d = pw.get("en_soft_t", {}).get("mean_diff", 0.0)
        lines.append(
            f"  {pw['arm_a']:32s} vs {pw['arm_b']:32s} | "
            f"Δsoft={st['mean_diff']:+.4f} (t={st['t']:+5.2f}, p={st['p']:.4g}{_sig_stars(st['p']):3s}) | "
            f"Δstrict={mc['delta']:+.3f} ({mc['n10']:2d}:{mc['n01']:2d}, p={mc['p_exact']:.4g}{_sig_stars(mc['p_exact']):3s}) | "
            f"ZH/EN={zh_d:+.3f}/{en_d:+.3f}"
        )
    if shown == 0:
        lines.append("  (No pairs matched filter; pass --all-pairs to print every pair.)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="SEFT-COMB Forensic Results Auditor")
    p.add_argument("archives", nargs="+", type=Path, help="One or more seft-comb-*.zip files or directories")
    p.add_argument("--ref", default="Qwen", help="Reference arm name for Walsh gap spectra (default: Qwen)")
    p.add_argument("--v1-anchor", default="arm0_full24", help="v1 anchor arm name for comparison")
    p.add_argument("--disambiguate", action="store_true", help="Keep duplicate arm names across zips prefixed by zip stem")
    p.add_argument("--all-pairs", action="store_true", help="Print all pairwise significance tests")
    p.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = p.parse_args(argv)

    audit = run_audit(
        args.archives,
        reference_arm=args.ref,
        v1_anchor_arm=args.v1_anchor,
        disambiguate_duplicates=args.disambiguate,
    )
    print(format_audit_report(audit, all_pairs=args.all_pairs))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSAVED_AUDIT_JSON: {args.json_out}")


if __name__ == "__main__":
    main()
