"""NumPy-only paired reporting, also usable after downloading the result archive."""

from __future__ import annotations

import csv
import io
import json
import math
from collections import defaultdict
from zipfile import ZipFile

import numpy as np

TASKS = ("object_position", "attribute_count", "title_position", "bbox_context")
CELLS = ("A", "B", "C", "D")
ARMS = ("H2-0", "H2-A", "H2-B", "H2-C", "H2-D", "H2-E", "H2-F", "E-json", "E-local")
N = 12
EDITS = 4
SEED = 310042
DRAWS = 10000
PROTOCOL = {
    "primary": "FP32 raw Refiner. Native formats only, cell D, second-order H2 loss E minus F. Positive favors F. Equal task, language, X pair and scene weights.",
    "interval": "Paired scene percentile bootstrap is primary, 10000 draws, seed 310042. Also resample the four paired edit IDs within each task, sharing IDs across languages. Crossed interval and other comparisons exploratory.",
    "unit": "A=original template family/familiar X pair, B=original/held X, C=rephrased/familiar X, D=rephrased/held X. Seen is relative to the H2 training X slot for this task and language. Y held fixed. Linearized posters are paired format controls, excluded from primary.",
    "zero": "Loss if the response were zero. Skill = 1 - mean(loss)/mean(zero). Dot, student and zero use the same per-region teacher-state denominator. First averages four directed edges. x,y are main effects averaged over the other factor.",
    "calibration": "Teacher assisted readout diagnosis only. Exclude the target scene for every donor. loo_same keeps X pair, loo_other omits it. other_template also swaps template. A_to_target uses A only and omits the matched pair. A_signed randomly flips donor signs. A_reverse reverses the A correction. X and Y have different semantics. Only Y repeats the same operation across X pairs.",
    "protection": "Real dev sample paired with H2-0 by ID. Positive refined RMSE change is adverse. No training or test scoring. No visual claims.",
    "sensitivity": "Re-encode the teacher alone for edit ID scene modulo four, all native tasks, both languages and four cells. Students fixed. Compare to the same subset of the batch run. Supplementary only.",
    "precision": "BF16 weights and encoder features, original FP32 adapter and RoPE, FP32 Refiner, FP64 readout reductions. Fixed H2 epoch 18. No low-precision projection test.",
    "seed": SEED,
    "draws": DRAWS,
}


def groupby(rows, fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return out


def csv_bytes(rows):
    if not rows:
        raise ValueError("Empty results table")
    buf = io.StringIO()
    names = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(buf, fieldnames=names)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def mean(rows, k):
    return math.fsum(float(r[k]) for r in rows) / len(rows)


def metrics(rows):
    energy = mean(rows, "zero")
    power = mean(rows, "student")
    dot = mean(rows, "dot")
    loss = mean(rows, "loss")
    if not math.isclose(loss, energy + power - 2 * dot, abs_tol=1e-11):
        raise ValueError("Response power mismatch")
    m = {
        "n": len(rows),
        "loss": loss,
        "zero": energy,
        "student": power,
        "dot": dot,
        "cosine": dot / math.sqrt(energy * power) if energy * power > 0 else None,
        "amplitude": math.sqrt(power / energy) if energy else None,
        "skill": 1 - loss / energy if energy else None,
        "beats_zero": sum(float(x["loss"]) < float(x["zero"]) for x in rows),
    }
    for col in (
        "loss_x",
        "loss_y",
        "loss_rest",
        "loo_same",
        "loo_other",
        "other_template",
        "A_to_target",
        "A_signed",
        "A_reverse",
    ):
        if rows[0].get(col) not in ("", None):
            m[col] = mean(rows, col)
    return m


def guards(samples):
    real = [s for s in samples if s["cohort"] == "real"]
    ref = {r["group"]: r for r in real if r["arm"] == "H2-0"}
    if len(ref) != 1626:
        raise ValueError("Missing real dev rows")
    result = []
    for (arm,), rs in groupby(real, ["arm"]).items():
        if len(rs) != 1626 or {r["group"] for r in rs} != set(ref):
            raise ValueError("Natural ID mismatch")
        for source, part in [(("all",), rs), *groupby(rs, ["kind"]).items()]:
            for stage in ("raw", "refined"):
                for subset, t in [("all", part), ("active", [r for r in part if int(r["active"])])]:
                    if not t:
                        continue
                    a = np.array([float(r[stage + "_sse"]) for r in t])
                    b = np.array([float(ref[r["group"]][stage + "_sse"]) for r in t])
                    inactive = np.array([int(r["active"]) == 0 for r in t])
                    if (a[inactive] != b[inactive]).any():
                        raise ValueError("Inactive gate changed the base metric")
                    tokens = sum(int(r["tokens"]) for r in t)
                    result.append(
                        {
                            "source": source[0],
                            "stage": stage,
                            "subset": subset,
                            "arm": arm,
                            "samples": len(t),
                            "active": int((~inactive).sum()),
                            "tokens": tokens,
                            "active_tokens": sum(int(r["active"]) for r in t),
                            "wins": int((a < b).sum()),
                            "ties": int((a == b).sum()),
                            "losses": int((a > b).sum()),
                            "rmse": float(np.sqrt(a.sum() / tokens)),
                            "change_pct": float(100 * (np.sqrt(a.sum() / b.sum()) - 1)),
                        }
                    )
    return result


def grid(events):
    # Native [order,arm,cell,task,lang,edit,scene].
    cube = np.full((2, len(ARMS), 4, 4, 2, EDITS, N), np.nan)
    for r in events:
        if r["fmt"] == "linear" or r["order"] not in ("first", "second"):
            continue
        index = (
            ("first", "second").index(r["order"]),
            ARMS.index(r["arm"]),
            CELLS.index(r["cell"]),
            TASKS.index(r["kind"]),
            ("zh", "en").index(r["language"]),
            int(r["edit"]),
            int(r["scene"]),
        )
        if not np.isnan(cube[index]):
            raise ValueError("Duplicate native group")
        cube[index] = float(r["loss"])
    if not np.isfinite(cube).all():
        raise ValueError("Incomplete native factorial")
    return cube


def contrast_tables(events):
    cube = grid(events)
    rng = np.random.default_rng(SEED)
    s = rng.integers(N, size=(DRAWS, N))
    e = rng.integers(EDITS, size=(DRAWS, 4, EDITS))
    sw = np.eye(N)[s].mean(1)
    ew = np.eye(EDITS)[e].mean(2)

    def interval(values):
        # First average the two translations. Keep X pair IDs paired within each task.
        x = values.mean(1)
        by_scene = x.mean((0, 1))
        by_edit = np.einsum("bke,ke->b", ew, x.mean(-1)) / 4
        crossed = np.einsum("bs,bks->b", sw, np.einsum("bke,kes->bks", ew, x)) / 4
        out = {"delta": float(x.mean()), "positive_scenes": int((by_scene > 0).sum())}
        for name, b in [("scene", by_scene[s].mean(1)), ("edit", by_edit), ("cross", crossed)]:
            out[name + "_low"], out[name + "_high"] = map(float, np.quantile(b, [0.025, 0.975]))
        return out

    results = []
    for oi, order in enumerate(["first", "second"]):
        for base, cand in [
            ("H2-E", "H2-F"),
            ("H2-0", "H2-E"),
            ("H2-0", "H2-F"),
            ("H2-0", "E-local"),
            ("H2-0", "E-json"),
            ("H2-D", "H2-E"),
            ("H2-A", "H2-C"),
            ("H2-B", "H2-D"),
        ]:
            a, b = (cube[oi, ARMS.index(k)] for k in (base, cand))
            gains = a - b
            for i, c in enumerate(CELLS):
                results.append(
                    dict(
                        order=order,
                        base=base,
                        candidate=cand,
                        term=c,
                        n=int(a[i].size),
                        baseline=float(a[i].mean()),
                        candidate_loss=float(b[i].mean()),
                        relative_gain_pct=float(100 * gains[i].mean() / a[i].mean())
                        if a[i].mean()
                        else None,
                        **interval(gains[i]),
                    )
                )
            A, B, C, D = gains
            for label, x in [
                ("novel_X", ((B - A) + (D - C)) / 2),
                ("rephrase", ((C - A) + (D - B)) / 2),
                ("interaction", D - C - B + A),
                ("D_minus_A", D - A),
            ]:
                results.append(
                    dict(
                        order=order, base=base, candidate=cand, term=label, n=int(x.size), **interval(x)
                    )
                )
    return results


def report(samples, events, sensitivity):
    native = [r for r in events if r["fmt"] != "linear"]
    summary = []
    for scope, sub, extra in [
        ("native", native, []),
        ("language", native, ["language"]),
        ("task", native, ["kind"]),
        ("format", events, ["kind", "fmt"]),
    ]:
        names = ["cell", "order", "arm"] + extra
        for k, rs in groupby(sub, names).items():
            summary.append(dict(scope=scope, **dict(zip(names, k, strict=True)), **metrics(rs)))
    contrasts = contrast_tables(events)
    primary = next(
        r
        for r in contrasts
        if (r["order"], r["base"], r["candidate"], r["term"]) == ("second", "H2-E", "H2-F", "D")
    )
    verdict = (
        "F_lower"
        if primary["scene_low"] > 0
        else "E_lower"
        if primary["scene_high"] < 0
        else "unresolved"
    )
    drift = []
    for (c, order), rs in groupby(sensitivity, ["cell", "order"]).items():
        index = {(v["group"], v["arm"]): v for v in rs}
        ids = sorted({v["group"] for v in rs})
        if len(ids) != 96 or len(rs) != 96 * len(ARMS):
            raise ValueError("Incomplete solo subset")

        def gain(field, index=index, ids=ids):
            return np.array(
                [float(index[g, "H2-E"][field]) - float(index[g, "H2-F"][field]) for g in ids]
            )

        batch, solo = gain("batch_loss"), gain("solo_loss")
        drift.append(
            {
                "cell": c,
                "order": order,
                "groups": len(ids),
                "batch_gain": float(batch.mean()),
                "solo_gain": float(solo.mean()),
                "delta": float((solo - batch).mean()),
                "group_sign_flips": int((np.sign(batch) != np.sign(solo)).sum()),
            }
        )
    return {"primary": primary, "verdict": verdict}, {
        "summary": summary,
        "contrasts": contrasts,
        "guard": guards(samples),
        "teacher_check": drift,
    }


def verify_table(key, table, payload):
    """Only edit/cross bootstrap bounds use order-dependent NumPy reductions."""
    rebuilt = csv_bytes(table)
    if rebuilt == payload:
        return
    if key != "contrasts":
        raise ValueError("Different table " + key)
    actual, expected = [csv.DictReader(io.StringIO(data.decode())) for data in (rebuilt, payload)]
    if actual.fieldnames != expected.fieldnames:
        raise ValueError("Different contrast columns")
    approximate = {"edit_low", "edit_high", "cross_low", "cross_high"}
    for i, (left, right) in enumerate(zip(actual, expected, strict=True)):
        if left.keys() != right.keys():
            raise ValueError("Malformed contrast row")
        for col, val in left.items():
            if val == right[col]:
                continue
            if (
                col in approximate
                and math.isclose(float(val), float(right[col]), rel_tol=1e-13, abs_tol=1e-18)
                and (float(val) > 0) == (float(right[col]) > 0)
                and (float(val) < 0) == (float(right[col]) < 0)
            ):
                continue
            raise ValueError(f"Different contrast row {i} field {col}")


def audit(path):
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError("Bad CRC")

        def rows(n):
            return list(csv.DictReader(io.StringIO(z.read(n + ".csv").decode())))

        samples, events, sens = map(rows, ["samples", "responses", "sensitivity"])
        result, tables = report(samples, events, sens)
        original = json.loads(z.read("result.json"))
        if any(original[k] != v for k, v in result.items()):
            raise ValueError("Different primary")
        for key, table in tables.items():
            verify_table(key, table, z.read(key + ".csv"))
        return original


if __name__ == "__main__":
    import sys

    print(json.dumps(audit(sys.argv[1]), indent=2, ensure_ascii=False))
