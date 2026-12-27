"""Independent offline audit for H3 full archives. Python with NumPy and pandas."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def require(x, name):
    if not x:
        raise ValueError(name)


def near(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-10, atol=2e-13)


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def check(path, folder, runner=None):
    folder.mkdir(parents=True, exist_ok=True)

    def save(name, x):
        x.to_csv(folder / (name + ".csv"), index=False)

    with ZipFile(path) as z:
        require(
            z.testzip() is None and len(set(z.namelist())) == len(z.namelist()) == 11, "ZIP integrity"
        )
        meta, res, design, log = [
            json.loads(z.read(n + ".json")) for n in ("manifest", "result", "design", "execution")
        ]
        s, r, t, c, guard = [
            pd.read_csv(z.open(n + ".csv"), float_precision="round_trip")
            for n in ("samples", "responses", "sensitivity", "contrasts", "guard")
        ]
    require(digest(meta)[:20] == res["run"], "Signature")
    if runner:
        with ZipFile(runner) as z:
            require(
                {
                    k: sha256(z.read(k)).hexdigest()
                    for k in z.namelist()
                    if k.startswith("moss_") and k.endswith(".py")
                }
                == meta["code"],
                "Source digest",
            )
            require(
                json.loads(z.read("historical.json"))["weights"] == meta["inputs"]["weights"],
                "Checkpoint provenance",
            )
    by_part = {}
    for row in design:
        part = row.pop("cohort")
        by_part.setdefault(part, []).append(row)
    require(
        digest(by_part) == meta["inputs"]["design"]
        and len(design) == 9216
        and {x["split"] for x in design} == {"dev"},
        "Prompt digest",
    )
    require(len(log) == len({item["part"] for item in log}) == res["segments"] == 17, "Completion")
    require((len(s), len(r), len(t)) == (97578, 82944, 6912), "Rows")
    require(
        set(r.arm) == set(s.arm) == set(t.arm) == set(meta["arms"]) and len(set(r.arm)) == 9, "Arms"
    )
    for frame, keys in ((s, ["group", "side"]), (r, ["group", "order"]), (t, ["group", "order"])):
        require(
            not frame.duplicated(keys + ["arm"]).any() and frame.groupby(keys).size().eq(9).all(),
            "Pairing",
        )
    require(
        set(t.group)
        == {
            row["group"] for row in design if row["fmt"] != "linear" and row["scene"] % 4 == row["edit"]
        },
        "Solo design",
    )
    require(set(r.group) == {x["group"] for x in design}, "Response design")
    require(
        (s.cohort == "real").sum() == 1626 * 9 and s.active.between(0, s.tokens).all(), "Natural set"
    )
    for col in ["loss", "zero", "student", "dot", "loss_x", "loss_y", "loss_rest"]:
        require(np.isfinite(r[col]).all(), "Finite " + col)
    near(r.loss, r.zero + r.student - 2 * r["dot"])
    near(r.loss, (r.loss_x + r.loss_y + r.loss_rest) / 3)
    require(r.groupby(["group", "order"]).zero.nunique().eq(1).all(), "Inconsistent teacher")
    near(
        t.batch_loss,
        r.set_index(["group", "order", "arm"]).loss.reindex(
            pd.MultiIndex.from_frame(t[["group", "order", "arm"]])
        ),
    )
    native = r[r.fmt != "linear"]
    task = ["object_position", "attribute_count", "title_position", "bbox_context"]
    ids = ["kind", "edit", "scene", "language", "order", "arm"]
    mat = native.pivot(index=ids, columns="cell", values="loss")
    require(mat.shape == (13824, 4) and mat.notna().all().all(), "Crossed cells")
    rng = np.random.default_rng(310042)
    ss = rng.integers(0, 12, (10000, 12))
    ee = rng.integers(0, 4, (10000, 4, 4))
    grid = pd.MultiIndex.from_product([task, range(4), range(12)], names=["kind", "edit", "scene"])
    a = mat.xs(("second", "H2-E"), level=["order", "arm"])
    b = mat.xs(("second", "H2-F"), level=["order", "arm"])
    g = (a - b).groupby(level=grid.names).mean().reindex(grid)
    primary = res["primary"]
    x = g.D.to_numpy().reshape(4, 4, 12)
    near(
        [primary["delta"], primary["baseline"], primary["candidate_loss"]],
        [x.mean(), a.D.mean(), b.D.mean()],
    )
    values = x[np.arange(4)[None, :, None], ee].mean((1, 2))
    for name, v in [
        ("scene", x.mean((0, 1))[ss].mean(1)),
        ("edit", values.mean(1)),
        ("cross", np.take_along_axis(values, ss, axis=1).mean(1)),
    ]:
        near([primary[name + "_low"], primary[name + "_high"]], np.percentile(v, [2.5, 97.5]))
    for (base, candidate, order), rows in c.groupby(["base", "candidate", "order"]):
        z = mat.xs((order, base), level=["order", "arm"]) - mat.xs(
            (order, candidate), level=["order", "arm"]
        )
        z["novel_X"] = (z.B + z.D - z.A - z.C) * 0.5
        z["rephrase"] = (z.C + z.D - z.A - z.B) * 0.5
        z["interaction"] = z.D + z.A - z.C - z.B
        z["D_minus_A"] = z.D - z.A
        scenes = z.groupby("scene").mean()
        for rec in rows.itertuples():
            by_scene = scenes[rec.term].to_numpy()
            near(
                [rec.delta, rec.scene_low, rec.scene_high],
                [by_scene.mean(), *np.quantile(by_scene[ss].mean(1), [0.025, 0.975])],
            )
    test = guard.query('source=="all" and subset=="all"')
    real = s[s.cohort == "real"]
    for rec in test.itertuples():
        v = real.pivot(index="group", columns="arm", values=rec.stage + "_sse")
        near(rec.change_pct, 100 * ((v[rec.arm].sum() / v["H2-0"].sum()) ** 0.5 - 1))
        require(
            rec.wins == (v[rec.arm] < v["H2-0"]).sum() and rec.losses == (v[rec.arm] > v["H2-0"]).sum(),
            "Guard",
        )
    save("guard", test)

    def reduce(frame, keys):
        cols = [
            "loss",
            "zero",
            "student",
            "dot",
            "loss_x",
            "loss_y",
            "loss_rest",
            "loo_same",
            "loo_other",
            "other_template",
            "A_to_target",
            "A_signed",
            "A_reverse",
        ]
        z = frame.groupby(keys)[cols].mean()
        z["n"] = frame.groupby(keys).size()
        z["skill_pct"] = 100 * (1 - z.loss / z.zero)
        z["cosine"] = z["dot"] / (z.student * z.zero) ** 0.5
        z["amplitude"] = (z.student / z.zero) ** 0.5
        z["A_skill_pct"] = 100 * (1 - z.A_to_target / z.zero)
        for k in cols[7:]:
            z[k + "_gain_pct"] = 100 * (1 - z[k] / z.loss)
        return z.reset_index()

    save("native", reduce(native, ["order", "cell", "arm"]))

    # Exploratory. Preserve the paired edit/scene sampling plan for a ratio of mean losses.
    # Y is fixed when changing X; these two axes test different transfer questions.
    def crossed_draws(x):
        task_samples = x[np.arange(4)[None, :, None], ee].mean((1, 2))
        return np.take_along_axis(task_samples, ss, axis=1).mean(1)

    zero_rows = []
    for (cell, order, arm), data in native.groupby(["cell", "order", "arm"]):
        totals = data.groupby(grid.names)[["loss", "zero", "dot", "student"]].mean().reindex(grid)
        loss, zero, dot, power = totals.mean()

        def draw(v):
            return crossed_draws(v.to_numpy().reshape(4, 4, 12))

        ratios = 100 * (1 - draw(totals.loss) / draw(totals.zero))
        lo, hi = np.quantile(ratios, [0.025, 0.975])
        zero_rows.append(
            {
                "cell": cell,
                "order": order,
                "arm": arm,
                "groups": len(data),
                "beats_zero": int((data.loss < data.zero).sum()),
                "skill_pct": 100 * (1 - loss / zero),
                "cross_low_pct": lo,
                "cross_high_pct": hi,
                "oracle_scalar": dot / power if power else None,
                "oracle_skill_pct": 100 * dot**2 / (zero * power) if power else None,
            }
        )
    save("zero_check", pd.DataFrame(zero_rows))
    save("task_format", reduce(r, ["kind", "fmt", "order", "cell", "arm"]))
    save("within_language", reduce(native, ["kind", "order", "language", "cell", "arm"]))
    sn = s[(s.cohort != "real") & (s.fmt != "linear")]
    stats = sn.groupby(["cell", "arm"])
    summary = stats[["raw_sse", "refined_sse", "tokens", "active"]].sum()
    summary["rmse"] = (summary.raw_sse / summary.tokens) ** 0.5
    summary["refined"] = (summary.refined_sse / summary.tokens) ** 0.5
    summary["local"] = stats.edit_mse.mean() ** 0.5
    save("alignment", summary.reset_index())
    save("effects", c[c.base.eq("H2-E") & c.candidate.eq("H2-F")])
    w = native.pivot(
        index=["cell", "order", "kind", "language", "edit", "scene"], columns="arm", values="loss"
    ).reset_index()
    w["delta"] = w["H2-E"] - w["H2-F"]
    w["F_wins"] = w.delta.gt(0)

    def by(ids):
        df = w.groupby(ids).agg(
            n=("delta", "size"),
            F_wins=("F_wins", "sum"),
            E=("H2-E", "mean"),
            F=("H2-F", "mean"),
            delta=("delta", "mean"),
        )
        df["gain_pct"] = 100 * df.delta / df.E
        return df.reset_index()

    save("groups", by(["cell", "order", "kind"]))
    save("scenes", by(["cell", "order", "scene"]))
    save("edits", by(["cell", "order", "kind", "edit"]))
    save("language", by(["cell", "order", "kind", "language"]))
    omit = []
    for k in task:
        u = w[(w.kind != k) & (w.cell == "D") & (w.order == "second")]
        omit.append(
            {
                "omit": k,
                "n": len(u),
                "gain_pct": 100 * u.delta.mean() / u["H2-E"].mean(),
                "delta": u.delta.mean(),
                "positive_scenes": int((u.groupby("scene").delta.mean() > 0).sum()),
            }
        )
    save("omit_task", pd.DataFrame(omit))
    fmt = r.query('fmt in ["linear","json"]').pivot(
        index=["order", "arm", "kind", "language", "edit", "scene", "cell"],
        columns="fmt",
        values="loss",
    )
    require(not fmt.isna().any().any(), "unmatched format control")
    fmt["diff"] = fmt.linear - fmt.json
    d = fmt.groupby(["cell", "kind", "arm", "order"]).mean().reset_index()
    d["change_pct"] = 100 * d["diff"] / d.json
    save("format_pairs", d)
    sels = t.pivot(
        index=["cell", "order", "group", "scene"], columns="arm", values=["batch_loss", "solo_loss"]
    )
    dif = sels.xs("H2-E", axis=1, level=1) - sels.xs("H2-F", axis=1, level=1)
    dif["solo_minus_batch"] = dif.solo_loss - dif.batch_loss
    dif["flip"] = np.sign(dif.solo_loss) != np.sign(dif.batch_loss)
    save("sensitivity", dif.groupby(["cell", "order"]).mean().reset_index())
    counts = {
        key: sum(line["counts"].get(key, 0) for line in log) for key in ("graph", "single", "batch")
    }
    require(sum(counts.values()) == 109956, "Unexpected forward count")
    info = {
        "zip_sha256": sha256(path.read_bytes()).hexdigest(),
        "run": res["run"],
        "code_checked": runner is not None,
        "primary": primary,
        "verdict": res["verdict"],
        "measured_seconds": sum(r["seconds"] for r in log),
        "peak_gib": max(r["peak_gib"] for r in log),
        "counts": counts,
        "fallbacks": sum(len(r["fallbacks"]) for r in log),
        "path_speedups": [
            p["serial_ms"] / p["selected_ms"]
            for r in log
            for p in r["paths"]
            if p["selected"] == "graph"
        ],
    }
    near([res["measured_seconds"], res["peak_gib"]], [info["measured_seconds"], info["peak_gib"]])
    (folder / "audit.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--runner", type=Path)
    p.add_argument("--output", type=Path, default=Path("audit_h3"))
    args = p.parse_args()
    check(args.archive, args.output, args.runner)
