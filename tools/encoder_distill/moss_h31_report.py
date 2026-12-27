"""NumPy-only H3.1 tables, paired confidence intervals and export replay."""

from __future__ import annotations

import csv
import io
import json
from itertools import product
from zipfile import ZipFile

import numpy as np

TASKS = ("object_position", "attribute_count")
LANGS = ("zh", "en")
TEMPLATES = ("orig", "rewrite")
XSETS = ("seen", "h3", "fresh")
YSETS = ("seen", "form", "fresh")
ARMS = ("H2-0", "H2-E", "H2-F", "E-local")
AXES = ("first", "x", "y", "second")
PROBES = (
    "fit_scale",
    "mean",
    "linear",
    "product",
    "direction",
    "signed",
    "same_x",
    "same_y",
    "same_xy",
    "in_template",
)
FIELDS = ("zero", "student", "dot", "loss", "loss_x", "loss_y", "loss_rest")
GATES = ("length", "body", "x_tokens", "y_tokens", "local", "on_x", "on_y", "other")
SEED = 310142
DRAWS = 10000
N = 1728
PROTOCOL = {
    "primary": "H2-E second order versus zero interaction. Fresh X and Y, rewrite, both tasks, paired zh/en, 384 quads. Positive skill is lower loss. Equal quad weights, ratio of means.",
    "uncertainty": "Paired scene percentile interval. Also crossed scene and within-task X and Y pairs, shared across translations. Other endpoints exploratory. All intervals conditional on frozen weights, probe fits and templates.",
    "zero": "100*(1-mean(loss)/mean(zero)), normalized using the same teacher-state power for both terms. Four directed edges for first. Main effects average opposing edges. Mixed is 11-10-01+00.",
    "teacher": "Both encoders batch one. BF16 feature storage, FP32 raw Refiner and RoPE, FP64 reductions. No independent test, new student training or image generation.",
    "probe": "Only H2-E. Each fold fits 108 other teacher labels. Strict changes template, X parity, Y parity and scene half together within task and language. relaxed folds retain the named factor set. No test label in prediction. Known four corners and spans.",
    "proof": "Per task-language, post-fit Gram matrices for strict fold 15 to refit held-out predictions independently.",
    "ridge": 1.0,
    "sign_seed": 310113,
    "draws": DRAWS,
    "seed": SEED,
}
SCHEMA = {
    "blocks": [f"{k}-{l}" for k, l in product(TASKS, LANGS)],
    "group_axes": ["template", "x", "y", "scene"],
    "shape": [2, 12, 6, 12],
    "order": "C",
    "templates": list(TEMPLATES),
    "xsets": list(XSETS),
    "ysets": list(YSETS),
    "corners": ["00", "10", "01", "11"],
    "native": ["block", "group", "axis", "arm", "field"],
    "probe": ["block", "group", "probe", "field"],
    "gate": ["block", "group", "corner", "gate_field"],
    "fold": ["block", "group"],
    "axes": list(AXES),
    "arms": list(ARMS),
    "probes": list(PROBES),
    "fields": list(FIELDS),
    "gate_fields": list(GATES),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def fold_ids():
    t, x, y, s = np.indices(SCHEMA["shape"]).reshape(4, -1)
    return 8 * t + 4 * (x % 2) + 2 * (y % 2) + s // 6


def validate_block(row, proof=True):
    a, p, g, f = (row[k] for k in ("native", "probe", "gate", "fold"))
    require(
        a.shape == (N, 4, 4, 7) and p.shape == (N, 10, 7) and g.shape == (N, 4, 8),
        "Wrong response dimensions",
    )
    require(np.array_equal(f, fold_ids()), "Mismatched fold IDs")
    require(
        np.issubdtype(g.dtype, np.integer) and (g >= 0).all() and (g[..., 2:4] > 0).all(),
        "Invalid gate counts",
    )
    require(
        (g[..., 0] >= g[..., 1]).all()
        and (g[..., 1] > g[..., 2] + g[..., 3]).all()
        and (g[..., 1] >= g[..., 4]).all()
        and (g[..., 4] == g[..., 5:].sum(-1)).all()
        and (g[..., 5:7] <= g[..., 2:4]).all()
        and (g[..., 7] <= g[..., 1] - g[..., 2] - g[..., 3]).all(),
        "Gate reconstruction failed",
    )
    for v in (a, p):
        require(
            v.dtype == np.float64 and np.isfinite(v).all() and (v[..., [0, 1, 3, 4, 5, 6]] >= 0).all(),
            "Invalid geometry",
        )
        z, u, d, l = np.moveaxis(v[..., :4], -1, 0)
        require(
            np.allclose(l, z + u - 2 * d, rtol=1e-10, atol=1e-12)
            and np.allclose(l, v[..., 4:].mean(-1), rtol=1e-10, atol=1e-12),
            "Loss identity failed",
        )
        require(
            (d * d <= z * u * (1 + 1e-10) + 1e-17).all()
            and np.allclose(z, z[..., :1], rtol=1e-12, atol=1e-15),
            "Inconsistent reference",
        )
    require(np.allclose(p[..., 0], a[:, 3, :1, 0], rtol=1e-11, atol=1e-14), "Probe target differs")
    if not proof:
        return
    shapes = {k: (216, 108) for k in ("x", "y", "mixed")}
    shapes.update(
        source=(108,), test=(108,), labels=(3, 216, 108), target=(108, 3), scale=(108, 3), scalar=(2,)
    )
    require(
        set(row) == {"native", "probe", "gate", "fold"} | {"proof_" + k for k in shapes},
        "Evidence fields",
    )
    for key, shape in shapes.items():
        x = row["proof_" + key]
        require(x.shape == shape and np.isfinite(x).all(), "Evidence shape " + key)
    for num, name in [(0, "source"), (15, "test")]:
        require(np.array_equal(np.flatnonzero(f == num), row["proof_" + name]), "Evidence donor mismatch")


def metrics(arr):
    v = arr.reshape(-1, len(FIELDS))
    m = v.mean(0)
    z, p, d, l = m[:4]
    require(z > 0, "Zero mean reference energy")
    return dict(
        n=len(v),
        **dict(zip(FIELDS, m.tolist(), strict=True)),
        skill_pct=float(100 * (1 - l / z)),
        wins=int(np.sum(v[:, 3] < v[:, 0])),
        amplitude=float(np.sqrt(p / z)),
        cosine=float(d / np.sqrt(z * p)) if p > 0 else None,
        oracle_scale=float(d / p) if p > 0 else None,
        oracle_skill_pct=float(100 * d * d / (z * p)) if p > 0 else 0.0,
    )


def cuts(a):
    return a.reshape(2, 2, 2, 12, 6, 12, *a.shape[2:])


def cell(cube, t, x, y):
    return cube[:, :, t, 4 * x : 4 * x + 4, 2 * y : 2 * y + 2]


def weights():
    """Keep the same scenes across tasks and the same X,Y pairs across translations."""
    rng = np.random.default_rng(SEED)

    def counts(k, b):
        draws = rng.integers(0, k, (DRAWS, b, k))
        return (draws[..., None] == np.arange(k)).sum(2)

    s = counts(12, 1)[:, 0]
    x = counts(4, 2)
    y = counts(2, 2)
    return s / 12, (
        (x[:, :, :, None, None] * y[:, :, None, :, None] * s[:, None, None, None, :]).reshape(DRAWS, -1)
        / 192
    )


def contrasts(native, probe):
    # The translation mean is taken before resampling. Every ratio uses paired draws.
    a = cell(native, 1, 2, 2)
    p = cell(probe, 1, 2, 2)
    specs = []

    def add(name, a, b):
        specs.append((name, a.mean(1), b.mean(1)))

    for idx, tag in enumerate(ARMS):
        for k, axis in enumerate(AXES):
            add(f"{tag}.{axis}", a[..., k, idx, 3], a[..., k, idx, 0])
    add("F_vs_E", a[..., 3, 2, 3], a[..., 3, 1, 3])
    for j, key in enumerate(PROBES):
        add(key, p[..., j, 3], p[..., j, 0])
    for key in ("signed", "fit_scale", "linear", "product", "mean"):
        add("direction_vs_" + key, p[..., PROBES.index("direction"), 3], p[..., PROBES.index(key), 3])
    data = np.stack([np.stack([v, b], -1) for _, v, b in specs], axis=-2)
    s, w = weights()
    scene = (s @ data.mean((0, 1, 2)).reshape(12, -1)).reshape(DRAWS, -1, 2)
    cross = (w @ data.reshape(192, -1)).reshape(DRAWS, -1, 2)

    def bounds(pairs):
        return np.percentile(100 * (1 - pairs[..., 0] / pairs[..., 1]), [2.5, 97.5], axis=0).T

    out = []
    for (name, v, b), ci, xc in zip(specs, bounds(scene), bounds(cross), strict=True):
        out.append(
            {
                "comparison": name,
                "n": 384,
                "loss": float(v.mean()),
                "reference": float(b.mean()),
                "gain_pct": float(100 * (1 - v.mean() / b.mean())),
                "scene_low": float(ci[0]),
                "scene_high": float(ci[1]),
                "cross_low": float(xc[0]),
                "cross_high": float(xc[1]),
                "won_scenes": int((v.mean((0, 1, 2)) < b.mean((0, 1, 2))).sum()),
            }
        )
    return out


def report(packed):
    require(
        set(packed) == {"native", "probe", "fold", "gate"} and all(len(v) == 4 for v in packed.values()),
        "Missing blocks",
    )
    for i in range(4):
        validate_block({k: v[i] for k, v in packed.items()}, proof=False)
    c = cuts(packed["native"])
    p = cuts(packed["probe"])
    g = cuts(packed["gate"])
    paired = contrasts(c, p)
    tables = {"contrasts": paired, "summary": [], "diagnostics": [], "gates": []}
    for t, x, y in product(range(2), range(3), range(3)):
        a, r, h = (cell(v, t, x, y) for v in (c, p, g))
        for k, l in product(range(3), range(3)):
            index = (k if k < 2 else slice(None), l if l < 2 else slice(None))
            info = {
                "kind": (*TASKS, "all")[k],
                "language": (*LANGS, "all")[l],
                "template": TEMPLATES[t],
                "xset": XSETS[x],
                "yset": YSETS[y],
            }
            block = a[index]
            for i, axis in enumerate(AXES):
                for j, arm in enumerate(ARMS):
                    tables["summary"].append(
                        dict(**info, axis=axis, arm=arm, **metrics(block[..., i, j, :]))
                    )
            for j, name in enumerate(PROBES):
                tables["diagnostics"].append(dict(**info, method=name, **metrics(r[index][..., j, :])))
            tokens = h[index].reshape(-1, len(GATES))
            tables["gates"].append(
                dict(
                    **info,
                    n=len(tokens),
                    active=int(np.sum(tokens[:, 4] > 0)),
                    any_y=int(np.sum(tokens[:, 6] > 0)),
                    full_y=int(np.sum(tokens[:, 6] == tokens[:, 3])),
                    **dict(zip(GATES, tokens.sum(0).tolist(), strict=True)),
                )
            )
    primary = next(v for v in paired if v["comparison"] == "H2-E.second")
    verdict = (
        "lower_than_zero"
        if primary["scene_low"] > 0
        else "higher_than_zero"
        if primary["scene_high"] < 0
        else "unresolved"
    )
    result = {
        "primary": primary,
        "verdict": verdict,
        "groups": 4 * N,
        "prompts": 16 * N,
        "token_count": int(g[..., 0].sum()),
        "protocol": PROTOCOL,
    }
    return result, tables


def replay(path):
    with ZipFile(path) as z:
        require(len(z.namelist()) == len(set(z.namelist())) and z.testzip() is None, "Damaged report")
        require(json.loads(z.read("schema.json")) == SCHEMA, "Schema changed")
        with np.load(io.BytesIO(z.read("measurements.npz")), allow_pickle=False) as raw:
            result, tables = report(dict(raw))
        ref = json.loads(z.read("result.json"))
        for key in result.keys() - {"primary"}:
            require(result[key] == ref[key], key + " changed")

        def check(rows, original, name):
            require(len(rows) == len(original), "Row count changed " + name)
            for row, other in zip(rows, original, strict=True):
                require(list(row) == list(other), "Column mismatch " + name)
                for k, v in row.items():
                    if isinstance(v, float):
                        b = float(other[k])
                        ok = abs(v - b) <= 2e-10 * max(1.0, abs(v)) and np.sign(v) == np.sign(b)
                    else:
                        ok = ("" if v is None else str(v)) == str(other[k])
                    require(ok, "Replay mismatch " + name + " " + k)

        check([result["primary"]], [ref["primary"]], "primary")
        for name, rows in tables.items():
            check(rows, list(csv.DictReader(io.StringIO(z.read(name + ".csv").decode()))), name)
        return result, tables


if __name__ == "__main__":
    import sys

    print(json.dumps(replay(sys.argv[1])[0]["primary"], indent=2))
