"""Independent H3.1 CPU replay. Uses only archive bytes, NumPy and Python stdlib."""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

RUN = "1d8d4f6d997fe3a96cb4"
PACKAGE = "16e15b4ad54ea21f3062b29aa995facf3bc3000c184b7b1ab2d9cff1569a1733"
RESULT = "821eab9a25f0136c1767bee666a7459dbde749060a280f8fa7fa8b3275c9031b"
TASKS = ["object_position", "attribute_count"]
LANGS = ["zh", "en"]
ARMS = ["H2-0", "H2-E", "H2-F", "E-local"]
AXES = ["first", "x", "y", "second"]
ALT = "fit_scale mean linear product direction signed same_x same_y same_xy in_template".split()
XS = ["seen", "h3", "fresh"]
YS = ["seen", "form", "fresh"]
TS = ["orig", "rewrite"]


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(x):
    return hashlib.sha256(
        x
        if isinstance(x, bytes)
        else json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def save(out, name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_rows(rows):
    buckets = defaultdict(list)
    prompt_set = set()
    for i, r in enumerate(rows):
        k, l, t, x, y, s, c = np.unravel_index(i, (2, 2, 2, 12, 6, 12, 4))
        key = f"{TASKS[k]}-{LANGS[l]}-{TS[t]}"
        need(
            (
                r["kind"],
                r["language"],
                r["template"],
                r["x"],
                r["y"],
                r["scene"],
                r["side"],
                r["cohort"],
                r["xset"],
                r["yset"],
                r["idx"],
                r["split"],
            )
            == (
                TASKS[k],
                LANGS[l],
                TS[t],
                x,
                y,
                s,
                c,
                key,
                XS[x // 4],
                YS[y // 2],
                i % 3456,
                "dev",
            ),
            "Row order",
        )
        need(r["prompt"] not in prompt_set, "Repeated prompt")
        prompt_set.add(r["prompt"])
        buckets[key].append({k: v for k, v in r.items() if k != "cohort"})
    for i in range(0, len(rows), 4):
        q = rows[i : i + 4]
        need(len({z["group"] for z in q}) == 1, "Mixed group")
        clean = []
        for z in q:
            text = z["prompt"]
            for k, (a, b) in sorted(enumerate(z["spans"]), key=lambda p: -p[1][0]):
                need(0 <= a < b <= len(text), "Invalid span")
                text = text[:a] + f"[{k}]" + text[b:]
            clean.append(text)
        need(len(set(clean)) == 1, "Context was modified")
        for axis in (0, 1):
            values = [z["prompt"][slice(*z["spans"][axis])] for z in q]
            need(
                len(set(values)) == 2
                and all(
                    v == values[((j >> axis) & 1) << axis] for j, v in enumerate(values)
                ),
                "Bad edge",
            )
    return digest(buckets)


def geometry(x):
    z, p, d, l = np.moveaxis(x[..., :4], -1, 0)
    need(np.isfinite(x).all() and (x[..., [0, 1, 3, 4, 5, 6]] >= 0).all(), "Bad loss")
    need(np.all(d * d <= z * p * (1 + 1e-10) + 1e-16), "Invalid angle")
    np.testing.assert_allclose(z, z[..., :1] + np.zeros_like(z), rtol=0, atol=2e-15)
    err = max(np.abs(l - z - p + 2 * d).max(), np.abs(l - x[..., 4:].mean(-1)).max())
    need(err < 1e-12, "Loss decomposition")
    return float(err)


def refit(block, proof, native, probe, fold):
    a = {
        k.removeprefix(f"b{block}_proof_"): v
        for k, v in proof.items()
        if k.startswith(f"b{block}_")
    }
    i, j = a["source"], a["test"]
    n = len(i)
    need(
        np.array_equal(i, np.nonzero(fold == 0)[0])
        and np.array_equal(j, np.nonzero(fold == 15)[0])
        and n == len(j) == 108,
        "Wrong donors",
    )
    gram, cross = a["labels"][:, :n, :], a["labels"][:, n:, :]
    scale, target = a["scale"], a["target"]
    norm = np.sqrt(np.diagonal(gram, axis1=1, axis2=2).sum(0))
    s = a["scalar"][0] / a["scalar"][1]
    direct = a["mixed"]
    mul = a["x"] * a["y"]
    avg = (direct + mul) / 2
    for k in ("x", "y", "mixed"):
        np.testing.assert_allclose(a[k][:n].diagonal(), 1.0, rtol=1e-11)
    rng = np.random.default_rng(310113 + 15)
    signs = rng.choice([-1.0, 1.0], n)
    errors = []
    for m in range(6):
        obs = probe[block, j, m]
        if m == 0:
            # Native evidence includes the total dot and energy, not the regional splits for this scalar.
            base = native[block, j, 3, 1]
            z, u, d = base[:, 0], base[:, 1] * s * s, base[:, 2] * s
            pred = np.stack((z, u, d, z - 2 * d + u), 1)
        else:
            if m == 1:
                w = np.full((n, n), 1 / n)
            else:
                ker = [direct, mul, avg, avg][m - 2]
                w = np.linalg.solve(ker[:n] + np.eye(n), ker[n:].T).T * (
                    norm.mean() / norm
                )
                if m == 5:
                    w *= signs
            u = ((w @ gram) * w).sum(2).T / scale
            d = (cross * w).sum(2).T / scale
            z = target / scale
            loss = z - 2 * d + u
            pred = np.column_stack(
                [z.mean(1), u.mean(1), d.mean(1), loss.mean(1), loss]
            )
        delta = np.abs(obs[:, : pred.shape[1]] - pred)
        need(delta.max() < 1e-11, f"Gram refit failed {block} {m}")
        errors.append(
            dict(
                block=block,
                method=ALT[m],
                targets=n,
                fields=pred.shape[1],
                max_abs=float(delta.max()),
            )
        )
    return errors


def gains(a, p):
    # Align on the 12 scene IDs and pair translations. Build raw resampling indices explicitly.
    def sub(v):
        return v.reshape(2, 2, 2, 12, 6, 12, *v.shape[2:])[:, :, 1, 8:, 4:].mean(axis=1)

    n, r = sub(a), sub(p)
    pairs = {}
    for j, arm in enumerate(ARMS):
        for k, axis in enumerate(AXES):
            pairs[arm + "." + axis] = (n[..., k, j, 3], n[..., k, j, 0])
    pairs["F_vs_E"] = (n[..., 3, 2, 3], n[..., 3, 1, 3])
    for j, name in enumerate(ALT):
        pairs[name] = (r[..., j, 3], r[..., j, 0])
    for ref in ("signed", "fit_scale", "linear", "product", "mean"):
        pairs["direction_vs_" + ref] = (r[..., 4, 3], r[..., ALT.index(ref), 3])
    rng = np.random.default_rng(310142)
    b = 10000
    scene = rng.integers(12, size=(b, 12))
    x = rng.integers(4, size=(b, 2, 4))
    y = rng.integers(2, size=(b, 2, 2))
    idx = (
        np.arange(2)[None, :, None, None, None],
        x[:, :, :, None, None],
        y[:, :, None, :, None],
        scene[:, None, None, None, :],
    )

    def gain(u, v):
        return 100 * (1 - u / v)

    def interval(u, v):
        return np.percentile(gain(u, v), [2.5, 97.5]).tolist()

    rows = []
    for name, (u, v) in pairs.items():
        q, t = (a.mean(axis=(0, 1, 2)) for a in (u, v))
        sl, sh = interval(q[scene].mean(-1), t[scene].mean(-1))
        xl, xh = interval(*(a[idx].reshape(b, -1).mean(1) for a in (u, v)))
        rows.append(
            dict(
                comparison=name,
                n=384,
                loss=u.mean(),
                reference=v.mean(),
                gain_pct=gain(u.mean(), v.mean()),
                scene_low=sl,
                scene_high=sh,
                cross_low=xl,
                cross_high=xh,
                won_scenes=int((q < t).sum()),
            )
        )
    return rows


def summary(a):
    out = []
    aa = a.reshape(2, 2, 2, 3, 4, 3, 2, 12, 4, 4, 7)
    for k, t, x, y, h, m in product(
        range(3), range(2), range(3), range(3), range(4), range(4)
    ):
        seq = aa[k if k != 2 else slice(None), :, t, x, :, y, :, :, h, m].reshape(-1, 7)
        z, u, d, l = seq.mean(0)[:4]
        cos = d / np.sqrt(z * u)
        out.append(
            dict(
                kind=(TASKS + ["all"])[k],
                template=TS[t],
                xset=XS[x],
                yset=YS[y],
                axis=AXES[h],
                arm=ARMS[m],
                n=len(seq),
                skill=100 * (1 - l / z),
                wins=int((seq[:, 3] < seq[:, 0]).sum()),
                amp=np.sqrt(u / z),
                cosine=cos,
                oracle_scale=d / u,
                oracle_gain=100 * cos**2,
            )
        )
    return out


def audit(result, runner, tokens, out):
    need(
        digest(result.read_bytes()) == RESULT
        and digest(runner.read_bytes()) == PACKAGE,
        "Unexpected archive digest",
    )
    with ZipFile(result) as z, ZipFile(runner) as run:
        need(
            z.testzip() is None
            and run.testzip() is None
            and len(set(z.namelist())) == len(z.namelist()) == 11,
            "Invalid ZIP",
        )
        m, d, r, e, s = [
            json.loads(z.read(k + ".json"))
            for k in ["manifest", "design", "result", "execution", "schema"]
        ]
        need(
            digest(m)[:20] == r["run"] == RUN and len(d) == r["prompts"] == 27648,
            "Run mismatch",
        )
        for src in (m, m["inputs"]):
            for name, h in src["code"].items():
                need(digest(run.read(name)) == h, name + " mismatched")
        need(
            json.loads(run.read("historical.json"))["weights"]
            == m["inputs"]["weights"],
            "Weight metadata",
        )
        need(
            s == m["schema"]
            and s["arms"] == ARMS
            and s["axes"] == AXES
            and s["probes"] == ALT,
            "Schema",
        )
        with np.load(io.BytesIO(z.read("measurements.npz")), allow_pickle=False) as rec:
            data = dict(rec)
        with np.load(io.BytesIO(z.read("evidence.npz")), allow_pickle=False) as rec:
            proof = dict(rec)
        stored = list(csv.DictReader(io.StringIO(z.read("contrasts.csv").decode())))
    grid = json.loads((tokens / "grid.json").read_bytes())
    need(m["inputs"]["design"] == grid["design"] == check_rows(d), "Design mismatch")
    need(
        m["grid"] == digest(grid["grids"]) == grid["grid"] and len(grid["grids"]) == 63,
        "Grid digest",
    )
    need(
        digest(
            dict(
                identity=m["inputs"],
                grids=grid["grids"],
                teacher_batch=1,
                liquid_batch=1,
            )
        )[:20]
        == m["features"],
        "Cache signature",
    )
    a, p, f, g = [data[k] for k in ("native", "probe", "fold", "gate")]
    need(
        a.shape == (4, 1728, 4, 4, 7)
        and p.shape == (4, 1728, 10, 7)
        and g.shape == (4, 1728, 4, 8),
        "Bad shape",
    )
    need(
        np.array_equal(g, np.load(tokens / "gate.npy", allow_pickle=False))
        and g[..., 0].sum() == r["token_count"] == 964224,
        "Token replay",
    )
    inactive = g[..., 4].sum(-1) == 0
    np.testing.assert_allclose(
        a[inactive][:, :, 3], a[inactive][:, :, 0], atol=1e-14, rtol=0
    )
    gerr = max(geometry(a), geometry(p))
    np.testing.assert_allclose(p[:, :, 0, 0], a[:, :, 3, 1, 0], atol=1e-14, rtol=0)
    fold = np.array(
        [
            8 * t + 4 * (x % 2) + 2 * (y % 2) + c // 6
            for t, x, y, c in product(range(2), range(12), range(6), range(12))
        ]
    )
    need((fold == f).all(), "Invalid fold")
    checks = []
    for b, item in enumerate(e):
        need(
            item["part"] == s["blocks"][b]
            and item["run"] == RUN
            and sum(item["counts"].values()) == 34560,
            "Block mismatch",
        )
        need(
            digest(np.arange(b * 6912, (b + 1) * 6912).reshape(-1, 4).tolist())
            == item["order"],
            "Order changed",
        )
        for k, h in item["arrays"].items():
            arr = data[k][b] if k in data else proof[f"b{b}_{k}"]
            need(digest(arr.tobytes()) == h, "Array mismatch")
        checks.extend(refit(b, proof, a, p, fold))
    need(len(e) == 4 and r["refiner_sentences"] == 138240, "Incomplete run")
    rows = gains(a, p)
    for row, ref in zip(rows, stored, strict=True):
        for k, v in row.items():
            need(
                v == ref[k] if k == "comparison" else abs(v - float(ref[k])) < 2e-10,
                "Bootstrap " + k,
            )
    primary = next(item for item in rows if item["comparison"] == "H2-E.second")
    for k, v in primary.items():
        need(
            v == r["primary"][k]
            if k == "comparison"
            else abs(v - r["primary"][k]) < 2e-10,
            "Primary " + k,
        )
    out.mkdir(exist_ok=True, parents=True)
    save(out, "intervals", rows)
    save(out, "factorial", summary(a))
    save(out, "refit", checks)
    info = dict(
        run=RUN,
        result_sha256=RESULT,
        runner_sha256=PACKAGE,
        primary=primary,
        groups=6912,
        all_responses=6912 * 26,
        equations_max_error=gerr,
        refit_max_error=max(item["max_abs"] for item in checks),
        predictions_refit=432 * 6,
        inactive_quads=int(inactive.sum()),
        verified_grid_hashes=63,
        tokens=r["token_count"],
        forward=r["refiner_sentences"],
        cuda_graph=sum(k["counts"]["graph"] for k in e),
        seconds=sum(k["seconds"] for k in e),
        peak_gib=max(k["peak_gib"] for k in e),
    )
    text = json.dumps(info, indent=2, allow_nan=False)
    (out / "audit.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["result", "runner", "tokens", "out"]:
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
