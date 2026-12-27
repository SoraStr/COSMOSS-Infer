"""One-colour-at-a-time MLX probe. Fix the read noun and the colour change, exchange its owner."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from h7_context_probe import delta, noun_indices, vector
from liquid_mlx import decoder, require
from liquid_run import read_model
from moss_h7_grid import BINDINGS, roster


def probe(package, out):
    out.mkdir(exist_ok=True, parents=True)
    net = read_model(package / "assets")
    require(
        net.meta["training"]["checkpoint"]
        == "6dead6083959b3457304b3c5bec7dc23e0708789644e00eeac445343f33e9d8e",
        "wrong version",
    )
    grid = {
        (r["family"], r["lang"], r["x"], r["y"]): r
        for r in roster()
        if r["category"] == "binding"
    }
    results = []
    # Use two replacements absent from the source palette. For each, the colour word being replaced
    # is the same at each location, and the other original colour stays fixed. Pool both directions.
    for i, lang, x, kind in itertools.product(
        range(8), ("zh", "en"), range(2), ("prompt", "alternate")
    ):
        example = BINDINGS[i]
        en = int(lang == "en")
        nouns = [example[k + en] for k in (0, 2)]
        if not en:
            nouns = [s[1:] for s in nouns]
        colour = [example[k + en] + ("" if en else "色") for k in (4, 6)]
        repl = ["pink", "black"] if en else ["粉色", "黑色"]
        for y in range(2):
            prompt = grid[i, lang, x, y][kind]
            base = net.encode(prompt, inspect=True)
            for owner, new in itertools.product((0, 1), repl):
                orig = colour[owner ^ y]
                require(prompt.count(orig) == 1, "ambiguous input")
                changed = prompt.replace(orig, new)
                edit = net.encode(changed, inspect=True)
                idx = base["ids"].tolist()
                jdx = edit["ids"].tolist()
                if len(idx) != len(jdx):
                    continue
                lexonly = decoder(
                    base["liquid"], edit["lex"], net.decoder, net.meta["cfg"]
                )
                liquidonly = decoder(
                    edit["liquid"], base["lex"], net.decoder, net.meta["cfg"]
                )
                mx.eval(lexonly, liquidonly)
                for pos, noun in enumerate(nouns):
                    left, u = noun_indices(net, prompt, noun, idx)
                    right, v = noun_indices(net, changed, noun, jdx)
                    if not (
                        u
                        and v
                        and left == right
                        and [idx[k] for k in left] == [jdx[k] for k in right]
                    ):
                        continue

                    def pooled(t, indices=left):
                        return vector(t)[indices].mean(0)

                    a = pooled(base["output"])
                    d = delta(a, pooled(lexonly))
                    if kind == "prompt" or owner > pos:
                        require(d == 0, "future lexical effect")
                    results.append(
                        {
                            "family": i,
                            "lang": lang,
                            "x": x,
                            "noun": noun,
                            "position": pos,
                            "format": kind,
                            "owner": owner,
                            "target": int(pos == owner),
                            "original": orig,
                            "new": new,
                            "full": delta(a, pooled(edit["output"])),
                            "lex_only": d,
                            "liquid_only": delta(a, pooled(liquidonly)),
                        }
                    )
    write(out / "edits.csv", results)
    # Keep only complete paired differences. Infer neither teacher fidelity nor pixel improvement here.
    groups = {}
    for r in results:
        k = tuple(
            r[t] for t in ("family", "lang", "x", "noun", "position", "original", "new")
        )
        group = groups.setdefault(k, {})
        label = (r["format"], r["target"])
        require(label not in group, "duplicate")
        group[label] = r
    tests = []
    for k, g in groups.items():
        if len(g) != 4:
            continue
        for mode, metric in itertools.product(
            ("prompt", "alternate"), ("full", "lex_only", "liquid_only")
        ):
            a, b = g[mode, 1][metric], g[mode, 0][metric]
            tests.append(
                {
                    "family": k[0],
                    "lang": k[1],
                    "position": k[4],
                    "noun": k[3],
                    "x": k[2],
                    "original": k[5],
                    "new": k[6],
                    "format": mode,
                    "channel": metric,
                    "own": a,
                    "other": b,
                    "gap": a - b,
                }
            )
    write(out / "matches.csv", tests)
    summary = []
    for mode, c, pos in itertools.product(
        ("prompt", "alternate"), ("full", "lex_only", "liquid_only"), (-1, 0, 1)
    ):
        subset = [
            r
            for r in tests
            if mode == r["format"] and r["channel"] == c and pos in (-1, r["position"])
        ]
        families = sorted({r["family"] for r in subset})
        per_family = np.array(
            [
                [
                    np.mean([r[key] for r in subset if r["family"] == f])
                    for key in ("own", "other", "gap")
                ]
                for f in families
            ]
        )
        a, b, d = per_family.mean(0)
        stats = {
            "mode": mode,
            "channel": c,
            "position": pos,
            "pairs": len(subset),
            "families": len(families),
            "own": float(a),
            "other": float(b),
            "gap": float(d),
            "positive": int((per_family[:, 2] > 0).sum()),
        }
        if c == "full" or pos == -1:
            print(stats)
        summary.append(stats)
    (out / "selectivity.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("package", type=Path)
    p.add_argument("out", type=Path)
    probe(**vars(p.parse_args()))
