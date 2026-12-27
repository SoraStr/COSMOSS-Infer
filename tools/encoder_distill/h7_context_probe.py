"""Matched H7 noun response to exchanging two colours. MLX, no images or judge involved."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from liquid_mlx import decoder, require, sha
from liquid_run import read_model
from moss_h7_grid import BINDINGS, roster


def vector(t):
    return np.asarray(t.astype(mx.float32)).astype(np.float64)


def noun_indices(enc, prompt, noun, expected):
    text = enc.meta["prefix"] + prompt + enc.meta["suffix"]
    require(prompt.count(noun) == 1, "ambiguous noun")
    lo = text.index(noun, len(enc.meta["prefix"]))
    hi = lo + len(noun)
    t = enc.grid.encode(text, add_special_tokens=False)
    require(t.ids == expected, "grid changed")
    idx = [j for j, (a, b) in enumerate(t.offsets) if a < hi and b > lo]
    require(bool(idx), "empty alignment")
    a, b = t.offsets[idx[0]][0], t.offsets[idx[-1]][1]
    return idx, text[a:b].strip() == noun


def delta(a, b):
    return float(np.linalg.norm(a - b) / np.sqrt((np.sum(a * a) + np.sum(b * b)) / 2))


def probe(package, out):
    enc = read_model(package / "assets")
    require(enc.meta["arm"] == "H6-key", "version")
    rows = {
        (r["family"], r["lang"], r["x"], r["y"]): r
        for r in roster()
        if r["category"] == "binding"
    }
    data = []
    for (fam, lang, x), kind in itertools.product(
        itertools.product(range(8), ("zh", "en"), range(2)), ("prompt", "alternate")
    ):
        prompts = [rows[fam, lang, x, y][kind] for y in range(2)]
        left, right = [enc.encode(p, inspect=True) for p in prompts]
        li, ri = left["ids"].tolist(), right["ids"].tolist()
        stop = next(k for k, (i, j) in enumerate(zip(li, ri, strict=False)) if i != j)
        n = min(len(li), len(ri))
        equal = len(li) == len(ri)
        # For unequal lengths, the intervention is restricted to their common prefix.
        edge = n if equal else stop
        with_fixed_context = decoder(
            mx.concatenate([left["liquid"][:edge], right["liquid"][edge:]]),
            right["lex"],
            enc.decoder,
            enc.meta["cfg"],
        )
        with_fixed_words = decoder(
            mx.concatenate([right["liquid"][:edge], left["liquid"][edge:]]),
            left["lex"],
            enc.decoder,
            enc.meta["cfg"],
        )
        mx.eval(with_fixed_context, with_fixed_words)
        zero = np.max(
            abs(vector(with_fixed_context[:stop]) - vector(left["output"][:stop]))
        )
        require(np.isfinite(zero), "nonfinite clamp")
        if equal:
            require(zero == 0, "causal prefix mismatch")
        for place in (0, 1):
            noun = BINDINGS[fam][2 * place + (lang == "en")]
            if lang == "zh":
                noun = noun[1:]
            i, u = noun_indices(enc, prompts[0], noun, li)
            j, v = noun_indices(enc, prompts[1], noun, ri)
            if kind == "prompt":
                require(max(i) < stop and i == j, "not a future edit")

            def mean(a, idx):
                return vector(a)[idx].mean(0)

            a, b = mean(left["output"], i), mean(right["output"], j)
            same = (
                equal
                and i == j
                and [li[z] for z in i] == [ri[z] for z in j]
                and u
                and v
            )
            item = {
                "family": fam,
                "lang": lang,
                "x": x,
                "place": place,
                "noun": noun,
                "format": kind,
                "n_a": len(li),
                "n_b": len(ri),
                "prefix": stop,
                "equal": int(equal),
                "isolated": int(u and v),
                "aligned": int(same),
                "clamped_prefix_max": float(zero),
                "relative_l2": delta(a, b),
                "liquid_l2": delta(mean(left["liquid"], i), mean(right["liquid"], j)),
                "frozen_liquid": None,
                "frozen_lex": None,
            }
            if same:
                item.update(
                    frozen_liquid=delta(a, mean(with_fixed_context, i)),
                    frozen_lex=delta(a, mean(with_fixed_words, i)),
                )
            data.append(item)
    require(len(data) == 128, "wrong count")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "noun-effects.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
    summary = []
    for lang in ("zh", "en", "both"):
        pairs = [
            (a, b)
            for a, b in zip(data[::2], data[1::2], strict=True)
            if lang in ("both", a["lang"])
        ]
        for a, b in pairs:
            require(
                a["format"] == b["format"] and (a["place"], b["place"]) == (0, 1),
                "order",
            )
        p = [r for pair in pairs for r in pair if r["format"] == "prompt"]
        q = [r for pair in pairs for r in pair if r["format"] == "alternate"]
        require(
            all(
                (a["family"], a["x"], a["lang"], a["noun"])
                == (b["family"], b["x"], b["lang"], b["noun"])
                for a, b in zip(p, q, strict=True)
            ),
            "changed noun",
        )
        for level in ("all", "isolated", "aligned"):
            sel = [
                (a, b)
                for a, b in zip(p, q, strict=True)
                if level == "all" or (a[level] and b[level])
            ]
            if not sel:
                continue
            row = {
                "lang": lang,
                "subset": level,
                "n": len(sel),
                "families": len({a["family"] for a, b in sel}),
                "larger": sum(a["relative_l2"] < b["relative_l2"] for a, b in sel),
            }
            for i, k in enumerate(["prompt", "alternate"]):
                for field in (
                    "relative_l2",
                    "liquid_l2",
                    "frozen_liquid",
                    "frozen_lex",
                ):
                    if field.startswith("frozen") and level != "aligned":
                        continue
                    row[k + "_" + field] = float(np.median([r[i][field] for r in sel]))
            summary.append(row)
            print(row)
    (out / "probe.json").write_text(
        json.dumps(
            {
                "protocol": "exchange colour allocation, pool each noun over overlapping grid tokens",
                "release": sha(package / "assets/weights/release.json"),
                "summary": summary,
                "max_prefix_drift": max(r["clamped_prefix_max"] for r in data),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("package", type=Path)
    p.add_argument("out", type=Path)
    probe(**vars(p.parse_args()))
