"""Secondary analyses of H8. Use the counts produced without the target numbers."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from audit_h4_images import csv_out, need
from moss_h8_grid import ARMS, roster

CATEGORIES = ("correct", "under", "over", "swap", "redistributed", "invalid")


def classify(a, b, x, y):
    if min(x, y) < 0:
        return "invalid"
    if (a, b) == (x, y):
        return "correct"
    if x + y < a + b:
        return "under"
    if x + y > a + b:
        return "over"
    return "swap" if (a, b) == (y, x) else "redistributed"


def summary(rows):
    lookup = {(q["id"], q["lang"]): q for q in roster()}
    need(
        len(rows) == len({r["key"] for r in rows}) == 1024,
        "duplicate or missing record",
    )
    result = []
    paired = []
    for arm in ARMS:
        by = {}
        for r in rows:
            if r["arm"] != arm:
                continue
            q = lookup[r["id"], r["lang"]]
            a, b = q["counts"]
            x, y = int(r["observed_a"]), int(r["observed_b"])
            label = classify(a, b, x, y)
            need(int(label == "correct") == int(r["free"]), "free count mismatch")
            key = q["family"], q["lang"], int(r["seed"]), q["x"], q["y"]
            need(key not in by, "duplicate cell")
            by[key] = {
                "label": label,
                "a": x,
                "b": y,
                "correct": int(label == "correct"),
                "both": int(r["count"]) and int(r["free"]),
                "order": int(r["order"]),
                "strict": int(r["strict"]),
                "free_strict": int(r["free_strict"]),
            }
        need(len(by) == 128, "wrong number of trials")
        for lang in ("all", "zh", "en"):
            part = [r for k, r in by.items() if lang == "all" or k[1] == lang]
            c = Counter(t["label"] for t in part)
            need(sum(c[k] for k in CATEGORIES) == len(part), "partition error")
            result.append(
                {
                    "arm": arm,
                    "language": lang,
                    "n": len(part),
                    **{k: c[k] for k in CATEGORIES},
                    "both_methods": sum(r["both"] for r in part),
                    "both_strict": sum(r["strict"] * r["free_strict"] for r in part),
                }
            )
        for (fam, lang, seed, x, y), r in by.items():
            if x:
                continue
            t = by[fam, lang, seed, 1, y]
            valid = min(r["a"], r["b"], t["a"], t["b"]) >= 0
            paired.append(
                {
                    "arm": arm,
                    "family": fam,
                    "lang": lang,
                    "seed": seed,
                    "colour_swap": y,
                    "both_correct": int(r["correct"] and t["correct"]),
                    "same_output_counts": int(
                        valid and (r["a"], r["b"]) == (t["a"], t["b"])
                    ),
                    "right_direction": int(
                        valid and t["a"] > r["a"] and t["b"] < r["b"]
                    ),
                    "valid": int(valid),
                }
            )
    return result, paired


def main(out):
    with (out / "ratings.csv").open() as f:
        rows = list(csv.DictReader(f))
    errors, paired = summary(rows)
    csv_out(out / "errors.csv", errors)
    csv_out(out / "count-swaps.csv", paired)
    for e in errors:
        if e["language"] == "all":
            part = [r for r in paired if r["arm"] == e["arm"]]
            print(
                e["arm"],
                *(e[k] for k in CATEGORIES),
                e["both_methods"],
                e["both_strict"],
                *(
                    sum(t[k] for t in part)
                    for k in (
                        "both_correct",
                        "same_output_counts",
                        "right_direction",
                        "valid",
                    )
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
