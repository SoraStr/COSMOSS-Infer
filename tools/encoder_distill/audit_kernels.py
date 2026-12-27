"""Check the captured A100 teacher timings against all 64 old condition fingerprints."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from audit_h4_images import csv_out, need
from audit_h6b import digest
from colab_runtime import H11, MODE

ARCHIVE = "f55bbe9f7a96158681a4379d8e11c5ef42dd62d832e9542e7b6c4fbd9fa52f4b"


def audit(src, runner, out):
    need(digest(src) == ARCHIVE and digest(runner) == H11, "experiment SHA")
    data = json.loads(src.read_bytes())
    need(
        data["program"] == digest(Path(__file__).with_name("colab_runtime.py"))
        and data["source"] == H11,
        "source",
    )
    with ZipFile(runner) as z:
        old = json.loads(z.read("h11protocol.json"))["locks"]["conditions"]
    need(len(old) == 64 and set(data["results"]) == set(MODE), "roster")
    summary = []
    reference = data["results"]["reference"]
    raw = []
    for name in MODE:
        group = data["results"][name]
        times = group["warm"]
        need(
            name == group["mode"]
            and len(times) == 3
            and median(times) == group["median"]
            and all(math.isfinite(x) and x > 0 for x in times + [group["first_pass"]]),
            "timing",
        )
        need(
            len(group["rows"]) == 64 and {r["id"] for r in group["rows"]} == set(old),
            "rows",
        )
        hits = 0
        for r, v in zip(group["rows"], reference["rows"], strict=True):
            hit = r["sha"] == old[r["id"]]["Qwen"]
            need(
                r["id"] == v["id"]
                and r["match"] == hit
                and (name != "reference" or hit),
                "condition",
            )
            need(
                r["values"] == v["values"]
                and r["values"] % 4096 == 0
                and 0 <= r["changed"] <= r["values"],
                "dimensions",
            )
            need(
                (r["changed"] == 0) == hit
                and (r["max_abs"] == 0) == hit
                and (r["rel_l2"] == 0) == hit
                and all(
                    math.isfinite(r[k]) and r[k] >= 0 for k in ("max_abs", "rel_l2")
                ),
                "error fields",
            )
            hits += hit
            raw.append(dict(mode=name, **r))
        need(hits == group["matching"], "hash count")
        rel = [r["rel_l2"] for r in group["rows"]]
        summary.append(
            {
                "mode": name,
                "matches": hits,
                "n": len(rel),
                "first_s": group["first_pass"],
                "warm_s": group["median"],
                "ratio": reference["median"] / group["median"],
                "seconds_saved": reference["median"] - group["median"],
                "median_l2": median(rel),
                "max_l2": max(rel),
            }
        )
    out.mkdir(exist_ok=True, parents=True)
    csv_out(out / "kernels.csv", summary)
    csv_out(out / "kernel-prompts.csv", raw)
    print(data["framework"], data["packages"])
    for r in summary:
        print(
            r["mode"],
            r["matches"],
            round(r["warm_s"], 4),
            round(r["ratio"], 4),
            round(r["max_l2"], 6),
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("src", "runner", "out"):
        p.add_argument(name, type=Path)
    audit(**vars(p.parse_args()))
