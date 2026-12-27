"""Offline replay of H3.1 grid, spans and local gate with the original tokenizer JSON files."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import numpy as np
import tokenizers

from moss_h23_data import Features, cell, gd, require, sha
from moss_h31 import gate_stats
from moss_h31_data import DESIGN, GRID
from moss_h31_design import generate

CFG = {
    "source": {
        "pairs": "1ac4634ce30b1c1b35d38f5bd376de5b471b3a8d7e276161aeb8084a789448b4",
        "quads": "b276795808f550c0841c5bc0660e38588f102a6655bcf35347ae7e7d9f6656c3",
    }
}


class Tokenizer:
    def __init__(self, path):
        self.tokenizer = tokenizers.Tokenizer.from_file(str(path))

    def __call__(self, text, add_special_tokens, **kw):
        x = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": x.ids, "offset_mapping": x.offsets}


def run(teacher, liquid, output):
    rows = generate(CFG)
    require(sha(rows) == DESIGN, "Prompt mismatch")
    study = NS(
        ctx=cell, run_h1=NS(exp=NS(grid=Tokenizer(teacher)), cache=NS(tokenizer=Tokenizer(liquid)))
    )
    with TemporaryDirectory() as td:
        ds = Features(study, rows, td, {}, {})
        grids = [s.grid for s in ds.shards["dev"]]
        require(sha(grids) == GRID, "Token grid mismatch")
        gate = np.asarray([gate_stats(ds, i)[1] for i in range(len(ds.rows))], np.int32).reshape(
            4, 1728, 4, 8
        )
        require(len(grids) == 63 and int(gate[..., 0].sum()) == 964224, "Unexpected sizes")
        doc = {
            "grids": grids,
            "teacher": gd._digest(teacher),
            "liquid": gd._digest(liquid),
            "design": DESIGN,
            "grid": GRID,
        }
        output.mkdir(exist_ok=True, parents=True)
        np.save(output / "gate.npy", gate, allow_pickle=False)
        (output / "grid.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(
            "Replayed",
            len(ds.rows),
            len(grids),
            int(gate[..., 0].sum()),
            "gate mask digest",
            gd._digest(output / "gate.npy"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "liquid", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(**vars(args))
