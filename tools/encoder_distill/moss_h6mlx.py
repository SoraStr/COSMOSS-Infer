"""Secondary MLX replication on B, separately labeled and never used for selection."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from safetensors.torch import load_file

import moss_h6b as b
from moss_h4_data import HERE, cell, gd, require, restore, sha
from moss_h4_infer import negative, student_conditions
from moss_h4_render import record, run, tensor_sha
from moss_h4_score import evaluate

MAC = "4925ba410e01c4b890adf50dfc3d9cfc4b28801a81e9dceeddfcab593724d98f"
RELEASE = "b3650acdc942fd568547"
LABEL = "H6-MLX"


def inputs(study, root, prior):
    path = HERE / "H6-mlx-B.safetensors"
    require(gd._digest(path) == MAC, "MLX buffer checksum mismatch")
    tensors = load_file(str(path))
    require(torch.equal(tensors.pop("empty"), negative(root)), "negative mismatch")
    ref = root / "h4-renders-v1" / prior
    expected = gd._read(ref / "manifest.json")
    release = root / "liquid-release-v1" / RELEASE
    spec = gd._read(release / "release.json")
    require(
        cell.signature(expected) == prior
        and expected["arms"][b.ARM]["release"] == RELEASE
        and expected["seeds"] == b.SEEDS
        and sha(expected["rows"]) == b.DATA
        and expected["runtime"] == spec["identity"]["runtime"],
        "incorrect reference",
    )
    require(
        cell.signature(spec["identity"]) == RELEASE
        and gd._digest(release / "decoder.safetensors") == b.CHECKPOINT,
        "wrong model",
    )
    require(set(tensors) == {r["id"] for r in expected["rows"]}, "wrong input keys")
    model = b.Decoder(b.Config(**spec["identity"]["cfg"]))
    model.load_state_dict(load_file(str(release / "decoder.safetensors")))
    model.eval().requires_grad_(False).cuda()
    table = b.h6.load_table(root)
    refs = student_conditions(study, {b.ARM: model}, table, expected["rows"])
    out = {}
    compare = []
    for tag, media in refs.items():
        y = media[b.ARM]
        v = tensors[tag]
        require(
            v.shape == y.shape and v.dtype == y.dtype and torch.isfinite(v).all(),
            "invalid MLX input",
        )
        require(
            tensor_sha(y) == expected["conditions"][tag][b.ARM],
            "CUDA control not identical to main run",
        )
        norm = (v.float() - y.float()).norm() / y.float().norm()
        c = torch.nn.functional.cosine_similarity(v.float(), y.float(), dim=-1)
        compare.append(
            dict(
                id=tag,
                length=len(v),
                rel=float(norm),
                min_cos=float(c.min()),
                mean_cos=float(c.mean()),
                mac=tensor_sha(v),
                cuda=tensor_sha(y),
            )
        )
        out[tag] = {LABEL: v}
    return out, compare


def main(args, extra):
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    opts = parser.parse_args(extra)
    prior = opts.reference
    require(
        len(prior) == 20 and all(x in "abcdef0123456789" for x in prior),
        "expected run id",
    )
    root = args.root
    study = restore(root)
    with gd._stage(torch):
        data, stats = inputs(study, root, prior)
    print(
        "H6-MLX versus A100",
        np.percentile([q["rel"] for q in stats], [0, 50, 95, 100]),
        flush=True,
    )

    def prepare(study, root, arms, rows):
        require(arms == [LABEL] and sha(rows) == b.DATA, "changed MLX job")
        return data, {
            LABEL: dict(
                reference=prior, checkpoint=b.CHECKPOINT, source=MAC, release=RELEASE
            )
        }

    options = NS(split="test", seeds=b.SEEDS, arms=[LABEL], first=0)
    images = run(
        study,
        root,
        options,
        prepare_fn=prepare,
        prompt_fn=lambda _: b.benchmark.heldout(),
    )
    record(images / "comparison.json", stats)
    gd._release(torch)
    ratings, net = evaluate(root, images.name, 16)
    del net
    gd._release(torch)
    target = Path("/content") / "H6-MLX-parity-B.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for item in [
                images / "comparison.json",
                images / f"H4-test-{images.name[:10]}.zip",
                ratings / f"H4-scores-{ratings.name[:10]}.zip",
            ]:
                z.write(item, item.name)
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "Parity archive damaged")

    cell.atomic(target, write)
    cell.atomic(ratings / target.name, lambda t: t.write_bytes(target.read_bytes()))
    print(
        "MLX_B_RESULT",
        target.name,
        gd._digest(target),
        images.name,
        ratings.name,
        flush=True,
    )
