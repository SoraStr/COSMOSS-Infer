"""Contextual carriers for every vocabulary id. Fixed prefixes per script, independent of all evaluation inputs."""

from __future__ import annotations

import re

import torch
from safetensors.torch import load_file

from moss_h4_data import HERE, LOCAL, cell, gd, lex_info, progress, require, sha


def info(study):
    tok = study.run_h1.exp.grid
    _, spec = lex_info(study)
    pref = {
        k: tok(cell.PREFIX + s, add_special_tokens=False)["input_ids"]
        for k, s in [("zh", "一幅画，画面中有"), ("other", "A clear picture showing")]
    }
    meta = dict(
        spec,
        version="h5-context-prefix-v1",
        prefix=pref,
        batch=128,
        module=gd._digest(HERE / "moss_h5_carrier.py"),
    )
    return LOCAL / ("lex5-" + cell.signature(meta)), meta


def check(folder, meta, start):
    path = folder / f"{start:06d}.safetensors"
    obj = gd._read(path.with_suffix(".json"))
    require(
        obj["start"] == start
        and obj["meta"] == cell.signature(meta)
        and obj["sha"] == gd._digest(path),
        "corrupt second carrier",
    )
    y = load_file(str(path))["y"]
    require(
        y.dtype == torch.bfloat16
        and y.shape == (min(meta["block"], meta["vocab"] - start), 4096),
        "shape",
    )
    return y


def load(study):
    folder, meta = info(study)
    return torch.cat(
        [check(folder, meta, k) for k in range(0, meta["vocab"], meta["block"])]
    )


@torch.no_grad()
def prepare(study):
    folder, meta = info(study)
    folder.mkdir(exist_ok=True, parents=True)
    print("H5 neutral prefix", folder, meta["prefix"], flush=True)
    tok = study.run_h1.exp.grid.backend_tokenizer
    han = re.compile("[\u3400-\u9fff]")
    net = None

    def encode(ids, prefix):
        batch = torch.cat([prefix.expand(len(ids), -1), ids[:, None]], 1)
        return (
            net(
                input_ids=batch,
                attention_mask=torch.ones_like(batch),
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[:, -1]
            .clone()
            .bfloat16()
        )

    cell.record(folder / "manifest.json", meta)
    for start in progress(range(0, meta["vocab"], meta["block"]), desc="H5 carrier"):
        path = folder / f"{start:06d}.safetensors"
        if path.with_suffix(".json").exists():
            check(folder, meta, start)
            continue
        if net is None:
            net = cell.load_encoder("teacher")
        ids = list(range(start, min(meta["vocab"], start + meta["block"])))
        lang = [
            "zh" if han.search(tok.decode([i], skip_special_tokens=False)) else "other"
            for i in ids
        ]
        dest = torch.zeros(len(ids), 4096, device="cuda", dtype=torch.bfloat16)
        errors = []
        for label, prefix in meta["prefix"].items():
            pos = [j for j, v in enumerate(lang) if v == label]
            if not pos:
                continue
            p = torch.tensor(prefix, device="cuda")
            sel = torch.tensor(pos, device="cuda")
            for n, chunk in enumerate(sel.split(meta["batch"])):
                x = chunk + start
                y = encode(x, p)
                dest[chunk] = y
                if n == 0 and len(chunk) > 1:
                    ref = encode(x[:1], p).float()
                    err = (y[:1].float() - ref).norm() / ref.norm().clamp_min(1e-6)
                    errors.append(float(err))
                    if err > 0.05:
                        # Recompute the entire language bucket for this shard individually.
                        print(
                            "H5 prefix guard: B1 for",
                            start,
                            label,
                            float(err),
                            flush=True,
                        )
                        for index in sel.split(1):
                            dest[index] = encode(index + start, p)
                        break
        require(
            torch.isfinite(dest).all().item()
            and (dest.float().norm(dim=-1) > 0).all().item(),
            "bad carrier tensor",
        )
        cell.dump_tensors(path, {"y": dest.cpu()})
        cell.record(
            path.with_suffix(".json"),
            dict(
                start=start,
                meta=cell.signature(meta),
                sha=gd._digest(path),
                bucket=sha(lang),
                zh=lang.count("zh"),
                guard=errors,
            ),
        )
    print("H5_CONTEXT_READY", folder, flush=True)
