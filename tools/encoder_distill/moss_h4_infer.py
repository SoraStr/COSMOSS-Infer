"""Load signed H4 checkpoints and run prompts without a Qwen forward in the student path."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from moss_h4_data import HERE, cell, gd, lex_table, require
from moss_h4_model import Config, Decoder, role_ids

RUN = "9815d1f8e20eb24f8195"
DIGEST = {
    "hybrid": "3bc34e82664b142552afa98f269debda34023e12e362a576aa529dc9160443e7",
    "liquid": "33edd19cf8709272edb2055cd498bded127e4d5d2b87c8fa4403241fab3e94ea",
    "lex": "b8d7903dff7634754fe8264f38bef2b436be7ea3e02ed7952bcf4669699566ae",
}
EMPTY = "2152e01e3a6156290a1ab8c0459092415f04c8f729adb938da35586e05c888fc"


def negative(root):
    path = (
        Path(root)
        / "c1ca08cdd093dacd01a8"
        / "downstream-v1"
        / "1eaa4752300edd3464c4"
        / "conditions"
        / "empty-G0.safetensors"
    )
    require(gd._digest(path) == EMPTY, "Empty fixed conditioning changed")
    y = load_file(str(path))["text"]
    require(y.dtype == torch.bfloat16 and y.shape == (10, 4096), "Empty tensor size")
    return y


def read_head(root, name):
    folder = Path(root) / "h4-carrier-v1" / RUN
    cfg = gd._read(folder / "manifest.json")
    require(
        cell.signature(cfg) == RUN
        and all(gd._digest(HERE / p) == h for p, h in cfg["code"].items()),
        "H4 training code mismatch",
    )
    folder = folder / name
    spec = gd._read(folder / "report.json")
    require(
        spec["sha"] == DIGEST[name] == gd._digest(folder / "best.safetensors"),
        "H4 weights changed",
    )
    require(
        spec["cfg"] in cfg["models"] and spec["cfg"]["variant"] == name,
        "invalid model config",
    )
    net = Decoder(Config(**spec["cfg"]))
    net.load_state_dict(load_file(str(folder / "best.safetensors")))
    return net.requires_grad_(False).eval()


def load_models(study, root, arms):
    models = {}
    identity = {}
    table = None
    for name in arms:
        if name == "Qwen":
            identity[name] = cell.model_spec("teacher")
        elif name == "H1-A":
            model, ref = study.run_h1._best()
            models[name] = model
            identity[name] = ref["weights"]
        elif name in DIGEST:
            models[name] = read_head(root, name).to(cell.DEVICE)
            identity[name] = DIGEST[name]
        else:
            raise ValueError(name)
    if any(name in arms for name in ("lex", "hybrid")):
        table = lex_table(study).to(cell.DEVICE)
    return models, identity, table


@torch.no_grad()
def student_conditions(study, models, table, rows):
    exp = study.run_h1.exp
    tok = study.run_h1.cache.tokenizer
    ctx = study.ctx
    states = {}
    active = any(k != "lex" for k in models)

    def single(prompt, net=None, taps=None):
        text = ctx.moss_text(prompt)
        ids, _ = ctx.tokenize(exp.grid, "teacher", text)
        n = len(ids)
        z = torch.as_tensor(ids, device=ctx.DEVICE)
        feat = (
            exp.mf._encode(ctx, net, taps, tok, exp.grid, text).to(ctx.DEVICE)
            if active
            else None
        )
        anchors = table[z][None] if table is not None else None
        role = role_ids(n, ctx.DEVICE)[None]
        out = {}
        for name, model in models.items():
            if name == "H1-A":
                pred = model(feat, None)[0]
            else:
                pred = model(
                    feat[None] if model.c.variant != "lex" else None,
                    anchors if model.c.variant != "liquid" else None,
                    role,
                )[0]
            out[name] = (
                gd._validate(torch, pred, (n, 4096), name).bfloat16().cpu().contiguous()
            )
        return out

    if active:
        net = ctx.load_encoder("liquid230")
        with exp.mf._capture(net) as taps:
            for row in rows:
                states[row["id"]] = single(row["prompt"], net, taps)
    else:
        for row in rows:
            states[row["id"]] = single(row["prompt"])
    return states


@torch.no_grad()
def teacher_conditions(study, rows):
    ctx = study.ctx
    grid = study.run_h1.exp.grid
    teacher = ctx.load_encoder("teacher")
    out = {}
    for row in rows:
        ids, _ = ctx.tokenize(grid, "teacher", ctx.moss_text(row["prompt"]))
        out[row["id"]] = ctx.encode_row(teacher, "teacher", ids)
    return out
