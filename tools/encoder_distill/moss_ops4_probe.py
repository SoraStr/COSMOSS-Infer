"""Paired count edits at the identical initial noise. No generation trajectory is shared."""

import torch
from moss_h4_data import cell, gd, require
from moss_h4_render import tensor_sha
from moss_h6 import Readout
from moss_ops4_grid import FORMS, SEEDS, quads


def differences(a):
    # 00, 01, 10, 11. Directed edges first, then mixed difference.
    return torch.stack(
        [a[2] - a[0], a[3] - a[1], a[1] - a[0], a[3] - a[2], a[3] - a[2] - a[1] + a[0]]
    )


def stats(q, l):
    t, s = differences(q.float()), differences(l.float())
    v = torch.stack(
        [
            t.square().mean(1),
            s.square().mean(1),
            (t * s).mean(1),
            (t - s).square().mean(1),
        ],
        dim=1,
    )
    require(torch.isfinite(v).all().item(), "nonfinite effects")
    return v.cpu().tolist()


@torch.no_grad()
def probe(study, states, root, identity):
    exp = study.run_h1.exp
    data = root / "ops4-v1" / cell.signature(identity)
    data.mkdir(exist_ok=True, parents=True)
    out = data / "probe.json"
    noise = torch.randn(
        gd._shape(),
        generator=torch.Generator(device="cpu").manual_seed(SEEDS[0]),
        dtype=torch.float32,
        device="cpu",
    )
    ident = dict(spec=identity, noise=tensor_sha(noise))
    saved = gd._read(out) if out.exists() else dict(info=ident, effects={})
    require(saved["info"] == ident, "probe id")
    if len(saved["effects"]) == len(quads()) * len(FORMS):
        return out
    dit = gd._component(exp, "transformer")
    read = Readout(dit)
    s = exp.api.MOSSImageScheduler(shift=gd.SETTINGS["shift"])
    s.set_timesteps(gd.SETTINGS["steps"], device=cell.DEVICE)
    t = s.timesteps[0]
    require(float(t) == 1000.0, "wrong K/V modulation time")
    latent = noise.clone().to(cell.DEVICE)
    for batch in quads():
        for f in FORMS:
            key = batch[0]["id"] + "-" + f
            if key in saved["effects"]:
                continue

            def features(v):
                x = v[None].to(cell.DEVICE)
                z = read.refine(x)
                k, u = read.kv(z, 0)
                p = dit(latent, t, x).sample.float()
                return [y.flatten().float() for y in (x, z, k, u, p)]

            rows = [
                features(states[r["id"]][m + "-" + f])
                for m in ("Qwen", "Liquid")
                for r in batch
            ]
            saved["effects"][key] = {
                name: stats(torch.stack(col[:4]), torch.stack(col[4:]))
                for name, col in zip(
                    ["raw", "refiner", "key", "value", "v1"], zip(*rows), strict=True
                )
            }
        cell.record(out, saved)
        print("OPS4 probes", len(saved["effects"]), "/ 48", flush=True)
    require(tensor_sha(latent) == ident["noise"], "modified latent")
    return out
