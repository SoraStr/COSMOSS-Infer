"""Local H9 experimental residual. Works on fixed H6 assets with no oracle labels."""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from liquid_mlx import decoder, proj, require, sha
from liquid_run import read_model, target


def predict(w, tag, h, base, scale):
    # Tiny FP32 head. Use CPU for agreement with the Torch reference on M5.
    with mx.stream(mx.cpu):
        return _head(w, tag, h, base, scale)


def _head(w, tag, h, base, scale):
    require(tag in ("H9-A", "H9-C", "H9-D"), "H9-B needs privileged labels")
    n = len(h)
    require(n <= 512, "pilot token limit")

    def ln(x, key):
        return mx.fast.layer_norm(x, w[key + ".weight"], w[key + ".bias"], 1e-5)

    u = proj(h, w, "down") + 0.25 * w["pos"][:n]
    z = ln(u, "norm")
    packed = z @ w["attn.in_proj_weight"].T + w["attn.in_proj_bias"]
    q, k, v = mx.split(packed.reshape(1, n, 12, 24).transpose(0, 2, 1, 3), 3, axis=1)
    scores = (q @ k.swapaxes(-1, -2)) * (24**-0.5)
    if tag == "H9-D":
        scores = mx.where(
            mx.arange(n)[:, None] >= mx.arange(n)[None, :], scores, -mx.inf
        )
    a = mx.softmax(scores, axis=-1) @ v
    u = u + proj(a.transpose(0, 2, 1, 3).reshape(n, 96), w, "attn.out_proj")
    logits = proj(u, w, "parser")
    p = [mx.softmax(t, axis=-1) for t in mx.split(logits, [3, 5], axis=-1)]
    features = u + proj(mx.concatenate(p, -1), w, "code")
    ctx = features
    if tag == "H9-C":
        owner = p[0][:, 1:]
        slots = (owner.T @ features) / mx.maximum(owner.T.sum(-1, keepdims=True), 1e-5)
        ctx = owner @ slots
    m = proj(ln(mx.concatenate([u, ctx], -1), "mix.0"), w, "mix.1")
    m = 0.5 * m * (1 + mx.erf(m / (2**0.5)))
    return base + proj(proj(m, w, "mix.3"), w, "up") * scale, logits


def load(folder, tag):
    meta = json.loads((folder / "diag.json").read_text())
    path = folder / (tag + ".safetensors")
    require(sha(path) == meta["train"][tag]["sha"], "changed weights")
    return mx.load(str(path))


def apply(enc, prompt, w, tag):
    if not prompt.strip():
        return enc.empty[None]
    q = enc.encode(prompt, inspect=True)
    inputs = decoder(
        q["liquid"], q["lex"], enc.decoder, enc.meta["cfg"], return_hidden=True
    )
    y, _ = predict(w, tag, *inputs)
    require(bool(mx.isfinite(y).all().item()), "finite condition")
    return y[None].astype(mx.bfloat16)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("assets", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("prompt")
    p.add_argument("--arm", required=True, choices=["H9-A", "H9-C", "H9-D"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    enc = read_model(a.assets)
    require(
        enc.meta["arm"] == "H6-key" and a.out.suffix == ".safetensors",
        "H6 and safetensors required",
    )
    positive = apply(enc, a.prompt, load(a.folder, a.arm), a.arm)
    mx.save_safetensors(
        str(target(a.out)), {"positive": positive[0], "negative": enc.empty}
    )
    print(a.arm, positive.shape)
