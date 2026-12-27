"""MOSS-Image Liquid encoder on Apple Silicon. No PyTorch, Qwen weights, or remote Python code."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

import mlx.core as mx
from tokenizers import Tokenizer

BACKBONE = "e2365f4805d311697d46c9aa326e50862466dab0b62c94b67c22b61aa779e45d"
TOKENIZERS = {
    "teacher": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "liquid": "1efc3a6609abf6b63b1f47188d139f3b59973a6a434dffe970a7261a51ed2711",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack_release(archive, folder, expected):
    require(sha(archive) == expected, "Wrong release SHA-256")
    with ZipFile(archive) as z:
        members = [
            "release.json",
            "decoder.safetensors",
            "lex4.safetensors",
            "parity.safetensors",
            "empty.safetensors",
        ]
        require(
            sorted(z.namelist()) == sorted(members) and z.testzip() is None,
            "Invalid release archive",
        )
        manifest = json.loads(z.read("release.json"))
        require(set(manifest["files"]) == set(members[1:]), "Unknown file roster")
        folder.mkdir(parents=True, exist_ok=True)
        for name in members:
            data = z.read(name)
            h = hashlib.sha256(data).hexdigest()
            target = folder / name
            if name != "release.json":
                require(manifest["files"][name] == h, "Damaged artifact " + name)
            if target.is_file():
                require(sha(target) == h, "File collision " + name)
            else:
                with target.open("xb") as f:
                    f.write(data)


def overlap(text, targets, src):
    by_char = [[] for _ in text]
    valid = []
    for i, (l, r) in enumerate(src):
        if r > l:
            valid.append(i)
            for k in range(l, r):
                by_char[k].append(i)
    require(valid, "Empty source sequence")
    ids = []
    mass = []
    for a, b in targets:
        require(0 <= a < b <= len(text), "Invalid target offset")
        w = {}
        for k in range(a, b):
            hits = by_char[k]
            require(hits or text[k].isspace(), "Unaligned text")
            for i in hits:
                w[i] = w.get(i, 0) + 1 / len(hits)
        if not w:
            w[min(valid, key=lambda j: max(src[j][0] - b, a - src[j][1], 0))] = 1.0
        ids.append(list(w))
        mass.append([v / sum(w.values()) for v in w.values()])
    width = max(map(len, ids))
    return mx.array([r + [0] * (width - len(r)) for r in ids]), mx.array(
        [r + [0.0] * (width - len(r)) for r in mass], dtype=mx.float32
    )


def norm(x):
    return mx.fast.layer_norm(x, None, None, 1e-5)


def rope(x, sin, cos):
    a, b = mx.split(x, 2, axis=-1)
    return x * cos + mx.concatenate([-b, a], axis=-1) * sin


def proj(x, w, prefix):
    v = x @ w[prefix + ".weight"].T
    return v + w[prefix + ".bias"] if prefix + ".bias" in w else v


class Liquid:
    def __init__(self, path):
        require(
            sha(path) == BACKBONE,
            "Use the pinned LFM2.5-Encoder-230M model.safetensors",
        )
        self.w = {
            k.removeprefix("lfm2."): v.astype(mx.bfloat16)
            for k, v in mx.load(str(path)).items()
        }
        mx.eval(self.w)

    def __call__(self, src):
        w = self.w
        n = len(src)
        h = w["embed_tokens.weight"][src][None]
        pieces = [h[0]]
        phase = (
            mx.arange(n, dtype=mx.float32)[:, None]
            * (1000000.0 ** (-mx.arange(32, dtype=mx.float32) / 32))[None, :]
        )
        phase = mx.concatenate([phase, phase], -1)
        sin, cos = mx.sin(phase).astype(mx.bfloat16), mx.cos(phase).astype(mx.bfloat16)

        def rms(x, key):
            return mx.fast.rms_norm(x, None, 1e-5) * w[key + ".weight"]

        for b in range(14):
            base = f"layers.{b}."
            z = rms(h, base + "operator_norm")
            c = base + "conv."
            k = base + "self_attn."
            if c + "in_proj.weight" in w:
                u, v, x = mx.split(proj(z, w, c + "in_proj"), 3, -1)
                # Bidirectional short conv. Align 3 taps around the token with zero padding.
                inp = mx.pad(u * x, [(0, 0), (1, 1), (0, 0)]).astype(mx.float32)
                weights = w[c + "conv.weight"][:, 0].astype(mx.float32)
                out = sum(inp[:, i : i + n] * weights[:, i] for i in range(3)).astype(
                    mx.bfloat16
                )
                update = proj(v * out, w, c + "out_proj")
            else:
                q = rms(
                    proj(z, w, k + "q_proj").reshape(1, n, 16, 64), k + "q_layernorm"
                ).transpose(0, 2, 1, 3)
                key = rms(
                    proj(z, w, k + "k_proj").reshape(1, n, 8, 64), k + "k_layernorm"
                ).transpose(0, 2, 1, 3)
                val = (
                    proj(z, w, k + "v_proj").reshape(1, n, 8, 64).transpose(0, 2, 1, 3)
                )
                out = mx.fast.scaled_dot_product_attention(
                    rope(q, sin, cos), rope(key, sin, cos), val, scale=0.125
                )
                update = proj(
                    out.transpose(0, 2, 1, 3).reshape(1, n, 1024), w, k + "out_proj"
                )
            h = h + update
            x = rms(h, base + "ffn_norm")
            ff = base + "feed_forward."
            gate = proj(x, w, ff + "w1")
            g = gate.astype(mx.float32)
            gate = (g * mx.sigmoid(g)).astype(mx.bfloat16)
            h = h + proj(gate * proj(x, w, ff + "w3"), w, ff + "w2")
            if b + 1 in (2, 5, 8, 11):
                pieces.append(h[0])
        pieces.append(rms(h, "embedding_norm")[0])
        return mx.concatenate(pieces, axis=-1)


def lexical(weights, ids):
    bits = weights["q"][ids]
    scale = weights["scale"][ids].astype(mx.float32)
    pair = mx.stack([bits & 15, bits >> 4], axis=-1).astype(mx.float32) - 8
    center = (pair.reshape(len(ids), -1, 64) * scale[..., None]).reshape(len(ids), 4096)
    return (center * weights["std"] + weights["mean"]).astype(mx.bfloat16)


def decoder(feat, lex, w, cfg, *, return_hidden=False):
    n = len(feat)
    width = cfg["width"]
    heads = cfg["heads"]
    d = width // heads
    role = mx.array([1, 2, 3] + [0] * (n - 10) + [4, 5, 6, 7, 8, 9, 10])
    stack = norm(feat.astype(mx.float32).reshape(n, 6, 1024))
    z = norm(mx.softmax(w["taps"], axis=-1) @ stack).reshape(n, 2048)
    center = lex.astype(mx.float32) - w["carrier_mean"]
    direct = center * w["slope"] * (role == 0)[:, None]
    h = w["role.weight"][role] + proj(z, w, "student") + proj(norm(center), w, "fixed")
    phase = mx.arange(n, dtype=mx.float32)[:, None] * w["freq"][None, :]
    phase = mx.concatenate([phase, phase], -1)
    sin, cos = mx.sin(phase), mx.cos(phase)

    def ln(x, key):
        return mx.fast.layer_norm(x, w[key + ".weight"], w[key + ".bias"], 1e-5)

    for j in range(cfg["depth"]):
        s = f"blocks.{j}."
        q, k, v = mx.split(
            proj(ln(h, s + "norm"), w, s + "qkv")
            .reshape(1, n, 3 * heads, d)
            .transpose(0, 2, 1, 3),
            3,
            axis=1,
        )
        out = mx.fast.scaled_dot_product_attention(
            rope(q, sin, cos),
            rope(k, sin, cos),
            v,
            scale=d**-0.5,
            mask="causal" if cfg["causal"] else None,
        )
        h = h + proj(out.transpose(0, 2, 1, 3).reshape(n, width), w, s + "out")
        y = proj(ln(h, s + "ff.0"), w, s + "ff.1")
        y = 0.5 * y * (1.0 + mx.tanh(0.7978845608028654 * (y + 0.044715 * y**3)))
        h = h + proj(y, w, s + "ff.3")
    h = ln(h, "norm")
    value = w["mean"][role] + direct
    result = (
        value
        + (
            proj(h, w, "pred") * w["magnitude"][role]
            + mx.tanh(proj(h, w, "gate")) * direct
        )
    )
    if return_hidden:
        return h, result, w["magnitude"][role]
    return result.astype(mx.bfloat16)


class Encoder:
    def __init__(self, release, backbone, teacher_tokenizer, liquid_tokenizer):
        self.root = Path(release)
        info = json.loads((self.root / "release.json").read_text())
        self.meta = info["identity"]
        require(
            self.meta["version"] == "liquid-carrier-4-v1"
            and self.meta["cfg"]["variant"] == "hybrid",
            "unsupported architecture",
        )
        for name in ("decoder.safetensors", "lex4.safetensors", "empty.safetensors"):
            require(
                sha(self.root / name) == info["files"][name], "Weight changed " + name
            )
        self.grid, self.tok = (
            self.tokenizer(teacher_tokenizer, "teacher"),
            self.tokenizer(liquid_tokenizer, "liquid"),
        )
        self.net = Liquid(backbone)
        self.decoder = mx.load(str(self.root / "decoder.safetensors"))
        self.table = mx.load(str(self.root / "lex4.safetensors"))
        self.empty = mx.load(str(self.root / "empty.safetensors"))["text"]
        require(self.empty.shape == (10, 4096), "Bad empty condition")
        mx.eval(self.decoder, self.table, self.empty)

    @staticmethod
    def tokenizer(path, k):
        require(sha(path) == TOKENIZERS[k], "Wrong tokenizer for " + k)
        return Tokenizer.from_file(str(path))

    def encode(self, prompt, inspect=False):
        q = prompt.strip()
        if not q and not inspect:
            return self.empty[None]
        if q.startswith("<tool_response>") and q.endswith("</tool_response>"):
            raise ValueError("unsupported MOSS wrapper")
        text = self.meta["prefix"] + q + self.meta["suffix"]
        dst = self.grid.encode(text, add_special_tokens=False)
        src = self.tok.encode(text, add_special_tokens=True)
        require(
            10 <= len(dst.ids) <= 4096 and 0 < len(src.ids) <= 4096,
            "Token limit exceeded",
        )
        ids = mx.array(dst.ids)
        source = mx.array(src.ids)
        ix, wt = overlap(text, dst.offsets, src.offsets)
        raw = self.net(source)
        feat = (raw[ix].astype(mx.float32) * wt[..., None]).sum(1).astype(mx.bfloat16)
        lex = lexical(self.table, ids)
        y = decoder(feat, lex, self.decoder, self.meta["cfg"])
        mx.eval(y)
        require(
            y.shape == (len(ids), 4096) and bool(mx.isfinite(y).all().item()),
            "Invalid encoder output",
        )
        return (
            dict(ids=ids, source=source, liquid=feat, lex=lex, output=y)
            if inspect
            else y[None]
        )

    def check(self):
        path = self.root / "parity.safetensors"
        require(
            sha(path)
            == json.loads((self.root / "release.json").read_text())["files"][path.name],
            "Calibration digest",
        )
        data = mx.load(str(path))
        log = []

        def error(x, t):
            a = x.astype(mx.float32)
            b = t.astype(mx.float32)
            return float(
                (mx.linalg.norm(a - b) / mx.maximum(mx.linalg.norm(b), 1e-12)).item()
            )

        for i, prompt in enumerate(self.meta["prompts"]):
            parts = self.encode(prompt, inspect=True)
            ref = {k: data[f"{i}_{k}"] for k in parts}
            for k in ("ids", "source"):
                require(
                    mx.array_equal(ref[k], parts[k]).item(), "Token IDs differ: " + k
                )
            item = {k: error(parts[k], ref[k]) for k in ("liquid", "lex", "output")}
            item["taps"] = [
                error(a, b)
                for a, b in zip(
                    mx.split(parts["liquid"], 6, -1),
                    mx.split(ref["liquid"], 6, -1),
                    strict=True,
                )
            ]
            item["decoder_only"] = error(
                decoder(ref["liquid"], ref["lex"], self.decoder, self.meta["cfg"]),
                ref["output"],
            )
            log.append(item)
        return log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--backbone", type=Path, required=True)
    p.add_argument("--teacher-tokenizer", type=Path, required=True)
    p.add_argument("--liquid-tokenizer", type=Path, required=True)
    p.add_argument("--check", type=Path)
    p.add_argument("--prompt")
    p.add_argument("--condition", type=Path)
    p.add_argument("--mlx-model", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    start = time.perf_counter()
    enc = Encoder(
        args.release, args.backbone, args.teacher_tokenizer, args.liquid_tokenizer
    )
    print("loaded", time.perf_counter() - start, flush=True)
    if args.check:
        report = enc.check()
        txt = json.dumps(report, indent=2)
        args.check.write_text(txt + "\n")
        print(txt, flush=True)
    if args.prompt is None:
        return
    t = time.perf_counter()
    pos, neg = enc.encode(args.prompt), enc.encode("")
    mx.eval(pos, neg)
    print("encoded", pos.shape, time.perf_counter() - t, "sec", flush=True)
    if args.condition:
        mx.save_safetensors(
            str(args.condition), {"positive": pos[0], "negative": neg[0]}
        )
    if args.image:
        require(args.mlx_model is not None, "Specify --mlx-model")
        from moss_image_mlx import MOSSImagePipeline, Request
        from PIL import Image

        del enc
        gc.collect()
        mx.clear_cache()
        pipe = MOSSImagePipeline(args.mlx_model, cache_dir=False)
        req = Request(
            prompt=args.prompt,
            width=args.size,
            height=args.size,
            steps=args.steps,
            seed=args.seed,
        )
        z = pipe.denoise(
            req,
            pos,
            neg,
            on_step=lambda i, n: print(
                i + 1, n, round(time.perf_counter() - t, 2), flush=True
            ),
        )
        rgb = pipe.decode(z)
        require(pipe.text_encoder is None, "Unexpected Qwen load")
        Image.fromarray(rgb).save(args.image, format="PNG")
        print(
            "rendered",
            time.perf_counter() - t,
            "peak GiB",
            mx.get_peak_memory() / 2**30,
        )


if __name__ == "__main__":
    main()
