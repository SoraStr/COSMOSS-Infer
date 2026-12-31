#!/usr/bin/env python3
"""Zero-copy streaming packer for single-file COSMOSS Universal checkpoints (`cosmoss-aio-v1`).

Combines DiT + COSMOSS-TE 2B + FLUX.2 VAE decoder + optional DMD8 (time_embedding + dataspace)
+ tokenizer.json into ONE standard `.safetensors` file without re-quantizing or modifying weights.

Streaming copy keeps host RAM usage tiny (< 128 MiB even when packing a ~12 GiB BF16 checkpoint).

Presets:
  550w (COSMOSS 550W v1.0): Official BF16 20-step DiT + COSMOSS-TE 2B W4A8 + VAE decoder + tokenizer
  550c (COSMOSS 550C v1.0): Universal INT8 8-step DiT + COSMOSS-TE 2B W4A8 + DMD8 + VAE decoder + tokenizer
  550a (COSMOSS 550A v1.0): Universal W4A8 8-step DiT + COSMOSS-TE 2B W4A8 + DMD8 + VAE decoder + tokenizer
  custom: explicit defaults via CLI flags

Examples (on Colab G4):
  # COSMOSS 550W v1.0 (~11.8 GiB)
  python3 tools/seft_comb_deploy/pack_cosmoss_aio.py \
    --preset 550w \
    --dit /content/MOSS-Image-Base/transformer \
    --te /content/v82_cpp_sub1g.safetensors \
    --vae /content/MOSS-Image-Base/vae \
    --tokenizer /content/MOSS-Image-Base/tokenizer/tokenizer.json \
    -o /content/cosmoss-550w-v1.0.safetensors

  # COSMOSS 550C v1.0 (~5.1 GiB)
  python3 tools/seft_comb_deploy/pack_cosmoss_aio.py \
    --preset 550c \
    --dit /content/dit_p2_releases/moss_base_dmd8_p2_int4.safetensors \
    --te /content/v82_cpp_sub1g.safetensors \
    --vae /content/MOSS-Image-Base/vae \
    --tokenizer /content/MOSS-Image-Base/tokenizer/tokenizer.json \
    --base8 /content/base8 \
    -o /content/cosmoss-550c-v1.0.safetensors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT_TAG = "cosmoss-aio-v1"
CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB streaming copy buffer
MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_TOKENIZER_BYTES = 64 * 1024 * 1024

PRESETS: dict[str, dict[str, Any]] = {
    "550w": {
        "name": "COSMOSS 550W v1.0",
        "defaults": {
            "tier": "high",
            "attention": "exact",
            "sampler": "euler",
            "steps": 20,
            "cfg": 3.0,
            "shift": 5.0,
            "skip_layers": [22],
            "baked_dmd_lora": False,
            "has_dmd8": False,
        },
    },
    "550c": {
        "name": "COSMOSS 550C v1.0",
        "defaults": {
            "tier": "turbo",
            "sampler": "dataspace",
            "steps": 8,
            "cfg": 1.0,
            "shift": 5.0,
            "skip_layers": [22],
            "baked_dmd_lora": True,
            "has_dmd8": True,
        },
    },
    "550a": {
        "name": "COSMOSS 550A v1.0",
        "defaults": {
            "tier": "high",
            "sampler": "dataspace",
            "steps": 8,
            "cfg": 1.0,
            "shift": 5.0,
            "skip_layers": [22],
            "baked_dmd_lora": True,
            "has_dmd8": True,
        },
    },
}


@dataclass(frozen=True)
class TensorSpan:
    out_name: str
    dtype: str
    shape: list[int]
    src_path: Path | None  # None when backed by `inline_bytes`
    src_offset: int
    nbytes: int
    inline_bytes: bytes = b""


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Parse safetensors header without reading any tensor payloads."""
    size = path.stat().st_size
    if size < 8:
        raise ValueError(f"{path}: file too small ({size} bytes)")
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or header_len > MAX_HEADER_BYTES or 8 + header_len > size:
            raise ValueError(f"{path}: invalid header length {header_len}")
        header = json.loads(f.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise TypeError(f"{path}: header JSON is not an object")
    return header, 8 + header_len


def resolve_safetensors_files(path: Path) -> list[Path]:
    """Accept either one `.safetensors` file or a folder containing shard index / `.safetensors` files."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Path not found: {path}")
    idx_files = sorted(path.glob("*.safetensors.index.json"))
    if idx_files:
        doc = json.loads(idx_files[0].read_text(encoding="utf-8"))
        wmap = doc.get("weight_map", {})
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError(f"{idx_files[0]}: missing or empty weight_map")
        seen: list[Path] = []
        for fname in sorted(set(wmap.values())):
            shard = path / fname
            if not shard.is_file():
                raise FileNotFoundError(f"Missing shard referenced by {idx_files[0]}: {shard}")
            seen.append(shard)
        return seen
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {path}")
    return files


def _collect_component(
    src: Path,
    prefix: str,
    *,
    strip_prefixes: tuple[str, ...] = (),
    vae_decoder_only: bool = False,
) -> tuple[list[TensorSpan], dict[str, str]]:
    files = resolve_safetensors_files(src)
    spans: list[TensorSpan] = []
    merged_meta: dict[str, str] = {}
    seen_names: set[str] = set()

    for fpath in files:
        header, data_start = read_safetensors_header(fpath)
        meta = header.get("__metadata__")
        if isinstance(meta, dict):
            for k, v in meta.items():
                if isinstance(k, str) and isinstance(v, str) and k not in merged_meta:
                    merged_meta[k] = v

        # Iterate in file-offset order for sequential reads.
        entries = [(k, v) for k, v in header.items() if k != "__metadata__"]
        entries.sort(key=lambda kv: int(kv[1]["data_offsets"][0]))
        for name, info in entries:
            key = name
            for sp in strip_prefixes:
                if key.startswith(sp):
                    key = key[len(sp) :]
                    break
            if vae_decoder_only and (
                key.startswith(("encoder.", "quant_conv.")) or key == "bn.num_batches_tracked"
            ):
                continue
            out_name = f"{prefix}{key}"
            if out_name in seen_names:
                raise ValueError(f"Duplicate tensor '{out_name}' while reading {src}")
            seen_names.add(out_name)
            b, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if e < b:
                raise ValueError(f"{fpath} [{name}]: invalid data_offsets [{b}, {e}]")
            spans.append(
                TensorSpan(
                    out_name=out_name,
                    dtype=str(info["dtype"]),
                    shape=[int(d) for d in info["shape"]],
                    src_path=fpath,
                    src_offset=data_start + b,
                    nbytes=e - b,
                )
            )
    if not spans:
        raise ValueError(f"No tensors collected from {src} (prefix={prefix!r})")
    return spans, merged_meta


def _stream_copy(src_f, src_offset: int, nbytes: int, dst_f, hasher) -> None:
    src_f.seek(src_offset)
    remaining = nbytes
    while remaining > 0:
        to_read = min(remaining, CHUNK_BYTES)
        buf = src_f.read(to_read)
        if not buf or len(buf) != to_read:
            raise OSError(f"Short read at offset {src_offset}: expected {to_read} bytes, got {len(buf)}")
        dst_f.write(buf)
        if hasher is not None:
            hasher.update(buf)
        remaining -= to_read


def pack_aio(
    *,
    output: Path,
    preset: str,
    name: str,
    dit: Path,
    te: Path,
    vae: Path,
    tokenizer: Path,
    time_embedding: Path | None = None,
    dataspace: Path | None = None,
    defaults_override: dict[str, Any] | None = None,
    compute_sha256: bool = True,
) -> dict[str, Any]:
    """Build a single-file `cosmoss-aio-v1` `.safetensors` checkpoint using streaming copy."""
    if not tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer.json not found: {tokenizer}")
    tok_bytes = tokenizer.read_bytes()
    if not tok_bytes or len(tok_bytes) > MAX_TOKENIZER_BYTES:
        raise ValueError(f"tokenizer.json size out of bounds (1..64 MiB): {len(tok_bytes)}")
    # Validate JSON upfront so bad tokenizer files fail fast before copying multi-GiB weights.
    json.loads(tok_bytes.decode("utf-8"))

    preset_cfg = PRESETS.get(preset, {"name": name or "COSMOSS Custom", "defaults": {}})
    eff_name = name or str(preset_cfg["name"])
    defaults = dict(preset_cfg["defaults"])
    if defaults_override:
        defaults.update({k: v for k, v in defaults_override.items() if v is not None})

    has_dmd8 = bool(time_embedding and dataspace)
    if (time_embedding is None) != (dataspace is None):
        raise ValueError("Pass both --time-embedding and --dataspace (or --base8), or neither.")
    if preset in ("550c", "550a") and not has_dmd8:
        raise ValueError(f"Preset '{preset}' requires --base8 (or both --time-embedding and --dataspace).")
    defaults["has_dmd8"] = has_dmd8

    dit_spans, dit_meta = _collect_component(dit, "dit.")
    te_spans, te_meta = _collect_component(te, "te.")
    if te_meta.get("mossinfer_te_arch") != "seft_comb_v6_2b":
        raise ValueError(
            f"{te}: expected mossinfer_te_arch='seft_comb_v6_2b', got {te_meta.get('mossinfer_te_arch')!r}"
        )
    vae_spans, vae_meta = _collect_component(
        vae, "vae.", strip_prefixes=("vae.", "first_stage_model."), vae_decoder_only=True
    )

    if preset in ("550c", "550a") and "baked_dmd_lora" not in dit_meta:
        dit_meta["baked_dmd_lora"] = "true" if defaults.get("baked_dmd_lora", True) else "false"

    all_spans: list[TensorSpan] = [*dit_spans, *te_spans, *vae_spans]
    dmd_te_bytes = 0
    dmd_ds_bytes = 0
    if time_embedding is not None and dataspace is not None:
        dte_spans, _ = _collect_component(
            time_embedding, "dmd8.te.", strip_prefixes=("model.diffusion_model.", "diffusion_model.")
        )
        dds_spans, _ = _collect_component(dataspace, "dmd8.ds.")
        dmd_te_bytes = sum(s.nbytes for s in dte_spans)
        dmd_ds_bytes = sum(s.nbytes for s in dds_spans)
        all_spans.extend(dte_spans)
        all_spans.extend(dds_spans)

    all_spans.append(
        TensorSpan(
            out_name="meta.tokenizer_json",
            dtype="U8",
            shape=[len(tok_bytes)],
            src_path=None,
            src_offset=0,
            nbytes=len(tok_bytes),
            inline_bytes=tok_bytes,
        )
    )

    metadata: dict[str, str] = {
        "cosmoss_format": FORMAT_TAG,
        "cosmoss_name": eff_name,
        "cosmoss_variant": preset,
        "cosmoss_defaults": json.dumps(defaults, ensure_ascii=False, separators=(",", ":")),
        "cosmoss_dit_meta": json.dumps(dit_meta, ensure_ascii=False, separators=(",", ":")),
        "cosmoss_te_meta": json.dumps(te_meta, ensure_ascii=False, separators=(",", ":")),
    }
    if vae_meta:
        metadata["cosmoss_vae_meta"] = json.dumps(vae_meta, ensure_ascii=False, separators=(",", ":"))

    header: dict[str, Any] = {"__metadata__": metadata}
    cursor = 0
    for s in all_spans:
        header[s.out_name] = {
            "dtype": s.dtype,
            "shape": s.shape,
            "data_offsets": [cursor, cursor + s.nbytes],
        }
        cursor += s.nbytes

    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    # Pad header JSON with trailing spaces to 8-byte alignment (valid JSON, clean offset alignment).
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ValueError(f"Output header length {len(header_bytes)} exceeds 16 MiB limit")

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".part")
    hasher = hashlib.sha256() if compute_sha256 else None
    prefix_len = struct.pack("<Q", len(header_bytes))

    open_files: dict[Path, Any] = {}
    try:
        with tmp.open("wb") as dst:
            dst.write(prefix_len)
            dst.write(header_bytes)
            if hasher is not None:
                hasher.update(prefix_len)
                hasher.update(header_bytes)
            for s in all_spans:
                if s.src_path is None:
                    dst.write(s.inline_bytes)
                    if hasher is not None:
                        hasher.update(s.inline_bytes)
                else:
                    fh = open_files.get(s.src_path)
                    if fh is None:
                        # Close previous shards if many files are open to keep fd usage minimal.
                        if len(open_files) >= 4:
                            for old_fh in open_files.values():
                                old_fh.close()
                            open_files.clear()
                        fh = s.src_path.open("rb")
                        open_files[s.src_path] = fh
                    _stream_copy(fh, s.src_offset, s.nbytes, dst, hasher)
        os.replace(tmp, output)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    finally:
        for fh in open_files.values():
            fh.close()

    total_bytes = output.stat().st_size
    return {
        "path": str(output),
        "format": FORMAT_TAG,
        "name": eff_name,
        "variant": preset,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 3),
        "header_bytes": len(header_bytes),
        "tensor_count": len(all_spans),
        "sections_mib": {
            "dit": round(sum(s.nbytes for s in dit_spans) / (1024**2), 2),
            "te": round(sum(s.nbytes for s in te_spans) / (1024**2), 2),
            "vae_decoder": round(sum(s.nbytes for s in vae_spans) / (1024**2), 2),
            "dmd8_te": round(dmd_te_bytes / (1024**2), 2),
            "dmd8_ds": round(dmd_ds_bytes / (1024**2), 2),
            "tokenizer": round(len(tok_bytes) / (1024**2), 2),
        },
        "defaults": defaults,
        "sha256": hasher.hexdigest() if hasher is not None else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack COSMOSS components into a single cosmoss-aio-v1 .safetensors file")
    p.add_argument("--preset", choices=["550w", "550c", "550a", "custom"], required=True)
    p.add_argument("--name", default="", help="Override display name in metadata")
    p.add_argument("--dit", type=Path, required=True, help="DiT safetensors file or HF transformer/ shard dir")
    p.add_argument("--te", type=Path, required=True, help="COSMOSS-TE 2B safetensors file")
    p.add_argument("--vae", type=Path, required=True, help="FLUX.2 VAE safetensors file or HF vae/ dir")
    p.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json path")
    p.add_argument("--base8", type=Path, default=None, help="Dir containing time_embedding.safetensors & dataspace.safetensors")
    p.add_argument("--time-embedding", type=Path, default=None)
    p.add_argument("--dataspace", type=Path, default=None)
    p.add_argument("--tier", choices=["turbo", "high", "reference"], default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--cfg", type=float, default=None)
    p.add_argument("--no-sha256", action="store_true")
    p.add_argument("-o", "--output", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    te_path = a.time_embedding or (a.base8 / "time_embedding.safetensors" if a.base8 else None)
    ds_path = a.dataspace or (a.base8 / "dataspace.safetensors" if a.base8 else None)
    rep = pack_aio(
        output=a.output,
        preset=a.preset,
        name=a.name,
        dit=a.dit,
        te=a.te,
        vae=a.vae,
        tokenizer=a.tokenizer,
        time_embedding=te_path,
        dataspace=ds_path,
        defaults_override={"tier": a.tier, "steps": a.steps, "cfg": a.cfg},
        compute_sha256=not a.no_sha256,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if rep["sha256"]:
        sha_path = a.output.with_suffix(a.output.suffix + ".sha256")
        sha_path.write_text(f"{rep['sha256']}  {a.output.name}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
