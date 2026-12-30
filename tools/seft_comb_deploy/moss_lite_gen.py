#!/usr/bin/env python3
"""One-click launcher for the COSMOSS 5 GiB Stack (COSMOSS-TE 2B + P2 DiT + 8-step DMD).

Supports ALL three deployment modes seamlessly:
  1. Turnkey `cosmoss.json` bundle directory (`--model ./COSMOSS`):
       Auto-selects the text encoder, best 8-step/base DiT, DMD8 defaults, and tier inside `moss-infer`.
  2. Native C++ 0-Python text encoder (`--te-cpp cosmoss-te-2b-w4a8.safetensors`):
       Directly invokes `moss-infer generate --te <cosmoss-te.safetensors> ...` in one zero-overhead process.
  3. External portable `<1 GiB` text encoder (`--te-bundle <pt_sub1g | openvino | mlx_sub1g>`):
       Encodes prompt (+ optional negative + Concept Cartridges) into BF16 `[S, 4096]` conditioning
       `.safetensors` (auto-releasing encoder GPU memory BEFORE `moss-infer` starts!) and launches
       `moss-infer generate --te none --conditioning <pair.safetensors> ...`.

Examples:
  # Turnkey COSMOSS single-folder launch with Concept Cartridge
  python tools/seft_comb_deploy/moss_lite_gen.py \\
      --moss-bin ./build/moss-infer \\
      --model ./COSMOSS \\
      --cartridge ./COSMOSS/cartridges/char.safetensors --cartridge-scale 1.0 \\
      --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶" \\
      -o out.png

  # Portable PyTorch/OpenVINO/MLX <1 GiB encoder -> moss-infer generate --conditioning
  python tools/seft_comb_deploy/moss_lite_gen.py \\
      --moss-bin ./build/moss-infer \\
      --model ./COSMOSS \\
      --te-bundle ./cosmoss_te_pt_sub1g \\
      --cartridge ./COSMOSS/cartridges/char.safetensors --cartridge-scale 0.8 \\
      --prompt "A red ceramic mug on the left of a blue glass vase" \\
      -o out.png
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


class _CartridgeAction(argparse.Action):
    """Append `[path, 1.0]` to `namespace.cartridge_specs` preserving CLI order."""

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace, values: Any, option_string: str | None = None) -> None:
        specs = list(getattr(namespace, "cartridge_specs", None) or [])
        specs.append([str(values), 1.0])
        namespace.cartridge_specs = specs


class _CartridgeScaleAction(argparse.Action):
    """Apply float scale to the immediately preceding `--cartridge` entry."""

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace, values: Any, option_string: str | None = None) -> None:
        specs = list(getattr(namespace, "cartridge_specs", None) or [])
        if not specs:
            raise argparse.ArgumentError(self, "--cartridge-scale must follow a --cartridge argument")
        scale = float(values)
        if not math.isfinite(scale):
            raise argparse.ArgumentError(self, f"--cartridge-scale must be finite, got {values!r}")
        specs[-1][1] = scale
        namespace.cartridge_specs = specs


def _load_cosmoss_manifest(model_dir: Path) -> dict[str, Any] | None:
    manifest_p = model_dir / "cosmoss.json"
    if not manifest_p.is_file():
        return None
    doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    if doc.get("format") != "cosmoss-bundle-v1":
        raise ValueError(f"Unsupported cosmoss.json format in {manifest_p}: {doc.get('format')!r}")
    return doc


def _resolve_cartridge_path(raw: str, model_dir: Path, cosmoss_doc: dict[str, Any] | None) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute() or p.is_file():
        return p.resolve()
    if cosmoss_doc is not None:
        cdir = model_dir / str(cosmoss_doc.get("cartridges_dir", "cartridges"))
        for cand in (cdir / raw, cdir / f"{raw}.safetensors"):
            if cand.is_file():
                return cand.resolve()
    return p


def _detect_bundle_kind(bundle_dir: Path) -> str:
    manifest_p = bundle_dir / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Bundle directory missing manifest.json: {bundle_dir}")
    fmt = json.loads(manifest_p.read_text(encoding="utf-8")).get("format", "")
    if fmt == "seft-comb-mlx-v1":
        return "mlx"
    if fmt == "seft-comb-openvino-v1":
        return "openvino"
    if fmt == "seft-comb-pt-v1":
        return "pytorch"
    raise ValueError(f"Unsupported bundle format in {manifest_p}: {fmt!r}")


def _encode_external(
    bundle_dir: Path,
    prompt: str,
    negative: str,
    need_negative: bool,
    device: str,
    out_safetensors: Path,
    cartridges: list[tuple[Path, float]] | None = None,
) -> float:
    t0 = time.perf_counter()
    kind = _detect_bundle_kind(bundle_dir)
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    cart_specs = [(str(p), float(s)) for p, s in (cartridges or [])]

    if kind == "mlx":
        import mlx.core as mx

        from tools.seft_comb_deploy.mlx_encoder import SeftCombMLXEncoder
        from tools.seft_comb_deploy.run_local import export_conditioning_pair

        enc = SeftCombMLXEncoder(bundle_dir)
        pos, neg = enc.encode_pair(prompt, negative, cartridges=cart_specs or None)
        export_conditioning_pair(out_safetensors, pos, neg, prompt=prompt)
        del enc, pos, neg
        gc.collect()
        mx.clear_cache()
    else:
        import torch
        from safetensors.torch import save_file as torch_save_safetensors

        from tools.comfyui_moss_v82.lite_encoder import MOSSLiteV82Encoder

        eff_dev = "openvino:CPU" if (kind == "openvino" and device == "auto") else device
        enc = MOSSLiteV82Encoder(bundle_dir, device=eff_dev)
        pos = (
            enc.encode(prompt, cartridges=cart_specs or None)[0]
            .to(dtype=torch.bfloat16, device="cpu")
            .contiguous()
        )
        tensors = {"positive": pos}
        if need_negative:
            neg = (
                enc.encode(negative, cartridges=cart_specs or None)[0]
                .to(dtype=torch.bfloat16, device="cpu")
                .contiguous()
            )
            tensors["negative"] = neg
        out_safetensors.parent.mkdir(parents=True, exist_ok=True)
        torch_save_safetensors(tensors, str(out_safetensors))
        del enc, tensors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return time.perf_counter() - t0


def _infer_tier(dit_path: Path | None, explicit_tier: str | None) -> str:
    if explicit_tier and explicit_tier != "auto":
        return explicit_tier
    if dit_path is not None:
        name = dit_path.name.lower()
        if "nvfp4" in name or "int4" in name or "w4" in name:
            return "turbo"
    return "high"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="One-click launcher for the COSMOSS 5 GiB Stack")
    p.add_argument("--moss-bin", type=Path, default=Path("moss-infer"), help="Path to compiled `moss-infer` binary")
    p.add_argument("--model", type=Path, required=True, help="COSMOSS folder (with cosmoss.json) or legacy MOSS-Image bundle dir")
    p.add_argument("--dit", type=Path, help="Single-file DiT (.safetensors P2 NVFP4 / INT4 / INT8 or .gguf)")
    p.add_argument("--vae", type=Path, help="Optional standalone FLUX.2 VAE .safetensors")
    p.add_argument("--distill", type=Path, help="Optional 8-step DMD distill dir (skipped/ignored if DiT has baked DMD LoRA)")
    te_grp = p.add_mutually_exclusive_group(required=False)
    te_grp.add_argument("--te-cpp", type=Path, help="Native C++ single-file COSMOSS-TE 2B .safetensors (0-Python path)")
    te_grp.add_argument("--te-bundle", type=Path, help="Portable <1 GiB bundle dir (pt_sub1g / openvino / mlx_sub1g)")
    p.add_argument(
        "--cartridge",
        dest="cartridge_specs",
        action=_CartridgeAction,
        default=[],
        help="Path or name of a cosmoss-cartridge-v1 .safetensors file (repeatable)",
    )
    p.add_argument(
        "--cartridge-scale",
        action=_CartridgeScaleAction,
        help="Scale factor applying to the preceding --cartridge (default: 1.0)",
    )
    p.add_argument("--device", default="auto", help="Encoder device for --te-bundle (auto|cuda|cpu|mps|openvino:CPU|openvino:GPU)")
    p.add_argument("--prompt", required=True, help="Prompt text")
    p.add_argument("--negative", default="", help="Negative prompt (used when --cfg != 1.0)")
    p.add_argument("-o", "--output", type=Path, required=True, help="Output PNG path")
    p.add_argument("--size", default="1024x1024", help="Output WxH (default 1024x1024)")
    p.add_argument("--steps", type=int, default=None, help="Sampling steps (auto: cosmoss.json or 8 with --distill else 20)")
    p.add_argument("--cfg", type=float, default=None, help="CFG scale (auto: cosmoss.json or 1.0 with --distill else 3.0)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tier", choices=["auto", "reference", "high", "turbo"], default="auto")
    p.add_argument("--mode", choices=["min_memory", "balanced", "max_speed"], default="balanced")
    p.add_argument("--vram-budget", type=float, default=None, help="Optional explicit VRAM budget in GiB")
    p.add_argument("--save-conditioning", type=Path, default=None, help="Optional path to keep exported conditioning .safetensors")
    p.add_argument("--dry-run", action="store_true", help="Print resolved moss-infer command without executing it")
    a = p.parse_args(argv)

    model_dir = a.model.expanduser()
    cosmoss_doc = _load_cosmoss_manifest(model_dir)
    if a.te_cpp is None and a.te_bundle is None and cosmoss_doc is None:
        p.error("Provide --te-cpp or --te-bundle (or point --model at a COSMOSS directory containing cosmoss.json)")

    resolved_cartridges: list[tuple[Path, float]] = [
        (_resolve_cartridge_path(raw, model_dir, cosmoss_doc), float(sc)) for raw, sc in a.cartridge_specs
    ]

    # When cosmoss.json is active, leave tier/steps/cfg omitted unless explicitly requested so moss-infer auto-selects.
    cmd = [
        str(a.moss_bin),
        "generate",
        "--model",
        str(a.model),
        "--mode",
        a.mode,
        "--size",
        a.size,
        "--seed",
        str(a.seed),
        "-o",
        str(a.output),
    ]
    if cosmoss_doc is not None:
        if a.tier and a.tier != "auto":
            cmd += ["--tier", a.tier]
        if a.steps is not None:
            cmd += ["--steps", str(a.steps)]
        if a.cfg is not None:
            cmd += ["--cfg", str(a.cfg)]
        eff_cfg = a.cfg if a.cfg is not None else float(cosmoss_doc.get("dmd8", {}).get("cfg", 1.0))
    else:
        tier = _infer_tier(a.dit, a.tier)
        steps = a.steps if a.steps is not None else (8 if a.distill else 20)
        eff_cfg = a.cfg if a.cfg is not None else (1.0 if a.distill else 3.0)
        cmd += ["--tier", tier, "--steps", str(steps), "--cfg", str(eff_cfg)]

    if a.dit:
        cmd += ["--dit", str(a.dit)]
    if a.vae:
        cmd += ["--vae", str(a.vae)]
    if a.distill:
        cmd += ["--distill", str(a.distill)]
    if a.vram_budget is not None:
        cmd += ["--vram-budget", str(a.vram_budget)]

    tmp_cond: Path | None = None
    try:
        if a.te_bundle is None:
            if a.te_cpp is not None:
                cmd += ["--te", str(a.te_cpp)]
            cmd += ["--prompt", a.prompt]
            if eff_cfg != 1.0 and a.negative:
                cmd += ["--negative", a.negative]
            for cpath, cscale in resolved_cartridges:
                cmd += ["--cartridge", str(cpath)]
                if cscale != 1.0:
                    cmd += ["--cartridge-scale", f"{cscale:g}"]
        else:
            if a.save_conditioning is not None:
                cond_path = a.save_conditioning.expanduser().resolve()
            else:
                with tempfile.NamedTemporaryFile(prefix="cosmoss_cond_", suffix=".safetensors", delete=False) as tf:
                    tmp_cond = Path(tf.name)
                cond_path = tmp_cond
            if not a.dry_run:
                dt = _encode_external(
                    a.te_bundle.expanduser().resolve(),
                    a.prompt,
                    a.negative,
                    need_negative=(eff_cfg != 1.0),
                    device=a.device,
                    out_safetensors=cond_path,
                    cartridges=resolved_cartridges or None,
                )
                print(f"[COSMOSS-TE 2B] encoded conditioning -> {cond_path} in {dt:.2f}s", flush=True)
            cmd += ["--te", "none", "--conditioning", str(cond_path), "--prompt", a.prompt]

        print("Running:", " ".join(cmd), flush=True)
        if a.dry_run:
            return
        subprocess.run(cmd, check=True)
    finally:
        if tmp_cond is not None and tmp_cond.exists():
            tmp_cond.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
