#!/usr/bin/env python3
"""Colab G4 build, quantize, A/B eval, side-by-side strip generator, and AIO packer for COSMOSS 550A v1.0.

Quantizes Universal grouped W4A8 / W6A8 ConvRot256 DiT candidates (compatible across RTX 20/30/40/50
sm_70..sm_120 via `decode_grouped_int8` + INT8 Tensor Cores), evaluates them head-to-head against
existing references (`550c` INT8, `p2_nvfp4`, and optional `official`), generates labeled side-by-side
comparison PNG strips, records exact timing / VRAM / host RAM / disk metrics in JSON, and optionally
packs the selected winner into `/content/cosmoss-550a-v1.0.safetensors` (+ `.sha256`).

Zero PyTorch dependencies: uses Python stdlib + Pillow only.

Examples (on Colab G4):
  # 1. Build moss-infer + quantize 3 Universal candidates + render 7 core prompts + strips
  python3 tools/seft_comb_deploy/run_550a_ab.py \
    --repo /content/mossimage.cpp \
    --build \
    --base-model /content/MOSS-Image-Base \
    --te /content/v82_cpp_sub1g.safetensors \
    --base8 /content/base8 \
    --lora /content/base8/lora.safetensors \
    --ref-550c /content/cosmoss-550c-v1.0.safetensors \
    --ref-nvfp4 /content/dit_p2_releases/moss_base_dmd8_p2_nvfp4.safetensors \
    --out-dir /content/exp_550a

  # 2. Pack selected winner into single-file COSMOSS 550A v1.0 and smoke-verify it
  python3 tools/seft_comb_deploy/run_550a_ab.py \
    --repo /content/mossimage.cpp \
    --skip-build --skip-eval \
    --pack-winner p2_w4a8_g16_lloyd \
    --base-model /content/MOSS-Image-Base \
    --te /content/v82_cpp_sub1g.safetensors \
    --base8 /content/base8 \
    --out-dir /content/exp_550a \
    --pack-out /content/cosmoss-550a-v1.0.safetensors
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_anime_ab import DEFAULT_PROMPTS, parse_session_report  # noqa: E402
from pack_cosmoss_aio import pack_aio  # noqa: E402

CORE_PROMPT_IDS: tuple[str, ...] = (
    "03_cyber_zh_sign",
    "01_shinkai_festival",
    "04_guofeng_xianxia",
    "05_en_cafe_bind",
    "06_mecha_action",
    "09_forest_spirit",
    "14_chibi_poster_zh",
)

CANDIDATES: dict[str, dict[str, Any]] = {
    "p2_w4a8_g16_lloyd": {
        "label": "P2 W4A8 g16 Lloyd-Max (180 i8 + 72 w4a8)",
        "format": "w4a8",
        "keep": "boundary_attn",
        "w4a8_group": 16,
        "codebook": "lloyd_max",
        "recipe": "mse",
        "est_dit_gib": 3.93,
    },
    "all_ffn_w4a8_g32_lloyd": {
        "label": "All-FFN W4A8 g32 Lloyd-Max (168 i8 + 84 w4a8)",
        "format": "w4a8",
        "keep": "all_ffn",
        "w4a8_group": 32,
        "codebook": "lloyd_max",
        "recipe": "mse",
        "est_dit_gib": 3.66,
    },
    "bnd_w4a8_g16_lloyd": {
        "label": "Boundary W4A8 g16 Lloyd-Max (36 i8 + 216 w4a8)",
        "format": "w4a8",
        "keep": "boundary",
        "w4a8_group": 16,
        "codebook": "lloyd_max",
        "recipe": "mse",
        "est_dit_gib": 3.38,
    },
    "p2_w6a8_g32": {
        "label": "P2 W6A8 g32 Uniform (180 i8 + 72 w6a8)",
        "format": "w6a8",
        "keep": "boundary_attn",
        "w4a8_group": 32,
        "codebook": "uniform",
        "recipe": "mse",
        "est_dit_gib": 4.30,
    },
}

DEFAULT_CANDIDATES = ("p2_w4a8_g16_lloyd", "all_ffn_w4a8_g32_lloyd", "p2_w6a8_g32")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _disk_free_gib(path: Path) -> float:
    probe = path if path.exists() else path.parent
    usage = shutil.disk_usage(probe)
    return round(usage.free / (1024**3), 2)


def _extract_full_metrics(report_path: Path, prompt_rows: list[dict[str, str]]) -> dict[str, Any]:
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    summary = parse_session_report(report_path, prompt_rows)
    entries = [raw] + list(raw.get("followups", []))
    arena_hw = max(float(e.get("memory_gib", {}).get("arena_high_water", 0.0)) for e in entries)
    host_pk = max(float(e.get("memory_gib", {}).get("host_private_peak", 0.0)) for e in entries)
    summary["arena_high_water_gib"] = round(arena_hw, 2)
    summary["host_private_peak_gib"] = round(host_pk, 2)
    summary["dit_linears"] = raw.get("dit_linears", "")
    summary["tier"] = raw.get("tier", {})
    summary["attention"] = raw.get("attention", "")
    return summary


def build_moss_infer(repo: Path, build_dir: Path, cuda_arch: str) -> Path:
    cmd = [
        "cmake",
        "-S",
        str(repo),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DMOSSINFER_TESTS=OFF",
    ]
    if cuda_arch:
        cmd.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}")
    _run(cmd)
    _run(["cmake", "--build", str(build_dir), "--target", "moss-infer", "-j"])
    binary = build_dir / "moss-infer"
    if not binary.is_file():
        raise FileNotFoundError(f"Expected built binary missing: {binary}")
    return binary


def quantize_candidate(
    binary: Path,
    name: str,
    cfg: dict[str, Any],
    base_model: Path,
    lora: Path | None,
    out_dit: Path,
    threads: int,
) -> float:
    if out_dit.is_file():
        print(f"[reuse] {out_dit} ({out_dit.stat().st_size / (1024**3):.3f} GiB)", flush=True)
        return round(out_dit.stat().st_size / (1024**3), 3)
    out_dit.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary),
        "quantize",
        str(base_model / "transformer"),
        "-o",
        str(out_dit),
        "--format",
        str(cfg["format"]),
        "--w4a8-group",
        str(cfg["w4a8_group"]),
        "--codebook",
        str(cfg["codebook"]),
        "--recipe",
        str(cfg["recipe"]),
        "--keep",
        str(cfg["keep"]),
        "--threads",
        str(threads),
    ]
    if lora is not None:
        cmd.extend(["--lora", str(lora), "--lora-scale", "1.0"])
    _run(cmd)
    return round(out_dit.stat().st_size / (1024**3), 3)


def eval_arm(
    binary: Path,
    arm_name: str,
    rows: list[dict[str, str]],
    out_dir: Path,
    *,
    width: int,
    height: int,
    seed: int,
    base_model: Path | None = None,
    te: Path | None = None,
    dit: Path | None = None,
    base8: Path | None = None,
    aio_model: Path | None = None,
    tier: str | None = None,
    attention: str | None = None,
) -> dict[str, Any]:
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    first_png = arm_dir / "01.png"
    report_json = arm_dir / "report.json"
    cmd = [
        str(binary),
        "generate",
        "--size",
        f"{width}x{height}",
        "--seed",
        str(seed),
        "-o",
        str(first_png),
        "--json-report",
        str(report_json),
        "--quiet",
    ]
    if aio_model is not None:
        cmd.extend(["--model", str(aio_model)])
    else:
        assert base_model is not None and te is not None and dit is not None and base8 is not None
        cmd.extend([
            "--model",
            str(base_model),
            "--te",
            str(te),
            "--dit",
            str(dit),
            "--vae",
            str(base_model / "vae"),
            "--time-embedding",
            str(base8 / "time_embedding.safetensors"),
            "--sampler",
            "dataspace",
            "--dataspace",
            str(base8 / "dataspace.safetensors"),
            "--steps",
            "8",
            "--cfg",
            "1.0",
            "--shift",
            "5.0",
            "--skip-layers",
            "22",
        ])
        if tier:
            cmd.extend(["--tier", tier])
        if attention:
            cmd.extend(["--attention", attention])
    cmd.extend(["--prompt", rows[0]["prompt"]])
    for r in rows[1:]:
        cmd.extend(["--then-prompt", r["prompt"]])
    _run(cmd)
    return _extract_full_metrics(report_json, rows)


def build_strips(
    arm_order: list[str],
    arm_labels: dict[str, str],
    rows: list[dict[str, str]],
    out_dir: Path,
) -> list[str]:
    from PIL import Image, ImageDraw
    SCRIPT_DIR = Path(__file__).resolve().parent
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from bench_anime_ab import _load_font

    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)
    font = _load_font(22)
    paths: list[str] = []
    for idx, row in enumerate(rows):
        fname = "01.png" if idx == 0 else f"01.{idx}.png"
        imgs: list[tuple[str, Image.Image]] = []
        for arm in arm_order:
            p = out_dir / arm / fname
            if p.is_file():
                imgs.append((arm_labels.get(arm, arm), Image.open(p).convert("RGB")))
        if len(imgs) < 2:
            continue
        w, h = imgs[0][1].size
        bar = 44
        canvas = Image.new("RGB", (w * len(imgs), h + bar), (20, 20, 24))
        draw = ImageDraw.Draw(canvas)
        for col, (label, im) in enumerate(imgs):
            if im.size != (w, h):
                im = im.resize((w, h), Image.Resampling.LANCZOS)
            canvas.paste(im, (col * w, bar))
            draw.text((col * w + 12, 10), label, fill=(245, 245, 250), font=font)
        sp = strips_dir / f"{row['id']}.png"
        canvas.save(sp)
        paths.append(str(sp))
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build, quantize, evaluate, and pack COSMOSS 550A v1.0 candidates")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--build-dir", type=Path, default=None)
    p.add_argument("--build", action="store_true")
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--cuda-arch", default="120", help="CMake CUDA arch (e.g. 120 for RTX PRO 6000 / G4)")
    p.add_argument("--base-model", type=Path, required=True)
    p.add_argument("--te", type=Path, required=True)
    p.add_argument("--base8", type=Path, required=True)
    p.add_argument("--lora", type=Path, default=None)
    p.add_argument("--ref-550c", type=Path, default=None)
    p.add_argument("--ref-nvfp4", type=Path, default=None)
    p.add_argument("--candidates", nargs="+", choices=sorted(CANDIDATES.keys()), default=list(DEFAULT_CANDIDATES))
    p.add_argument("--prompts", choices=["core7", "all15"], default="core7")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--cleanup-losers", action="store_true", help="Delete losing candidate DiT files after packing")
    p.add_argument("--pack-winner", choices=sorted(CANDIDATES.keys()), default=None)
    p.add_argument("--pack-out", type=Path, default=Path("/content/cosmoss-550a-v1.0.safetensors"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/exp_550a"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    build_dir = a.build_dir or (a.repo / "build")
    if a.build and not a.skip_build:
        binary = build_moss_infer(a.repo, build_dir, a.cuda_arch)
    else:
        binary = build_dir / "moss-infer"
        if not binary.is_file():
            raise FileNotFoundError(f"moss-infer binary not found: {binary} (pass --build)")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    dits_dir = a.out_dir / "dits"
    dits_dir.mkdir(parents=True, exist_ok=True)
    print(f"[disk] free before run: {_disk_free_gib(a.out_dir)} GiB", flush=True)

    rows = (
        [r for r in DEFAULT_PROMPTS if r["id"] in CORE_PROMPT_IDS]
        if a.prompts == "core7"
        else list(DEFAULT_PROMPTS)
    )
    summary: dict[str, Any] = {"disk_free_start_gib": _disk_free_gib(a.out_dir), "arms": {}, "strips": []}
    arm_order: list[str] = []
    arm_labels: dict[str, str] = {}

    if not a.skip_eval:
        if a.ref_550c and a.ref_550c.is_file():
            print("[eval] ref_550c", flush=True)
            summary["arms"]["ref_550c"] = eval_arm(
                binary, "ref_550c", rows, a.out_dir, width=a.width, height=a.height, seed=a.seed, aio_model=a.ref_550c
            )
            summary["arms"]["ref_550c"]["file_gib"] = round(a.ref_550c.stat().st_size / (1024**3), 3)
            arm_order.append("ref_550c")
            arm_labels["ref_550c"] = "Ref 550C INT8 (6.7G AIO)"

        if a.ref_nvfp4 and a.ref_nvfp4.is_file():
            print("[eval] ref_nvfp4", flush=True)
            summary["arms"]["ref_nvfp4"] = eval_arm(
                binary,
                "ref_nvfp4",
                rows,
                a.out_dir,
                width=a.width,
                height=a.height,
                seed=a.seed,
                base_model=a.base_model,
                te=a.te,
                dit=a.ref_nvfp4,
                base8=a.base8,
                tier="turbo",
            )
            summary["arms"]["ref_nvfp4"]["file_gib"] = round(a.ref_nvfp4.stat().st_size / (1024**3), 3)
            arm_order.append("ref_nvfp4")
            arm_labels["ref_nvfp4"] = "Ref P2 NVFP4 (RTX50 only)"

        for cname in a.candidates:
            cfg = CANDIDATES[cname]
            free = _disk_free_gib(dits_dir)
            if free < cfg["est_dit_gib"] + 3.0:
                raise RuntimeError(f"Insufficient disk free ({free} GiB) to quantize {cname} (~{cfg['est_dit_gib']} GiB)")
            out_dit = dits_dir / f"moss_dit_base_dmd8_{cname}.safetensors"
            print(f"[quantize] {cname} -> {out_dit}", flush=True)
            dit_gib = quantize_candidate(binary, cname, cfg, a.base_model, a.lora, out_dit, a.threads)
            print(f"[eval] {cname} ({dit_gib} GiB)", flush=True)
            metrics = eval_arm(
                binary,
                cname,
                rows,
                a.out_dir,
                width=a.width,
                height=a.height,
                seed=a.seed,
                base_model=a.base_model,
                te=a.te,
                dit=out_dit,
                base8=a.base8,
                tier="high",
            )
            metrics["dit_gib"] = dit_gib
            summary["arms"][cname] = metrics
            arm_order.append(cname)
            arm_labels[cname] = f"{cfg['label']} ({dit_gib:.2f}G DiT)"

        summary["strips"] = build_strips(arm_order, arm_labels, rows, a.out_dir)

    if a.pack_winner:
        win_dit = dits_dir / f"moss_dit_base_dmd8_{a.pack_winner}.safetensors"
        if not win_dit.is_file():
            raise FileNotFoundError(f"Winner DiT missing: {win_dit}")
        print(f"[pack] {a.pack_winner} -> {a.pack_out}", flush=True)
        pack_rep = pack_aio(
            output=a.pack_out,
            preset="550a",
            name="COSMOSS 550A v1.0",
            dit=win_dit,
            te=a.te,
            vae=a.base_model / "vae",
            tokenizer=a.base_model / "tokenizer" / "tokenizer.json",
            time_embedding=a.base8 / "time_embedding.safetensors",
            dataspace=a.base8 / "dataspace.safetensors",
            compute_sha256=True,
        )
        if pack_rep["sha256"]:
            a.pack_out.with_suffix(a.pack_out.suffix + ".sha256").write_text(
                f"{pack_rep['sha256']}  {a.pack_out.name}\n", encoding="utf-8"
            )
        summary["packed"] = pack_rep
        print("[verify] single-file smoke test", flush=True)
        verify_metrics = eval_arm(
            binary,
            "verify_550a_aio",
            rows[:2],
            a.out_dir,
            width=a.width,
            height=a.height,
            seed=a.seed,
            aio_model=a.pack_out,
        )
        summary["verify_550a_aio"] = verify_metrics
        if a.cleanup_losers:
            for cname in a.candidates:
                if cname == a.pack_winner:
                    continue
                p = dits_dir / f"moss_dit_base_dmd8_{cname}.safetensors"
                if p.is_file():
                    p.unlink()
                    print(f"[cleanup] removed {p}", flush=True)

    summary["disk_free_end_gib"] = _disk_free_gib(a.out_dir)
    out_json = a.out_dir / "summary_550a.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
