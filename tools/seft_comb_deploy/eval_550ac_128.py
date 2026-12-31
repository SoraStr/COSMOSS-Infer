#!/usr/bin/env python3
"""128-prompt bilingual compositional + 12 wild benchmark for COSMOSS 550A / 550C (native moss-infer).

Matches the exact prompt roster, seed, resolution, and blinded VLM judge protocol used by
`audit_v82_stock20_128.json` and `audit_v82_prod_p2_128.json`:
  - Prompts: `build_factorial_roster(families=(0, 1))` (128 factorial: 64 ZH + 64 EN)
             + `build_wild_sanity_roster()` (12 open-world prompts: w00..w11) = 140 prompts/arm
  - Resolution: 512x512 (`DEFAULT_SETTINGS` in `tools/seft_comb/batched_render.py`)
  - Seed: 13711
  - Judge: blinded `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`
           (`tools/seft_comb/vlm_judge.py:evaluate_render_dir`)

All models run as standalone single-file checkpoints via native C++ `moss-infer generate --model ...`
(zero loose flags) in one warm session per arm, and finish before the VLM judge loads on GPU.

Examples (Colab A100 80G):
  # Build moss-infer for the attached GPU (auto-detects sm_80 on A100) and run 550C + 550A:
  python3 -u /content/mossimage.cpp/tools/seft_comb_deploy/eval_550ac_128.py \
    --repo /content/mossimage.cpp --build

  # Reuse an already-built moss-infer binary and pass explicit checkpoint paths:
  python3 -u /content/mossimage.cpp/tools/seft_comb_deploy/eval_550ac_128.py \
    --repo /content/mossimage.cpp \
    --model-550c /content/drive/MyDrive/moss-distill/cosmoss-550c-v1.0.safetensors \
    --model-550a /content/drive/MyDrive/moss-distill/cosmoss-550a-v1.0.safetensors \
    --out-dir /content/eval_550ac_128
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _default_model_candidates(name: str) -> list[Path]:
    return [
        Path(f"/content/{name}"),
        Path(f"/content/drive/MyDrive/moss-distill/{name}"),
    ]


def _resolve_model_path(explicit: str, filename: str, arm: str) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"[{arm}] Model file not found: {p}")
        return p
    for cand in _default_model_candidates(filename):
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in _default_model_candidates(filename))
    raise FileNotFoundError(f"[{arm}] Could not locate {filename}. Searched: {searched}")


def _detect_cuda_arch() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception as exc:
        raise RuntimeError(f"Failed to detect GPU compute_cap via nvidia-smi: {exc}") from exc
    if not out:
        raise RuntimeError("nvidia-smi returned empty compute_cap")
    first = out.splitlines()[0].strip()
    return first.replace(".", "")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd[:10])}" + (" ..." if len(cmd) > 10 else ""), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _build_moss_infer(repo: Path, build_dir: Path, cuda_arch: str) -> Path:
    arch = cuda_arch or _detect_cuda_arch()
    print(f"[build] configuring moss-infer for sm_{arch}", flush=True)
    _run(
        [
            "cmake",
            "-S",
            str(repo),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            "-DMOSSINFER_WERROR=OFF",
            "-DMOSSINFER_TESTS=OFF",
        ]
    )
    _run(["cmake", "--build", str(build_dir), "--target", "moss-infer", "-j"])
    binary = build_dir / "moss-infer"
    if not binary.is_file():
        raise FileNotFoundError(f"Built binary missing: {binary}")
    return binary


def _render_arm(
    binary: Path,
    arm: str,
    model_path: Path,
    rows: list[dict[str, Any]],
    seed: int,
    width: int,
    height: int,
    out_dir: Path,
    *,
    force_render: bool = False,
) -> dict[str, Any]:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / f"raw_{arm}"
    stats_path = out_dir / f"stats_{arm}.json"

    expected_paths = [img_dir / f"{r['id']}_{seed}_{arm}.png" for r in rows]
    if not force_render and stats_path.is_file() and all(p.is_file() for p in expected_paths):
        print(f"[reuse] {arm}: all {len(rows)} PNGs already present", flush=True)
        return json.loads(stats_path.read_text(encoding="utf-8"))

    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    first_png = raw_dir / "01.png"
    report_path = raw_dir / "report.json"
    cmd = [
        str(binary),
        "generate",
        "--model",
        str(model_path),
        "--size",
        f"{width}x{height}",
        "--seed",
        str(seed),
        "-o",
        str(first_png),
        "--json-report",
        str(report_path),
        "--quiet",
        "--prompt",
        rows[0]["prompt"],
    ]
    for r in rows[1:]:
        cmd.extend(["--then-prompt", r["prompt"]])

    t0 = time.perf_counter()
    print(f"[render] {arm}: {model_path} ({len(rows)} prompts, {width}x{height}, seed={seed})", flush=True)
    _run(cmd)
    wall_s = time.perf_counter() - t0

    raw = json.loads(report_path.read_text(encoding="utf-8"))
    entries = [raw] + list(raw.get("followups", []))
    if len(entries) != len(rows):
        raise RuntimeError(f"[{arm}] Expected {len(rows)} report entries, got {len(entries)}")

    for row, entry, dst in zip(rows, entries, expected_paths, strict=True):
        src_field = entry.get("image")
        if not src_field:
            raise RuntimeError(f"[{arm}] Missing 'image' field for row {row['id']}")
        src = Path(src_field)
        if not src.is_file():
            raise FileNotFoundError(f"[{arm}] Missing rendered PNG for {row['id']}: {src}")
        shutil.move(str(src), str(dst))

    warm = entries[1:] if len(entries) > 1 else entries
    def _mean(items: list[dict[str, Any]], key: str) -> float:
        vals = [float(x.get("timings_s", {}).get(key, 0.0)) for x in items]
        return sum(vals) / max(len(vals), 1)

    t0_d = raw.get("timings_s", {})
    stats = {
        "arm": arm,
        "model_path": str(model_path),
        "model_bytes": model_path.stat().st_size,
        "model_gib": round(model_path.stat().st_size / (1024**3), 3),
        "count": len(rows),
        "size": f"{width}x{height}",
        "seed": seed,
        "wall_s": round(wall_s, 2),
        "load_s": round(float(t0_d.get("load", 0.0)), 3),
        "cold_encode_s": round(float(t0_d.get("encode", 0.0)), 3),
        "cold_denoise_s": round(float(t0_d.get("denoise", 0.0)), 3),
        "cold_decode_s": round(float(t0_d.get("decode", 0.0)), 3),
        "warm_avg_encode_s": round(_mean(warm, "encode"), 4),
        "warm_avg_denoise_s": round(_mean(warm, "denoise"), 4),
        "warm_avg_decode_s": round(_mean(warm, "decode"), 4),
        "warm_avg_gen_s": round(_mean(warm, "encode") + _mean(warm, "denoise") + _mean(warm, "decode"), 4),
        "device_peak_gib": round(max(float(e.get("memory_gib", {}).get("device_peak", 0.0)) for e in entries), 2),
        "arena_high_water_gib": round(max(float(e.get("memory_gib", {}).get("arena_high_water", 0.0)) for e in entries), 2),
        "host_private_peak_gib": round(
            max(
                float(e.get("host_memory_gib", {}).get("private_peak", e.get("memory_gib", {}).get("host_private_peak", 0.0)))
                for e in entries
            ),
            2,
        ),
        "gpu_arch": raw.get("quality", {}).get("gpu_arch", ""),
        "tier": raw.get("quality", {}).get("tier", ""),
        "dit_precision": raw.get("quality", {}).get("config", {}).get("dit_precision", ""),
        "attention": raw.get("quality", {}).get("config", {}).get("attention", ""),
        "dit_linears": raw.get("models", {}).get("dit", {}).get("linears", ""),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(report_path, out_dir / f"report_{arm}.json")
    print(
        f"[done] {arm}: wall={stats['wall_s']}s load={stats['load_s']}s "
        f"warm_gen={stats['warm_avg_gen_s']}s (enc={stats['warm_avg_encode_s']}s "
        f"den={stats['warm_avg_denoise_s']}s dec={stats['warm_avg_decode_s']}s) "
        f"dev_pk={stats['device_peak_gib']}GiB host_pk={stats['host_private_peak_gib']}GiB "
        f"arch={stats['gpu_arch']} attn={stats['attention']}",
        flush=True,
    )
    return stats


def _summarize(
    rows: list[dict[str, Any]],
    arms: list[str],
    ratings: dict[str, Any],
    render_stats: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    row_by_id = {r["id"]: r for r in rows}
    arm_table: dict[str, Any] = {}

    def _avg(items: list[dict[str, Any]], key: str) -> float:
        return sum(float(x[key]) for x in items) / max(len(items), 1)

    for arm in arms:
        fact = [v for v in ratings.values() if v["arm"] == arm and v["kind"] == "factorial"]
        wild = [v for v in ratings.values() if v["arm"] == arm and v["kind"] == "wild"]
        zh = [x for x in fact if row_by_id[x["id"]]["lang"] == "zh"]
        en = [x for x in fact if row_by_id[x["id"]]["lang"] == "en"]
        rows_f = [x for x in fact if row_by_id[x["id"]]["layout_form"] == "rows"]
        named_f = [x for x in fact if row_by_id[x["id"]]["layout_form"] == "named"]
        ocr_f = [x for x in fact if "ocr_s2t_equiv" in x]

        arm_table[arm] = {
            "factorial_n": len(fact),
            "strict_hits": int(sum(int(x["strict"]) for x in fact)),
            "strict": _avg(fact, "strict"),
            "binding_strict": _avg(fact, "binding_strict"),
            "soft": _avg(fact, "soft_score"),
            "zh_strict": _avg(zh, "strict"),
            "en_strict": _avg(en, "strict"),
            "zh_soft": _avg(zh, "soft_score"),
            "en_soft": _avg(en, "soft_score"),
            "count_ok": _avg(fact, "count_ok"),
            "color_ok": _avg(fact, "color_ok"),
            "placement_ok": _avg(fact, "placement_ok"),
            "rows_placement": _avg(rows_f, "placement_ok"),
            "named_placement": _avg(named_f, "placement_ok"),
            "banner_ok": _avg(fact, "banner_ok"),
            "banner_s2t_only": int(sum(1 for x in ocr_f if x.get("ocr_status") == "s2t_equiv")),
            "banner_corrupt": int(sum(1 for x in ocr_f if x.get("ocr_status") == "corrupt")),
            "bg_ok": _avg(fact, "bg_ok"),
            "wild_n": len(wild),
            "wild_hits": int(sum(int(x["strict"]) for x in wild)),
            "wild_strict": _avg(wild, "strict"),
            "wild_soft": _avg(wild, "soft_score"),
            "foil_hits": int(sum(int(x["foil_hit"]) for x in fact + wild)),
            "render": render_stats.get(arm, {}),
        }

    md_lines = [
        "| 配置 | 显存峰值 | 步数 | 严格通过（128 题） | 中文严格 | 英文严格 | 综合分 | 计数 | 颜色绑定 | 空间位置 | 文字招牌 | 背景 | 开放场景（12 题） | 512x512 热态均耗时 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    labels = {
        "550c": "550C（8 步均衡版，INT8）",
        "550a": "550A（8 步轻量版，W4A8）",
        "550w": "550W（20 步画质版，BF16）",
    }
    for arm in arms:
        t = arm_table[arm]
        rs = t["render"]
        steps_txt = "20 步" if arm == "550w" else "8 步"
        vram_txt = f"{rs.get('device_peak_gib', 0.0):.2f} GiB" if rs else "-"
        gen_txt = f"{rs.get('warm_avg_gen_s', 0.0):.3f}s" if rs else "-"
        md_lines.append(
            f"| {labels.get(arm, arm)} | {vram_txt} | {steps_txt} | "
            f"{t['strict_hits']}/{t['factorial_n']} ({t['strict'] * 100:.2f}%) | "
            f"{t['zh_strict'] * 100:.2f}% | {t['en_strict'] * 100:.2f}% | {t['soft']:.4f} | "
            f"{t['count_ok'] * 100:.2f}% | {t['color_ok'] * 100:.2f}% | {t['placement_ok'] * 100:.2f}% | "
            f"{t['banner_ok'] * 100:.2f}% | {t['bg_ok'] * 100:.2f}% | "
            f"{t['wild_hits']}/{t['wild_n']} ({t['wild_strict'] * 100:.2f}%) | {gen_txt} |"
        )
    summary = {
        "arms": arms,
        "arm_table": arm_table,
    }
    return summary, "\n".join(md_lines) + "\n"


def _pack_zip(out_dir: Path, zip_path: Path, *, include_images: bool = False) -> None:
    def _write(tmp: Path) -> None:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for f in sorted(out_dir.rglob("*")):
                if not f.is_file():
                    continue
                rel = f.relative_to(out_dir)
                if rel.parts[0].startswith("raw_"):
                    continue
                if rel.parts[0] == "images" and not include_images:
                    continue
                if f.suffix in (".json", ".md", ".txt", ".log") or (include_images and f.suffix == ".png"):
                    z.write(f, rel)

    tmp = zip_path.with_name(zip_path.name + ".part")
    _write(tmp)
    tmp.replace(zip_path)
    drive_dir = Path("/content/drive/MyDrive/moss-distill")
    if drive_dir.is_dir():
        try:
            dst = drive_dir / zip_path.name
            shutil.copy2(zip_path, dst)
            print(f"[drive] copied {dst} ({dst.stat().st_size / (1024**2):.2f} MiB)", flush=True)
        except Exception as exc:
            print(f"[drive] copy skipped: {exc}", flush=True)
    print(f"[zip] {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MiB)", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 128-prompt + 12 wild benchmark on COSMOSS 550C / 550A")
    p.add_argument("--repo", type=Path, default=REPO_ROOT)
    p.add_argument("--build-dir", type=Path, default=None)
    p.add_argument("--build", action="store_true", help="Compile moss-infer for the current GPU arch")
    p.add_argument("--cuda-arch", default="", help="Override CUDA arch (e.g. 80 for A100; empty = auto)")
    p.add_argument("--arms", nargs="+", choices=["550c", "550a", "550w"], default=["550c", "550a"])
    p.add_argument("--model-550c", default="")
    p.add_argument("--model-550a", default="")
    p.add_argument("--model-550w", default="")
    p.add_argument("--families", type=int, nargs="+", default=[0, 1])
    p.add_argument("--seed", type=int, default=13711)
    p.add_argument("--size", default="512x512")
    p.add_argument("--judge-batch", type=int, default=24)
    p.add_argument("--skip-render", action="store_true")
    p.add_argument("--skip-judge", action="store_true")
    p.add_argument("--force-render", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/content/eval_550ac_128"))
    p.add_argument("--zip-out", type=Path, default=Path("/content/eval_550ac_128_results.zip"))
    p.add_argument("--zip-images", action="store_true", help="Include rendered PNGs in the result zip")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    a.repo = a.repo.expanduser().resolve()
    a.out_dir = a.out_dir.expanduser().resolve()
    a.zip_out = a.zip_out.expanduser().resolve()
    if str(a.repo) not in sys.path:
        sys.path.insert(0, str(a.repo))
    width_s, height_s = a.size.lower().split("x", 1)
    width, height = int(width_s), int(height_s)

    from tools.seft_comb.factorial_eval import build_factorial_roster, build_wild_sanity_roster
    from tools.seft_comb.vlm_judge import evaluate_render_dir

    rows = build_factorial_roster(families=tuple(a.families)) + build_wild_sanity_roster()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[setup] {len(rows)} prompts ({sum(r['kind']=='factorial' for r in rows)} factorial + {sum(r['kind']=='wild' for r in rows)} wild), arms={a.arms}, size={width}x{height}, seed={a.seed}", flush=True)

    render_stats: dict[str, dict[str, Any]] = {}
    if not a.skip_render:
        build_dir = a.build_dir or (a.repo / "build")
        binary = _build_moss_infer(a.repo, build_dir, a.cuda_arch) if a.build else (build_dir / "moss-infer")
        if not binary.is_file():
            raise FileNotFoundError(f"moss-infer binary not found: {binary} (pass --build)")

        model_map = {
            "550c": (a.model_550c, "cosmoss-550c-v1.0.safetensors"),
            "550a": (a.model_550a, "cosmoss-550a-v1.0.safetensors"),
            "550w": (a.model_550w, "cosmoss-550w-v1.0.safetensors"),
        }
        for arm in a.arms:
            explicit, fname = model_map[arm]
            mpath = _resolve_model_path(explicit, fname, arm)
            render_stats[arm] = _render_arm(
                binary,
                arm,
                mpath,
                rows,
                a.seed,
                width,
                height,
                a.out_dir,
                force_render=a.force_render,
            )
        (a.out_dir / "render_stats.json").write_text(
            json.dumps(render_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    elif (a.out_dir / "render_stats.json").is_file():
        render_stats = json.loads((a.out_dir / "render_stats.json").read_text(encoding="utf-8"))

    if not a.skip_judge:
        try:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "Missing Qwen3-VL judge dependency. Run: pip install -q -U 'transformers>=4.57' accelerate pillow"
            ) from exc

        # Ensure VRAM is clean before loading Qwen3-VL-8B-Instruct
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        ratings, _ = evaluate_render_dir(
            a.out_dir,
            rows,
            a.arms,
            [a.seed],
            judge_batch=a.judge_batch,
        )
        summary, md_table = _summarize(rows, a.arms, ratings, render_stats)
        summary["prompt_count"] = len(rows)
        summary["seed"] = a.seed
        summary["size"] = f"{width}x{height}"
        summary["families"] = list(a.families)

        (a.out_dir / "summary_550ac_128.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (a.out_dir / "summary_550ac_128.md").write_text(md_table, encoding="utf-8")
        print("\n=== MODEL_CARD TABLE ROWS ===\n" + md_table, flush=True)
        for arm in a.arms:
            t = summary["arm_table"][arm]
            print(
                f"[{arm}] strict={t['strict_hits']}/{t['factorial_n']} ({t['strict']*100:.2f}%) "
                f"bind={t['binding_strict']*100:.2f}% soft={t['soft']:.4f} "
                f"ZH/EN={t['zh_strict']*100:.2f}%/{t['en_strict']*100:.2f}% "
                f"rows/named={t['rows_placement']*100:.2f}%/{t['named_placement']*100:.2f}% "
                f"s2t_only={t['banner_s2t_only']} cor={t['banner_corrupt']} "
                f"wild={t['wild_hits']}/{t['wild_n']} foil={t['foil_hits']}",
                flush=True,
            )

    _pack_zip(a.out_dir, a.zip_out, include_images=a.zip_images)


if __name__ == "__main__":
    main()
