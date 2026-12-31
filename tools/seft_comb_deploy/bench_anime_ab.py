#!/usr/bin/env python3
"""Simple 3-way A/B/C anime comparison script (all via native C++ moss-infer):
  1. official   : Official MOSS-Image-Base (9B TE + BF16 DiT, 20 steps, CFG=3.0)
  2. te2b_dit20 : COSMOSS-TE 2B + Official BF16 DiT (20 steps, CFG=3.0)
  3. cosmoss_5g : COSMOSS 5 GiB bundle (COSMOSS-TE 2B + 8-step DiT, CFG=1.0)

Zero PyTorch / transformers dependencies: uses only Python stdlib + Pillow.
Each arm runs all 15 prompts in ONE warm moss-infer session via --then-prompt.

Example (turnkey COSMOSS dir):
  python tools/seft_comb_deploy/bench_anime_ab.py \
    --moss-infer ./build/moss-infer \
    --official-dir /content/MOSS-Image-Base \
    --te /content/COSMOSS-v1.0-int4/cosmoss-te-2b-w4a8.safetensors \
    --cosmoss-dir /content/COSMOSS-v1.0-int4

Example (loose P2 DiT + base8):
  python tools/seft_comb_deploy/bench_anime_ab.py \
    --moss-infer ./build/moss-infer \
    --official-dir /content/MOSS-Image-Base \
    --te /content/v82_cpp_sub1g.safetensors \
    --dit /content/dit_p2_releases/moss_base_dmd8_p2_int4.safetensors \
    --base8 /content/base8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

DEFAULT_PROMPTS: list[dict[str, str]] = [
    {
        "id": "01_shinkai_festival",
        "prompt": (
            "新海诚风格日漫插画，平视镜头，夏日祭典的夜晚，"
            "穿着水蓝色樱花浴衣的黑发少女手持金鱼灯笼站在河边，"
            "河面上漂浮着点亮的祈愿灯，远处烟花在夜空中绽放成粉紫色花火，"
            "暖橙灯火与冷调夜色形成鲜明对比，画面细腻通透。"
        ),
    },
    {
        "id": "02_dual_color_bind",
        "prompt": (
            "高质量日系动画插画，雨夜东京十字路口，严格左右构图："
            "画面左侧是一位红发双马尾少女，穿着白色水手服，右手举着蓝色透明雨伞；"
            "画面右侧是一位银色短发少女，穿着黑色长风衣，左手举着红色雨伞。"
            "地面湿润倒映着灯光，电影级景深与光影。"
        ),
    },
    {
        "id": "03_cyber_zh_sign",
        "prompt": (
            "赛博朋克日漫插画，繁华雨夜小巷，"
            "建筑上方挂着清晰发光的中文霓虹招牌，左边写着「夜光拉面」，右边写着「星云书店」。"
            "一名戴着透明护目镜、穿机能夹克的少女站在前景回眸微笑，"
            "青紫与品红霓虹打在湿漉漉的发丝和路面积水上。"
        ),
    },
    {
        "id": "04_guofeng_xianxia",
        "prompt": (
            "国风仙侠厚涂插画，云海之上的悬空仙山与飞檐楼阁，"
            "一位身穿青白渐变汉服、衣袂飘飘的古风少女御剑掠过云端，"
            "身旁数只白鹤展翅伴飞，清晨金色阳光穿过薄雾，水墨与金箔质感。"
        ),
    },
    {
        "id": "05_en_cafe_bind",
        "prompt": (
            "High quality anime illustration of a cozy sunlit wooden cafe by the window. "
            "On the table in the foreground are three distinct items in exact order: "
            "a strawberry shortcake on the left, a steaming matcha latte in the center, "
            "and a tiny calico cat figurine on the right. "
            "A brown-haired anime girl in a cream sweater sits behind reading a blue hardcover book."
        ),
    },
    {
        "id": "06_mecha_action",
        "prompt": (
            "热血日系动画电影关键帧，强透视低角度仰拍，"
            "一位身穿白蓝涂装流线型机甲外骨骼的少女在夕阳高空中高速俯冲，"
            "背后推进器喷出青白色离子尾焰，云层被撕裂出冲击波，逆光轮廓光与细碎火花。"
        ),
    },
    {
        "id": "07_sakura_rooftop",
        "prompt": (
            "清新日系动画插画，春日午后的学校天台，"
            "穿着白色长袖水手服配浅蓝百褶裙的少女倚靠铁丝网微笑，"
            "微风卷起粉白樱花花瓣与长发，蓝天白云下远处城市清晰可见，通透自然逆光。"
        ),
    },
    {
        "id": "08_gothic_cathedral",
        "prompt": (
            "哥特幻想风格精致二次元插画，宏伟教堂彩色玫瑰花窗前，"
            "金发蓝瞳的少女穿着黑金蕾丝洛丽塔长裙静立中央，"
            "绚丽的光束穿过彩色玻璃形成丁达尔效应，空气中飘浮着微尘与白玫瑰花瓣。"
        ),
    },
    {
        "id": "09_forest_spirit",
        "prompt": (
            "吉卜力电影质感治愈系动画插画，幽静古老的青苔森林，"
            "长着小巧鹿角的白衣少女蹲在溪边轻触一只发光的半透明灵鹿，"
            "阳光透过茂密树冠洒下斑驳光影，蕨类植物与野花层次丰富。"
        ),
    },
    {
        "id": "10_winter_station",
        "prompt": (
            "电影感日漫雪景插画，冬日夜晚的乡村无人电车站，"
            "戴着鲜红针织围巾、穿藏青牛角扣大衣的短发少女站在站台路灯下哈出白气，"
            "鹅毛大雪纷纷飘落，远处一列发出暖黄车灯的电车正缓缓驶来。"
        ),
    },
    {
        "id": "11_underwater_jellyfish",
        "prompt": (
            "唯美幻想二次元插画，幽蓝深海梦境，"
            "长发随水流轻轻飘散的白裙少女闭眼仰望上方，"
            "四周环绕着发光的蓝紫色透明水母群，海面折射下的金色波纹光束照亮她的侧脸。"
        ),
    },
    {
        "id": "12_en_magic_library",
        "prompt": (
            "Detailed fantasy anime illustration inside a towering arched magic library. "
            "Hundreds of glowing open books float through golden sunbeams between dark oak shelves. "
            "A young witch in a navy cloak and pointed hat holds up a warm brass lantern, "
            "looking up in wonder, rich painterly lighting."
        ),
    },
    {
        "id": "13_rainy_tram",
        "prompt": (
            "昭和怀旧风格日系动画插画，黄昏雨中的老式有轨电车车厢内，"
            "戴着复古头戴式耳机的少女托腮靠窗望向窗外，"
            "雨滴沿着车窗玻璃滑落，模糊倒映出橙红晚霞与街边暖黄店铺灯光。"
        ),
    },
    {
        "id": "14_chibi_poster_zh",
        "prompt": (
            "可爱二次元Q版插画海报，明亮马卡龙配色，顶部有清晰醒目的手写中文标题「今日营业中」。"
            "画面中央是一只棕发猫耳咖啡师少女，系着米色围裙双手端着拉花拿铁微笑，"
            "周围点缀着可颂、草莓和手绘星星贴纸，干净平涂插画风。"
        ),
    },
    {
        "id": "15_en_fantasy_knight",
        "prompt": (
            "Epic anime fantasy key visual of a silver-armored young knight with short blonde hair "
            "standing on a mossy cliff edge at dawn, her crimson cape fluttering strongly in the wind. "
            "She holds a gleaming greatsword planted in the stone, overlooking a sea of clouds "
            "and a distant sunlit floating castle."
        ),
    },
]

ARM_LABELS: dict[str, str] = {
    "official": "Official MOSS-Base (9B + BF16)",
    "te2b_dit20": "COSMOSS-TE 2B + 20-step BF16",
    "cosmoss_5g": "COSMOSS 5 GiB (2B + 8-step)",
}
ALL_ARMS = ("official", "te2b_dit20", "cosmoss_5g")


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _extract_entry(doc: dict[str, Any]) -> dict[str, Any]:
    t = doc.get("timings_s", {})
    m = doc.get("memory_gib", {})
    enc = float(t.get("encode", 0.0))
    den = float(t.get("denoise", 0.0))
    dec = float(t.get("decode", 0.0))
    return {
        "image": doc.get("image", ""),
        "steps_run": int(doc.get("steps_run", 0)),
        "gen_s": round(enc + den + dec, 3),
        "encode_s": round(enc, 3),
        "denoise_s": round(den, 3),
        "decode_s": round(dec, 3),
        "load_s": round(float(t.get("load", 0.0)), 3),
        "peak_gib": round(float(m.get("device_peak", 0.0)), 2),
    }


def parse_session_report(report_path: Path, prompt_rows: list[dict[str, str]]) -> dict[str, Any]:
    """Parse one moss-infer --then-prompt JSON report into per-id records + summary."""
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    entries = [_extract_entry(raw)] + [_extract_entry(f) for f in raw.get("followups", [])]
    if len(entries) != len(prompt_rows):
        raise RuntimeError(f"{report_path}: expected {len(prompt_rows)} images, got {len(entries)}")
    items = {row["id"]: ent for row, ent in zip(prompt_rows, entries)}
    warm = entries[1:] if len(entries) > 1 else entries
    return {
        "items": items,
        "load_s": entries[0]["load_s"],
        "peak_gib": round(max(e["peak_gib"] for e in entries), 2),
        "avg_gen_s": round(sum(e["gen_s"] for e in entries) / len(entries), 3),
        "warm_avg_gen_s": round(sum(e["gen_s"] for e in warm) / len(warm), 3),
        "warm_avg_denoise_s": round(sum(e["denoise_s"] for e in warm) / len(warm), 3),
    }


def build_arm_cmd(arm: str, rows: list[dict[str, str]], out_dir: Path, args: argparse.Namespace) -> list[str]:
    arm_dir = out_dir / arm
    first_png = arm_dir / "01.png"
    report_json = arm_dir / "report.json"
    cmd = [
        str(args.moss_infer),
        "generate",
        "--size",
        f"{args.width}x{args.height}",
        "--seed",
        str(args.seed),
        "-o",
        str(first_png),
        "--json-report",
        str(report_json),
        "--quiet",
    ]
    if arm == "official":
        cmd.extend([
            "--model", str(args.official_dir),
            "--tier", "reference",
            "--steps", "20", "--cfg", "3", "--shift", "5", "--skip-layers", "22",
        ])
    elif arm == "te2b_dit20":
        cmd.extend([
            "--model", str(args.official_dir),
            "--te", str(args.te),
            "--tier", "high", "--attention", "exact",
            "--steps", "20", "--cfg", "3", "--shift", "5", "--skip-layers", "22",
        ])
    elif arm == "cosmoss_5g":
        if args.cosmoss_dir:
            cmd.extend(["--model", str(args.cosmoss_dir)])
        else:
            base8 = Path(args.base8)
            cmd.extend([
                "--model", str(args.official_dir),
                "--dit", str(args.dit),
                "--te", str(args.te),
                "--time-embedding", str(base8 / "time_embedding.safetensors"),
                "--sampler", "dataspace",
                "--dataspace", str(base8 / "dataspace.safetensors"),
                "--steps", "8", "--cfg", "1",
                "--tier", str(args.cosmoss_tier),
            ])
    else:
        raise ValueError(f"Unknown arm: {arm}")

    cmd.extend(["--prompt", rows[0]["prompt"]])
    for r in rows[1:]:
        cmd.extend(["--then-prompt", r["prompt"]])
    return cmd


def stitch_strip(cols: list[tuple[str, str, Path]], out_path: Path, *, gap: int = 12, header_h: int = 58) -> None:
    imgs = [Image.open(p).convert("RGB") for _, _, p in cols]
    w, h = imgs[0].size
    imgs = [im if im.size == (w, h) else im.resize((w, h), Image.Resampling.LANCZOS) for im in imgs]
    canvas = Image.new("RGB", (len(imgs) * w + (len(imgs) - 1) * gap, h + header_h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22)
    f_sub = _load_font(16)
    for i, ((title, sub, _), im) in enumerate(zip(cols, imgs)):
        x = i * (w + gap)
        draw.text((x + 14, 8), title, fill=(242, 245, 250), font=f_title)
        draw.text((x + 14, 34), sub, fill=(160, 196, 255), font=f_sub)
        canvas.paste(im, (x, header_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def build_overview(strips: list[tuple[str, Path]], out_path: Path, *, thumb_h: int = 300, pad: int = 12) -> None:
    if not strips:
        return
    thumbs: list[tuple[str, Image.Image]] = []
    max_w = 0
    for label, p in strips:
        im = Image.open(p).convert("RGB")
        r = im.resize((max(1, int(im.width * (thumb_h / im.height))), thumb_h), Image.Resampling.LANCZOS)
        thumbs.append((label, r))
        max_w = max(max_w, r.width)
    lh = 24
    canvas = Image.new("RGB", (max_w + 2 * pad, sum(lh + im.height + pad for _, im in thumbs) + pad), (15, 17, 21))
    draw = ImageDraw.Draw(canvas)
    f = _load_font(16)
    y = pad
    for label, im in thumbs:
        draw.text((pad, y + 3), label, fill=(220, 226, 236), font=f)
        canvas.paste(im, (pad, y + lh))
        y += lh + im.height + pad
    canvas.save(out_path)


def stitch_and_pack(
    rows: list[dict[str, str]],
    arms: list[str],
    results: dict[str, dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    compare_dir = out_dir / "compare"
    strips: list[tuple[str, Path]] = []
    for row in rows:
        rid = row["id"]
        cols = []
        for arm in arms:
            e = results[arm]["items"][rid]
            cfg = "CFG=1" if arm == "cosmoss_5g" else "CFG=3"
            cols.append((
                ARM_LABELS[arm],
                f"{e['steps_run']} steps {cfg} | gen {e['gen_s']:.2f}s (den {e['denoise_s']:.2f}s) | peak {e['peak_gib']:.1f} GiB",
                Path(e["image"]),
            ))
        out_strip = compare_dir / f"{rid}.png"
        stitch_strip(cols, out_strip)
        strips.append((rid, out_strip))

    overview = out_dir / "overview.png"
    build_overview(strips, overview)

    summary = {
        arm: {
            "load_s": results[arm]["load_s"],
            "peak_gib": results[arm]["peak_gib"],
            "avg_gen_s": results[arm]["avg_gen_s"],
            "warm_avg_gen_s": results[arm]["warm_avg_gen_s"],
            "warm_avg_denoise_s": results[arm]["warm_avg_denoise_s"],
        }
        for arm in arms
    }
    metrics = {"size": f"{args.width}x{args.height}", "seed": args.seed, "arms": arms, "summary": summary, "prompts": rows, "results": results}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    zip_path = Path(args.zip_out)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.resolve() != zip_path.resolve():
                zf.write(p, arcname=p.relative_to(out_dir))

    print("\n=== SUMMARY (warm = avg of images 2..N) ===")
    for arm in arms:
        s = summary[arm]
        print(f"  {arm:12s} | warm_gen={s['warm_avg_gen_s']:.2f}s (den={s['warm_avg_denoise_s']:.2f}s) | load={s['load_s']:.1f}s | peak={s['peak_gib']:.2f} GiB")
    print(f"DONE -> overview: {overview} | zip: {zip_path}")
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simple 15-image A/B/C comparison via moss-infer")
    p.add_argument("--moss-infer", default="./build/moss-infer")
    p.add_argument("--official-dir", default="/content/MOSS-Image-Base", help="Official MOSS-Image-Base folder")
    p.add_argument("--te", default="", help="COSMOSS-TE 2B safetensors (required for te2b_dit20, and loose cosmoss_5g)")
    p.add_argument("--cosmoss-dir", default="", help="Turnkey folder containing cosmoss.json (for cosmoss_5g)")
    p.add_argument("--dit", default="", help="Loose 8-step DiT safetensors (when not using --cosmoss-dir)")
    p.add_argument("--base8", default="/content/base8", help="Dir with time_embedding.safetensors & dataspace.safetensors")
    p.add_argument("--cosmoss-tier", default="turbo", choices=["turbo", "high", "reference"])
    p.add_argument("--arms", default=",".join(ALL_ARMS), help="Comma-separated arms to run")
    p.add_argument("--prompts-json", default="", help="Optional JSON overriding DEFAULT_PROMPTS")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="/content/cosmoss_anime_ab")
    p.add_argument("--zip-out", default="/content/cosmoss_anime_ab.zip")
    p.add_argument("--overwrite", action="store_true", help="Re-run arms even if a valid report.json already exists")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            raise SystemExit(f"Unknown arm '{a}'; choose from {', '.join(ALL_ARMS)}")
    rows = json.loads(Path(args.prompts_json).read_text(encoding="utf-8")) if args.prompts_json else list(DEFAULT_PROMPTS)
    out_dir = Path(args.out_dir)

    if args.dry_run:
        print(f"DRY_RUN: {len(rows)} prompts x {len(arms)} arms ({', '.join(arms)}), {args.width}x{args.height}, seed={args.seed}")
        for r in rows:
            print(f"  - {r['id']}: {r['prompt'][:48]}...")
        for arm in arms:
            c = build_arm_cmd(arm, rows[:2], out_dir, args)
            print(f"CMD[{arm}] (2-prompt sample):", " ".join(c[:18]), "...")
        return

    # Fail fast before loading any large weights.
    if not Path(args.moss_infer).is_file():
        raise SystemExit(f"moss-infer binary not found: {args.moss_infer}")
    if (any(a in arms for a in ("official", "te2b_dit20")) or not args.cosmoss_dir) and not Path(args.official_dir).is_dir():
        raise SystemExit(f"Official MOSS-Image-Base dir not found: {args.official_dir}")
    if "te2b_dit20" in arms and (not args.te or not Path(args.te).is_file()):
        raise SystemExit(f"--te file not found: {args.te or '<empty>'}")
    if "cosmoss_5g" in arms:
        if args.cosmoss_dir:
            if not (Path(args.cosmoss_dir) / "cosmoss.json").is_file():
                raise SystemExit(f"cosmoss.json not found under --cosmoss-dir: {args.cosmoss_dir}")
        else:
            if not args.dit or not args.te:
                raise SystemExit("Pass either --cosmoss-dir <bundle> or both --dit <file> and --te <file> for cosmoss_5g.")
            base8 = Path(args.base8)
            for p in (Path(args.dit), Path(args.te), base8 / "time_embedding.safetensors", base8 / "dataspace.safetensors"):
                if not p.is_file():
                    raise SystemExit(f"Required file not found for cosmoss_5g: {p}")

    results: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_dir = out_dir / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        report_path = arm_dir / "report.json"
        if report_path.is_file() and not args.overwrite:
            try:
                cached = parse_session_report(report_path, rows)
                if all(Path(e["image"]).is_file() for e in cached["items"].values()):
                    results[arm] = cached
                    print(f"\n[{arm}] Reusing existing report.json (warm_gen={cached['warm_avg_gen_s']:.2f}s peak={cached['peak_gib']:.2f} GiB)", flush=True)
                    continue
            except (json.JSONDecodeError, OSError, RuntimeError, KeyError) as exc:
                print(f"\n[{arm}] Existing report.json unusable ({exc}); re-running.", flush=True)
        cmd = build_arm_cmd(arm, rows, out_dir, args)
        print(f"\n[{arm}] Running {len(rows)} prompts in one warm session...", flush=True)
        subprocess.run(cmd, check=True)
        results[arm] = parse_session_report(report_path, rows)
        s = results[arm]
        print(f"[{arm}] Done: warm_gen={s['warm_avg_gen_s']:.2f}s peak={s['peak_gib']:.2f} GiB", flush=True)

    stitch_and_pack(rows, arms, results, out_dir, args)


if __name__ == "__main__":
    main()
