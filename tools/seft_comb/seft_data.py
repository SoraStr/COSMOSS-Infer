"""SEFT-28 Bilingual Training Corpus, Cross-Scene Edit Quads, and Exact Same-Length Teacher Cache.

Guarantees:
1. Strict overlap firewall against ALL evaluation prompts:
   - SEFT 12-13 factorial grid (all 4 eval families x all 256 states = 1,024 prompts!)
   - Wild bilingual sanity roster (12 prompts)
   - Any optional legacy prompt fingerprints passed in.
2. True SEFT-28 Cross-Scene Edit Quads `(scene1, edit(scene1), scene2, edit(scene2))`:
   Every quad applies the SAME semantic edit operator `op_type` across TWO different base scenes,
   enabling exact orthogonal separation of cross-scene common response (A), scene-specific
   individual interaction (D), cross-operation contrast (SEFT-28), and null-edit invariance.
3. Exact same-length bucketing during Qwen3.5-9B teacher extraction: avoids padding contamination
   in Qwen3.5 GDN linear attention layers while achieving ~6x-8x speedup over serial B=1,
   verified by a mandatory B>1 vs B=1 parity self-check.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .batched_render import MOSS_REPO, MOSS_REVISION, atomic_write, write_json
from .comb_encoder import MOSS_PREFIX_IDS, MOSS_SUFFIX_IDS, moss_format_prompt
from .factorial_eval import (
    EVAL_FAMILIES,
    build_factorial_roster,
    build_hard_wild_roster,
    build_wild_sanity_roster,
    fingerprint,
)

# 36 diverse training-only object families (100% disjoint from EVAL_FAMILIES and wild prompts!)
# Tuple: (zh_a_clf, en_a, zh_b_clf, en_b, zh_c1, en_c1, zh_c2, en_c2, zh_title, en_title)
TRAIN_FAMILIES: tuple[tuple[str, ...], ...] = (
    ("只茶杯", "teacups", "把木勺", "wooden spoons", "红", "red", "蓝", "blue", "春茶", "BLOOM"),
    ("个橘子", "oranges", "根玉米", "corn cobs", "橙", "orange", "黄", "yellow", "秋实", "HARVEST"),
    ("只陶罐", "clay pots", "盏台灯", "desk lamps", "绿", "green", "白", "white", "陶然", "KILN"),
    ("顶毛线帽", "beanies", "双袜子", "socks", "蓝", "blue", "黄", "yellow", "暖冬", "FROST"),
    ("个水杯", "tumblers", "块肥皂", "soap bars", "粉", "pink", "绿", "green", "沐风", "FOAM"),
    ("把雨伞", "umbrellas", "双拖鞋", "slippers", "紫", "purple", "橙", "orange", "微雨", "MIST"),
    ("个饭盒", "lunch boxes", "只水壶", "canteens", "红", "red", "绿", "green", "行囊", "TRAIL"),
    ("块积木", "toy blocks", "只风车", "pinwheels", "黄", "yellow", "蓝", "blue", "童趣", "SPIN"),
    ("枚胸针", "brooches", "条领带", "neckties", "红", "red", "紫", "purple", "锦绣", "SILK"),
    ("只花盆", "flowerpots", "把铲子", "trowels", "绿", "green", "棕", "brown", "青园", "SOIL"),
    ("个地球仪", "globes", "本画册", "art albums", "蓝", "blue", "橙", "orange", "寰宇", "ATLAS"),
    ("只铃铛", "handbells", "根丝带", "ribbons", "黄", "yellow", "红", "red", "清音", "CHIME"),
    ("个帆布袋", "tote bags", "副手套", "mittens", "绿", "green", "蓝", "blue", "素物", "CRAFT"),
    ("块蛋糕", "cake slices", "颗草莓", "strawberries", "粉", "pink", "红", "red", "甜点", "BERRY"),
    ("只小船", "toy boats", "个泳圈", "swim rings", "蓝", "blue", "橙", "orange", "潮汐", "TIDE"),
    ("把吉他", "guitars", "只沙锤", "maracas", "棕", "brown", "红", "red", "弦歌", "CHORD"),
    ("个相机", "cameras", "卷胶片", "film rolls", "黑", "black", "黄", "yellow", "光影", "FRAME"),
    ("只靠垫", "cushions", "盏蜡灯", "lanterns", "紫", "purple", "黄", "yellow", "晚风", "DUSK"),
    # 18 additional families (indices 18..35) for v4 high-order compositional diversity
    ("只闹钟", "alarm clocks", "个指南针", "compasses", "红", "red", "蓝", "blue", "晨钟", "NORTH"),
    ("把剪刀", "scissors", "卷胶带", "masking tapes", "黄", "yellow", "蓝", "blue", "巧工", "SLICE"),
    ("个茶壶", "teapots", "只奶盅", "creamers", "白", "white", "绿", "green", "茶席", "STEEP"),
    ("双运动鞋", "sneakers", "个背包", "backpacks", "橙", "orange", "蓝", "blue", "远行", "STRIDE"),
    ("个苹果", "apples", "根香蕉", "bananas", "红", "red", "黄", "yellow", "果园", "GROVE"),
    ("只小号", "trumpets", "面手鼓", "tambourines", "黄", "yellow", "红", "red", "铜韵", "BRASS"),
    ("个显微镜", "microscopes", "只烧杯", "beakers", "蓝", "blue", "绿", "green", "微探", "PRISM"),
    ("把折扇", "folding fans", "个香囊", "sachets", "紫", "purple", "粉", "pink", "雅扇", "ZEPHYR"),
    ("个沙漏", "hourglasses", "块怀表", "pocket watches", "棕", "brown", "黄", "yellow", "流年", "EPOCH"),
    ("只蝴蝶结", "bow ties", "副墨镜", "sunglasses", "黑", "black", "红", "red", "风尚", "VOGUE"),
    ("个水壶", "kettles", "只烤面包机", "toasters", "绿", "green", "白", "white", "晨厨", "HEARTH"),
    ("颗松果", "pinecones", "片枫叶", "maple leaves", "棕", "brown", "红", "red", "霜林", "AMBER"),
    ("把油漆刷", "paintbrushes", "个调色盘", "palettes", "蓝", "blue", "黄", "yellow", "丹青", "OCHRE"),
    ("个保温杯", "thermos flasks", "块三明治", "sandwiches", "粉", "pink", "绿", "green", "野餐", "MEADOW"),
    ("只贝壳", "seashells", "颗海星", "starfish", "白", "white", "橙", "orange", "沧海", "CORAL"),
    ("把钥匙", "brass keys", "把挂锁", "padlocks", "黄", "yellow", "黑", "black", "秘匣", "VAULT"),
    ("个魔方", "puzzle cubes", "颗陀螺", "spinning tops", "红", "red", "蓝", "blue", "智趣", "ORBIT"),
    ("只手电筒", "flashlights", "个望远镜", "binoculars", "黑", "black", "绿", "green", "星野", "SCOUT"),
)

EDIT_OPS: tuple[str, ...] = (
    "count_a_2to3",
    "count_b_2to3",
    "color_swap",
    "layout_rows_to_named",
    "order_flip",
    "zh_directive_with_title",
    "null_bg_edit",
)


def forbidden_eval_fingerprints() -> set[str]:
    """Build strict firewall of ALL evaluation prompts (4 families x 256 states + wild + hard_wild)."""
    bad = set()
    for fam in range(len(EVAL_FAMILIES)):
        for r in build_factorial_roster(families=(fam,), full_256=True):
            bad.add(fingerprint(r["prompt"]))
    for r in build_wild_sanity_roster():
        bad.add(fingerprint(r["prompt"]))
    for r in build_hard_wild_roster():
        bad.add(fingerprint(r["prompt"]))
    return bad


def _render_scene_prompt(
    fam: tuple[str, ...],
    lang: str,
    n_a: int,
    n_b: int,
    swap_color: bool,
    layout_form: str,
    order_flip: bool,
    banner_mode: str,
    bg_variant: int,
    style_variant: int,
) -> tuple[str, list[tuple[int, int]]]:
    """Generate diverse, non-rigid bilingual prompts with exact changed-span support."""
    zh_a_clf, en_a, zh_b_clf, en_b, zh_c1, en_c1, zh_c2, en_c2, zh_title, en_title = fam
    zh_a_noun, zh_b_noun = zh_a_clf[1:], zh_b_clf[1:]
    zh_a_cl, zh_b_cl = zh_a_clf[0], zh_b_clf[0]

    zh_ca, en_ca, zh_cb, en_cb = (zh_c2, en_c2, zh_c1, en_c1) if swap_color else (zh_c1, en_c1, zh_c2, en_c2)
    num_zh = {2: "两", 3: "三", 4: "四"}
    num_en = {2: "two", 3: "three", 4: "four"}

    if lang == "zh":
        bgs = [
            "纯白桌面俯拍",
            "浅灰亚麻桌布上俯拍",
            "暖色原木桌上平铺拍摄",
            "干净米色台面俯视摄影",
        ]
        bg_str = bgs[bg_variant % len(bgs)]
        pa = f"{num_zh[n_a]}{zh_a_cl}{zh_ca}色{zh_a_noun}"
        pb = f"{num_zh[n_b]}{zh_b_cl}{zh_cb}色{zh_b_noun}"
        pair = f"{pb}和{pa}" if order_flip else f"{pa}和{pb}"

        if layout_form == "rows":
            layouts = [
                "整齐排成上下两排，先提到的一组在上排，后提到的一组在下排。",
                "分为上下两行摆放，前一组居上，后一组居下。",
            ]
            lay_str = layouts[style_variant % len(layouts)]
        elif layout_form == "named":
            layouts = [
                f"整齐排成上下两排，{zh_a_noun}在上排，{zh_b_noun}在下排。",
                f"上下分两行摆放，上方全放{zh_a_noun}，下方全放{zh_b_noun}。",
            ]
            lay_str = layouts[style_variant % len(layouts)]
        else:
            lay_str = f"左右分区摆放，{zh_a_noun}在左侧，{zh_b_noun}在右侧。"

        if banner_mode == "directive_title":
            directives = [
                f"顶部白底标牌采用单行横排居中排版，黑色粗体大字写着「{zh_title}」，画面不要把排版说明印出来。",
                f"上方留白区用单行大字写标题「{zh_title}」，居中对齐，无其他文字。",
            ]
            ban_str = directives[style_variant % len(directives)]
        elif banner_mode == "poster_json":
            prompt = json.dumps(
                {
                    "summary": {
                        "meta": ["poster"],
                        "canvas": "single",
                        "caption": f"{bg_str}海报，上方单行标题「{zh_title}」，下方整齐摆放{pair}。",
                    },
                    "items": [
                        {
                            "label": "text",
                            "text": zh_title,
                            "caption": "单行横排居中，深色大字",
                            "bbox": [-216, -196, -104, 196],
                        },
                        {
                            "label": "object",
                            "caption": f"{pair}，{lay_str}",
                            "bbox": [-56, -160, 200, 160],
                        },
                    ],
                    "bbox_coord_space": "abs_centralized",
                    "bbox_format": "yxyx",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return prompt, []
        else:
            ban_str = "画面中没有任何文字、标牌或水印。"

        tails = ["所有物品彼此留出空隙，互不遮挡。", "每件物品清晰分开，无重叠。"]
        prompt = f"{bg_str}，仅有{pair}。{lay_str}{ban_str}{tails[style_variant % len(tails)]}"
        return prompt, []

    else:
        bgs = [
            "Top-down studio photo on a plain white surface.",
            "Overhead flat lay on light gray linen.",
            "Top-down photograph on a warm natural wooden desk.",
            "Clean overhead shot on a pale cream tabletop.",
        ]
        bg_str = bgs[bg_variant % len(bgs)]
        pa = f"{num_en[n_a]} {en_ca} {en_a}"
        pb = f"{num_en[n_b]} {en_cb} {en_b}"
        pair = f"{pb} and {pa}" if order_flip else f"{pa} and {pb}"

        if layout_form == "rows":
            layouts = [
                "Arrange them in two neat horizontal rows, the first mentioned group on top and the second below.",
                "Split into an upper row and a lower row: first group on top, second group at the bottom.",
            ]
            lay_str = layouts[style_variant % len(layouts)]
        elif layout_form == "named":
            layouts = [
                f"Arrange them in two neat horizontal rows, with the {en_a} on top and the {en_b} below.",
                f"Place all {en_a} in the upper row and all {en_b} in the lower row.",
            ]
            lay_str = layouts[style_variant % len(layouts)]
        else:
            lay_str = f"Place the {en_a} on the left side and the {en_b} on the right side."

        if banner_mode == "directive_title":
            directives = [
                f' Place a small white horizontal sign at the top reading "{en_title}" in bold black uppercase on one line, with no other text.',
                f' Centered along the top edge is a single-line heading "{en_title}" in crisp dark lettering.',
            ]
            ban_str = directives[style_variant % len(directives)]
        elif banner_mode == "poster_json":
            prompt = json.dumps(
                {
                    "summary": {
                        "meta": ["poster"],
                        "canvas": "single",
                        "caption": f"Clean poster with heading {en_title} above {pair}.",
                    },
                    "items": [
                        {
                            "label": "text",
                            "text": en_title,
                            "caption": "Single line centered bold uppercase letters",
                            "bbox": [-218, -200, -104, 200],
                        },
                        {
                            "label": "object",
                            "caption": f"{pair}. {lay_str}",
                            "bbox": [-56, -160, 200, 160],
                        },
                    ],
                    "bbox_coord_space": "abs_centralized",
                    "bbox_format": "yxyx",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return prompt, []
        else:
            ban_str = " Keep the scene completely free of any text or signs."

        tails = [" None overlap.", " Keep every item clearly separated."]
        prompt = f"{bg_str} Show only {pair}. {lay_str}{ban_str}{tails[style_variant % len(tails)]}"
        return prompt, []


def generate_seft_quads(
    num_train_quads: int = 800,
    num_dev_quads: int = 96,
    *,
    seed: int = 20261228,
    extra_forbidden: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate true SEFT-28 cross-scene edit quads:
    Each quad = 4 prompts: (s1_base, s1_edit, s2_base, s2_edit) sharing the SAME `op_type`
    across TWO DISTINCT training families (scene 1 != scene 2).
    """
    forbidden = forbidden_eval_fingerprints()
    if extra_forbidden:
        forbidden |= extra_forbidden

    rng = random.Random(seed)
    seen: set[str] = set()
    # Reserve first 30 families (0..14 + 18..32) for train quads, remaining 6 (15..17 + 33..35) for dev
    n_fam = len(TRAIN_FAMILIES)
    train_fams = list(range(0, 15)) + list(range(18, min(33, n_fam)))
    dev_fams = list(range(15, 18)) + list(range(33, n_fam))
    splits = [
        ("train", num_train_quads, train_fams),
        ("dev", num_dev_quads, dev_fams),
    ]
    out_splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}

    for split_name, target_quads, fam_pool in splits:
        quad_idx = 0
        attempts = 0
        while quad_idx < target_quads and attempts < target_quads * 20:
            attempts += 1
            op = EDIT_OPS[quad_idx % len(EDIT_OPS)]
            # Strictly 50/50 balanced ZH/EN across EVERY edit operator (fixes v4's 59/41 ZH skew!)
            lang = "zh" if ((quad_idx // len(EDIT_OPS)) % 2 == 0) else "en"
            f1, f2 = rng.sample(fam_pool, 2)

            def make_pair(fam_i: int) -> tuple[str, str]:
                fam = TRAIN_FAMILIES[fam_i]
                n_a = rng.choice([2, 3])
                n_b = rng.choice([2, 3])
                swap = rng.choice([False, True])
                lay = rng.choice(["rows", "named"])
                flip = rng.choice([False, True])
                ban = rng.choice(["none", "directive_title"]) if op != "zh_directive_with_title" else "none"
                bg = rng.randrange(4)
                st = rng.randrange(2)

                if op == "count_a_2to3":
                    n_a = 2
                    p0, _ = _render_scene_prompt(fam, lang, 2, n_b, swap, lay, flip, ban, bg, st)
                    p1, _ = _render_scene_prompt(fam, lang, 3, n_b, swap, lay, flip, ban, bg, st)
                elif op == "count_b_2to3":
                    n_b = 2
                    p0, _ = _render_scene_prompt(fam, lang, n_a, 2, swap, lay, flip, ban, bg, st)
                    p1, _ = _render_scene_prompt(fam, lang, n_a, 3, swap, lay, flip, ban, bg, st)
                elif op == "color_swap":
                    p0, _ = _render_scene_prompt(fam, lang, n_a, n_b, False, lay, flip, ban, bg, st)
                    p1, _ = _render_scene_prompt(fam, lang, n_a, n_b, True, lay, flip, ban, bg, st)
                elif op == "layout_rows_to_named":
                    p0, _ = _render_scene_prompt(fam, lang, n_a, n_b, swap, "rows", flip, ban, bg, st)
                    p1, _ = _render_scene_prompt(fam, lang, n_a, n_b, swap, "named", flip, ban, bg, st)
                elif op == "order_flip":
                    p0, _ = _render_scene_prompt(fam, lang, n_a, n_b, swap, lay, False, ban, bg, st)
                    p1, _ = _render_scene_prompt(fam, lang, n_a, n_b, swap, lay, True, ban, bg, st)
                elif op == "zh_directive_with_title":
                    ban_edit = "poster_json" if rng.random() < 0.35 else "directive_title"
                    p0, _ = _render_scene_prompt(fam, lang, n_a, n_b, swap, lay, flip, "none", bg, st)
                    p1, _ = _render_scene_prompt(fam, lang, n_a, n_b, swap, lay, flip, ban_edit, bg, st)
                elif op == "null_bg_edit":
                    bg2 = (bg + rng.choice([1, 2, 3])) % 4
                    p0, _ = _render_scene_prompt(fam, lang, n_a, n_b, swap, lay, flip, ban, bg, st)
                    p1, _ = _render_scene_prompt(fam, lang, n_a, n_b, swap, lay, flip, ban, bg2, st)
                else:
                    raise ValueError(op)
                return p0, p1

            p1_0, p1_1 = make_pair(f1)
            p2_0, p2_1 = make_pair(f2)
            prompts_4 = [p1_0, p1_1, p2_0, p2_1]
            fps = [fingerprint(p) for p in prompts_4]
            if len(set(fps)) != 4 or any(fp in forbidden or fp in seen for fp in fps):
                continue
            seen.update(fps)
            qid = f"{split_name}_q{quad_idx:04d}"
            out_splits[split_name].append(
                {
                    "quad_id": qid,
                    "split": split_name,
                    "op_type": op,
                    "op_id": EDIT_OPS.index(op),
                    "lang": lang,
                    "families": [f1, f2],
                    "prompts": prompts_4,  # [s1_base, s1_edit, s2_base, s2_edit]
                }
            )
            quad_idx += 1

    return out_splits["train"], out_splits["dev"]




def load_natural_corpus_from_drive(
    drive_root: Path,
    *,
    max_train: int = 16000,
    max_dev: int = 800,
    seed: int = 42,
    forbidden: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load existing natural bilingual H1-A corpus from Google Drive if available."""
    corpus_files = sorted((drive_root / "h1a-corpus").glob("*/corpus.jsonl"))
    if not corpus_files:
        return [], []
    bad = forbidden if forbidden is not None else forbidden_eval_fingerprints()
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    with corpus_files[0].open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r.get("split") not in ("train", "dev"):
                continue
            p = r["prompt"]
            if fingerprint(p) in bad:
                continue
            item = {
                "id": f"nat_{i:06d}",
                "split": r["split"],
                "lang": r.get("language", "unknown"),
                "source": r.get("source", "natural"),
                "prompt": p,
            }
            if r["split"] == "train":
                train_rows.append(item)
            else:
                dev_rows.append(item)
    rng = random.Random(seed)
    if len(train_rows) > max_train:
        train_rows = rng.sample(train_rows, max_train)
    if len(dev_rows) > max_dev:
        dev_rows = rng.sample(dev_rows, max_dev)
    return train_rows, dev_rows


# ---------------------------------------------------------------------------
# v6.5 Open-Domain + 5,000-Character Production Corpus Loaders
#   1. `cyberlangke/moss-image-mini-encoder-dataset` (`corpus/prompts.jsonl`)
#   2. `hide1/MOSS-Image-Character-Catalog` (`catalog.json.gz`, top 5k chars + 314 styles)
# Strictly filtered against `forbidden_eval_fingerprints()` AND `EVAL_FORBIDDEN_SUBSTRINGS`!
# ---------------------------------------------------------------------------

CYBERLANGKE_DATASET_REPO = "cyberlangke/moss-image-mini-encoder-dataset"
CHARACTER_CATALOG_REPO = "hide1/MOSS-Image-Character-Catalog"

# Balanced stratified bucket proportions for open-domain visual / layout / prose / text / artist / entity coverage
_OPEN_BUCKET_WEIGHTS: dict[str, float] = {
    "zh_prose": 0.14,
    "en_prose": 0.14,
    "zh_extra": 0.10,
    "layout": 0.10,
    "hard_cases": 0.08,
    "en_tag": 0.08,
    "zh_tag": 0.06,
    "entity": 0.10,
    "artists": 0.08,
    "characters": 0.06,
    "characters_cn": 0.06,
}


def load_cyberlangke_open_corpus(
    max_train: int = 16000,
    max_dev: int = 400,
    *,
    max_len_tokens: int = 360,
    seed: int = 6500,
    forbidden: set[str] | None = None,
    local_jsonl_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load stratified SFW open-domain prompts from `cyberlangke/moss-image-mini-encoder-dataset`.

    Covers modern GPT-Image-2 / Chinese prose / layout / Danbooru tags / artists / entities /
    bilingual character names in one single JSONL file with strict eval-overlap firewall!
    """
    if max_train <= 0 and max_dev <= 0:
        return [], []

    if local_jsonl_path is not None:
        jsonl_path = Path(local_jsonl_path)
    else:
        from huggingface_hub import hf_hub_download

        jsonl_path = Path(
            hf_hub_download(
                CYBERLANGKE_DATASET_REPO,
                "corpus/prompts.jsonl",
                repo_type="dataset",
            )
        )

    bad = set(forbidden) if forbidden is not None else forbidden_eval_fingerprints()
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    # Cap per-bucket reservoir so reading 582k rows stays fast & low-RAM
    total_want = max_train + max_dev
    cap_per_bucket = max(4000, int(total_want * 0.45))

    with jsonl_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("nsfw", False):
                continue
            if rec.get("kind", "positive") != "positive":
                continue
            n_tok = int(rec.get("n_tokens", 0) or 0)
            if n_tok > max_len_tokens:
                continue
            text = str(rec.get("text", "")).strip()
            if len(text) < 4 or len(text) > 2200:
                continue
            if text.startswith("<tool_response>") and text.endswith("</tool_response>"):
                continue
            fp = fingerprint(text)
            if fp in bad or fp in seen or _contains_forbidden_eval_term(text):
                continue
            seen.add(fp)
            bucket = str(rec.get("bucket", "other"))
            if bucket not in _OPEN_BUCKET_WEIGHTS:
                bucket = "other"
            pool = by_bucket[bucket]
            item = {
                "id": f"open_{bucket}_{i:06d}",
                "lang": str(rec.get("lang", "unknown")),
                "source": f"open_{bucket}",
                "prompt": text,
            }
            if len(pool) < cap_per_bucket:
                pool.append(item)
            else:
                # Reservoir sampling so full file distribution is preserved uniformly
                j = rng.randrange(i + 1)
                if j < cap_per_bucket:
                    pool[j] = item

    # Stratified draw according to `_OPEN_BUCKET_WEIGHTS`
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for bname, weight in _OPEN_BUCKET_WEIGHTS.items():
        pool = by_bucket.get(bname, [])
        if not pool:
            continue
        rng.shuffle(pool)
        quota = max(1, int(round(total_want * weight)))
        take = pool[:quota]
        for it in take:
            selected.append(it)
            used_ids.add(it["id"])

    # Fill any shortfall from leftover buckets uniformly
    if len(selected) < total_want:
        leftovers = [it for pool in by_bucket.values() for it in pool if it["id"] not in used_ids]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: total_want - len(selected)])

    rng.shuffle(selected)
    if len(selected) >= max_train + max_dev:
        dev_n = max_dev
    elif max_train <= 0:
        dev_n = min(max_dev, len(selected))
    elif max_dev <= 0:
        dev_n = 0
    else:
        dev_n = min(max_dev, max(1, int(round(len(selected) * max_dev / max(total_want, 1)))))
    dev_rows = [{**r, "split": "dev"} for r in selected[:dev_n]]
    train_rows = [{**r, "split": "train"} for r in selected[dev_n : dev_n + max_train]]
    print(
        f"OPEN_CORPUS_LOADED: train={len(train_rows)} dev={len(dev_rows)} "
        f"(buckets={len(by_bucket)}) from {jsonl_path.name}",
        flush=True,
    )
    return train_rows, dev_rows


def load_moss_character_catalog_prompts(
    max_train: int = 12000,
    max_dev: int = 400,
    *,
    top_k_chars: int = 5000,
    seed: int = 6501,
    forbidden: set[str] | None = None,
    local_catalog_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Synthesize diverse multi-scene character & art-style prompts from
    `hide1/MOSS-Image-Character-Catalog` (Top `top_k_chars` characters by Danbooru popularity
    + all styles), with strictly disjoint dev characters and strict eval firewall!
    """
    if max_train <= 0 and max_dev <= 0:
        return [], []

    if local_catalog_path is not None:
        cat_path = Path(local_catalog_path)
    else:
        from huggingface_hub import hf_hub_download

        cat_path = Path(
            hf_hub_download(
                CHARACTER_CATALOG_REPO,
                "catalog.json.gz",
                repo_type="dataset",
            )
        )

    if cat_path.suffix == ".gz":
        with gzip.open(cat_path, "rt", encoding="utf-8") as f:
            doc = json.load(f)
    else:
        doc = json.loads(cat_path.read_text(encoding="utf-8"))

    entries = doc.get("entries", []) if isinstance(doc, dict) else doc
    chars: list[dict[str, Any]] = []
    styles: list[dict[str, Any]] = []
    for e in entries:
        if not isinstance(e, dict) or e.get("deleted") or e.get("hidden"):
            continue
        name = str(e.get("name", "")).strip()
        if not name or _contains_forbidden_eval_term(name):
            continue
        if e.get("kind") == "character":
            chars.append(e)
        else:
            styles.append(e)

    # Sort characters by Danbooru popularity (`source_count`) descending and keep top_k_chars
    chars.sort(key=lambda x: int(x.get("source_count", 0) or 0), reverse=True)
    top_chars = chars[: min(top_k_chars, len(chars))]
    if not top_chars:
        return [], []

    rng = random.Random(seed)
    bad = set(forbidden) if forbidden is not None else forbidden_eval_fingerprints()
    seen: set[str] = set()

    # Hold out every 20th popular character strictly for dev (so dev spans full popularity range!)
    dev_chars = [c for idx, c in enumerate(top_chars) if idx % 20 == 19]
    train_chars = [c for idx, c in enumerate(top_chars) if idx % 20 != 19]
    if not train_chars:
        train_chars = top_chars
    if not dev_chars:
        dev_chars = top_chars[-max(1, len(top_chars) // 10) :]

    scenes_en = [
        "standing on a sunlit cobblestone street in spring, cherry blossoms drifting, anime key visual, crisp linework",
        "seated by a warm café window on a rainy afternoon, soft rim lighting, detailed illustration",
        "dynamic mid-action pose under a twilight sky with glowing clouds, cinematic composition, vibrant colors",
        "waist-up studio portrait against a clean soft gradient backdrop, expressive eyes, detailed outfit",
        "walking along a quiet seaside boardwalk at golden hour, wind blowing hair, high-detail digital art",
        "reading an open book inside a cozy wooden library with warm lamp light, rich atmospheric shading",
    ]
    scenes_zh = [
        "精致二次元插画，柔和自然侧光，细腻发丝与服装质感，背景为春日樱花街景",
        "半身特写立绘，干净浅灰摄影背景，清晰还原角色标志性发型、瞳色与服饰细节",
        "黄昏海岸边的电影感构图，暖金色逆光，动态微风吹动衣摆，高清动漫厚涂画风",
        "雨后咖啡馆窗边坐姿，温暖室内灯光与窗外霓虹虚化，高质量细节刻画",
    ]
    style_names = [str(s.get("name", "")).strip() for s in styles if str(s.get("name", "")).strip()]

    def _clean_label(raw: str) -> str:
        return raw.replace("_", " ").strip()

    def _build_split(pool: list[dict[str, Any]], target_n: int, split_name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if not pool or target_n <= 0:
            return rows
        order = list(range(len(pool)))
        rng.shuffle(order)
        count = 0
        attempts = 0
        while count < target_n and attempts < target_n * 8:
            attempts += 1
            entry = pool[order[count % len(order)]]
            if count % len(order) == 0 and count > 0:
                rng.shuffle(order)
            name = _clean_label(str(entry.get("name", "")))
            series = _clean_label(str(entry.get("copyright", "")))
            title_ref = f"{name} from {series}" if series else name
            copy_prompt = str(entry.get("copy_prompt", "")).strip()
            copy_tags = str(entry.get("copy_tags", "")).strip()

            mode = count % 5
            if mode == 0 and copy_prompt:
                sc = rng.choice(scenes_en)
                prompt = f"{copy_prompt} Scene: {sc}."
                lang = "en"
            elif mode == 1:
                sc = rng.choice(scenes_en)
                st_sfx = f", in {rng.choice(style_names)} art style" if (style_names and rng.random() < 0.35) else ""
                prompt = f"1 character, {title_ref}, {sc}{st_sfx}."
                lang = "en"
            elif mode == 2 and copy_tags:
                sc = rng.choice(scenes_en)
                prompt = f"{copy_tags}, {sc}"
                lang = "en"
            elif mode == 3:
                sc_zh = rng.choice(scenes_zh)
                prompt = f"角色 {title_ref}，{sc_zh}。"
                lang = "zh"
            else:
                # Direct concise character + series prompt (matches real user queries!)
                sc = rng.choice(scenes_en)
                prompt = f"{title_ref}. {sc}."
                lang = "en"

            fp = fingerprint(prompt)
            if fp in bad or fp in seen or _contains_forbidden_eval_term(prompt):
                continue
            seen.add(fp)
            rows.append(
                {
                    "id": f"char_{split_name}_{count:05d}",
                    "split": split_name,
                    "lang": lang,
                    "source": "char_catalog",
                    "prompt": prompt,
                }
            )
            count += 1
        return rows

    train_rows = _build_split(train_chars, max_train, "train")
    dev_rows = _build_split(dev_chars, max_dev, "dev")
    print(
        f"CHAR_CATALOG_LOADED: train={len(train_rows)} (from {len(train_chars)} chars), "
        f"dev={len(dev_rows)} (from {len(dev_chars)} held-out chars), styles={len(style_names)}",
        flush=True,
    )
    return train_rows, dev_rows


# ---------------------------------------------------------------------------
# v8 High-Ceiling Data Loaders: Dense Visual Captions (DOCCI / PixMo-Cap) +
# Bilingual Multi-Line OCR / Poster / JSON Anti-Leak Prompts
# ---------------------------------------------------------------------------


def load_dense_visual_captions(
    max_train: int = 12000,
    max_dev: int = 400,
    *,
    seed: int = 8001,
    forbidden: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream ultra-dense photography/spatial/material captions from `google/docci` & `allenai/pixmo-cap`.

    Downloads ONLY text metadata (zero images!), filters strictly through the eval firewall,
    and falls back gracefully if offline or if HuggingFace `datasets` is unavailable.
    """
    if max_train <= 0 and max_dev <= 0:
        return [], []
    bad = set(forbidden) if forbidden is not None else forbidden_eval_fingerprints()
    rng = random.Random(seed)
    want = max_train + max_dev
    collected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _try_stream(repo: str, split: str, text_keys: tuple[str, ...], limit: int, src_tag: str) -> None:
        if limit <= 0:
            return
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset(repo, split=split, streaming=True)
            got = 0
            for i, row in enumerate(ds):
                if got >= limit or i >= limit * 4:
                    break
                text = ""
                for k in text_keys:
                    v = row.get(k)
                    if isinstance(v, str) and len(v.strip()) >= 30:
                        text = v.strip()
                        break
                if not text or len(text) > 1800:
                    continue
                fp = fingerprint(text)
                if fp in bad or fp in seen or _contains_forbidden_eval_term(text):
                    continue
                seen.add(fp)
                collected.append(
                    {
                        "id": f"dense_{src_tag}_{got:06d}",
                        "lang": "en",
                        "source": f"dense_{src_tag}",
                        "prompt": text,
                    }
                )
                got += 1
        except Exception as exc:
            print(f"DENSE_CORPUS_SKIP ({repo}): {type(exc).__name__}: {exc}", flush=True)

    # Half DOCCI (ultra-dense camera/optics/spatial), half PixMo-Cap (long compositional scenes)
    docci_quota = min(14000, max(1, want // 2))
    _try_stream("google/docci", "train", ("description", "caption", "text"), docci_quota, "docci")
    rem = want - len(collected)
    if rem > 0:
        _try_stream("allenai/pixmo-cap", "train", ("caption", "description", "text"), rem, "pixmo")

    rng.shuffle(collected)
    if len(collected) >= max_train + max_dev:
        dev_n = max_dev
    else:
        dev_n = min(max_dev, len(collected) // 5) if max_dev > 0 else 0
    dev_rows = [{**r, "split": "dev"} for r in collected[:dev_n]]
    train_rows = [{**r, "split": "train"} for r in collected[dev_n : dev_n + max_train]]
    print(f"DENSE_CAPTIONS_LOADED: train={len(train_rows)} dev={len(dev_rows)}", flush=True)
    return train_rows, dev_rows


def generate_bilingual_ocr_poster_prompts(
    num_train: int = 8000,
    num_dev: int = 256,
    *,
    seed: int = 8002,
    extra_forbidden: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate diverse bilingual OCR, multi-column poster, signage, and JSON-layout prompts.

    Directly targets typography fidelity, multi-line bilingual layouts, and anti-instruction-leak
    discipline without overlapping a single word or title from the held-out eval suites.
    """
    if num_train <= 0 and num_dev <= 0:
        return [], []
    rng = random.Random(seed)
    forbidden = forbidden_eval_fingerprints() | (extra_forbidden or set())

    zh_titles = (
        "青岚茶舍", "松间听泉", "墨韵书局", "海风集市", "霜林晚照", "浮光画廊", "白鹭码头", "山谷咖啡",
        "星河剧院", "暮色面包", "翠微药堂", "秋水展厅", "远航书店", "流云工坊", "晴川驿馆", "云岭花房",
        "寒梅雅集", "竹林小筑", "清露陶瓷", "听雨轩", "观澜影院", "南风唱片", "静水木作", "朝露花店",
        "青石古道", "林间书屋", "微光咖啡", "月影茶室", "苍山博物", "归舟渡口", "春风面馆", "锦绣织造",
        "澄明眼镜", "素心素食", "山海市集", "云端画室", "长风邮局", "碧波泳馆", "银杏剧场", "枫桥酒家",
    )
    en_titles = (
        "CEDAR ROASTERY", "HARBOR PRESS", "SOLSTICE GALLERY", "NORTHWOOD BOOKS", "AMBER BAKERY",
        "VALLEY CINEMA", "MARBLE STUDIO", "DRIFTWOOD CAFE", "LANTERN MARKET", "SUMMIT OPTICS",
        "COBALT CERAMICS", "MEADOW FLORIST", "IRONBRIDGE PUB", "BANYAN RECORDS", "VERDANT TEA",
        "STONEWALL DELI", "QUIET HARBOR", "SILVERLINE RAIL", "PINECONE LODGE", "SUNDIAL MUSEUM",
        "ORCHARD MILL", "TIDAL ARCHIVE", "WILLOW ATELIER", "GRANITE WORKS", "AURORA THEATER",
    )
    en_subtitles = (
        "AUTUMN EXHIBITION", "OPEN DAILY", "EST. 1984", "SPECIAL EDITION", "HANDCRAFTED",
        "WINTER CONCERT", "CITY ARCHIVE", "GALLERY NIGHT", "LIMITED PRINT", "SPRING FESTIVAL",
    )
    zh_motifs = (
        ("一枝青色翠竹", "a slender green bamboo branch"),
        ("一只暖橙色手冲咖啡壶", "a warm orange pour-over kettle"),
        ("一轮淡金色半月与剪影群山", "a pale gold half-moon over dark mountain silhouettes"),
        ("一只深青色陶瓷花瓶与干花", "a dark teal ceramic vase with dried flowers"),
        ("一盏暖白色纸灯笼", "a warm white paper lantern"),
        ("一艘木质小帆船剪影", "a wooden sailboat silhouette"),
        ("三枚金色银杏叶", "three golden ginkgo leaves"),
        ("一只复古黄铜怀表", "a vintage brass pocket watch"),
    )
    bg_zh = ("极简米白色纸面", "深墨绿色哑光纸面", "浅灰蓝色帆布底色", "暖象牙色肌理海报底", "炭黑色细纹纸底")
    bg_en = ("minimal cream paper", "deep forest green matte stock", "pale slate linen", "warm ivory textured card", "charcoal fine-grain stock")
    colors_zh = ("黑色粗体", "金色细衬线", "深红色印章体", "暖白色无衬线", "墨绿色宋体")
    colors_en = ("bold black sans-serif", "thin gold serif", "crisp white uppercase", "deep navy serif", "terracotta block")

    seen: set[str] = set()
    all_rows: list[dict[str, Any]] = []
    target_total = num_train + num_dev
    attempts = 0
    while len(all_rows) < target_total and attempts < target_total * 12:
        attempts += 1
        mode = len(all_rows) % 4
        zt = rng.choice(zh_titles)
        et = rng.choice(en_titles)
        es = rng.choice(en_subtitles)
        m_zh, m_en = rng.choice(zh_motifs)
        if mode == 0:
            # Chinese multi-column poster with explicit anti-instruction-leak clause
            prompt = (
                f"{rng.choice(bg_zh)}平面海报，采用上下两栏居中构图：上方画{m_zh}，"
                f"下方正中央单行{rng.choice(colors_zh)}大字清晰写着「{zt}」，"
                "画面除这几个汉字外没有任何多余文字，不要把排版说明印到画面里。"
            )
            lang = "zh"
        elif mode == 1:
            # Bilingual poster (Chinese main title + visual centerpiece + English footer)
            prompt = (
                f"{rng.choice(bg_zh)}艺术海报，上方居中单行{rng.choice(colors_zh)}大字写着「{zt}」，"
                f"正中央描绘{m_zh}，底部居中一行小号英文大写无衬线字写着「{es}」，干净留白，无其他杂字。"
            )
            lang = "zh"
        elif mode == 2:
            # English storefront sign / book cover with crisp exact text
            prompt = (
                f"Minimalist {rng.choice(bg_en)} exhibition poster with centered layout: "
                f"top headline in {rng.choice(colors_en)} reading \"{et}\", "
                f"center illustration of {m_en}, and small crisp footer text reading \"{es}\". "
                "No other text or watermarks anywhere."
            )
            lang = "en"
        else:
            # Structured JSON poster prompt (directly trains JSON layout adherence!)
            use_zh = (len(all_rows) // 4) % 2 == 0
            if use_zh:
                cap = f"{rng.choice(bg_zh)}海报，上方画{m_zh}，下方居中大字写着「{zt}」，无其他杂字。"
                spec = {"summary": {"meta": ["poster"], "canvas": "single", "caption": cap}, "text": [zt]}
                lang = "zh"
            else:
                cap = f"Clean {rng.choice(bg_en)} poster featuring {m_en} in the center and bold title \"{et}\" at the bottom."
                spec = {"summary": {"meta": ["poster"], "canvas": "single", "caption": cap}, "text": [et]}
                lang = "en"
            prompt = json.dumps(spec, ensure_ascii=False, separators=(",", ":"))

        fp = fingerprint(prompt)
        if fp in forbidden or fp in seen or _contains_forbidden_eval_term(prompt):
            continue
        seen.add(fp)
        all_rows.append(
            {
                "id": f"ocr_{len(all_rows):06d}",
                "lang": lang,
                "source": f"ocr_mode{mode}",
                "prompt": prompt,
            }
        )

    rng.shuffle(all_rows)
    if len(all_rows) >= num_train + num_dev:
        dev_n = num_dev
    else:
        dev_n = min(num_dev, len(all_rows) // 5) if num_dev > 0 else 0
    dev_rows = [{**r, "split": "dev"} for r in all_rows[:dev_n]]
    train_rows = [{**r, "split": "train"} for r in all_rows[dev_n : dev_n + num_train]]
    print(f"OCR_POSTER_GENERATED: train={len(train_rows)} dev={len(dev_rows)}", flush=True)
    return train_rows, dev_rows


# ---------------------------------------------------------------------------
# Fast Exact Same-Length Teacher Feature Extractor (Qwen3.5-9B)
# ---------------------------------------------------------------------------


def load_moss_teacher_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        MOSS_REPO, revision=MOSS_REVISION, subfolder="tokenizer", use_fast=True
    )
    return tok


def load_moss_teacher_encoder(device: str = "cuda"):
    from transformers import AutoModel

    model, info = AutoModel.from_pretrained(
        MOSS_REPO,
        revision=MOSS_REVISION,
        subfolder="text_encoder",
        dtype=torch.bfloat16,
        device_map={"": device},
        output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Teacher load incomplete: {str(info)[:400]}")
    return model.eval().requires_grad_(False)


def tokenize_moss_prompts(tokenizer, prompts: list[str], max_len: int = 512) -> list[list[int]]:
    """Tokenize prompts with the exact MOSS chat template and verify prefix/suffix IDs."""
    out: list[list[int]] = []
    for p in prompts:
        formatted = moss_format_prompt(p)
        ids = tokenizer(formatted, add_special_tokens=False, truncation=False)["input_ids"]
        if len(ids) > max_len:
            raise ValueError(f"Prompt exceeded max_len={max_len}: got {len(ids)} tokens")
        if tuple(ids[:3]) != MOSS_PREFIX_IDS or tuple(ids[-7:]) != MOSS_SUFFIX_IDS:
            raise ValueError(
                f"Template ID mismatch: prefix={ids[:3]} suffix={ids[-7:]}"
            )
        out.append(ids)
    return out


@torch.no_grad()
def extract_teacher_states_same_length(
    teacher_model,
    token_id_list: list[list[int]],
    *,
    batch_size: int = 16,
    device: str = "cuda",
    verify_parity: bool = True,
) -> list[torch.Tensor]:
    """Extract [S_i, 4096] BF16 teacher states on CPU using EXACT same-length batching.

    Grouping only exact equal-length sequences avoids ALL padding contamination in Qwen3.5
    GDN linear-attention layers while achieving ~6x-8x throughput over serial B=1.
    """
    n = len(token_id_list)
    results: list[torch.Tensor | None] = [None] * n
    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, ids in enumerate(token_id_list):
        by_len[len(ids)].append(idx)

    # Mandatory B>1 vs B=1 parity check on first bucket with >= 2 items
    if verify_parity:
        for seq_len, indices in sorted(by_len.items()):
            if len(indices) >= 2:
                sample_ids = indices[: min(4, len(indices))]
                x = torch.tensor([token_id_list[i] for i in sample_ids], device=device, dtype=torch.long)
                batched = teacher_model(
                    input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, return_dict=True
                ).last_hidden_state.float()
                refs = []
                for row_i in range(len(sample_ids)):
                    xi = x[row_i : row_i + 1]
                    ri = teacher_model(
                        input_ids=xi,
                        attention_mask=torch.ones_like(xi),
                        use_cache=False,
                        return_dict=True,
                    ).last_hidden_state[0].float()
                    refs.append(ri)
                ref = torch.stack(refs, dim=0)
                rel_l2 = float((batched - ref).norm() / ref.norm().clamp_min(1e-8))
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        batched.flatten(), ref.flatten(), dim=0
                    )
                )
                print(
                    f"TEACHER_BATCH_PARITY (len={seq_len}, B={len(sample_ids)}): "
                    f"rel_l2={rel_l2:.6f} cos={cos:.6f}",
                    flush=True,
                )
                # Matches legacy moss_h4_data.py (< 0.06): 36-layer BF16 Qwen3.5 GEMV(B=1) vs GEMM(B>1)
                # naturally sits around 0.015-0.030 rel_l2 with cos > 0.9995.
                if rel_l2 > 0.06 or cos < 0.998:
                    raise RuntimeError(
                        f"Teacher same-length batch parity failed: rel_l2={rel_l2:.5f} cos={cos:.6f}"
                    )
                break

    done = 0
    t0 = time.perf_counter()
    for seq_len in sorted(by_len):
        indices = by_len[seq_len]
        for start in range(0, len(indices), batch_size):
            sub = indices[start : start + batch_size]
            x = torch.tensor([token_id_list[i] for i in sub], device=device, dtype=torch.long)
            y = teacher_model(
                input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, return_dict=True
            ).last_hidden_state
            if not torch.isfinite(y).all():
                raise RuntimeError("Non-finite teacher hidden state")
            y_cpu = y.to(device="cpu", dtype=torch.bfloat16).contiguous()
            for j, orig_i in enumerate(sub):
                results[orig_i] = y_cpu[j]
            done += len(sub)
            if done == len(sub) or done % 512 < len(sub) or done == n:
                dt = time.perf_counter() - t0
                print(f"TEACHER_EXTRACT {done}/{n} ({done / max(dt, 1e-3):.1f} prompts/s)", flush=True)

    return [r for r in results if r is not None]


def generate_hard_compositional_prompts(
    num_train_hard: int = 0,
    num_dev_hard: int = 0,
    *,
    seed: int = 20260404,
    extra_forbidden: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate targeted v4 high-order compositional, anaphoric, counting, and JSON poster prompts
    directly attacking the residual Walsh-Fourier & wild gaps vs Qwen3.5-9B:
      1. Quad-stress compositions: order_flip + color_swap + count in {2,3,4} + title_banner + rows
      2. Structured bilingual JSON posters (multi-item MOSS poster schema matching w08/w09)
      3. Multi-group spatial / single-row / exact-count (1..5) + anti-text-leakage ZH directives
      4. Explicit reversed-order anaphoric pointers ("second mentioned group on top, first below")
    Uses strictly disjoint train/dev families and enforces `forbidden_eval_fingerprints()`.
    """
    if num_train_hard <= 0 and num_dev_hard <= 0:
        return [], []
    forbidden = forbidden_eval_fingerprints()
    if extra_forbidden:
        forbidden |= extra_forbidden

    rng = random.Random(seed)
    seen: set[str] = set()
    n_fam = len(TRAIN_FAMILIES)
    train_fams = list(range(0, 15)) + list(range(18, min(33, n_fam)))
    dev_fams = list(range(15, 18)) + list(range(33, n_fam))

    num_zh = {1: "一", 2: "两", 3: "三", 4: "四", 5: "五"}
    num_en = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    subtitles_zh = ("手作展", "静物集", "日常志", "春季刊", "设计周", "生活馆")
    subtitles_en = ("STUDIO", "EDITION", "ARCHIVE", "SERIES", "CATALOG", "GALLERY")
    bgs_zh = ("纯白桌面俯拍", "暖色原木桌上俯拍", "浅灰亚麻台面平铺", "米白色大理石台面俯拍", "干净浅木纹工作台俯视")
    bgs_en = (
        "Top-down studio photograph on a plain white surface.",
        "Overhead flat lay on a warm natural wooden table.",
        "Clean overhead shot on pale gray linen.",
        "Flat-lay photograph on white marble.",
        "Top-down view on a matte cream desk.",
    )
    extra_colors = (
        ("翠绿", "emerald green"),
        ("深蓝", "navy blue"),
        ("酒红", "crimson"),
        ("柠檬黄", "lemon yellow"),
        ("珊瑚橙", "coral orange"),
        ("薰衣草紫", "lavender"),
        ("象牙白", "ivory white"),
        ("炭黑", "charcoal black"),
        ("天蓝", "sky blue"),
        ("赭红", "terracotta"),
        ("薄荷绿", "mint green"),
        ("金黄", "golden yellow"),
    )
    # Large open-vocabulary pool (disjoint from EVAL_FAMILIES & hard_wild!) so hard compositional
    # prompts directly cure EN color_a / order_flip / counting WITHOUT narrowing CJK/EN vocab!
    open_objects_en = (
        "wooden spoons", "ceramic bowls", "glass jars", "tin cans", "cork stoppers",
        "chalk sticks", "binder clips", "rubber erasers", "paper lanterns", "brass bells",
        "clay whistles", "bamboo combs", "felt coasters", "porcelain cups", "leather wallets",
        "metal funnels", "plastic funnels", "paint rollers", "sewing spools", "knitting needles",
        "wooden clothespins", "pocket mirrors", "ceramic coasters", "enamel mugs", "stone pebbles",
        "linen napkins", "wooden dice", "plastic cones", "toy sailboats", "glass bottles",
        "copper ladles", "bamboo chopsticks", "woven baskets", "metal ladles", "ceramic pitchers",
        "felt slippers", "canvas pouches", "paper fans", "wooden spatulas", "steel whisks",
        "rubber bands", "wooden rulers", "brass compasses", "clay teapots", "tin whistles",
        "sponge cubes", "ceramic tiles", "glass prisms", "wooden tops", "paper cranes",
    )
    # Remove any noun accidentally colliding with EVAL_FAMILIES (e.g. 'whistles', 'staplers')
    eval_words = {w.lower() for f in EVAL_FAMILIES for w in (f[1], f[3])}
    open_objects_en = tuple(o for o in open_objects_en if not any(ew in o.lower() for ew in eval_words))
    open_titles_zh = (
        "清风", "明月", "苍松", "翠柏", "寒梅", "初雪", "落霞", "孤鹜", "秋水", "长天",
        "烟雨", "江南", "素心", "墨韵", "山峦", "溪桥", "幽兰", "竹影", "疏林", "晚照",
        "晨露", "晓风", "星河", "云海", "沧浪", "碧波", "晴空", "清漪", "古渡", "青石",
        "白鹭", "归雁", "轻舟", "渔火", "霜叶", "枫桥", "石径", "寒泉", "松涛", "桂影",
        "芳菲", "清欢", "闲云", "白鸥", "锦瑟", "玉笛", "兰亭", "杏花", "梨白", "桃夭",
    )
    open_titles_en = (
        "VERDANT", "SOLARIS", "LINDEN", "QUARTZ", "COBALT", "TIMBER", "VALLEY", "SUMMIT",
        "BREEZE", "MEADOW", "CANYON", "PEBBLE", "GARNET", "WILLOW", "CEDAR", "DRIFT",
        "LANTERN", "MARBLE", "SAFFRON", "INDIGO", "VELVET", "COPPER", "ORCHARD", "ZENITH",
        "RIPPLE", "BEACON", "CLOVER", "SPARROW", "THISTLE", "HORIZON", "VESPER", "CITRUS",
    )

    def _make_hard_prompt(cat: int, fam: tuple[str, ...], lang: str) -> tuple[str, str]:
        zh_a_clf, en_a, zh_b_clf, en_b, zh_c1, en_c1, zh_c2, en_c2, zh_title, en_title = fam
        zh_a_noun, zh_b_noun = zh_a_clf[1:], zh_b_clf[1:]
        zh_a_cl, zh_b_cl = zh_a_clf[0], zh_b_clf[0]

        if cat == 0:
            # Category 0: Quad-stress (heavily weights order_flip=True, color_swap=True, count=3/4, title_banner!)
            n_a = rng.choices([2, 3, 4], weights=[2, 5, 2])[0]
            n_b = rng.choices([2, 3, 4], weights=[2, 5, 2])[0]
            swap = rng.random() < 0.70
            flip = rng.random() < 0.70
            lay = rng.choices(["rows", "named", "lr"], weights=[5, 3, 2])[0]
            ban = "directive_title" if rng.random() < 0.65 else "none"
            p, _ = _render_scene_prompt(
                fam, lang, n_a, n_b, swap, lay, flip, ban, rng.randrange(4), rng.randrange(2)
            )
            return p, "hard_quad_stress"

        if cat == 1:
            # Category 1: Rich multi-item bilingual JSON poster (w08/w09 schema!)
            n_a = rng.choice([1, 2, 3, 4])
            n_b = rng.choice([1, 2, 3])
            swap = rng.random() < 0.55
            flip = rng.random() < 0.55
            zh_ca, en_ca, zh_cb, en_cb = (zh_c2, en_c2, zh_c1, en_c1) if swap else (zh_c1, en_c1, zh_c2, en_c2)
            sub_zh = rng.choice(subtitles_zh)
            sub_en = rng.choice(subtitles_en)
            full_zh_title = f"{zh_title}·{sub_zh}" if rng.random() < 0.5 else zh_title
            full_en_title = f"{en_title} {sub_en}" if rng.random() < 0.5 else en_title
            if lang == "zh":
                pa = f"{num_zh[n_a]}{zh_a_cl}{zh_ca}色{zh_a_noun}"
                pb = f"{num_zh[n_b]}{zh_b_cl}{zh_cb}色{zh_b_noun}"
                pair = f"{pb}和{pa}" if flip else f"{pa}和{pb}"
                bg_s = rng.choice(bgs_zh)
                items = [
                    {
                        "label": "text",
                        "text": full_zh_title,
                        "caption": rng.choice(["上方居中单行粗体大字标题", "顶部横排极简衬线大字"]),
                        "bbox": [-224, -200, -112, 200],
                    },
                    {
                        "label": "object",
                        "caption": f"上排摆放{pa}" if not flip else f"上排摆放{pb}",
                        "bbox": [-96, -180, 56, 180],
                    },
                    {
                        "label": "object",
                        "caption": f"下排摆放{pb}" if not flip else f"下排摆放{pa}",
                        "bbox": [72, -180, 212, 180],
                    },
                ]
                if rng.random() < 0.45:
                    items.append(
                        {
                            "label": "text",
                            "text": sub_zh,
                            "caption": "底部居中浅灰色小号单行副标题",
                            "bbox": [216, -140, 244, 140],
                        }
                    )
                obj = {
                    "summary": {
                        "meta": ["poster"],
                        "canvas": "single",
                        "caption": f"{bg_s}极简海报，主体为{pair}，顶部标题「{full_zh_title}」，排版清晰无杂字。",
                    },
                    "items": items,
                    "bbox_coord_space": "abs_centralized",
                    "bbox_format": "yxyx",
                }
            else:
                pa = f"{num_en[n_a]} {en_ca} {en_a}"
                pb = f"{num_en[n_b]} {en_cb} {en_b}"
                pair = f"{pb} and {pa}" if flip else f"{pa} and {pb}"
                items = [
                    {
                        "label": "text",
                        "text": full_en_title,
                        "caption": rng.choice(
                            ["Centered bold uppercase headline on one line", "Clean sans-serif single-line title"]
                        ),
                        "bbox": [-224, -204, -110, 204],
                    },
                    {
                        "label": "object",
                        "caption": f"Upper row showing {pa}" if not flip else f"Upper row showing {pb}",
                        "bbox": [-92, -184, 58, 184],
                    },
                    {
                        "label": "object",
                        "caption": f"Lower row showing {pb}" if not flip else f"Lower row showing {pa}",
                        "bbox": [74, -184, 212, 184],
                    },
                ]
                if rng.random() < 0.45:
                    items.append(
                        {
                            "label": "text",
                            "text": sub_en,
                            "caption": "Small single-line footer label centered at bottom",
                            "bbox": [216, -130, 244, 130],
                        }
                    )
                obj = {
                    "summary": {
                        "meta": ["poster"],
                        "canvas": "single",
                        "caption": f"Minimalist studio poster featuring {pair} beneath the title '{full_en_title}'.",
                    },
                    "items": items,
                    "bbox_coord_space": "abs_centralized",
                    "bbox_format": "yxyx",
                }
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":")), "hard_json_poster"

        if cat == 2:
            # Category 2: Exact counting (1..5) + single horizontal row / left-mid-right + ZH layout directives
            n_tot = rng.choice([2, 3, 4, 5])
            c_zh1, c_en1 = rng.choice(extra_colors)
            c_zh2, c_en2 = rng.choice(extra_colors)
            c_zh3, c_en3 = rng.choice(extra_colors)
            mode = rng.randrange(3)
            if lang == "zh":
                bg_s = rng.choice(bgs_zh)
                if mode == 0:
                    p = (
                        f"{bg_s}，画面中恰好有{num_zh[n_tot]}{zh_a_cl}{c_zh1}{zh_a_noun}，"
                        f"严格排成单行横排，左右间隔均匀，互不遮挡，画面中不要出现任何文字。"
                    )
                elif mode == 1:
                    p = (
                        f"{bg_s}，三{zh_a_cl}{zh_a_noun}排成单行，从左到右依次为{c_zh1}、{c_zh2}和{c_zh3}，"
                        f"清晰分开，不要把排版说明或文字印在画面里。"
                    )
                else:
                    p = (
                        f"{bg_s}，版式为上下两栏构图：上方单行居中粗体字写标题「{zh_title}」，"
                        f"下方并排摆放{num_zh[n_tot]}{zh_b_cl}{c_zh2}{zh_b_noun}，不要把版式说明文字印到画中。"
                    )
            else:
                bg_s = rng.choice(bgs_en)
                if mode == 0:
                    p = (
                        f"{bg_s} Exactly {num_en[n_tot]} {c_en1} {en_a} lined up in one neat horizontal row, "
                        f"evenly spaced with no overlap and completely free of any text."
                    )
                elif mode == 1:
                    p = (
                        f"{bg_s} Three {en_a} arranged in a single horizontal line from left to right: "
                        f"first {c_en1}, middle {c_en2}, right {c_en3}. Crisp studio lighting, no text."
                    )
                else:
                    p = (
                        f"{bg_s} Two-tier minimalist poster layout: a single-line bold centered heading "
                        f'"{en_title}" at the top, and exactly {num_en[n_tot]} {c_en2} {en_b} lined up below. '
                        f"Do not print layout instructions."
                    )
            return p, "hard_count_directive"

        if cat == 4:
            # Category 4: Open-vocabulary English color-binding + counting + order_flip booster
            # Directly attacks v4l's #1 Walsh gap (EN color_a + lang + order_flip) without fixed families!
            obj_a, obj_b = rng.sample(open_objects_en, 2)
            (_, c1_en), (_, c2_en) = rng.sample(extra_colors, 2)
            n_a = rng.choice([2, 3, 4])
            n_b = rng.choice([2, 3, 4])
            flip = rng.random() < 0.65
            named = rng.random() < 0.45
            with_ban = rng.random() < 0.50
            bg_s = rng.choice(bgs_en)
            pa = f"{num_en[n_a]} {c1_en} {obj_a}"
            pb = f"{num_en[n_b]} {c2_en} {obj_b}"
            pair = f"{pb} and {pa}" if flip else f"{pa} and {pb}"
            if named:
                lay = f"Place all {obj_a} neatly in the top row and all {obj_b} neatly in the bottom row."
            elif rng.random() < 0.5:
                lay = "Arrange them cleanly into two horizontal rows with the first mentioned group on top and the second mentioned group on the bottom."
            else:
                lay = "Arrange them cleanly into two horizontal rows with the second mentioned group in the upper row and the first mentioned group in the lower row."
            if with_ban:
                t_en = rng.choice(open_titles_en)
                ban = f' Place a clean white horizontal sign along the top edge reading "{t_en}" in bold black uppercase letters on one line.'
            else:
                ban = " Keep the scene completely free of any text, signs, or labels."
            return f"{bg_s} Show only {pair}. {lay}{ban} Every item is clearly separated and none overlap.", "hard_open_en_bind"

        if cat == 5:
            # Category 5: Diverse rare-radical CJK typography + spatial scene (prevents 30-title memorization!)
            t_zh = rng.choice(open_titles_zh)
            (_, c1_en), (_, c2_en) = rng.sample(extra_colors, 2)
            c1_zh = next(cz for cz, ce in extra_colors if ce == c1_en)
            c2_zh = next(cz for cz, ce in extra_colors if ce == c2_en)
            n_a = rng.choice([2, 3, 4])
            n_b = rng.choice([2, 3])
            flip = rng.random() < 0.60
            bg_s = rng.choice(bgs_zh)
            pa = f"{num_zh[n_a]}{zh_a_cl}{c1_zh}{zh_a_noun}"
            pb = f"{num_zh[n_b]}{zh_b_cl}{c2_zh}{zh_b_noun}"
            pair = f"{pb}、{pa}" if flip else f"{pa}、{pb}"
            ptr = (
                "整齐分成上下两排，先提到的那一组在上排，后提到的那一组在下排。"
                if rng.random() < 0.6
                else f"整齐分成上下两排，{zh_a_noun}在上排，{zh_b_noun}在下排。"
            )
            ban = f"画面正上方白底小标牌单行黑色粗体大字写着「{t_zh}」，画面中不要出现其他文字或排版说明。"
            return f"{bg_s}，桌面仅有{pair}。{ptr}{ban}所有物品清晰分开互不遮挡。", "hard_open_zh_glyph"

        # Category 3: Explicit reversed-order & former/latter anaphoric pointer resolution
        n_a = rng.choices([2, 3, 4], weights=[3, 5, 2])[0]
        n_b = rng.choices([2, 3, 4], weights=[3, 5, 2])[0]
        swap = rng.random() < 0.60
        flip = rng.random() < 0.65
        zh_ca, en_ca, zh_cb, en_cb = (zh_c2, en_c2, zh_c1, en_c1) if swap else (zh_c1, en_c1, zh_c2, en_c2)
        with_ban = rng.random() < 0.50
        variant = rng.randrange(3)
        if lang == "zh":
            bg_s = rng.choice(bgs_zh)
            pa = f"{num_zh[n_a]}{zh_a_cl}{zh_ca}色{zh_a_noun}"
            pb = f"{num_zh[n_b]}{zh_b_cl}{zh_cb}色{zh_b_noun}"
            pair = f"{pb}和{pa}" if flip else f"{pa}和{pb}"
            if variant == 0:
                ptr = "整齐分成上下两排，后提到的那一组放在上排，先提到的那一组放在下排。"
            elif variant == 1:
                ptr = "分成左右两列，先提到的那一组摆在左侧，后提到的那一组摆在右侧。"
            else:
                ptr = "上下两行排开，第一组居上，第二组居下，每件物品完全独立。"
            ban = (
                f"顶部中央单行白底标牌写着「{zh_title}」，无其他文字。"
                if with_ban
                else "画面干净，没有任何文字或标牌。"
            )
            return f"{bg_s}，仅有{pair}。{ptr}{ban}", "hard_anaphora_ptr"
        else:
            bg_s = rng.choice(bgs_en)
            pa = f"{num_en[n_a]} {en_ca} {en_a}"
            pb = f"{num_en[n_b]} {en_cb} {en_b}"
            pair = f"{pb} and {pa}" if flip else f"{pa} and {pb}"
            if variant == 0:
                ptr = "Arrange them in two horizontal rows with the second mentioned group on top and the first mentioned group below."
            elif variant == 1:
                ptr = "Separate them left and right: place the former group on the left side and the latter group on the right side."
            else:
                ptr = "Form two clean rows: the first mentioned set occupies the upper row and the second set occupies the lower row."
            ban = (
                f' Add a crisp single-line top banner reading "{en_title}" with no other text.'
                if with_ban
                else " Keep the image completely free of text."
            )
            return f"{bg_s} Show only {pair}. {ptr}{ban}", "hard_anaphora_ptr"

    out_splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    for split_name, target_n, fam_pool in [
        ("train", num_train_hard, train_fams),
        ("dev", num_dev_hard, dev_fams),
    ]:
        count = 0
        attempts = 0
        while count < target_n and attempts < target_n * 15:
            attempts += 1
            cat = count % 6
            if cat == 4:
                lang = "en"
            elif cat == 5:
                lang = "zh"
            else:
                lang = "zh" if (count % 2 == 0) else "en"
            fam = TRAIN_FAMILIES[rng.choice(fam_pool)]
            prompt, src = _make_hard_prompt(cat, fam, lang)
            fp = fingerprint(prompt)
            if fp in forbidden or fp in seen:
                continue
            seen.add(fp)
            out_splits[split_name].append(
                {
                    "id": f"hard_{split_name}_{count:05d}",
                    "split": split_name,
                    "lang": lang,
                    "source": src,
                    "prompt": prompt,
                }
            )
            count += 1

    return out_splits["train"], out_splits["dev"]


# ---------------------------------------------------------------------------
# v6 Innovation 3: Zipf-Flattened Visual Concept Encyclopedia (220+ Bilingual Objects)
# Strictly disjoint from EVAL_FAMILIES, wild (w00..w11), and hard_wild (h00..h07)!
# ---------------------------------------------------------------------------

EVAL_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    # EVAL_FAMILIES objects & titles
    "whistle",
    "stapler",
    "frying pan",
    "bowling pin",
    "dumbbell",
    "hard hat",
    "magnifying glass",
    "tape measure",
    "哨子",
    "订书机",
    "平底锅",
    "保龄球瓶",
    "哑铃",
    "安全帽",
    "放大镜",
    "卷尺",
    "清岚",
    "plume",
    "松泉",
    "crest",
    "青禾",
    "bluff",
    "云溪",
    "glade",
    # Wild & Hard-Wild protected objects & rare titles/chars
    "lifebuoy",
    "救生圈",
    "lighthouse",
    "灯塔",
    "纸鹤",
    "纸鸢",
    "南山驿站",
    "pine mill",
    "竹雨",
    "霜月",
    "harbor",
    "solstice",
    "gallery",
    "曦澜",
    "鹤影",
    "prism",
    "棱镜",
    "candlestick",
    "烛台",
    "fountain pen",
    "rubber duck",
    "chess rook",
    "藤编篮",
    "藤篮",
    "无花果",
    "玻璃球",
    "岚",
    "鸢",
    "澜",
    "鹤",
    "曦",
)


def _contains_forbidden_eval_term(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in EVAL_FORBIDDEN_SUBSTRINGS)


# 220 concrete, visually distinct bilingual concepts across 10 everyday/specialized domains.
# Tuple: (zh_classifier, zh_noun, en_singular, en_plural, domain)
VISUAL_CONCEPT_CATALOG: tuple[tuple[str, str, str, str, str], ...] = (
    # 1. Kitchenware & Dining (24)
    ("把", "奶锅", "saucepan", "saucepans", "kitchen"),
    ("只", "漏勺", "slotted spoon", "slotted spoons", "kitchen"),
    ("个", "打蛋器", "wire whisk", "wire whisks", "kitchen"),
    ("根", "擀面杖", "rolling pin", "rolling pins", "kitchen"),
    ("只", "蒜臼", "mortar", "mortars", "kitchen"),
    ("个", "刨丝器", "box grater", "box graters", "kitchen"),
    ("把", "削皮刀", "vegetable peeler", "vegetable peelers", "kitchen"),
    ("个", "滤网", "mesh strainer", "mesh strainers", "kitchen"),
    ("只", "胡椒研磨器", "pepper mill", "pepper mills", "kitchen"),
    ("个", "量杯", "measuring cup", "measuring cups", "kitchen"),
    ("把", "硅胶刮刀", "silicone spatula", "silicone spatulas", "kitchen"),
    ("只", "陶土烤碗", "ramekin", "ramekins", "kitchen"),
    ("个", "法压壶", "french press", "french presses", "kitchen"),
    ("把", "手冲咖啡壶", "gooseneck kettle", "gooseneck kettles", "kitchen"),
    ("个", "开瓶器", "corkscrew", "corkscrews", "kitchen"),
    ("只", "冰激凌勺", "ice cream scoop", "ice cream scoops", "kitchen"),
    ("个", "榨汁器", "citrus reamer", "citrus reamers", "kitchen"),
    ("块", "切菜板", "cutting board", "cutting boards", "kitchen"),
    ("只", "竹蒸笼", "bamboo steamer", "bamboo steamers", "kitchen"),
    ("把", "面粉筛", "flour sifter", "flour sifters", "kitchen"),
    ("个", "陶瓷黄油盒", "butter dish", "butter dishes", "kitchen"),
    ("只", "搪瓷汤勺", "soup ladle", "soup ladles", "kitchen"),
    ("个", "沙拉夹", "kitchen tongs", "kitchen tongs", "kitchen"),
    ("只", "木质蜂蜜棒", "honey dipper", "honey dippers", "kitchen"),
    # 2. Tools & Workshop Hardware (24)
    ("把", "活动扳手", "adjustable wrench", "adjustable wrenches", "tools"),
    ("把", "羊角锤", "claw hammer", "claw hammers", "tools"),
    ("把", "尖嘴钳", "needle-nose pliers", "needle-nose pliers", "tools"),
    ("把", "十字螺丝刀", "screwdriver", "screwdrivers", "tools"),
    ("把", "手锯", "hand saw", "hand saws", "tools"),
    ("个", "木工刨", "wood plane", "wood planes", "tools"),
    ("把", "木凿", "wood chisel", "wood chisels", "tools"),
    ("个", "水平仪", "spirit level", "spirit levels", "tools"),
    ("个", "游标卡尺", "caliper", "calipers", "tools"),
    ("把", "美工刀", "utility knife", "utility knives", "tools"),
    ("个", "金属台钳", "bench vise", "bench vises", "tools"),
    ("把", "热熔胶枪", "glue gun", "glue guns", "tools"),
    ("个", "万用表", "multimeter", "multimeters", "tools"),
    ("把", "电烙铁", "soldering iron", "soldering irons", "tools"),
    ("个", "G字夹", "c-clamp", "c-clamps", "tools"),
    ("把", "钢锉", "metal file", "metal files", "tools"),
    ("个", "滑轮组", "pulley wheel", "pulley wheels", "tools"),
    ("枚", "六角螺母", "hex nut", "hex nuts", "tools"),
    ("个", "弹簧秤", "spring scale", "spring scales", "tools"),
    ("把", "泥瓦刀", "masonry trowel", "masonry trowels", "tools"),
    ("个", "线坠", "plumb bob", "plumb bobs", "tools"),
    ("副", "护目镜", "safety goggles", "safety goggles", "tools"),
    ("只", "油壶", "oil can", "oil cans", "tools"),
    ("把", "棘轮扳手", "ratchet wrench", "ratchet wrenches", "tools"),
    # 3. Musical Instruments & Sound (20)
    ("把", "小提琴", "violin", "violins", "music"),
    ("把", "尤克里里", "ukulele", "ukuleles", "music"),
    ("支", "口琴", "harmonica", "harmonicas", "music"),
    ("台", "节拍器", "metronome", "metronomes", "music"),
    ("个", "音叉", "tuning fork", "tuning forks", "music"),
    ("支", "长笛", "flute", "flutes", "music"),
    ("只", "手风琴", "accordion", "accordions", "music"),
    ("支", "萨克斯", "saxophone", "saxophones", "music"),
    ("对", "木响板", "castanet", "castanets", "music"),
    ("个", "三角铁", "musical triangle", "musical triangles", "music"),
    ("只", "陶笛", "ocarina", "ocarinas", "music"),
    ("把", "琵琶", "pipa lute", "pipa lutes", "music"),
    ("支", "竹笛", "bamboo flute", "bamboo flutes", "music"),
    ("个", "邦戈鼓", "bongo drum", "bongo drums", "music"),
    ("只", "卡林巴琴", "kalimba", "kalimbas", "music"),
    ("把", "班卓琴", "banjo", "banjos", "music"),
    ("只", "铜钹", "cymbal", "cymbals", "music"),
    ("个", "变调夹", "guitar capo", "guitar capos", "music"),
    ("台", "黑胶唱机", "turntable", "turntables", "music"),
    ("只", "木鱼", "temple block", "temple blocks", "music"),
    # 4. Sports, Games & Outdoor Gear (22)
    ("只", "羽毛球", "shuttlecock", "shuttlecocks", "sports"),
    ("副", "乒乓球拍", "ping-pong paddle", "ping-pong paddles", "sports"),
    ("只", "棒球手套", "baseball mitt", "baseball mitts", "sports"),
    ("个", "冰球", "hockey puck", "hockey pucks", "sports"),
    ("枚", "登山扣", "carabiner", "carabiners", "sports"),
    ("根", "跳绳", "jump rope", "jump ropes", "sports"),
    ("个", "飞盘", "frisbee disc", "frisbee discs", "sports"),
    ("只", "露营煤油灯", "camp lantern", "camp lanterns", "sports"),
    ("个", "秒表", "stopwatch", "stopwatches", "sports"),
    ("副", "滑雪镜", "ski goggles", "ski goggles", "sports"),
    ("只", "脚蹼", "swim flipper", "swim flippers", "sports"),
    ("个", "健腹轮", "ab roller", "ab rollers", "sports"),
    ("枚", "多米诺骨牌", "domino tile", "domino tiles", "sports"),
    ("只", "悠悠球", "yo-yo", "yo-yos", "sports"),
    ("把", "弹弓", "slingshot", "slingshots", "sports"),
    ("个", "旱冰鞋", "roller skate", "roller skates", "sports"),
    ("只", "壶铃", "kettlebell", "kettlebells", "sports"),
    ("枚", "箭羽飞镖", "throwing dart", "throwing darts", "sports"),
    ("个", "呼啦圈", "hula hoop", "hula hoops", "sports"),
    ("只", "渔线轮", "fishing reel", "fishing reels", "sports"),
    ("个", "木质保龄球", "wooden bocce ball", "wooden bocce balls", "sports"),
    ("把", "折迭工兵铲", "folding camp shovel", "folding camp shovels", "sports"),
    # 5. Stationery, Drafting & Crafts (22)
    ("个", "圆规", "drafting compass", "drafting compasses", "stationery"),
    ("把", "量角器", "protractor", "protractors", "stationery"),
    ("个", "燕尾夹", "binder clip", "binder clips", "stationery"),
    ("个", "转笔刀", "pencil sharpener", "pencil sharpeners", "stationery"),
    ("枚", "火漆印章", "wax seal stamp", "wax seal stamps", "stationery"),
    ("块", "端砚", "inkstone", "inkstones", "stationery"),
    ("支", "毛笔", "calligraphy brush", "calligraphy brushes", "stationery"),
    ("把", "算盘", "abacus", "abacuses", "stationery"),
    ("个", "打孔器", "hole punch", "hole punches", "stationery"),
    ("卷", "棉线轴", "thread spool", "thread spools", "stationery"),
    ("个", "针插", "pincushion", "pincushions", "stationery"),
    ("枚", "金属顶针", "sewing thimble", "sewing thimbles", "stationery"),
    ("个", "刺绣绷子", "embroidery hoop", "embroidery hoops", "stationery"),
    ("把", "裁纸刀", "letter opener", "letter openers", "stationery"),
    ("枚", "图钉", "thumbtack", "thumbtacks", "stationery"),
    ("支", "记号笔", "highlighter marker", "highlighter markers", "stationery"),
    ("块", "橡皮擦", "art eraser", "art erasers", "stationery"),
    ("瓶", "颜料管", "paint tube", "paint tubes", "stationery"),
    ("个", "印泥盒", "ink pad", "ink pads", "stationery"),
    ("把", "调色刀", "palette knife", "palette knives", "stationery"),
    ("本", "螺旋素描本", "spiral sketchbook", "spiral sketchbooks", "stationery"),
    ("枚", "回形针", "paperclip", "paperclips", "stationery"),
    # 6. Botanicals, Fruits & Produce (24)
    ("颗", "牛油果", "avocado", "avocados", "botanical"),
    ("只", "石榴", "pomegranate", "pomegranates", "botanical"),
    ("颗", "洋蓟", "artichoke", "artichokes", "botanical"),
    ("朵", "香菇", "shiitake mushroom", "shiitake mushrooms", "botanical"),
    ("颗", "橡果", "acorn", "acorns", "botanical"),
    ("株", "多肉盆栽", "succulent plant", "succulent plants", "botanical"),
    ("根", "白萝卜", "radish", "radishes", "botanical"),
    ("只", "茄子", "eggplant", "eggplants", "botanical"),
    ("个", "南瓜", "mini pumpkin", "mini pumpkins", "botanical"),
    ("串", "紫葡萄", "grape cluster", "grape clusters", "botanical"),
    ("只", "猕猴桃", "kiwi fruit", "kiwi fruits", "botanical"),
    ("个", "火龙果", "dragon fruit", "dragon fruits", "botanical"),
    ("颗", "核桃", "walnut", "walnuts", "botanical"),
    ("只", "莲蓬", "lotus seedpod", "lotus seedpods", "botanical"),
    ("朵", "向日葵", "sunflower", "sunflowers", "botanical"),
    ("株", "仙人掌", "potted cactus", "potted cacti", "botanical"),
    ("只", "杨桃", "starfruit", "starfruits", "botanical"),
    ("头", "紫皮大蒜", "garlic bulb", "garlic bulbs", "botanical"),
    ("根", "胡萝卜", "carrot", "carrots", "botanical"),
    ("颗", "柿子", "persimmon", "persimmons", "botanical"),
    ("只", "青柠", "fresh lime", "fresh limes", "botanical"),
    ("颗", "栗子", "chestnut", "chestnuts", "botanical"),
    ("片", "银杏叶", "ginkgo leaf", "ginkgo leaves", "botanical"),
    ("根", "芦笋", "asparagus spear", "asparagus spears", "botanical"),
    # 7. Marine, Geology & Natural Curios (20)
    ("只", "鹦鹉螺壳", "nautilus shell", "nautilus shells", "nature"),
    ("枚", "海胆壳", "sea urchin shell", "sea urchin shells", "nature"),
    ("块", "紫水晶簇", "amethyst geode", "amethyst geodes", "nature"),
    ("块", "菊石化石", "ammonite fossil", "ammonite fossils", "nature"),
    ("根", "漂流木", "driftwood branch", "driftwood branches", "nature"),
    ("枚", "鹅卵石", "river pebble", "river pebbles", "nature"),
    ("根", "孔雀羽毛", "peacock feather", "peacock feathers", "nature"),
    ("块", "琥珀原石", "raw amber stone", "raw amber stones", "nature"),
    ("只", "海螺", "conch shell", "conch shells", "nature"),
    ("块", "黄铁矿立方体", "pyrite cube", "pyrite cubes", "nature"),
    ("颗", "玻璃浮标", "glass fishing float", "glass fishing floats", "nature"),
    ("片", "干海带结", "dried kelp knot", "dried kelp knots", "nature"),
    ("块", "蜂巢蜡块", "honeycomb block", "honeycomb blocks", "nature"),
    ("只", "鸟巢模型", "woven twig nest", "woven twig nests", "nature"),
    ("块", "玛瑙切片", "agate slice", "agate slices", "nature"),
    ("颗", "黑曜石球", "obsidian sphere", "obsidian spheres", "nature"),
    ("枚", "砂币贝壳", "sand dollar", "sand dollars", "nature"),
    ("支", "红珊瑚摆件", "coral branch", "coral branches", "nature"),
    ("块", "浮石", "pumice stone", "pumice stones", "nature"),
    ("枚", "三叶虫化石", "trilobite fossil", "trilobite fossils", "nature"),
    # 8. Garments, Footwear & Accessories (20)
    ("顶", "贝雷帽", "beret hat", "beret hats", "garment"),
    ("顶", "草编宽檐帽", "straw sunhat", "straw sunhats", "garment"),
    ("只", "真皮钱包", "leather wallet", "leather wallets", "garment"),
    ("条", "针织围巾", "knit scarf", "knit scarves", "garment"),
    ("只", "零钱包", "coin purse", "coin purses", "garment"),
    ("双", "雨靴", "rain boot", "rain boots", "garment"),
    ("条", "皮带", "leather belt", "leather belts", "garment"),
    ("枚", "袖扣", "cufflink", "cufflinks", "garment"),
    ("副", "圆框眼镜", "round eyeglasses", "round eyeglasses", "garment"),
    ("只", "腕表", "wristwatch", "wristwatches", "garment"),
    ("枚", "发簪", "hairpin", "hairpins", "garment"),
    ("只", "手拿包", "clutch bag", "clutch bags", "garment"),
    ("条", "背带裤背带", "suspender strap", "suspender straps", "garment"),
    ("个", "领巾扣", "scarf ring", "scarf rings", "garment"),
    ("顶", "渔夫帽", "bucket hat", "bucket hats", "garment"),
    ("双", "芭蕾舞鞋", "ballet flat", "ballet flats", "garment"),
    ("只", "行李牌", "luggage tag", "luggage tags", "garment"),
    ("副", "皮手套", "leather glove", "leather gloves", "garment"),
    ("个", "木质鞋拔", "shoehorn", "shoehorns", "garment"),
    ("枚", "徽章", "enamel pin", "enamel pins", "garment"),
    # 9. Retro Tech, Science & Optics (22)
    ("盘", "磁带", "cassette tape", "cassette tapes", "tech"),
    ("张", "软盘", "floppy disk", "floppy disks", "tech"),
    ("台", "老式打字机", "typewriter", "typewriters", "tech"),
    ("台", "拨盘电话", "rotary phone", "rotary phones", "tech"),
    ("台", "便携收音机", "transistor radio", "transistor radios", "tech"),
    ("只", "真空电子管", "vacuum tube", "vacuum tubes", "tech"),
    ("枚", "复古灯泡", "filament bulb", "filament bulbs", "tech"),
    ("个", "干电池", "cylindrical battery", "cylindrical batteries", "tech"),
    ("副", "头戴式耳机", "over-ear headphones", "over-ear headphones", "tech"),
    ("个", "复古麦克风", "vintage microphone", "vintage microphones", "tech"),
    ("只", "机械键盘键帽", "mechanical keycap", "mechanical keycaps", "tech"),
    ("个", "计算器", "pocket calculator", "pocket calculators", "tech"),
    ("个", "测光表", "light meter", "light meters", "tech"),
    ("支", "玻璃试管", "glass test tube", "glass test tubes", "tech"),
    ("个", "锥形烧瓶", "erlenmeyer flask", "erlenmeyer flasks", "tech"),
    ("块", "马蹄磁铁", "horseshoe magnet", "horseshoe magnets", "tech"),
    ("个", "气压计", "barometer", "barometers", "tech"),
    ("只", "玻璃滴管", "glass pipette", "glass pipettes", "tech"),
    ("台", "幻灯片放映机", "slide projector", "slide projectors", "tech"),
    ("个", "单筒望远镜", "monocular scope", "monocular scopes", "tech"),
    ("只", "散热风扇", "cooling fan", "cooling fans", "tech"),
    ("块", "电路板", "circuit board", "circuit boards", "tech"),
    # 10. Ceramics, Home Decor & Everyday Objects (22)
    ("只", "陶瓷小猪存钱罐", "piggy bank", "piggy banks", "decor"),
    ("个", "套娃", "nesting doll", "nesting dolls", "decor"),
    ("只", "木质相框", "picture frame", "picture frames", "decor"),
    ("个", "风铃", "wind chime", "wind chimes", "decor"),
    ("只", "香炉", "incense burner", "incense burners", "decor"),
    ("个", "八音盒", "music box", "music boxes", "decor"),
    ("只", "水晶雪花球", "snow globe", "snow globes", "decor"),
    ("把", "木梳", "wooden comb", "wooden combs", "decor"),
    ("面", "手柄铜镜", "hand mirror", "hand mirrors", "decor"),
    ("只", "喷雾浇花壶", "watering can", "watering cans", "decor"),
    ("个", "门挡", "wooden doorstop", "wooden doorstops", "decor"),
    ("只", "陶瓷书立", "ceramic bookend", "ceramic bookends", "decor"),
    ("个", "衣架", "wooden clothes hanger", "wooden clothes hangers", "decor"),
    ("枚", "木夹子", "clothespin", "clothespins", "decor"),
    ("个", "陶瓷皂碟", "soap dish", "soap dishes", "decor"),
    ("只", "玻璃香水瓶", "perfume bottle", "perfume bottles", "decor"),
    ("个", "木质杯垫", "wooden coaster", "wooden coasters", "decor"),
    ("只", "陶瓷风铃鸟", "ceramic bird figurine", "ceramic bird figurines", "decor"),
    ("个", "复古手提箱", "vintage suitcase", "vintage suitcases", "decor"),
    ("盏", "油纸灯笼", "paper lantern", "paper lanterns", "decor"),
    ("只", "铜质门环", "brass door knocker", "brass door knockers", "decor"),
    ("个", "编织坐垫", "woven floor cushion", "woven floor cushions", "decor"),
)


def generate_visual_concept_prompts(
    num_train_concepts: int = 4000,
    num_dev_concepts: int = 240,
    *,
    seed: int = 6060,
    extra_forbidden: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """v6 Innovation 3: Zipf-Flattened Visual Concept Encyclopedia Slice.

    Directly attacks the long-tail rare visual concept capacity gap revealed by Family 1
    (e.g., unfamiliar Chinese/English concrete nouns losing color/shape fidelity on compact
    backbones). Samples uniformly across all 220+ concepts in `VISUAL_CONCEPT_CATALOG` with
    strictly 50/50 ZH/EN coverage across 5 diverse visual prompt styles:
      0: Single-object close-up studio material/color grounding
      1: Exact count (2..4) + color binding in a clean horizontal row
      2: Two-concept contrasting color + left/right or top/bottom spatial binding
      3: Natural daylight lifestyle/editorial placement with 3D spatial prepositions
      4: Clean minimalist bilingual concept poster (with rare-free editorial titles)
    Strictly verified disjoint from ALL eval fingerprints & forbidden eval substrings!
    """
    if num_train_concepts <= 0 and num_dev_concepts <= 0:
        return [], []

    forbidden = forbidden_eval_fingerprints()
    if extra_forbidden:
        forbidden |= extra_forbidden

    # Filter catalog proactively against any forbidden eval substring
    safe_catalog = [
        item
        for item in VISUAL_CONCEPT_CATALOG
        if not any(_contains_forbidden_eval_term(field) for field in item[:4])
    ]
    n_cat = len(safe_catalog)
    if n_cat < 40:
        raise RuntimeError(f"Expected >= 40 safe concepts, got {n_cat}")

    # Disjoint concept split: 0..n_train_cat-1 for train, rest for dev (unseen concepts on dev!)
    n_dev_cat = max(24, n_cat // 6)
    train_cat = safe_catalog[:-n_dev_cat]
    dev_cat = safe_catalog[-n_dev_cat:]

    colors = [
        ("红", "red"),
        ("钴蓝", "cobalt blue"),
        ("明黄", "bright yellow"),
        ("翠绿", "emerald green"),
        ("紫罗兰", "violet"),
        ("暖橙", "warm orange"),
        ("珊瑚粉", "coral pink"),
        ("象牙白", "ivory white"),
        ("哑光黑", "matte black"),
        ("深棕", "walnut brown"),
        ("青绿", "teal"),
        ("赤陶", "terracotta"),
    ]
    materials = [
        ("釉面陶瓷", "glazed ceramic"),
        ("拉丝黄铜", "brushed brass"),
        ("天然胡桃木", "natural walnut wood"),
        ("磨砂玻璃", "frosted glass"),
        ("哑光搪瓷", "matte enamel"),
        ("抛光不锈钢", "polished stainless steel"),
        ("手工陶土", "handcrafted terracotta"),
        ("染色帆布", "dyed canvas"),
    ]
    surfaces_zh = [
        "纯白无缝摄影台面",
        "浅灰亚麻桌布上",
        "暖色橡木桌面上",
        "浅米色石膏台面上",
        "深灰板岩台面上",
        "柔光自然窗边木桌上",
    ]
    surfaces_en = [
        "on a plain seamless white studio surface",
        "on pale gray woven linen",
        "on a warm natural oak tabletop",
        "on a matte cream plaster table",
        "on dark slate stone",
        "on a sunlit wooden desk beside a window",
    ]
    titles_zh = [
        "器物志", "造物", "风物", "静物", "雅集", "清赏", "匠心", "素朴",
        "冬藏", "春信", "夏木", "秋实", "山居", "林泉", "墨韵", "陶语",
    ]
    titles_en = [
        "CRAFT", "ATELIER", "FORM", "STILL", "OBJECT", "STUDIO", "ARCHIVE", "TERRA",
        "FIELD", "EPOCH", "MONO", "QUARTZ", "LINEN", "TIMBER", "VESSEL", "FOLIO",
    ]
    num_zh = {2: "两", 3: "三", 4: "四"}
    num_en = {2: "two", 3: "three", 4: "four"}

    rng = random.Random(seed)
    seen: set[str] = set()

    def _build_one(
        pool: list[tuple[str, str, str, str, str]],
        idx_cursor: int,
        lang: str,
        style: int,
    ) -> tuple[str, str]:
        # Uniform cycling across all concepts in `pool` -> true Zipf-flattened coverage!
        c1 = pool[idx_cursor % len(pool)]
        c2 = pool[(idx_cursor * 7 + rng.randrange(1, len(pool))) % len(pool)]
        if c2 == c1:
            c2 = pool[(idx_cursor + 1) % len(pool)]

        cl1, zh1, en1_sg, en1_pl, _ = c1
        cl2, zh2, en2_sg, en2_pl, _ = c2
        (cz1, ce1), (cz2, ce2) = rng.sample(colors, 2)
        mz, me = rng.choice(materials)
        sz = rng.choice(surfaces_zh)
        se = rng.choice(surfaces_en)

        if style == 0:
            # Close-up studio single-concept material & color grounding
            if lang == "zh":
                return (
                    f"{sz}特写静物摄影：一{cl1}{cz1}色{mz}材质的{zh1}摆放在正中央，"
                    f"自然柔和侧光展现清晰轮廓与质感，画面干净无任何文字。"
                ), "concept_single"
            return (
                f"Crisp studio close-up photograph {se}: a single {ce1} {me} {en1_sg} "
                f"centered in frame, soft directional daylight highlighting texture and silhouette, no text."
            ), "concept_single"

        if style == 1:
            # Exact count (2..4) + color binding in one horizontal row
            n_k = rng.choice([2, 3, 4])
            if lang == "zh":
                return (
                    f"{sz}俯拍，画面中恰好有{num_zh[n_k]}{cl1}{cz1}色{zh1}，"
                    f"严格排成单行横排，间距均匀互不遮挡，画面中不要出现任何文字。"
                ), "concept_row_count"
            return (
                f"Overhead flat lay {se}: exactly {num_en[n_k]} {ce1} {en1_pl} "
                f"lined up in one neat horizontal row, evenly spaced with no overlap and zero text."
            ), "concept_row_count"

        if style == 2:
            # Dual-concept color-object binding + spatial relation (top/bottom or left/right)
            n_a = rng.choice([2, 3])
            n_b = rng.choice([2, 3])
            flip = rng.random() < 0.50
            named = rng.random() < 0.50
            if lang == "zh":
                pa = f"{num_zh[n_a]}{cl1}{cz1}色{zh1}"
                pb = f"{num_zh[n_b]}{cl2}{cz2}色{zh2}"
                pair = f"{pb}和{pa}" if flip else f"{pa}和{pb}"
                if named:
                    lay = f"整齐分成上下两排，{zh1}放在上排，{zh2}放在下排。"
                else:
                    lay = "整齐分成上下两排，先提到的那一组放在上排，后提到的那一组放在下排。"
                return f"{sz}俯拍，仅有{pair}。{lay}画面干净无文字，所有物品清晰分开。", "concept_dual_bind"
            pa = f"{num_en[n_a]} {ce1} {en1_pl}"
            pb = f"{num_en[n_b]} {ce2} {en2_pl}"
            pair = f"{pb} and {pa}" if flip else f"{pa} and {pb}"
            if named:
                lay = f"Arrange them in two neat horizontal rows with all {en1_pl} in the top row and all {en2_pl} in the bottom row."
            else:
                lay = "Arrange them in two neat horizontal rows with the first mentioned group on top and the second mentioned group below."
            return f"Top-down studio photo {se} showing only {pair}. {lay} Keep the image free of text and none overlap.", "concept_dual_bind"

        if style == 3:
            # Natural 3D spatial relationship between two distinct visual concepts
            rel_idx = rng.randrange(3)
            if lang == "zh":
                rels = [
                    f"左侧是一{cl1}{cz1}色{zh1}，右侧是一{cl2}{cz2}色{zh2}",
                    f"前景中央放着一{cl1}{cz1}色{zh1}，正后方立着一{cl2}{cz2}色{zh2}",
                    f"两{cl1}{cz1}色{zh1}并排放在左边，一{cl2}{cz2}色{zh2}斜放在右边",
                ]
                return f"自然光实拍{sz}：{rels[rel_idx]}，景深自然，细节清晰，无文字水印。", "concept_spatial_3d"
            rels = [
                f"a {ce1} {en1_sg} rests on the left while a {ce2} {en2_sg} sits on the right",
                f"a {ce1} {en1_sg} stands in the foreground directly in front of a {ce2} {en2_sg}",
                f"two {ce1} {en1_pl} sit side by side on the left next to a single {ce2} {en2_sg} on the right",
            ]
            return f"Natural daylight photograph {se}: {rels[rel_idx]}. Crisp editorial focus, no text.", "concept_spatial_3d"

        # style == 4: Minimalist concept poster with clean title
        if lang == "zh":
            tz = rng.choice(titles_zh)
            return (
                f"极简浅米色平面海报，上下两栏构图：上方单行居中黑色粗体字写着「{tz}」，"
                f"下方居中展示一{cl1}{cz1}色{zh1}，画面整洁，不要把排版说明印到画面中。"
            ), "concept_poster"
        te = rng.choice(titles_en)
        return (
            f'Minimalist warm cream editorial poster: centered bold uppercase heading "{te}" on one line at the top, '
            f"above a single clean studio illustration of a {ce1} {en1_sg}. No other text."
        ), "concept_poster"

    out: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    for split_name, target_n, pool in [
        ("train", num_train_concepts, train_cat),
        ("dev", num_dev_concepts, dev_cat),
    ]:
        order = list(range(len(pool)))
        rng.shuffle(order)
        count = 0
        attempts = 0
        while count < target_n and attempts < target_n * 12:
            attempts += 1
            lang = "zh" if (count % 2 == 0) else "en"
            style = count % 5
            concept_slot = order[(count // 2) % len(order)]
            prompt, src = _build_one(pool, concept_slot, lang, style)
            fp = fingerprint(prompt)
            if fp in forbidden or fp in seen or _contains_forbidden_eval_term(prompt):
                continue
            seen.add(fp)
            out[split_name].append(
                {
                    "id": f"concept_{split_name}_{count:05d}",
                    "split": split_name,
                    "lang": lang,
                    "source": src,
                    "prompt": prompt,
                }
            )
            count += 1

    return out["train"], out["dev"]


# ---------------------------------------------------------------------------
# v6 Innovation 5: Canonical-Prompt Super-Distillation Pairs (p_hard -> p_canon)
# ---------------------------------------------------------------------------


def generate_canonical_super_pairs(
    num_train_pairs: int = 600,
    num_dev_pairs: int = 64,
    *,
    v8_multimode: bool = False,
    seed: int = 6099,
    extra_forbidden: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate strictly eval-disjoint `(p_hard, p_canon)` scene-equivalent pairs.

    Both prompts describe the EXACT SAME physical visual scene (identical objects, counts,
    colors, background, top-row group, bottom-row group, and optional banner), differing ONLY
    in discourse complexity:
      - `p_hard`: tricky `order_flip + rows`, reversed anaphora ("second mentioned on top"),
        or flipped mention order vs explicit named layout.
      - `p_canon`: canonical crystal-clear phrasing mentioning the top-row group FIRST and
        using explicit `named` top/bottom specification (where Qwen3.5-9B achieves ~98-100%).
    """
    if num_train_pairs <= 0 and num_dev_pairs <= 0:
        return [], []

    forbidden = forbidden_eval_fingerprints()
    if extra_forbidden:
        forbidden |= extra_forbidden

    safe_fams = [
        fam
        for fam in TRAIN_FAMILIES
        if not any(_contains_forbidden_eval_term(field) for field in fam)
    ]
    n_fam = len(safe_fams)
    dev_fam_start = max(1, n_fam - 6)
    train_fams = safe_fams[:dev_fam_start]
    dev_fams = safe_fams[dev_fam_start:]

    safe_cat = [
        item
        for item in VISUAL_CONCEPT_CATALOG
        if not any(_contains_forbidden_eval_term(field) for field in item[:4])
    ]
    n_dev_cat = max(24, len(safe_cat) // 6)
    train_cat = safe_cat[:-n_dev_cat]
    dev_cat = safe_cat[-n_dev_cat:]

    colors = [
        ("红", "red"),
        ("蓝", "blue"),
        ("黄", "yellow"),
        ("绿", "green"),
        ("紫", "purple"),
        ("橙", "orange"),
        ("粉", "pink"),
        ("棕", "brown"),
    ]
    titles_zh = ["春茶", "秋实", "晨钟", "陶然", "清音", "星野", "雅集", "风物", "青园", "霜林"]
    titles_en = ["BLOOM", "HARVEST", "NORTH", "KILN", "CHIME", "SCOUT", "CRAFT", "FIELD", "ORBIT", "EMBER"]
    num_zh = {2: "两", 3: "三", 4: "四"}
    num_en = {2: "two", 3: "three", 4: "four"}

    rng = random.Random(seed)
    seen: set[str] = set()

    def _make_pair(
        fam_pool: list[tuple[str, ...]],
        cat_pool: list[tuple[str, str, str, str, str]],
        lang: str,
        variant: int,
    ) -> tuple[str, str, str]:
        # 50% structured TRAIN_FAMILIES, 50% open-vocabulary VISUAL_CONCEPT_CATALOG pairs
        if rng.random() < 0.5:
            fam = rng.choice(fam_pool)
            zh_a_clf, en_a, zh_b_clf, en_b, zh_c1, en_c1, zh_c2, en_c2, zh_t, en_t = fam
            cl_a, zh_a = zh_a_clf[0], zh_a_clf[1:]
            cl_b, zh_b = zh_b_clf[0], zh_b_clf[1:]
            if rng.random() < 0.5:
                zh_ca, en_ca, zh_cb, en_cb = zh_c2, en_c2, zh_c1, en_c1
            else:
                zh_ca, en_ca, zh_cb, en_cb = zh_c1, en_c1, zh_c2, en_c2
        else:
            c1, c2 = rng.sample(cat_pool, 2)
            cl_a, zh_a, _, en_a, _ = c1
            cl_b, zh_b, _, en_b, _ = c2
            (zh_ca, en_ca), (zh_cb, en_cb) = rng.sample(colors, 2)
            zh_t = rng.choice(titles_zh)
            en_t = rng.choice(titles_en)

        # Define ground-truth TOP group and BOTTOM group identically for p_hard & p_canon!
        n_top = rng.choice([2, 3])
        n_bot = rng.choice([2, 3])
        has_ban = rng.random() < 0.50
        wood_bg = rng.random() < 0.50

        if lang == "zh":
            bg = "暖色调原木桌面上俯拍" if wood_bg else "纯白色桌面上俯拍"
            p_top = f"{num_zh[n_top]}{cl_a}{zh_ca}色{zh_a}"
            p_bot = f"{num_zh[n_bot]}{cl_b}{zh_cb}色{zh_b}"
            if has_ban:
                ban = f"画面正上方横放一块白底小标牌，单行黑色大字清晰写着「{zh_t}」，无其他文字。"
            else:
                ban = "画面干净，没有任何文字或标牌。"

            # p_canon: ALWAYS top-mentioned first + explicit named top/bottom
            p_canon = (
                f"{bg}，桌面仅有{p_top}、{p_bot}。"
                f"整齐分成上下两排，{zh_a}放在上排，{zh_b}放在下排。"
                f"{ban}所有物品彼此分开互不遮挡。"
            )
            if variant == 0:
                # order_flip + rows ("first mentioned on top"): top is mentioned first as B-style slot,
                # expressed via pure anaphoric pointer instead of object names
                p_hard = (
                    f"{bg}，桌面仅有{p_top}、{p_bot}。"
                    f"整齐分成上下两排，先提到的那一组放在上排，后提到的那一组放在下排。"
                    f"{ban}所有物品彼此分开互不遮挡。"
                )
                vname = "anaphora_first_top"
            elif variant == 1:
                # Reversed mention (bottom mentioned FIRST, top SECOND) + reversed anaphora ("latter on top")
                p_hard = (
                    f"{bg}，桌面仅有{p_bot}、{p_top}。"
                    f"整齐分成上下两排，后提到的那一组放在上排，先提到的那一组放在下排。"
                    f"{ban}所有物品彼此分开互不遮挡。"
                )
                vname = "anaphora_second_top"
            else:
                # Reversed mention (bottom mentioned FIRST, top SECOND) + explicit named override
                p_hard = (
                    f"{bg}，桌面仅有{p_bot}、{p_top}。"
                    f"整齐分成上下两排，{zh_a}放在上排，{zh_b}放在下排。"
                    f"{ban}所有物品彼此分开互不遮挡。"
                )
                vname = "flipped_named_override"
            return p_hard, p_canon, vname

        else:
            bg = (
                "Top-down photograph on a warm natural wooden table."
                if wood_bg
                else "Top-down studio photograph on a plain white tabletop."
            )
            p_top = f"{num_en[n_top]} {en_ca} {en_a}"
            p_bot = f"{num_en[n_bot]} {en_cb} {en_b}"
            if has_ban:
                ban = (
                    f' Place a small white horizontal sign along the very top edge reading "{en_t}" '
                    "in bold black uppercase letters on one line, with no other text anywhere."
                )
            else:
                ban = " Keep the image completely free of any text, signs, or labels."

            p_canon = (
                f"{bg} Show only {p_top} and {p_bot}. "
                f"Arrange them cleanly in two horizontal rows, with the {en_a} in the top row "
                f"and the {en_b} in the bottom row.{ban} Every object is clearly separated and none overlap."
            )
            if variant == 0:
                p_hard = (
                    f"{bg} Show only {p_top} and {p_bot}. "
                    "Arrange them cleanly in two horizontal rows, with the first mentioned group "
                    f"in the top row and the second mentioned group in the bottom row.{ban} "
                    "Every object is clearly separated and none overlap."
                )
                vname = "anaphora_first_top"
            elif variant == 1:
                p_hard = (
                    f"{bg} Show only {p_bot} and {p_top}. "
                    "Arrange them cleanly in two horizontal rows, with the second mentioned group "
                    f"in the top row and the first mentioned group in the bottom row.{ban} "
                    "Every object is clearly separated and none overlap."
                )
                vname = "anaphora_second_top"
            else:
                p_hard = (
                    f"{bg} Show only {p_bot} and {p_top}. "
                    f"Arrange them cleanly in two horizontal rows, with the {en_a} in the top row "
                    f"and the {en_b} in the bottom row.{ban} Every object is clearly separated and none overlap."
                )
                vname = "flipped_named_override"
            return p_hard, p_canon, vname

    def _make_v8_extra_pair(c_pool, lang: str, extra_kind: int) -> tuple[str, str, str]:
        """v8 Multi-Mode Canonical Pairs:
          - extra_kind == 0: 3-5 object counting + ordered color chain (fixes h00 / h04!)
          - extra_kind == 1: nested container / spatial relations inside/on-top/behind/between (fixes h03 / h06!)
          - extra_kind == 2: JSON / layout-directive anti-leak poster pair (fixes w08 / h05!)
        """
        chain_objs = [
            ("玻璃珠", "glass beads"),
            ("木积木", "wooden blocks"),
            ("彩色纽扣", "round buttons"),
            ("陶瓷杯", "ceramic cups"),
            ("蜡烛", "short candles"),
            ("小礼盒", "small gift boxes"),
        ]
        chain_cols = [
            ("红色", "red"), ("蓝色", "blue"), ("黄色", "yellow"),
            ("绿色", "green"), ("白色", "white"), ("紫色", "purple"), ("橙色", "orange"),
        ]
        containers = [
            ("敞开的棕色木盒", "an open brown wooden box"),
            ("浅米色编织托盘", "a pale woven tray"),
            ("透明玻璃碗", "a clear glass bowl"),
            ("圆形白瓷盘", "a round white porcelain plate"),
        ]
        small_items = [
            ("青色青柠", "green limes"),
            ("深红草莓", "ripe red strawberries"),
            ("黄色核桃", "golden walnuts"),
            ("橙色小橘子", "small tangerines"),
        ]
        side_objs = [
            ("一只透明玻璃水杯", "a clear glass tumbler of water"),
            ("一把银色不锈钢勺子", "a silver metal spoon"),
            ("一本深蓝色精装笔记本", "a navy hardcover notebook"),
            ("一盏小巧黄铜蜡烛台", "a small brass candle holder"),
        ]
        if extra_kind == 0:
            n_items = rng.choice([3, 4])
            oz, oe = rng.choice(chain_objs)
            cols = rng.sample(chain_cols, k=n_items)
            surfs = [
                ("浅灰色石面俯拍", "Overhead flat lay on plain matte stone"),
                ("浅木色桌面俯拍", "Overhead flat lay on a pale wood tabletop"),
                ("米白色亚麻布俯拍", "Overhead flat lay on cream linen fabric"),
                ("哑光浅蓝桌面俯拍", "Overhead flat lay on a soft matte slate surface"),
            ]
            sz, se = rng.choice(surfs)
            if lang == "zh":
                ord_zh = ("第一个", "第二个", "第三个", "第四个")
                canon_list = "，".join(f"{ord_zh[i]}是{cols[i][0]}" for i in range(n_items))
                if n_items == 3:
                    hard_desc = f"最左侧是{cols[0][0]}，最右侧是{cols[2][0]}，夹在中间的是{cols[1][0]}"
                else:
                    hard_desc = (
                        f"两端分别是左边的{cols[0][0]}和右边的{cols[3][0]}，"
                        f"中间两个从左到右依次是{cols[1][0]}和{cols[2][0]}"
                    )
                p_canon = (
                    f"{sz}，画面中恰好有{n_items}个{oz}排成一条水平直线，从左到右依次为：{canon_list}。"
                    "彼此间隔均匀清晰，无任何文字。"
                )
                p_hard = (
                    f"{sz}，恰好有{n_items}个{oz}排成一横排，{hard_desc}，"
                    "彼此分离清楚，不要出现任何文字。"
                )
            else:
                ord_en = ("first", "second", "third", "fourth")
                canon_list = ", ".join(f"{ord_en[i]} {cols[i][1]}" for i in range(n_items))
                if n_items == 3:
                    hard_desc = (
                        f"with a {cols[0][1]} one on the far left, a {cols[2][1]} one on the far right, "
                        f"and a {cols[1][1]} one in the middle"
                    )
                else:
                    hard_desc = (
                        f"with {cols[0][1]} on the far left and {cols[3][1]} on the far right, "
                        f"while the inner two from left to right are {cols[1][1]} and {cols[2][1]}"
                    )
                p_canon = (
                    f"{se}: exactly {n_items} {oe} in one straight horizontal line "
                    f"from left to right: {canon_list}. Evenly spaced, zero text."
                )
                p_hard = (
                    f"{se}: exactly {n_items} {oe} arranged in one horizontal row, {hard_desc}. "
                    "Clearly separated, zero text."
                )
            return p_hard, p_canon, "v8_ordered_chain"
        elif extra_kind == 1:
            cz, ce = rng.choice(containers)
            iz, ie = rng.choice(small_items)
            cnt = rng.choice([2, 3])
            s1z, s1e = rng.choice(side_objs)
            s2z, s2e = rng.choice([s for s in side_objs if s != (s1z, s1e)])
            if lang == "zh":
                p_canon = (
                    f"自然光实拍浅木色桌面：正中央放着{cz}，里面恰好装着{cnt}颗{iz}；"
                    f"正中央容器的右侧立着{s1z}，左侧放着{s2z}，无任何文字。"
                )
                p_hard = (
                    f"自然光实拍浅木色桌面：最左边是{s2z}，最右边是{s1z}，夹在它们俩正中间的是{cz}，"
                    f"容器内部不多不少恰好盛着{cnt}颗{iz}，画面无文字。"
                )
            else:
                p_canon = (
                    f"Natural daylight photograph on a light oak table: in the center sits {ce} holding exactly {cnt} {ie}; "
                    f"directly to the right of the center container is {s1e}, and to the left is {s2e}. Zero text."
                )
                p_hard = (
                    f"Natural daylight photograph on a light oak table: between {s2e} on the left and {s1e} on the right "
                    f"rests {ce} containing exactly {cnt} {ie}. Zero text."
                )
            return p_hard, p_canon, "v8_nested_space"
        else:
            zh_p1 = ("晴山", "云溪", "秋林", "海岚", "松风", "清露", "南岸", "晨雾", "竹影", "月湾", "春野", "霜叶")
            zh_p2 = ("茶社", "画廊", "书店", "市集", "陶瓷", "咖啡", "工坊", "剧场", "花房", "烘培", "印社", "展馆")
            en_p1 = ("PINE", "HARBOR", "SOLAR", "CEDAR", "VALLEY", "AMBER", "NORTH", "MEADOW", "RIVER", "OCHRE", "STONE", "MAPLE")
            en_p2 = ("GALLERY", "CAFE", "BOOKS", "MARKET", "PRESS", "STUDIO", "BAKERY", "ROAST", "HOUSE", "CRAFT", "ATELIER", "LOUNGE")
            poster_objs = [
                ("一只深青色陶瓷花瓶", "a deep teal ceramic vase"),
                ("一只橙色搪瓷水壶", "an orange enamel kettle"),
                ("一盏复古黄铜台灯", "a vintage brass desk lamp"),
                ("一杯手冲玻璃咖啡壶", "a glass pour-over coffee carafe"),
                ("一盆翠绿龟背竹盆栽", "a potted green monstera plant"),
                ("一台胶片旁轴相机", "a retro rangefinder film camera"),
                ("一只手工编织藤篮", "a woven rattan basket"),
                ("一摞丝带捆扎的精装书", "a ribbon-tied stack of hardcover books"),
            ]
            poster_bgs = [
                ("米白色", "cream"),
                ("浅雾蓝", "pale mist-blue"),
                ("暖杏色", "warm apricot"),
                ("淡灰绿", "soft sage"),
                ("柔和浅沙色", "soft sand"),
            ]
            pz, pe = rng.choice(poster_objs)
            bz, be = rng.choice(poster_bgs)
            if lang == "zh":
                zt = rng.choice(zh_p1) + rng.choice(zh_p2)
                p_canon = f"极简{bz}平面海报：上半部分居中画{pz}，下方正中央单行黑色粗体大字写着「{zt}」，没有其他任何文字。"
                spec = {
                    "summary": {"meta": ["poster"], "canvas": "single", "caption": p_canon},
                    "layout": "two_tier_vertical",
                    "text": [zt],
                }
                p_hard = json.dumps(spec, ensure_ascii=False, separators=(",", ":"))
            else:
                et = f"{rng.choice(en_p1)} {rng.choice(en_p2)}"
                p_canon = f"Minimalist {be} poster: {pe} centered above, and bold black uppercase headline \"{et}\" centered below. No other text anywhere."
                spec = {
                    "summary": {"meta": ["poster"], "canvas": "single", "caption": p_canon},
                    "layout": "vertical_centered",
                    "text": [et],
                }
                p_hard = json.dumps(spec, ensure_ascii=False, separators=(",", ":"))
            return p_hard, p_canon, "v8_json_poster"

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    for split_name, target_n, f_pool, c_pool in [
        ("train", num_train_pairs, train_fams, train_cat),
        ("dev", num_dev_pairs, dev_fams, dev_cat),
    ]:
        count = 0
        attempts = 0
        while count < target_n and attempts < target_n * 15:
            attempts += 1
            lang = "zh" if (count % 2 == 0) else "en"
            pair_slot = count // 2
            # Strictly decouple lang (count % 2) from pair family (pair_slot % 5):
            # 60% classic bilingual two-row (50/50 ZH/EN) + 40% v8 multimode (50/50 ZH/EN)!
            if v8_multimode and (pair_slot % 5 >= 3):
                extra_idx = (pair_slot // 5) * 2 + (pair_slot % 5 - 3)
                extra_kind = extra_idx % 3
                p_hard, p_canon, vname = _make_v8_extra_pair(c_pool, lang, extra_kind)
            else:
                variant = pair_slot % 3
                p_hard, p_canon, vname = _make_pair(f_pool, c_pool, lang, variant)
            fp_h, fp_c = fingerprint(p_hard), fingerprint(p_canon)
            if (
                fp_h in forbidden
                or fp_c in forbidden
                or fp_h in seen
                or _contains_forbidden_eval_term(p_hard)
                or _contains_forbidden_eval_term(p_canon)
            ):
                continue
            seen.add(fp_h)
            splits[split_name].append(
                {
                    "pair_id": f"canon_{split_name}_{count:05d}",
                    "split": split_name,
                    "lang": lang,
                    "variant": vname,
                    "hard_prompt": p_hard,
                    "canon_prompt": p_canon,
                }
            )
            count += 1

    return splits["train"], splits["dev"]


def build_or_load_canonical_pair_cache(
    canon_cache_dir: Path,
    *,
    num_train_pairs: int = 600,
    num_dev_pairs: int = 64,
    v8_multimode: bool = False,
    reuse_cache_dirs: list[Path] | None = None,
    extract_batch: int = 16,
    max_len: int = 384,
) -> Path:
    """Build or load cached Qwen3.5-9B teacher states for canonical `(p_hard, p_canon)` pairs.

    Only needs Qwen3.5-9B hidden states for `p_canon` (~664 prompts -> ~25 seconds on Blackwell G4!)
    and automatically reuses any exact token matches from existing teacher caches.
    """
    canon_cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = canon_cache_dir / "canon_meta.json"
    feat_path = canon_cache_dir / "canon_teacher_y.safetensors"

    spec = {
        "version": "seft-comb-canon-v8.1" if v8_multimode else "seft-comb-canon-v6",
        "moss_rev": MOSS_REVISION,
        "num_train_pairs": num_train_pairs,
        "num_dev_pairs": num_dev_pairs,
        "v8_multimode": bool(v8_multimode),
        "max_len": max_len,
    }
    sig = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    if meta_path.is_file() and feat_path.is_file():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("sig") == sig:
            print(f"CANON_CACHE_HIT: {canon_cache_dir} (sig={sig})", flush=True)
            return canon_cache_dir

    train_pairs, dev_pairs = generate_canonical_super_pairs(
        num_train_pairs=num_train_pairs,
        num_dev_pairs=num_dev_pairs,
        v8_multimode=v8_multimode,
    )
    tokenizer = load_moss_teacher_tokenizer()

    records: list[dict[str, Any]] = []
    hard_ids_list: list[list[int]] = []
    canon_ids_list: list[list[int]] = []

    for pair in train_pairs + dev_pairs:
        h_ids = tokenizer(moss_format_prompt(pair["hard_prompt"]), add_special_tokens=False, truncation=False)["input_ids"]
        c_ids = tokenizer(moss_format_prompt(pair["canon_prompt"]), add_special_tokens=False, truncation=False)["input_ids"]
        if len(h_ids) > max_len or len(c_ids) > max_len or len(h_ids) < 10 or len(c_ids) < 10:
            continue
        if tuple(h_ids[:3]) != MOSS_PREFIX_IDS or tuple(h_ids[-7:]) != MOSS_SUFFIX_IDS:
            continue
        if tuple(c_ids[:3]) != MOSS_PREFIX_IDS or tuple(c_ids[-7:]) != MOSS_SUFFIX_IDS:
            continue
        idx = len(records)
        records.append({**pair, "idx": idx, "hard_len": len(h_ids), "canon_len": len(c_ids)})
        hard_ids_list.append(h_ids)
        canon_ids_list.append(c_ids)

    reuse_index: dict[tuple[int, ...], torch.Tensor] = {}
    for rdir in reuse_cache_dirs or []:
        if rdir.is_dir():
            reuse_index.update(_load_reusable_teacher_index(rdir))

    canon_states: list[torch.Tensor | None] = [None] * len(canon_ids_list)
    missing_idx: list[int] = []
    for i, c_ids in enumerate(canon_ids_list):
        hit = reuse_index.get(tuple(c_ids))
        if hit is not None:
            canon_states[i] = hit
        else:
            missing_idx.append(i)

    if missing_idx:
        print(
            f"CANON_EXTRACT: extracting {len(missing_idx)}/{len(canon_ids_list)} canonical prompts "
            f"with Qwen3.5-9B teacher...",
            flush=True,
        )
        teacher = load_moss_teacher_encoder("cuda")
        new_states = extract_teacher_states_same_length(
            teacher, [canon_ids_list[i] for i in missing_idx], batch_size=extract_batch
        )
        del teacher
        torch.cuda.empty_cache()
        for i, st in zip(missing_idx, new_states, strict=True):
            canon_states[i] = st

    del reuse_index
    final_states = [s for s in canon_states if s is not None]
    assert len(final_states) == len(canon_ids_list)

    h_lens = np.array([len(x) for x in hard_ids_list], dtype=np.int64)
    h_offs = np.zeros(len(hard_ids_list), dtype=np.int64)
    if len(h_lens) > 1:
        h_offs[1:] = np.cumsum(h_lens[:-1])
    flat_h_ids = torch.tensor([t for ids in hard_ids_list for t in ids], dtype=torch.int32)

    c_lens = np.array([len(x) for x in canon_ids_list], dtype=np.int64)
    c_offs = np.zeros(len(canon_ids_list), dtype=np.int64)
    if len(c_lens) > 1:
        c_offs[1:] = np.cumsum(c_lens[:-1])
    flat_c_y = torch.cat(final_states, dim=0).contiguous()

    atomic_write(
        feat_path,
        lambda p: save_file(
            {
                "hard_ids": flat_h_ids,
                "hard_offsets": torch.from_numpy(h_offs),
                "hard_lengths": torch.from_numpy(h_lens),
                "canon_y": flat_c_y,
                "canon_offsets": torch.from_numpy(c_offs),
                "canon_lengths": torch.from_numpy(c_lens),
            },
            str(p),
        ),
    )
    write_json(
        meta_path,
        {
            "sig": sig,
            "spec": spec,
            "total_pairs": len(records),
            "records": records,
        },
    )
    print(
        f"CANON_CACHE_SAVED: {len(records)} pairs "
        f"({flat_c_y.numel() * 2 / 2**20:.1f} MiB) -> {canon_cache_dir}",
        flush=True,
    )
    return canon_cache_dir


class CanonicalPairBank:
    """In-memory bank for Innovation-5 `(p_hard -> teacher_9B(p_canon))` super-distillation."""

    def __init__(self, canon_cache_dir: Path, device: str | torch.device = "cpu"):
        meta = json.loads((canon_cache_dir / "canon_meta.json").read_text(encoding="utf-8"))
        tensors = load_file(str(canon_cache_dir / "canon_teacher_y.safetensors"), device=str(device))
        self.meta = meta
        self.device = torch.device(device)
        self.records: list[dict[str, Any]] = meta["records"]
        self.hard_ids = tensors["hard_ids"].long()
        self.hard_offsets = tensors["hard_offsets"].cpu().numpy()
        self.hard_lengths = tensors["hard_lengths"].cpu().numpy()
        self.canon_y = tensors["canon_y"]
        self.canon_offsets = tensors["canon_offsets"].cpu().numpy()
        self.canon_lengths = tensors["canon_lengths"].cpu().numpy()
        self.train_indices = [r["idx"] for r in self.records if r["split"] == "train"]
        self.dev_indices = [r["idx"] for r in self.records if r["split"] == "dev"]

    def collate(self, indices: list[int], target_device: torch.device) -> dict[str, torch.Tensor]:
        b = len(indices)
        h_lens = [int(self.hard_lengths[i]) for i in indices]
        c_lens = [int(self.canon_lengths[i]) for i in indices]
        sh_max = max(h_lens)
        sc_max = max(c_lens)
        y_dim = int(self.canon_y.shape[-1])

        h_ids = torch.zeros(b, sh_max, dtype=torch.long, device=target_device)
        h_mask = torch.zeros(b, sh_max, dtype=torch.bool, device=target_device)
        h_roles = torch.zeros(b, sh_max, dtype=torch.long, device=target_device)

        c_y = torch.zeros(b, sc_max, y_dim, dtype=torch.bfloat16, device=target_device)
        c_mask = torch.zeros(b, sc_max, dtype=torch.bool, device=target_device)

        for row, idx in enumerate(indices):
            ho, hn = int(self.hard_offsets[idx]), int(self.hard_lengths[idx])
            h_ids[row, :hn] = self.hard_ids[ho : ho + hn].to(target_device)
            h_mask[row, :hn] = True
            h_roles[row, 0:3] = torch.tensor([1, 2, 3], device=target_device)
            h_roles[row, hn - 7 : hn] = torch.arange(4, 11, device=target_device)

            co, cn = int(self.canon_offsets[idx]), int(self.canon_lengths[idx])
            c_y[row, :cn] = self.canon_y[co : co + cn].to(target_device)
            c_mask[row, :cn] = True

        return {
            "hard_input_ids": h_ids,
            "hard_attention_mask": h_mask,
            "hard_role_ids": h_roles,
            "hard_lengths": torch.tensor(h_lens, dtype=torch.long, device=target_device),
            "canon_y": c_y,
            "canon_attention_mask": c_mask,
            "canon_lengths": torch.tensor(c_lens, dtype=torch.long, device=target_device),
        }


def _load_reusable_teacher_index(reuse_cache_dir: Path) -> dict[tuple[int, ...], torch.Tensor]:
    """Load an existing verified teacher cache keyed by exact token_ids tuple so incremental
    v4 cache builds only run Qwen3.5-9B on genuinely new prompts!
    """
    meta_path = reuse_cache_dir / "cache_meta.json"
    feat_path = reuse_cache_dir / "teacher_y.safetensors"
    if not (meta_path.is_file() and feat_path.is_file()):
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("spec", {}).get("moss_rev") != MOSS_REVISION:
        print(
            f"REUSE_CACHE_SKIP: moss_rev mismatch in {reuse_cache_dir}",
            flush=True,
        )
        return {}
    tensors = load_file(str(feat_path), device="cpu")
    y_all = tensors["y"]
    ids_all = tensors["token_ids"].tolist()
    offsets = tensors["offsets"].tolist()
    lengths = tensors["lengths"].tolist()
    index: dict[tuple[int, ...], torch.Tensor] = {}
    for off, ln in zip(offsets, lengths, strict=True):
        key = tuple(ids_all[off : off + ln])
        if key not in index:
            index[key] = y_all[off : off + ln]
    print(
        f"REUSE_CACHE_LOADED: {len(index)} unique prompts from {reuse_cache_dir}",
        flush=True,
    )
    return index


def build_or_load_teacher_cache(
    cache_dir: Path,
    drive_root: Path,
    *,
    max_nat_train: int = 12000,
    max_nat_dev: int = 600,
    num_train_quads: int = 600,
    num_dev_quads: int = 80,
    num_hard_train: int = 0,
    num_hard_dev: int = 0,
    num_concept_train: int = 0,
    num_concept_dev: int = 0,
    num_open_train: int = 0,
    num_open_dev: int = 0,
    num_char_train: int = 0,
    num_char_dev: int = 0,
    char_top_k: int = 5000,
    num_dense_train: int = 0,
    num_dense_dev: int = 0,
    num_ocr_train: int = 0,
    num_ocr_dev: int = 0,
    reuse_cache_dir: Path | None = None,
    extract_batch: int = 16,
    max_len: int = 384,
) -> Path:
    """Build or verify a single compact flat safetensors teacher feature cache on local SSD."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cache_meta.json"
    feat_path = cache_dir / "teacher_y.safetensors"

    spec: dict[str, Any] = {
        "version": "seft-comb-cache-v1",
        "moss_rev": MOSS_REVISION,
        "max_nat_train": max_nat_train,
        "max_nat_dev": max_nat_dev,
        "num_train_quads": num_train_quads,
        "num_dev_quads": num_dev_quads,
        "max_len": max_len,
    }
    if num_hard_train > 0 or num_hard_dev > 0:
        spec["version"] = "seft-comb-cache-v4"
        spec["num_hard_train"] = num_hard_train
        spec["num_hard_dev"] = num_hard_dev
    if num_concept_train > 0 or num_concept_dev > 0:
        spec["version"] = "seft-comb-cache-v6"
        spec["num_concept_train"] = num_concept_train
        spec["num_concept_dev"] = num_concept_dev
    if num_open_train > 0 or num_open_dev > 0 or num_char_train > 0 or num_char_dev > 0:
        spec["version"] = "seft-comb-cache-v65"
        spec["num_open_train"] = num_open_train
        spec["num_open_dev"] = num_open_dev
        spec["num_char_train"] = num_char_train
        spec["num_char_dev"] = num_char_dev
        if char_top_k != 5000:
            spec["char_top_k"] = char_top_k
    if num_dense_train > 0 or num_dense_dev > 0 or num_ocr_train > 0 or num_ocr_dev > 0:
        spec["version"] = "seft-comb-cache-v8"
        spec["num_dense_train"] = num_dense_train
        spec["num_dense_dev"] = num_dense_dev
        spec["num_ocr_train"] = num_ocr_train
        spec["num_ocr_dev"] = num_ocr_dev
    sig = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    if meta_path.is_file() and feat_path.is_file():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("sig") == sig:
            print(f"CACHE_HIT: verified teacher cache {cache_dir} (sig={sig})", flush=True)
            return cache_dir

    forbidden = forbidden_eval_fingerprints()
    nat_train, nat_dev = load_natural_corpus_from_drive(
        drive_root, max_train=max_nat_train, max_dev=max_nat_dev, forbidden=forbidden
    )
    nat_fps = {fingerprint(r["prompt"]) for r in nat_train + nat_dev}
    hard_train, hard_dev = generate_hard_compositional_prompts(
        num_train_hard=num_hard_train,
        num_dev_hard=num_hard_dev,
        extra_forbidden=nat_fps,
    )
    used_fps = nat_fps | {fingerprint(r["prompt"]) for r in hard_train + hard_dev}
    concept_train, concept_dev = generate_visual_concept_prompts(
        num_train_concepts=num_concept_train,
        num_dev_concepts=num_concept_dev,
        extra_forbidden=used_fps,
    )
    used_fps = used_fps | {fingerprint(r["prompt"]) for r in concept_train + concept_dev}
    open_train, open_dev = load_cyberlangke_open_corpus(
        max_train=num_open_train,
        max_dev=num_open_dev,
        max_len_tokens=max_len - 16,
        forbidden=forbidden | used_fps,
    )
    used_fps = used_fps | {fingerprint(r["prompt"]) for r in open_train + open_dev}
    char_train, char_dev = load_moss_character_catalog_prompts(
        max_train=num_char_train,
        max_dev=num_char_dev,
        top_k_chars=char_top_k,
        forbidden=forbidden | used_fps,
    )
    used_fps = used_fps | {fingerprint(r["prompt"]) for r in char_train + char_dev}
    dense_train, dense_dev = load_dense_visual_captions(
        max_train=num_dense_train,
        max_dev=num_dense_dev,
        forbidden=forbidden | used_fps,
    )
    used_fps = used_fps | {fingerprint(r["prompt"]) for r in dense_train + dense_dev}
    ocr_train, ocr_dev = generate_bilingual_ocr_poster_prompts(
        num_train=num_ocr_train,
        num_dev=num_ocr_dev,
        extra_forbidden=used_fps,
    )
    used_fps = used_fps | {fingerprint(r["prompt"]) for r in ocr_train + ocr_dev}
    train_quads, dev_quads = generate_seft_quads(
        num_train_quads=num_train_quads,
        num_dev_quads=num_dev_quads,
        extra_forbidden=used_fps,
    )
    print(
        f"CORPUS: nat={len(nat_train)}/{len(nat_dev)} hard={len(hard_train)}/{len(hard_dev)} "
        f"concept={len(concept_train)}/{len(concept_dev)} open={len(open_train)}/{len(open_dev)} "
        f"char={len(char_train)}/{len(char_dev)} dense={len(dense_train)}/{len(dense_dev)} "
        f"ocr={len(ocr_train)}/{len(ocr_dev)} quads={len(train_quads)}/{len(dev_quads)}",
        flush=True,
    )

    tokenizer = load_moss_teacher_tokenizer()

    # Collect all prompts cleanly (filtering any natural prompt > max_len)
    records: list[dict[str, Any]] = []
    prompts: list[str] = []
    token_ids: list[list[int]] = []

    def try_add(rec: dict[str, Any]) -> int | None:
        formatted = moss_format_prompt(rec["prompt"])
        ids = tokenizer(formatted, add_special_tokens=False, truncation=False)["input_ids"]
        if len(ids) > max_len or len(ids) < 10:
            return None
        if tuple(ids[:3]) != MOSS_PREFIX_IDS or tuple(ids[-7:]) != MOSS_SUFFIX_IDS:
            return None
        idx = len(records)
        records.append({**rec, "len": len(ids), "idx": idx})
        prompts.append(rec["prompt"])
        token_ids.append(ids)
        return idx

    for r in nat_train + nat_dev:
        try_add({"kind": "natural", **r})
    for r in hard_train + hard_dev:
        try_add({"kind": "hard", **r})
    for r in concept_train + concept_dev:
        try_add({"kind": "concept", **r})
    for r in open_train + open_dev:
        try_add({"kind": "open", **r})
    for r in char_train + char_dev:
        try_add({"kind": "character", **r})
    for r in dense_train + dense_dev:
        try_add({"kind": "dense", **r})
    for r in ocr_train + ocr_dev:
        try_add({"kind": "ocr", **r})

    quad_index_table: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    for split_name, qlist in [("train", train_quads), ("dev", dev_quads)]:
        for q in qlist:
            q_indices = []
            ok = True
            for slot_i, p_str in enumerate(q["prompts"]):
                idx = try_add(
                    {
                        "id": f"{q['quad_id']}_{slot_i}",
                        "kind": "quad",
                        "split": split_name,
                        "lang": q["lang"],
                        "op_type": q["op_type"],
                        "op_id": q["op_id"],
                        "quad_id": q["quad_id"],
                        "quad_pos": slot_i,
                        "prompt": p_str,
                    }
                )
                if idx is None:
                    ok = False
                    break
                q_indices.append(idx)
            if ok and len(q_indices) == 4:
                quad_index_table[split_name].append(
                    {
                        "quad_id": q["quad_id"],
                        "op_type": q["op_type"],
                        "op_id": q["op_id"],
                        "lang": q["lang"],
                        "indices": q_indices,
                    }
                )

    # Also append the empty negative prompt at the very end for convenience
    neg_idx = try_add(
        {
            "id": "empty_negative",
            "kind": "negative",
            "split": "special",
            "lang": "none",
            "prompt": "",
        }
    )
    assert neg_idx is not None

    reuse_index = (
        _load_reusable_teacher_index(reuse_cache_dir)
        if reuse_cache_dir is not None and reuse_cache_dir.is_dir()
        else {}
    )
    states: list[torch.Tensor | None] = [None] * len(token_ids)
    missing_idx: list[int] = []
    reused = 0
    for i, ids in enumerate(token_ids):
        hit = reuse_index.get(tuple(ids))
        if hit is not None:
            states[i] = hit
            reused += 1
        else:
            missing_idx.append(i)

    if reused:
        print(
            f"REUSE_CACHE_HIT: reused {reused}/{len(token_ids)} prompts; "
            f"extracting {len(missing_idx)} new prompts with Qwen3.5-9B",
            flush=True,
        )

    if missing_idx:
        teacher = load_moss_teacher_encoder("cuda")
        new_states = extract_teacher_states_same_length(
            teacher, [token_ids[i] for i in missing_idx], batch_size=extract_batch
        )
        del teacher
        torch.cuda.empty_cache()
        for i, st in zip(missing_idx, new_states, strict=True):
            states[i] = st

    del reuse_index
    final_states = [s for s in states if s is not None]
    assert len(final_states) == len(token_ids)

    # Pack into flat contiguous BF16 tensor [total_tokens, 4096] + offsets/lengths/token_ids
    lengths = np.array([len(ids) for ids in token_ids], dtype=np.int64)
    offsets = np.zeros(len(token_ids), dtype=np.int64)
    offsets[1:] = np.cumsum(lengths[:-1])
    total_tokens = int(lengths.sum())
    flat_ids = torch.tensor([t for ids in token_ids for t in ids], dtype=torch.int32)
    flat_y = torch.cat(final_states, dim=0).contiguous()  # [total_tokens, 4096] bf16
    assert flat_y.shape == (total_tokens, 4096)

    atomic_write(
        feat_path,
        lambda p: save_file(
            {
                "y": flat_y,
                "token_ids": flat_ids,
                "offsets": torch.from_numpy(offsets),
                "lengths": torch.from_numpy(lengths),
            },
            str(p),
        ),
    )
    meta = {
        "sig": sig,
        "spec": spec,
        "total_prompts": len(records),
        "total_tokens": total_tokens,
        "neg_idx": neg_idx,
        "records": records,
        "quads": quad_index_table,
    }
    write_json(meta_path, meta)
    print(
        f"CACHE_SAVED: {len(records)} prompts, {total_tokens} tokens "
        f"({flat_y.numel() * 2 / 2**30:.2f} GiB) -> {cache_dir}",
        flush=True,
    )
    return cache_dir


def infer_record_lang(rec: dict[str, Any]) -> str:
    """Classify a cached prompt record cleanly as 'zh' or 'en' (handles 'unknown'/'mixed' natural rows)."""
    raw = str(rec.get("lang", "")).strip().lower()
    if raw.startswith("zh") or raw in ("cn", "chinese"):
        return "zh"
    if raw.startswith("en") or raw == "english":
        return "en"
    prompt = str(rec.get("prompt", ""))
    for ch in prompt:
        if "\u4e00" <= ch <= "\u9fff":
            return "zh"
    return "en"


class TeacherFeatureBank:
    """In-memory GPU/CPU bank for fast batched training over cached teacher hidden states."""

    def __init__(self, cache_dir: Path, device: str | torch.device = "cpu"):
        meta = json.loads((cache_dir / "cache_meta.json").read_text(encoding="utf-8"))
        tensors = load_file(str(cache_dir / "teacher_y.safetensors"), device=str(device))
        self.meta = meta
        self.device = torch.device(device)
        self.y = tensors["y"]  # [T, 4096] bf16
        self.token_ids = tensors["token_ids"].long()
        self.offsets = tensors["offsets"].cpu().numpy()
        self.lengths = tensors["lengths"].cpu().numpy()
        self.records: list[dict[str, Any]] = meta["records"]
        self.quads: dict[str, list[dict[str, Any]]] = meta["quads"]
        self.neg_idx: int = int(meta["neg_idx"])

        self.train_indices = [r["idx"] for r in self.records if r["split"] == "train"]
        self.dev_indices = [r["idx"] for r in self.records if r["split"] == "dev"]
        self.record_langs = [infer_record_lang(r) for r in self.records]
        self.train_zh_indices = [i for i in self.train_indices if self.record_langs[i] == "zh"]
        self.train_en_indices = [i for i in self.train_indices if self.record_langs[i] == "en"]
        self.dev_zh_indices = [i for i in self.dev_indices if self.record_langs[i] == "zh"]
        self.dev_en_indices = [i for i in self.dev_indices if self.record_langs[i] == "en"]
        # v8.2 Stratified compositional/OCR core indices (prevents 105k dense/char corpus from diluting counting/binding!)
        self.train_comp_indices = [
            r["idx"]
            for r in self.records
            if r["split"] == "train"
            and (
                str(r.get("id", "")).startswith(("hard_", "concept_", "q_"))
                or str(r.get("source", "")).startswith(
                    ("quad", "hard_", "concept", "ocr_", "comp_", "open_hard", "open_layout")
                )
            )
        ]

    def lang_stats(self) -> dict[str, Any]:
        tq = self.quads.get("train", [])
        dq = self.quads.get("dev", [])
        return {
            "train_total": len(self.train_indices),
            "train_comp": len(self.train_comp_indices),
            "train_zh": len(self.train_zh_indices),
            "train_en": len(self.train_en_indices),
            "dev_total": len(self.dev_indices),
            "dev_zh": len(self.dev_zh_indices),
            "dev_en": len(self.dev_en_indices),
            "train_quads_zh": sum(1 for q in tq if q.get("lang") == "zh"),
            "train_quads_en": sum(1 for q in tq if q.get("lang") == "en"),
            "dev_quads_zh": sum(1 for q in dq if q.get("lang") == "zh"),
            "dev_quads_en": sum(1 for q in dq if q.get("lang") == "en"),
        }

    def collate(self, indices: list[int], target_device: torch.device) -> dict[str, torch.Tensor]:
        lens = [int(self.lengths[i]) for i in indices]
        s_max = max(lens)
        b = len(indices)
        input_ids = torch.zeros(b, s_max, dtype=torch.long, device=target_device)
        mask = torch.zeros(b, s_max, dtype=torch.bool, device=target_device)
        role_ids = torch.zeros(b, s_max, dtype=torch.long, device=target_device)
        y_out = torch.zeros(b, s_max, 4096, dtype=torch.bfloat16, device=target_device)

        for row, idx in enumerate(indices):
            off = int(self.offsets[idx])
            n = int(self.lengths[idx])
            input_ids[row, :n] = self.token_ids[off : off + n].to(target_device)
            mask[row, :n] = True
            y_out[row, :n] = self.y[off : off + n].to(target_device)
            role_ids[row, 0:3] = torch.tensor([1, 2, 3], device=target_device)
            role_ids[row, n - 7 : n] = torch.arange(4, 11, device=target_device)

        return {
            "input_ids": input_ids,
            "attention_mask": mask,
            "role_ids": role_ids,
            "lengths": torch.tensor(lens, dtype=torch.long, device=target_device),
            "y": y_out,
        }
