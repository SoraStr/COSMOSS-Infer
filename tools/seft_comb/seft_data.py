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
    build_wild_sanity_roster,
    fingerprint,
)

# 18 diverse training-only object families (100% disjoint from EVAL_FAMILIES!)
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
    """Build strict firewall of ALL evaluation prompts (4 families x 256 states + wild)."""
    bad = set()
    for fam in range(len(EVAL_FAMILIES)):
        for r in build_factorial_roster(families=(fam,), full_256=True):
            bad.add(fingerprint(r["prompt"]))
    for r in build_wild_sanity_roster():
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
    # Reserve families 0..14 for train quads, 15..17 for dev quads (zero family leakage!)
    splits = [
        ("train", num_train_quads, list(range(0, 15))),
        ("dev", num_dev_quads, list(range(15, 18))),
    ]
    out_splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}

    for split_name, target_quads, fam_pool in splits:
        quad_idx = 0
        attempts = 0
        while quad_idx < target_quads and attempts < target_quads * 20:
            attempts += 1
            op = EDIT_OPS[quad_idx % len(EDIT_OPS)]
            lang = "zh" if (op == "zh_directive_with_title" or rng.random() < 0.52) else "en"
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
                    p0, _ = _render_scene_prompt(fam, "zh", n_a, n_b, swap, lay, flip, "none", bg, st)
                    p1, _ = _render_scene_prompt(fam, "zh", n_a, n_b, swap, lay, flip, ban_edit, bg, st)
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


def build_or_load_teacher_cache(
    cache_dir: Path,
    drive_root: Path,
    *,
    max_nat_train: int = 12000,
    max_nat_dev: int = 600,
    num_train_quads: int = 600,
    num_dev_quads: int = 80,
    extract_batch: int = 16,
    max_len: int = 384,
) -> Path:
    """Build or verify a single compact flat safetensors teacher feature cache on local SSD."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cache_meta.json"
    feat_path = cache_dir / "teacher_y.safetensors"

    spec = {
        "version": "seft-comb-cache-v1",
        "moss_rev": MOSS_REVISION,
        "max_nat_train": max_nat_train,
        "max_nat_dev": max_nat_dev,
        "num_train_quads": num_train_quads,
        "num_dev_quads": num_dev_quads,
        "max_len": max_len,
    }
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
    train_quads, dev_quads = generate_seft_quads(
        num_train_quads=num_train_quads,
        num_dev_quads=num_dev_quads,
        extra_forbidden=nat_fps,
    )
    print(
        f"CORPUS: nat_train={len(nat_train)} nat_dev={len(nat_dev)} "
        f"train_quads={len(train_quads)} ({4*len(train_quads)} prompts) "
        f"dev_quads={len(dev_quads)} ({4*len(dev_quads)} prompts)",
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

    teacher = load_moss_teacher_encoder("cuda")
    states = extract_teacher_states_same_length(teacher, token_ids, batch_size=extract_batch)
    del teacher
    torch.cuda.empty_cache()

    # Pack into flat contiguous BF16 tensor [total_tokens, 4096] + offsets/lengths/token_ids
    lengths = np.array([len(ids) for ids in token_ids], dtype=np.int64)
    offsets = np.zeros(len(token_ids), dtype=np.int64)
    offsets[1:] = np.cumsum(lengths[:-1])
    total_tokens = int(lengths.sum())
    flat_ids = torch.tensor([t for ids in token_ids for t in ids], dtype=torch.int32)
    flat_y = torch.cat(states, dim=0).contiguous()  # [total_tokens, 4096] bf16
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
