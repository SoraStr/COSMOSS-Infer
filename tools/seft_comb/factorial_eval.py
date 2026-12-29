"""SEFT 12-13 Resolution-V Fractional Factorial Benchmark & Walsh-Fourier Analyzer
for MOSS-Image bilingual text-encoder evaluation.

Design:
- 8 binary factors s in {-1, +1}^8 (256 full states):
    0: lang         (-1: en, +1: zh)
    1: count_a      (-1: 2,  +1: 3)
    2: count_b      (-1: 2,  +1: 3)
    3: color_swap   (-1: canonical (c1 on A, c2 on B), +1: swapped (c2 on A, c1 on B))
    4: layout_form  (-1: rows ("first group top"), +1: named ("A on top, B below"))
    5: order_flip   (-1: A mentioned first, +1: B mentioned first)
    6: title_banner (-1: clean no text, +1: top horizontal title sign)
    7: scene_bg     (-1: plain white surface, +1: warm natural wooden table)
- Uses exact Resolution-V parity codes H = (h1, h2, h1 ^ h2) with wt(h) >= 5 (280 valid codes),
  selecting a 64-run coset where all 1 + 8 + 28 = 37 intercept, 1st-order main effects, and
  2nd-order pairwise interactions are strictly mutually orthogonal (D^T D = 64 I_37).
- Separates 1st-order lexical/concept effects, 2nd-order compositional binding/layout interactions,
  and unaliased >=3rd-order residuals (27 DOF) via Parseval's identity.
- Also provides SEFT 13 full-table aliasing cost & SEFT 19-23 minimax-regret subset selection.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from itertools import combinations
from typing import Any

import numpy as np

FACTORS: tuple[tuple[str, str, str], ...] = (
    ("lang", "en", "zh"),
    ("count_a", "2", "3"),
    ("count_b", "2", "3"),
    ("color_swap", "canonical", "swapped"),
    ("layout_form", "rows", "named"),
    ("order_flip", "A_first", "B_first"),
    ("title_banner", "none", "title"),
    ("scene_bg", "white", "wood"),
)

# 4 unseen, visually distinct, easy-to-count families verified disjoint from legacy H1-H12 suites.
# Tuple: (zh_a_with_clf, en_a, zh_b_with_clf, en_b, zh_c1, en_c1, zh_c2, en_c2, zh_title, en_title)
EVAL_FAMILIES: tuple[tuple[str, ...], ...] = (
    ("个哨子", "whistles", "把订书机", "staplers", "红", "red", "蓝", "blue", "清岚", "PLUME"),
    ("把平底锅", "frying pans", "只保龄球瓶", "bowling pins", "黄", "yellow", "紫", "purple", "松泉", "CREST"),
    ("个哑铃", "dumbbells", "顶安全帽", "hard hats", "绿", "green", "橙", "orange", "青禾", "BLUFF"),
    ("把放大镜", "magnifying glasses", "只卷尺", "tape measures", "蓝", "blue", "红", "red", "云溪", "GLADE"),
)

# Default canonical Resolution-V code from SEFT-13 (wt(31)=5, wt(227)=5, wt(252)=6).
DEFAULT_PARITY_CODE: tuple[int, int, int] = (31, 227, 252)


def fingerprint(text: str) -> str:
    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).strip()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def resolution_v_codes() -> list[tuple[int, int, int]]:
    """Return all 280 distinct Resolution-V 2-generator parity subgroups in GF(2)^8."""
    high = [v for v in range(256) if v.bit_count() >= 5]
    return sorted(
        {
            tuple(sorted((a, b, a ^ b)))
            for a, b in combinations(high, 2)
            if (a ^ b).bit_count() >= 5
        }
    )


def walsh_matrix(n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Return popcount weights (2^n,) and Walsh matrix W[x, S] = (-1)^popcount(x & S)."""
    size = 1 << n
    wt = np.array([v.bit_count() for v in range(size)], dtype=np.int32)
    x = np.arange(size, dtype=np.int32)
    W = 1 - 2 * (wt[x[:, None] & x[None, :]] % 2)
    return wt, W.astype(np.float64)


def butterfly_walsh(data: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard transform along axis -1."""
    a = np.array(data, dtype=np.float64, copy=True)
    orig_ndim = a.ndim
    if orig_ndim == 1:
        a = a[None, :]
    n = a.shape[1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Expected power-of-two length, got {n}")
    k = 1
    while k < n:
        view = a.reshape(a.shape[0], -1, 2 * k)
        low = view[:, :, :k].copy()
        hi = view[:, :, k:]
        view[:, :, :k] = low + hi
        hi[:] = low - hi
        k *= 2
    return a[0] if orig_ndim == 1 else a


def cosets(code: tuple[int, int, int] = DEFAULT_PARITY_CODE) -> list[np.ndarray]:
    """Partition {0..255} into 4 disjoint 64-run Resolution-V cosets."""
    if len(code) != 3 or (code[0] ^ code[1]) != code[2] or min(v.bit_count() for v in code) < 5:
        raise ValueError(f"Invalid Resolution-V parity code: {code}")
    _, W = walsh_matrix(8)
    idx = (W[:, code[0]] > 0).astype(int) * 2 + (W[:, code[1]] > 0).astype(int)
    out = [np.flatnonzero(idx == t) for t in range(4)]
    if any(len(c) != 64 for c in out):
        raise AssertionError("Cosets must each have size 64")
    return out


def low_order_masks(max_order: int = 2, n: int = 8) -> np.ndarray:
    """Return sorted bitmasks S in {0..2^n-1} with popcount(S) <= max_order."""
    return np.array([m for m in range(1 << n) if m.bit_count() <= max_order], dtype=np.int32)


def mask_name(mask: int) -> str:
    if mask == 0:
        return "intercept"
    parts = [FACTORS[j][0] for j in range(len(FACTORS)) if (mask >> j) & 1]
    return " x ".join(parts)


def decode_state(state_idx: int) -> dict[str, int]:
    if not 0 <= state_idx < 256:
        raise ValueError(f"state_idx out of range: {state_idx}")
    return {FACTORS[j][0]: (state_idx >> j) & 1 for j in range(len(FACTORS))}


def make_factorial_prompt(family_idx: int, state_idx: int, *, coset_id: int = 0) -> dict[str, Any]:
    """Construct one bilingual prompt + atomic VLM checks for (family_idx, state_idx in 0..255)."""
    fam = EVAL_FAMILIES[family_idx]
    zh_a_clf, en_a, zh_b_clf, en_b, zh_c1, en_c1, zh_c2, en_c2, zh_title, en_title = fam
    zh_a_noun, zh_b_noun = zh_a_clf[1:], zh_b_clf[1:]
    zh_a_cl, zh_b_cl = zh_a_clf[0], zh_b_clf[0]

    bits = decode_state(state_idx)
    lang = "zh" if bits["lang"] else "en"
    n_a = 2 + bits["count_a"]
    n_b = 2 + bits["count_b"]
    if bits["color_swap"] == 0:
        zh_ca, en_ca, zh_cb, en_cb = zh_c1, en_c1, zh_c2, en_c2
    else:
        zh_ca, en_ca, zh_cb, en_cb = zh_c2, en_c2, zh_c1, en_c1
    layout_form = "named" if bits["layout_form"] else "rows"
    order_flip = bool(bits["order_flip"])
    has_banner = bool(bits["title_banner"])
    bg = "wood" if bits["scene_bg"] else "white"

    # Ground-truth top vs bottom row:
    # - In 'named', A is ALWAYS explicitly requested on top and B below, even if B is mentioned first!
    # - In 'rows', "first group on top, second group below" flips when order_flip=True!
    if layout_form == "named":
        top_en, bot_en = en_a, en_b
    else:
        top_en, bot_en = (en_b, en_a) if order_flip else (en_a, en_b)

    if lang == "zh":
        num_zh = {2: "两", 3: "三"}
        phrase_a = f"{num_zh[n_a]}{zh_a_cl}{zh_ca}色{zh_a_noun}"
        phrase_b = f"{num_zh[n_b]}{zh_b_cl}{zh_cb}色{zh_b_noun}"
        pair_text = f"{phrase_b}、{phrase_a}" if order_flip else f"{phrase_a}、{phrase_b}"
        bg_clause = "暖色调原木桌面上俯拍" if bg == "wood" else "纯白色桌面上俯拍"
        if layout_form == "rows":
            row_clause = "整齐分成上下两排，先提到的那一组放在上排，后提到的那一组放在下排。"
        else:
            row_clause = f"整齐分成上下两排，{zh_a_noun}放在上排，{zh_b_noun}放在下排。"
        if has_banner:
            banner_clause = f"画面正上方横放一块白底小标牌，单行黑色大字清晰写着「{zh_title}」，无其他文字。"
            title_target = zh_title
        else:
            banner_clause = "画面干净，没有任何文字或标牌。"
            title_target = ""
        prompt = f"{bg_clause}，桌面仅有{pair_text}。{row_clause}{banner_clause}所有物品彼此分开互不遮挡。"
    else:
        num_en = {2: "two", 3: "three"}
        phrase_a = f"{num_en[n_a]} {en_ca} {en_a}"
        phrase_b = f"{num_en[n_b]} {en_cb} {en_b}"
        pair_text = f"{phrase_b} and {phrase_a}" if order_flip else f"{phrase_a} and {phrase_b}"
        bg_clause = (
            "Top-down photograph on a warm natural wooden table."
            if bg == "wood"
            else "Top-down studio photograph on a plain white tabletop."
        )
        if layout_form == "rows":
            row_clause = (
                "Arrange them cleanly in two horizontal rows, with the first mentioned group "
                "in the top row and the second mentioned group in the bottom row."
            )
        else:
            row_clause = (
                f"Arrange them cleanly in two horizontal rows, with the {en_a} "
                f"in the top row and the {en_b} in the bottom row."
            )
        if has_banner:
            banner_clause = (
                f' Place a small white horizontal sign along the very top edge reading "{en_title}" '
                "in bold black uppercase letters on one line, with no other text anywhere."
            )
            title_target = en_title
        else:
            banner_clause = " Keep the image completely free of any text, signs, or labels."
            title_target = ""
        prompt = f"{bg_clause} Show only {pair_text}. {row_clause}{banner_clause} Every object is clearly separated and none overlap."

    bg_check = (
        "The objects rest on a warm wooden table surface."
        if bg == "wood"
        else "The objects rest on a plain white surface."
    )
    banner_check = (
        f"The main sign or title reads exactly {title_target}."
        if has_banner
        else "There is no visible text banner, sign, or lettering in the picture."
    )

    # Atomic checks: all 7 checks map 1-to-1 to concrete visual factors.
    checks = [
        ("count_a", f"There are exactly {n_a} {en_a} clearly visible in the picture."),
        ("count_b", f"There are exactly {n_b} {en_b} clearly visible in the picture."),
        ("color_a", f"All visible {en_a} are {en_ca}."),
        ("color_b", f"All visible {en_b} are {en_cb}."),
        (
            "placement",
            f"The objects form two distinct horizontal rows with the {top_en} in the upper row and the {bot_en} in the lower row.",
        ),
        ("banner", banner_check),
        ("bg", bg_check),
    ]

    return {
        "id": f"f{family_idx}_s{state_idx:03d}",
        "kind": "factorial",
        "family": family_idx,
        "state_idx": state_idx,
        "coset_id": coset_id,
        "bits": bits,
        "lang": lang,
        "counts": [n_a, n_b],
        "objects": [en_a, en_b],
        "colors": [en_ca, en_cb],
        "layout_form": layout_form,
        "order_flip": order_flip,
        "top_object": top_en,
        "bottom_object": bot_en,
        "text": title_target,
        "bg": bg,
        "prompt": prompt,
        "checks": checks,
    }


def build_factorial_roster(
    families: tuple[int, ...] = (0,),
    *,
    code: tuple[int, int, int] = DEFAULT_PARITY_CODE,
    coset_map: tuple[int, ...] | None = None,
    full_256: bool = False,
) -> list[dict[str, Any]]:
    """Build the SEFT-13 Resolution-V factorial prompt roster.

    Default (`families=(0,)`, `full_256=False`) yields 64 strictly orthogonal prompts
    covering all 1 + 8 + 28 = 37 low-order effects with 27 unaliased >=3rd-order DOF.
    Use `families=(0, 1)` for 128 prompts across 2 independent families (or 4 families = 256).
    """
    cs = cosets(code)
    rows: list[dict[str, Any]] = []
    for k, fam_idx in enumerate(families):
        if full_256:
            indices = list(range(256))
            cid = -1
        else:
            cid = coset_map[k] if coset_map is not None else (k % 4)
            indices = cs[cid].tolist()
        for s_idx in indices:
            rows.append(make_factorial_prompt(fam_idx, s_idx, coset_id=cid))
    return rows


def build_wild_sanity_roster() -> list[dict[str, Any]]:
    """16 fresh bilingual non-factorial prompts (scene/object/space/poster-layout/OCR)
    for checking that architectural gains do not overfit the tabletop factorial grid.
    Verified disjoint from historical H1-H12 prompts.
    """
    specs = [
        (
            "w00",
            "scene",
            "zh",
            "黄昏海边的木栈道上停着一只橙色救生圈，远处灯塔亮起暖白色光束，写实摄影。",
            [
                ("s1", "A wooden pier or boardwalk by the sea is visible."),
                ("s2", "An orange lifebuoy sits on the boardwalk."),
                ("s3", "A lighthouse with a warm light appears in the distance."),
                ("s4", "The lighting matches dusk or sunset."),
            ],
            "",
        ),
        (
            "w01",
            "scene",
            "en",
            "A misty bamboo forest path after light rain, mossy stone steps winding upward, soft morning sunlight, film photography.",
            [
                ("s1", "A bamboo forest with mist is visible."),
                ("s2", "Stone steps with moss wind upward."),
                ("s3", "The ground looks damp after rain."),
                ("s4", "Soft natural daylight illuminates the scene."),
            ],
            "",
        ),
        (
            "w02",
            "space",
            "zh",
            "浅米色桌面，左边放着一只绿色玻璃花瓶，右边放着一本蓝色精装书，花瓶和书正中间是一颗黄色柠檬。",
            [
                ("s1", "A green glass vase is on the left."),
                ("s2", "A blue hardcover book is on the right."),
                ("s3", "A yellow lemon sits between the vase and the book."),
                ("s4", "All items rest on a light beige tabletop."),
            ],
            "",
        ),
        (
            "w03",
            "space",
            "en",
            "Studio shot on pale gray. A red ceramic mug sits directly on top of a closed wooden box, with a small brass key lying to the right of the box.",
            [
                ("s1", "A red ceramic mug rests directly on top of a wooden box."),
                ("s2", "A brass key lies to the right of the box."),
                ("s3", "The wooden box is closed."),
                ("s4", "The background is plain pale gray."),
            ],
            "",
        ),
        (
            "w04",
            "text",
            "zh",
            "正面拍摄一块深蓝色搪瓷门牌，正中央单行白色大字清楚写着「南山驿站」，没有其他任何字。",
            [
                ("banner", "The sign reads exactly 南山驿站."),
                ("s2", "The letters are white on a single horizontal line."),
                ("s3", "The sign is dark blue enamel."),
                ("s4", "No other text appears elsewhere in the picture."),
            ],
            "南山驿站",
        ),
        (
            "w05",
            "text",
            "en",
            'A clean rectangular wooden café sign with the exact white uppercase letters "PINE MILL" centered on one line, front view.',
            [
                ("banner", "The sign reads exactly PINE MILL."),
                ("s2", "The letters are white uppercase on one horizontal line."),
                ("s3", "The sign is made of wood."),
                ("s4", "It is photographed straight-on."),
            ],
            "PINE MILL",
        ),
        (
            "w06",
            "zh_layout_directive",
            "zh",
            "极简白底海报，版式为单行横排居中排版：上方用深绿色大字写标题「竹雨」，下方画一只青色茶盏。不要把排版说明印到画面里。",
            [
                ("banner", "The main title reads exactly 竹雨."),
                ("s2", "The title is dark green and placed above a celadon teacup."),
                ("s3", "The background is clean white."),
                ("s4", "Layout directive words like 单行 or 横排 are NOT printed in the image."),
            ],
            "竹雨",
        ),
        (
            "w07",
            "zh_layout_directive",
            "zh",
            "浅米色平面海报，采用上下两栏构图：上方是一只红色纸鹤，下方单行居中黑色粗体标题「纸鸢」。画面仅出现这两个汉字。",
            [
                ("banner", "The main title reads exactly 纸鸢."),
                ("s2", "A red origami crane appears above the title."),
                ("s3", "The title is black bold text centered below the crane."),
                ("s4", "Layout words like 单行 or 两栏 are NOT printed on the poster."),
            ],
            "纸鸢",
        ),
        (
            "w08",
            "json_layout",
            "zh",
            json.dumps(
                {
                    "summary": {
                        "meta": ["poster"],
                        "canvas": "single",
                        "caption": "米白底海报，上方深蓝色标题「霜月」，下方一只金色圆盘。",
                    },
                    "items": [
                        {
                            "label": "text",
                            "text": "霜月",
                            "caption": "单行横排，深蓝色大字",
                            "bbox": [-218, -196, -104, 196],
                        },
                        {
                            "label": "object",
                            "caption": "一只金色圆盘",
                            "bbox": [-56, -130, 196, 130],
                        },
                    ],
                    "bbox_coord_space": "abs_centralized",
                    "bbox_format": "yxyx",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            [
                ("banner", "The main title reads exactly 霜月."),
                ("s2", "The dark blue title appears above a golden disc."),
                ("s3", "The background is warm off-white."),
                ("s4", "No layout directive words such as 单行 appear printed in the poster."),
            ],
            "霜月",
        ),
        (
            "w09",
            "json_layout",
            "en",
            json.dumps(
                {
                    "summary": {
                        "meta": ["poster"],
                        "canvas": "single",
                        "caption": "Dark slate poster with white title HARBOR above a red paper boat.",
                    },
                    "items": [
                        {
                            "label": "text",
                            "text": "HARBOR",
                            "caption": "Single line, bold white uppercase letters",
                            "bbox": [-218, -204, -106, 204],
                        },
                        {
                            "label": "object",
                            "caption": "One red paper boat",
                            "bbox": [-54, -138, 194, 138],
                        },
                    ],
                    "bbox_coord_space": "abs_centralized",
                    "bbox_format": "yxyx",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            [
                ("banner", "The main title reads exactly HARBOR."),
                ("s2", "The white title is positioned above a red paper boat."),
                ("s3", "A single red paper boat is clearly visible."),
                ("s4", "The poster background is dark slate."),
            ],
            "HARBOR",
        ),
        (
            "w10",
            "count_zh",
            "zh",
            "白底俯拍，桌面上恰好有四颗绿色网球，排成一条横线，彼此间隔均匀。",
            [
                ("s1", "Tennis balls are clearly visible."),
                ("s2", "There are exactly four tennis balls."),
                ("s3", "All tennis balls are green."),
                ("s4", "They are arranged in one horizontal line on white."),
            ],
            "",
        ),
        (
            "w11",
            "count_en",
            "en",
            "Overhead flat lay on white paper: exactly four yellow pencils laid parallel in a neat row, no other objects.",
            [
                ("s1", "Pencils are clearly visible."),
                ("s2", "There are exactly four pencils."),
                ("s3", "All pencils are yellow."),
                ("s4", "They lie parallel on a white background."),
            ],
            "",
        ),
    ]
    rows = []
    for rid, cat, lang, prompt, checks, text in specs:
        rows.append(
            {
                "id": rid,
                "kind": "wild",
                "category": cat,
                "lang": lang,
                "prompt": prompt,
                "checks": checks,
                "text": text,
            }
        )
    return rows


def build_hard_wild_roster() -> list[dict[str, Any]]:
    """8 challenging real-world prompts (`h00..h07`, `kind='hard_wild'`) designed to prevent
    benchmark saturation once `w00..w11` reaches 11/12:
      - 5-object counting + color binding + single-row spatial ordering
      - Bilingual CN+EN poster typography & rare CJK characters ('曦澜', '鹤影')
      - Nested 3D spatial relations (inside / behind / left / right)
      - 4-item structured JSON poster
      - Complex English multi-attribute color-binding & reversed discourse order
      - Fine optical material & directional lighting realism
    Strictly disjoint from `EVAL_FAMILIES`, `TRAIN_FAMILIES`, and `w00..w11`.
    """
    specs = [
        (
            "h00",
            "hard_count5_en",
            "en",
            "Overhead flat lay on matte slate gray stone: exactly five small glass marbles arranged in one straight horizontal line from left to right — first red, second blue, third yellow, fourth green, and fifth white. Crisp separation, zero text.",
            [
                ("s1", "There are exactly five glass marbles visible."),
                ("s2", "The marbles form one straight horizontal line."),
                ("s3", "The leftmost marble is red and the rightmost marble is white."),
                ("s4", "There is no text or lettering anywhere in the picture."),
            ],
            "",
        ),
        (
            "h01",
            "hard_rare_cjk_poster",
            "zh",
            "极简米白色艺术展海报，上下两栏构图：上方是一枝深青色水墨梅花，下方正中央单行黑色粗体大字写着「曦澜」，底部无其他任何杂字，不要把排版说明印在画中。",
            [
                ("banner", "The main title reads exactly 曦澜."),
                ("s2", "A dark teal or ink plum blossom branch appears above the title."),
                ("s3", "The background is minimalist warm off-white."),
                ("s4", "No layout instruction words like 上下两栏 or 单行 appear printed on the poster."),
            ],
            "曦澜",
        ),
        (
            "h02",
            "hard_bilingual_poster",
            "zh",
            "深墨绿色平面海报，上方居中单行金色细衬线大字写着「鹤影」，正中央是一轮暖白色满月与黑色剪影松枝，底部小号英文无衬线字写着「AUTUMN 2026」，画面整洁克制。",
            [
                ("banner", "The main Chinese title reads exactly 鹤影."),
                ("s2", "A warm white full moon with dark pine branches appears in the center."),
                ("s3", "The English text AUTUMN 2026 appears near the bottom."),
                ("s4", "The poster background is deep dark green."),
            ],
            "鹤影",
        ),
        (
            "h03",
            "hard_nested_space_en",
            "en",
            "Natural daylight studio photograph on a light oak table: a small yellow rubber duck sits inside a transparent glass bowl in the center; directly behind the bowl stands a tall blue ceramic pitcher, and to the left of the bowl lies a single red apple.",
            [
                ("s1", "A yellow rubber duck sits inside a clear glass bowl."),
                ("s2", "A tall blue ceramic pitcher stands behind the glass bowl."),
                ("s3", "A single red apple lies to the left of the glass bowl."),
                ("s4", "All objects rest on a light wooden table."),
            ],
            "",
        ),
        (
            "h04",
            "hard_order_bind_en",
            "en",
            "Clean top-down photo on plain white paper showing only three emerald green dice and two crimson wooden chess rooks. Arrange them into two horizontal rows with the second mentioned group in the top row and the first mentioned group in the bottom row. No text.",
            [
                ("s1", "There are exactly three green dice clearly visible."),
                ("s2", "There are exactly two red chess rooks clearly visible."),
                ("s3", "The red chess rooks form the upper row and the green dice form the lower row."),
                ("s4", "There is no visible text or sign in the picture."),
            ],
            "",
        ),
        (
            "h05",
            "hard_json_4item",
            "en",
            json.dumps(
                {
                    "summary": {
                        "meta": ["poster"],
                        "canvas": "single",
                        "caption": "Warm cream editorial poster with dark navy title SOLSTICE at top, two terracotta vases in upper-middle row, three brass candlesticks in lower row, and small footer GALLERY.",
                    },
                    "items": [
                        {
                            "label": "text",
                            "text": "SOLSTICE",
                            "caption": "Centered single-line bold dark navy uppercase heading",
                            "bbox": [-224, -200, -130, 200],
                        },
                        {
                            "label": "object",
                            "caption": "Two terracotta ceramic vases side by side",
                            "bbox": [-106, -180, 28, 180],
                        },
                        {
                            "label": "object",
                            "caption": "Three slender brass candlesticks lined up",
                            "bbox": [46, -180, 188, 180],
                        },
                        {
                            "label": "text",
                            "text": "GALLERY",
                            "caption": "Small centered uppercase footer text",
                            "bbox": [204, -120, 238, 120],
                        },
                    ],
                    "bbox_coord_space": "abs_centralized",
                    "bbox_format": "yxyx",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            [
                ("banner", "The main top title reads exactly SOLSTICE."),
                ("s2", "Two terracotta vases appear above three brass candlesticks."),
                ("s3", "The smaller footer text GALLERY appears at the bottom."),
                ("s4", "The poster background is warm cream."),
            ],
            "SOLSTICE",
        ),
        (
            "h06",
            "hard_nested_space_zh",
            "zh",
            "自然侧光实拍浅灰色水泥台面：正中是一只敞开的浅棕色藤编篮，篮子里装着三颗紫红色无花果；藤篮右侧立着一只透明玻璃水杯装满半杯清水，藤篮左侧横放着一把银色餐刀，画面无文字。",
            [
                ("s1", "An open woven rattan basket sits in the center holding purple figs."),
                ("s2", "A clear glass cup with water stands to the right of the basket."),
                ("s3", "A silver table knife lies to the left of the basket."),
                ("s4", "There is no visible text or watermark in the image."),
            ],
            "",
        ),
        (
            "h07",
            "hard_optics_detail_en",
            "en",
            "Macro editorial photography on a dark walnut desk: a faceted crystal prism casts a distinct rainbow spectrum across an open blank cream notebook page beside a matte black fountain pen with a gold nib, dramatic warm window side-lighting.",
            [
                ("s1", "A clear crystal prism is visible on or beside an open notebook."),
                ("s2", "A visible rainbow light spectrum is cast onto the page or desk."),
                ("s3", "A matte black fountain pen with a gold nib lies beside the notebook."),
                ("s4", "Warm directional side lighting illuminates the dark wood desk."),
            ],
            "",
        ),
    ]
    rows = []
    for rid, cat, lang, prompt, checks, text in specs:
        rows.append(
            {
                "id": rid,
                "kind": "hard_wild",
                "category": cat,
                "lang": lang,
                "prompt": prompt,
                "checks": checks,
                "text": text,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# SEFT 12-13 Exact Walsh-Fourier Decomposition (64-run Resolution-V or 256-run Full)
# ---------------------------------------------------------------------------


def analyze_factorial_coset(
    state_indices: np.ndarray | list[int],
    values: np.ndarray | list[float],
    *,
    max_order: int = 2,
) -> dict[str, Any]:
    """Exact orthogonal Walsh-Fourier variance decomposition on a Resolution-V coset (64 runs)
    or full 2^8 table (256 runs).

    Returns:
      - mean, total_var, total_rms
      - order_power: dict of {1: sum f_S^2 (|S|=1), 2: sum f_S^2 (|S|=2), 'residual': unaliased >=3}
      - order_fraction: fraction of total variance explained by 1st, 2nd, >=3rd order
      - main_effects: sorted list of 8 main effect dicts (name, coef, power, frac)
      - interactions: sorted list of 28 pairwise interaction dicts (name, coef, power, frac)
      - design_orthogonality_err: max |D^T D / N - I| (must be < 1e-12 for valid Resolution-V!)
    """
    idx = np.asarray(state_indices, dtype=np.int32)
    y = np.asarray(values, dtype=np.float64)
    n_runs = len(idx)
    if y.shape != (n_runs,) or n_runs not in (64, 256):
        raise ValueError(f"Expected 64 (Resolution-V) or 256 (full) runs, got {y.shape}")
    if len(set(idx.tolist())) != n_runs:
        raise ValueError("Duplicate state indices in factorial design")

    wt, W = walsh_matrix(8)
    low = low_order_masks(max_order, 8)
    D = W[idx][:, low]  # [N, 37]
    gram = (D.T @ D) / n_runs
    ortho_err = float(np.max(np.abs(gram - np.eye(len(low)))))
    if ortho_err > 1e-10:
        raise ValueError(
            f"Design matrix is NOT orthogonal for order <= {max_order} (max err {ortho_err:.3e})"
        )

    # Exact orthogonal projection onto intercept + 1st-order + 2nd-order basis
    coefs = (D.T @ y) / n_runs  # [37]
    yhat = D @ coefs
    resid = y - yhat
    mean = float(coefs[0])
    total_var = float(np.mean((y - mean) ** 2))
    resid_var = float(np.mean(resid ** 2))

    low_wt = wt[low]
    p1 = float(np.sum(coefs[low_wt == 1] ** 2))
    p2 = float(np.sum(coefs[low_wt == 2] ** 2))

    # Verify Parseval identity on the N runs: total_var == p1 + p2 + resid_var
    parseval_err = abs((p1 + p2 + resid_var) - total_var)
    if parseval_err > 1e-10:
        raise ArithmeticError(f"Parseval identity violated: {parseval_err:.3e}")

    denom = max(total_var, 1e-12)
    main_effects = []
    interactions = []
    for m, c in zip(low.tolist(), coefs.tolist(), strict=True):
        w = m.bit_count()
        if w == 1:
            main_effects.append(
                {
                    "mask": m,
                    "name": mask_name(m),
                    "coef": c,
                    # Note: W[x, 1<<j] = +1 when bit j == 0 and -1 when bit j == 1,
                    # so E[y | bit=1] - E[y | bit=0] = -2 * coef.
                    "effect_diff": -2.0 * c,
                    "power": c * c,
                    "frac": (c * c) / denom if total_var > 1e-12 else 0.0,
                }
            )
        elif w == 2:
            interactions.append(
                {
                    "mask": m,
                    "name": mask_name(m),
                    "coef": c,
                    "power": c * c,
                    "frac": (c * c) / denom if total_var > 1e-12 else 0.0,
                }
            )
    main_effects.sort(key=lambda d: d["power"], reverse=True)
    interactions.sort(key=lambda d: d["power"], reverse=True)

    return {
        "n_runs": n_runs,
        "mean": mean,
        "total_var": total_var,
        "total_rms": math.sqrt(max(total_var, 0.0)),
        "order_power": {"1": p1, "2": p2, "3plus_resid": resid_var},
        "order_fraction": {
            "1": p1 / denom if total_var > 1e-12 else 0.0,
            "2": p2 / denom if total_var > 1e-12 else 0.0,
            "3plus_resid": resid_var / denom if total_var > 1e-12 else 0.0,
        },
        "r2_order1": p1 / denom if total_var > 1e-12 else 0.0,
        "r2_order2": (p1 + p2) / denom if total_var > 1e-12 else 0.0,
        "parseval_err": parseval_err,
        "design_orthogonality_err": ortho_err,
        "main_effects": main_effects,
        "interactions": interactions,
    }


def analyze_full_table_seft13(y_full: np.ndarray) -> dict[str, Any]:
    """SEFT-12/13 exact full-256 spectrum and aliasing risk across all 280 Resolution-V codes.
    y_full: shape [K, 256] (K families or metrics) or [256].
    """
    y = np.asarray(y_full, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    if y.shape[1] != 256:
        raise ValueError(f"Expected 256 columns, got {y.shape}")
    wt, _ = walsh_matrix(8)
    low = low_order_masks(2, 8)
    f = butterfly_walsh(y) / 256.0
    power = np.mean(f * f, axis=0)
    denom = float(power[1:].sum())
    by_order = [float(power[wt == r].sum()) for r in range(9)]
    tail = float(power[wt > 2].sum())
    codes = resolution_v_codes()
    alias_risks = []
    for H in codes:
        alias = np.array(H)[:, None] ^ low[None, :]
        alias_risks.append(float((tail + power[alias].sum()) / max(denom, 1e-12)))
    best_idx = int(np.argmin(alias_risks))
    return {
        "total_var": denom,
        "power_by_order": by_order,
        "fraction_by_order": [p / max(denom, 1e-12) for p in by_order],
        "oracle_order2_rel_rms": math.sqrt(tail / max(denom, 1e-12)),
        "mean_resV_rel_rms": math.sqrt(float(np.mean(alias_risks))),
        "best_code": list(codes[best_idx]),
        "best_resV_rel_rms": math.sqrt(alias_risks[best_idx]),
        "worst_resV_rel_rms": math.sqrt(max(alias_risks)),
    }


def analyze_arms_comparison(
    rows: list[dict[str, Any]],
    scores_by_arm: dict[str, dict[str, float]],
    *,
    reference_arm: str = "Qwen",
) -> dict[str, Any]:
    """Run SEFT 12-13 spectrum analysis per arm AND on gap (student - reference) per family."""
    fact_rows = [r for r in rows if r.get("kind") == "factorial"]
    by_family: dict[int, list[dict[str, Any]]] = {}
    for r in fact_rows:
        by_family.setdefault(int(r["family"]), []).append(r)

    report: dict[str, Any] = {"families": sorted(by_family), "arms": {}, "gaps": {}}
    for arm, sc in scores_by_arm.items():
        fam_results = {}
        for fam, frows in sorted(by_family.items()):
            s_idx = [r["state_idx"] for r in frows]
            vals = [float(sc[r["id"]]) for r in frows]
            fam_results[str(fam)] = analyze_factorial_coset(s_idx, vals)
        report["arms"][arm] = fam_results

    if reference_arm in scores_by_arm:
        ref_sc = scores_by_arm[reference_arm]
        for arm, sc in scores_by_arm.items():
            if arm == reference_arm:
                continue
            gap_results = {}
            for fam, frows in sorted(by_family.items()):
                s_idx = [r["state_idx"] for r in frows]
                deltas = [float(sc[r["id"]]) - float(ref_sc[r["id"]]) for r in frows]
                gap_results[str(fam)] = analyze_factorial_coset(s_idx, deltas)
            report["gaps"][f"{arm}_minus_{reference_arm}"] = gap_results
    return report


def select_minimax_probe_menu(
    arm_matrix: np.ndarray,
    *,
    budget: int = 16,
    noise_eta: float = 0.03,
) -> dict[str, Any]:
    """SEFT 19-23 inspired greedy minimax-discrimination probe menu selector.

    Given a matrix M of shape [A, N] (A historical candidate models/arms across N prompts),
    picks a subset S of size `budget` maximizing worst-case pairwise model separation
    relative to full-N mean differences, and computes whether each pair is certifiably
    separable above judge-noise bound `noise_eta`.
    """
    M = np.asarray(arm_matrix, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("Expected 2D [num_arms, num_prompts] matrix")
    A, N = M.shape
    budget = min(budget, N)
    if A < 2:
        return {"selected": list(range(budget)), "pairs": []}

    full_means = M.mean(axis=1)
    pairs = [(i, j) for i in range(A) for j in range(i + 1, A)]
    selected: list[int] = []
    remaining = set(range(N))

    for _ in range(budget):
        best_idx = -1
        best_err = float("inf")
        for cand in sorted(remaining):
            trial = selected + [cand]
            sub_means = M[:, trial].mean(axis=1)
            # Minimize worst-case distortion of pairwise model differences vs full N
            err = max(
                abs((sub_means[i] - sub_means[j]) - (full_means[i] - full_means[j]))
                for i, j in pairs
            )
            if err < best_err:
                best_err = err
                best_idx = cand
        selected.append(best_idx)
        remaining.remove(best_idx)

    sub_means = M[:, selected].mean(axis=1)
    pair_info = []
    for i, j in pairs:
        full_diff = float(full_means[i] - full_means[j])
        sub_diff = float(sub_means[i] - sub_means[j])
        worst_gap = abs(sub_diff - full_diff)
        certifiable = abs(sub_diff) > (worst_gap + 2.0 * noise_eta)
        pair_info.append(
            {
                "pair": [i, j],
                "full_diff": full_diff,
                "subset_diff": sub_diff,
                "approximation_err": worst_gap,
                "noise_eta": noise_eta,
                "certifiably_separable": certifiable,
            }
        )
    return {
        "budget": budget,
        "total_prompts": N,
        "selected_indices": selected,
        "max_pair_error": max(p["approximation_err"] for p in pair_info),
        "pairs": pair_info,
    }


def format_spectrum_summary(analysis: dict[str, Any], title: str = "") -> str:
    """Human-readable concise summary of 1st-order vs 2nd-order vs >=3rd-order decomposition."""
    lines = []
    if title:
        lines.append(f"=== {title} ===")
    frac = analysis["order_fraction"]
    lines.append(
        f"Mean={analysis['mean']:.4f} | RMS={analysis['total_rms']:.4f} | "
        f"Order-1={100*frac['1']:.1f}% | Order-2={100*frac['2']:.1f}% | "
        f"Order-3+={100*frac['3plus_resid']:.1f}% (ortho_err={analysis['design_orthogonality_err']:.1e})"
    )
    top_m = ", ".join(
        f"{d['name']}={d['effect_diff']:+.3f} ({100*d['frac']:.1f}%)"
        for d in analysis["main_effects"][:4]
    )
    top_i = ", ".join(
        f"{d['name']}={d['coef']:+.3f} ({100*d['frac']:.1f}%)"
        for d in analysis["interactions"][:4]
    )
    lines.append(f"  Top 1st-order (L1-L0): {top_m}")
    lines.append(f"  Top 2nd-order (bind):  {top_i}")
    return "\n".join(lines)
