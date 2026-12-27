"""H3.1. Balanced Cartesian X and Y edits, all in new scenes, both H3 wordings."""

from __future__ import annotations

from collections import defaultdict
from itertools import product

import moss_h3_design as prev
from moss_h23_data import hp, hq, mc, require

TASKS = ("object_position", "attribute_count")
LANGS = ("zh", "en")
TEMPLATES = ("orig", "rewrite")
XSETS = ("seen", "h3", "fresh")
YSETS = ("seen", "form", "fresh")
NX = 12
NY = 6
SCENES = (
    ("岩石展厅", "a rock exhibition hall"),
    ("木偶剧场", "a puppet theater"),
    ("野外观鸟站", "a birdwatching station"),
    ("地铁站台", "a subway platform"),
    ("航海学校", "a navigation school"),
    ("制琴工坊", "a violin workshop"),
    ("皮具店", "a leather goods store"),
    ("旧书交换站", "a book exchange"),
    ("度假村大厅", "a resort lobby"),
    ("露天电影院", "an outdoor cinema"),
    ("泥塑教室", "a clay sculpture classroom"),
    ("刺绣作坊", "an embroidery workshop"),
)
NS = len(SCENES)
EXTRA = {
    "object_position": (
        ("水壶", "kettle"),
        ("相框", "picture frame"),
        ("手电筒", "flashlight"),
        ("信封", "envelope"),
        ("口琴", "harmonica"),
        ("微型钢琴", "miniature piano"),
        ("漏斗", "funnel"),
        ("钥匙", "key"),
    ),
    "attribute_count": (
        ("栗棕", "chestnut"),
        ("乳白", "ivory"),
        ("草绿", "grass green"),
        ("浅紫", "lilac"),
        ("橙黄", "orange"),
        ("杏黄", "apricot"),
        ("天蓝", "sky blue"),
        ("桃红", "peach pink"),
    ),
}
YS = {
    "object_position": (
        (("左边", "右边"), ("to the left of", "to the right of")),
        (("上方", "下方"), ("above", "below")),
        (("左侧", "右侧"), ("on the left side of", "on the right side of")),
        (("上边", "下边"), ("higher than", "lower than")),
        (("左上方", "右下方"), ("to the upper left of", "to the lower right of")),
        (("右上方", "左下方"), ("to the upper right of", "to the lower left of")),
    ),
    "attribute_count": (
        (("三", "六"), ("three", "six")),
        (("四", "七"), ("four", "seven")),
        (("3", "6"), ("3", "6")),
        (("4", "7"), ("4", "7")),
        (("十", "十三"), ("ten", "thirteen")),
        (("十一", "十四"), ("eleven", "fourteen")),
    ),
}


def xpair(kind, lang, i):
    if i < 8:
        return tuple(prev.factors(lang, kind, i % 4, i >= 4)[0])
    return tuple(EXTRA[kind][2 * (i - 8) + a][LANGS.index(lang)] for a in range(2))


def ypair(kind, lang, j):
    return YS[kind][j][LANGS.index(lang)]


def wording(kind, lang, t, s):
    j = LANGS.index(lang)
    original = prev.template(lang, kind, s, t == "rewrite")
    require(original.count(prev.SCENES[s][j]) == 1, "Mismatched scene")
    return original.replace(prev.SCENES[s][j], SCENES[s][j])


def verify_edits():
    p = hp._generate({"per_cell": {"train": 256, "dev": 48}, "seed": 42}, set())
    q = hq._generate({"train": 64, "dev": 12}, 42, {mc._fingerprint(r["prompt"]) for r in p})
    train = defaultdict(set)
    for i in range(0, len(q), 4):
        r = q[i]
        if r["split"] != "train":
            continue
        for k in [0, 1]:
            train[r["kind"], r["language"], k].add(frozenset(prev.value(q[i + j], k) for j in range(4)))
    for kind, lang in product(TASKS, LANGS):
        for k, (n, seen, fn) in enumerate([(NX, 4, xpair), (NY, 2, ypair)]):
            pairs = train[kind, lang, k]
            vocab = set().union(*pairs)
            used = set()
            for idx in range(n):
                pair = frozenset(fn(kind, lang, idx))
                require(len(pair) == 2 and used.isdisjoint(pair), "Duplicate edit value")
                used.update(pair)
                require(
                    (pair in pairs if idx < seen else vocab.isdisjoint(pair)),
                    f"Wrong H2 slot status {kind} {lang} {k} {pair}",
                )


def generate(cfg):
    verify_edits()
    blocked = prev.train_check(cfg)
    blocked.update(mc._fingerprint(r["prompt"]) for rows in prev.generate(cfg).values() for r in rows)
    data = {}
    for kind, lang, t in product(TASKS, LANGS, TEMPLATES):
        key = f"{kind}-{lang}-{t}"
        rows = []
        for x, y, s in product(range(NX), range(NY), range(NS)):
            template = wording(kind, lang, t, s)
            xs, ys = xpair(kind, lang, x), ypair(kind, lang, y)
            name = f"{key}-{x:02d}-{y}-{s:02d}"
            for side, (i, j) in enumerate(hq.CORNERS):
                text, spans = hq._render(template, xs[i], ys[j])
                fp = mc._fingerprint(text)
                require(fp not in blocked and not hp._forbidden(text), f"Duplicate or held out {name}")
                blocked.add(fp)
                row = {
                    "idx": len(rows),
                    "group": name,
                    "kind": kind,
                    "language": lang,
                    "template": t,
                    "x": x,
                    "y": y,
                    "scene": s,
                    "xset": XSETS[x // 4],
                    "yset": YSETS[y // 2],
                    "side": side,
                    "source": "h31_quad",
                    "split": "dev",
                    "synthetic": True,
                    "prompt": text,
                    "spans": spans,
                }
                require(prev.value(row, 0) == xs[i] and prev.value(row, 1) == ys[j], "Edit mismatch")
                for axis, (a, b) in sorted(enumerate(spans), key=lambda u: u[1][0], reverse=True):
                    text = text[:a] + ("@X@" if axis == 0 else "@Y@") + text[b:]
                require(text == template, "Non-target change")
                rows.append(row)
        data[key] = rows
    require(len(data) == 8 and all(len(r) == 3456 for r in data.values()), "Incomplete Cartesian grid")
    return data
