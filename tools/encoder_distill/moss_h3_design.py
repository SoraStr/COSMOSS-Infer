"""H3 matched X edits. A–D share the same context, Y operation and four corners."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import product

import moss_h23_data as old
from moss_h23_data import hp, hq, mc, require

SCENES = (
    ("铜器修复室", "a bronze restoration room"),
    ("竹编工坊", "a basket weaving studio"),
    ("河口灯塔", "an estuary lighthouse"),
    ("山地气象站", "a mountain weather station"),
    ("室内冰场", "an indoor ice rink"),
    ("香料铺", "a spice shop"),
    ("渡轮候船室", "a ferry waiting room"),
    ("报纸印刷厂", "a newspaper pressroom"),
    ("植物标本室", "a herbarium"),
    ("小镇邮局", "a village post office"),
    ("纺织展厅", "a textile gallery"),
    ("铁路调度室", "a railway control room"),
)
CELLS = ("A", "B", "C", "D")
EDITS = 4
N = len(SCENES)
# Each familiar X pair is attested in both H2 training languages, including the exact box values.
OBJ = ((0, 2), (1, 3), (4, 5), (6, 7))
COL = ((0, 1), (2, 3), (4, 5), (6, 7))
NOVEL_OBJECTS = (
    ("风铃", "wind chime"),
    ("望远镜", "telescope"),
    ("墨水瓶", "inkwell"),
    ("雨靴", "rain boot"),
    ("打字机", "typewriter"),
    ("怀表", "pocket watch"),
    ("算盘", "abacus"),
    ("螺丝刀", "screwdriver"),
)
NOVEL_COLORS = (
    ("藏青", "navy"),
    ("柠黄", "lemon"),
    ("玫红", "magenta"),
    ("松石绿", "sea green"),
    ("烟灰", "smoke gray"),
    ("赭石", "ochre"),
    ("琥珀", "amber"),
    ("薄荷绿", "mint green"),
)
NOVEL_ROOTS = (("潮", "TIDE"), ("枫", "MAPLE"), ("星", "STAR"), ("风", "WIND"))
BOX_START = (-140, -159, -184, -199)


# Retain the same direction across X edits. Count/direction/context are never called unseen.
def factors(lang, kind, edit, novel):
    j = hp.LANGUAGES.index(lang)
    zh = j == 0
    if kind == "object_position":
        x = (
            [NOVEL_OBJECTS[2 * edit + t][j] for t in range(2)]
            if novel
            else [hp.OBJECTS[i][j] for i in OBJ[edit]]
        )
        y = ["左边", "右边"] if zh else ["to the left of", "to the right of"]
    elif kind == "attribute_count":
        x = (
            [NOVEL_COLORS[2 * edit + t][j] for t in range(2)]
            if novel
            else [hp.COLORS[i][j] for i in COL[edit]]
        )
        y = ["三", "六"] if zh else ["three", "six"]
    elif kind == "title_position":
        root = NOVEL_ROOTS[edit][j] if novel else hp.ROOTS["train"][(0, 2, 3, 1)[edit]][j]
        x = [root + ("" if zh else " ") + t[j] for t in hp.ENDINGS[edit]]
        y = [mc._json([-197, a, -97, a + 158]) for a in (-144, 88)]
    elif kind == "bbox_context":
        # New absolute Y coordinate, unchanged width, height and horizontal displacement.
        top = 12 + int(novel)
        x = [mc._json([top, a, top + 120, a + 104]) for a in (BOX_START[edit], BOX_START[edit] + 240)]
        y = (
            ["奶油色纸面，平面色块", "暗色展板，浮雕质感"]
            if zh
            else ["Ivory paper and flat colors", "Dark board with raised relief"]
        )
    else:
        raise ValueError(kind)
    return x, y


def template(lang, kind, scene, new):
    zh = lang == "zh"
    j = int(not zh)
    loc = SCENES[scene][j]
    style = hp.STYLES[scene % 5][j]
    prefix = f"{loc}主题，{style}。" if zh else f"Theme: {loc}. A {style}. "
    if new:
        prefix = f"用{style}表现{loc}。" if zh else f"Depict {loc} in the style of a {style}. "
    if kind == "object_position":
        if zh:
            return prefix + (
                "在篮子的@Y@摆一件朱红色的@X@，两者分开。"
                if new
                else "朱红色的@X@在篮子的@Y@，两者分开。"
            )
        return prefix + (
            "Place the vermilion @X@ @Y@ the basket. Keep the objects apart."
            if new
            else "The vermilion @X@ is @Y@ the basket. Separate the objects."
        )
    if kind == "attribute_count":
        if zh:
            return prefix + (
                "背景只有一个银白色的茶壶，前景摆放恰好@Y@个@X@色的木箱。"
                if new
                else "恰好@Y@个@X@色的木箱在前景，后方只有一个银白色的茶壶。"
            )
        return prefix + (
            "Behind exactly @Y@ @X@ crates is a single silver teapot."
            if new
            else "Exactly @Y@ @X@ crates in front of a single silver teapot."
        )
    heading = (
        ("标题排成一行" if zh else "Title on one line")
        if new
        else ("单行标题" if zh else "Single line title")
    )
    obj = "湖蓝色花瓶" if zh else "turquoise vase"
    if kind == "title_position":
        return hq._poster(prefix, "@X@", obj, "@BOX@", [24, -57, 149, 57], heading).replace(
            "@BOX@", "@Y@"
        )
    title = "月桥" if zh else "MOON GATE"
    return hq._poster(prefix + "@Y@", title, obj, [-211, -192, -118, 192], "@BOX@", heading).replace(
        "@BOX@", "@X@"
    )


def linearize(text, lang):
    # Decode a completed poster so that plain and JSON use identical values, including coordinates.
    doc = json.loads(text)
    caption = doc["summary"]["caption"].strip()
    t, o = doc["items"]
    tb, ob = mc._json(t["bbox"]), mc._json(o["bbox"])
    if lang == "zh":
        return (
            f"单张海报。{caption} 标题文字「{t['text']}」，{t['caption']}，标题框 {tb}。"
            f"物体为{o['caption']}，物体框 {ob}。使用以画布中心为原点的绝对坐标，顺序 yxyx。"
        )
    return (
        f"Single poster. {caption} Title text “{t['text']}”, {t['caption']}, title box {tb}. "
        f"Object: {o['caption']}, object box {ob}. Use absolute coordinates centered on the canvas, in yxyx order."
    )


def value(row, axis):
    a, b = row["spans"][axis]
    return row["prompt"][a:b]


def train_check(cfg):
    # Assert membership on actual reconstructed training slots, not a vocabulary guess.
    _, blocked = old.legacy(cfg)
    blocked.update(mc._fingerprint(r["prompt"]) for r in old.fresh(blocked))
    p = hp._generate(dict(per_cell=dict(train=256, dev=48), seed=42), set())
    q = hq._generate(dict(train=64, dev=12), 42, {mc._fingerprint(r["prompt"]) for r in p})
    seen = defaultdict(set)
    for i in range(0, len(q), 4):
        r = q[i]
        if r["split"] == "train":
            seen[r["language"], r["kind"]].add(frozenset((value(r, 0), value(q[i + 1], 0))))
    for lang, kind in product(hp.LANGUAGES, hq.KINDS):
        vocab = set().union(*seen[lang, kind])
        for e in range(EDITS):
            familiar, y = factors(lang, kind, e, False)
            novel, y2 = factors(lang, kind, e, True)
            require(
                y == y2 and frozenset(familiar) in seen[lang, kind],
                f"Missing training edit {lang} {kind} {familiar}",
            )
            require(vocab.isdisjoint(novel), f"Novel X leaked into H2 task {lang} {kind}")
    return blocked


def generate(cfg):
    blocked = train_check(cfg)
    output = {}
    for kind, lang in product(
        ("object_position", "attribute_count", "title_position", "bbox_context"), hp.LANGUAGES
    ):
        layouts = kind in hq.KINDS[:2]
        for fmt in ("json", "linear") if layouts else ("plain",):
            key = f"{kind}-{lang}-{fmt}"
            rows = []
            for c, e, scene in product(CELLS, range(EDITS), range(N)):
                group = f"{key}-{c}-{e}-{scene:02d}"
                t = template(lang, kind, scene, c in "CD")
                x, y = factors(lang, kind, e, c in "BD")
                skeletons = set()
                for side, (i, j) in enumerate(hq.CORNERS):
                    text, spans = hq._render(t, x[i], y[j])
                    if fmt == "linear":
                        text = linearize(text, lang)
                        spans = []
                        for slot in (x[i], y[j]):
                            require(text.count(slot) == 1, "Ambiguous linearized slot")
                            start = text.index(slot)
                            spans.append([start, start + len(slot)])
                    fp = mc._fingerprint(text)
                    require(
                        fp not in blocked and not hp._forbidden(text), f"Duplicate or excluded {group}"
                    )
                    blocked.add(fp)
                    item = dict(
                        idx=len(rows),
                        group=group,
                        scene=scene,
                        cell=c,
                        edit=e,
                        kind=kind,
                        language=lang,
                        fmt=fmt,
                        side=side,
                        split="dev",
                        source="h3_quad",
                        synthetic=True,
                        prompt=text,
                        spans=spans,
                    )
                    require(value(item, 0) == x[i] and value(item, 1) == y[j], "Corner label mismatch")
                    for a, b in sorted(spans, reverse=True):
                        text = text[:a] + "#" + text[b:]
                    skeletons.add(text)
                    rows.append(item)
                require(len(skeletons) == 1, "Non-target text changed")
            output[key] = rows
    require(
        len(output) == 12 and all(len(v) == 4 * 4 * EDITS * N for v in output.values()),
        "Incomplete H3 grid",
    )
    return output
