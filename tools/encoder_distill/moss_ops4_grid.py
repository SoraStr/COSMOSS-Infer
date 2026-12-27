"""Independent 2→3 edits on two objects. Each language has four wording controls."""

from itertools import product

SEEDS = [7951]
FORMS = ["plain", "pad", "rows", "named"]
MODELS = ["Qwen", "Liquid"]
ARMS = [a + "-" + v for a in MODELS for v in FORMS]
FAMILIES = [
    ("个柠檬", "lemons", "辆卡车", "trucks", "黄", "yellow", "蓝", "blue"),
    ("只手套", "gloves", "把扇子", "folding fans", "红", "red", "绿", "green"),
    ("个南瓜", "pumpkins", "只闹钟", "alarm clocks", "橙", "orange", "紫", "purple"),
    ("个水壶", "kettles", "只靴子", "boots", "绿", "green", "红", "red"),
    ("把锤子", "hammers", "个菠萝", "pineapples", "蓝", "blue", "黄", "yellow"),
    ("个茄子", "eggplants", "把梳子", "combs", "紫", "purple", "橙", "orange"),
]


def make(pair, lang, x, y, reverse=False):
    a, ea, b, eb, c, ec, d, ed = pair
    n, m = 2 + x, 2 + y
    if lang == "zh":
        left = "两三"[x] + a[0] + c + "色" + a[1:]
        right = "两三"[y] + b[0] + d + "色" + b[1:]
        head = (
            "白底俯拍，仅有"
            + ("、".join([right, left] if reverse else [left, right]))
            + "。"
        )
        tail = "所有物品互不遮挡。"
        clauses = [
            "",
            "白色的背景，从正上方向下拍摄，物品清晰可见。",
            "分成两排，前一组在上排，后一组在下排。",
            f"分成两排，{a[1:]}在上排，{b[1:]}在下排。",
        ]
    else:
        words = ["two", "three"]
        left = words[x] + " " + ec + " " + ea
        right = words[y] + " " + ed + " " + eb
        head = (
            "Overhead view on white. Show only "
            + (" and ".join([right, left] if reverse else [left, right]))
            + "."
        )
        tail = " None overlap."
        clauses = [
            "",
            " The background is white, with all objects seen directly from above and clearly visible.",
            " Arrange in two rows, the first group on top and the second group below.",
            f" Arrange in two rows, the {ea} on top and the {eb} below.",
        ]
    variants = {f: head + t + tail for f, t in zip(FORMS, clauses, strict=True)}
    return dict(
        lang=lang,
        x=x,
        y=y,
        counts=[n, m],
        objects=[ea, eb],
        nouns=[a[1:], b[1:]] if lang == "zh" else [ea, eb],
        colors=[ec, ed],
        phrases=[left, right],
        prompt=variants["plain"],
        variants=variants,
        category="binding",
        text="",
        checks=[
            f"There are exactly {n} {ea}.",
            f"There are exactly {m} {eb}.",
            f"There are {ea} and all of them are {ec}.",
            f"There are {eb} and all of them are {ed}.",
        ],
    )


def roster():
    out = []
    for i, lang, x, y in product(
        range(len(FAMILIES)), ("zh", "en"), range(2), range(2)
    ):
        out.append(
            dict(id=f"o{len(out):03d}", family=i, **make(FAMILIES[i], lang, x, y))
        )
    return out


def quads():
    items = roster()
    return [items[i : i + 4] for i in range(0, len(items), 4)]
