"""H8 two by two interventions on numeric form and explicit row placement."""

from itertools import product

SEEDS = [3491, 6827]
FORMS = ["words", "digits", "rows", "both"]
ARMS = [a + "-" + f for a in ("Qwen", "Liquid") for f in FORMS]
PAIRS = [
    ("个苹果", "apples", "把雨伞", "umbrellas", "红", "red", "蓝", "blue", 2, 3),
    (
        "只橡皮鸭",
        "rubber ducks",
        "辆自行车",
        "bicycles",
        "黄",
        "yellow",
        "绿",
        "green",
        2,
        4,
    ),
    (
        "顶棒球帽",
        "baseball caps",
        "只蝴蝶",
        "butterflies",
        "紫",
        "purple",
        "橙",
        "orange",
        3,
        4,
    ),
    ("个甜甜圈", "donuts", "艘帆船", "sailboats", "蓝", "blue", "红", "red", 2, 3),
    ("个梨", "pears", "个足球", "soccer balls", "绿", "green", "黄", "yellow", 2, 4),
    ("把椅子", "chairs", "个背包", "backpacks", "橙", "orange", "紫", "purple", 3, 4),
    ("辆小汽车", "cars", "个铃铛", "bells", "红", "red", "绿", "green", 2, 3),
    ("只手表", "wristwatches", "把吉他", "guitars", "蓝", "blue", "黄", "yellow", 2, 4),
]


def describe(lang, first, second, form):
    if form not in FORMS or lang not in ("zh", "en"):
        raise ValueError("format")

    def phrase(t):
        n, c, obj = t
        k = (
            str(n)
            if form in ("digits", "both")
            else (
                "零一两三四"[n]
                if lang == "zh"
                else ["zero", "one", "two", "three", "four"][n]
            )
        )
        return k + obj[0] + c + "色" + obj[1:] if lang == "zh" else f"{k} {c} {obj}"

    a, b = phrase(first), phrase(second)
    rows = form in ("rows", "both")
    if lang == "zh":
        return (
            f"白底俯拍，仅有{a}和{b}。"
            + ("分成两排，前一组在上排，后一组在下排。" if rows else "")
            + "所有物品互不遮挡。"
        )
    return (
        f"Overhead view on white. Show only {a} and {b}. "
        + (
            "Arrange in two rows, the first group on top and the second group below. "
            if rows
            else ""
        )
        + "None overlap."
    )


def roster():
    result = []
    for i, x, y, lang in product(range(len(PAIRS)), range(2), range(2), ("zh", "en")):
        p = PAIRS[i]
        n, m = p[8 + x], p[9 - x]
        a, b = p[1], p[3]
        c, d = p[5 + 2 * y], p[7 - 2 * y]
        e = int(lang == "en")
        first = (n, p[4 + 2 * y + e], p[e])
        second = (m, p[6 - 2 * y + e], p[2 + e])
        variants = {f: describe(lang, first, second, f) for f in FORMS}
        result.append(
            {
                "id": f"s{len(result):03d}",
                "category": "binding",
                "lang": lang,
                "family": i,
                "x": x,
                "y": y,
                "prompt": variants["words"],
                "variants": variants,
                "objects": [a, b],
                "counts": [n, m],
                "text": "",
                "checks": [
                    f"There are exactly {n} {a}.",
                    f"There are exactly {m} {b}.",
                    f"There are {a} and all of them are {c}.",
                    f"There are {b} and all of them are {d}.",
                ],
            }
        )
    if (
        len(result) != 64
        or len({v for r in result for v in r["variants"].values()}) != 256
    ):
        raise ValueError("grid")
    return result
