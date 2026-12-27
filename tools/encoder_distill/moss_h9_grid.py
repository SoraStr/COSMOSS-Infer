"""Pilot data. No split shares object nouns with OPS-4 or any other split."""

import random
from itertools import product

from moss_ops4_grid import make

TRAIN = [
    ("本书", "books", "个花瓶", "vases"),
    ("把椅子", "chairs", "个足球", "soccer balls"),
    ("个苹果", "apples", "把雨伞", "umbrellas"),
    ("个梨", "pears", "顶帽子", "hats"),
    ("支铅笔", "pencils", "只杯子", "cups"),
    ("个背包", "backpacks", "架飞机", "airplanes"),
    ("个铃铛", "bells", "只小鸭", "ducklings"),
    ("只蝴蝶", "butterflies", "个甜甜圈", "donuts"),
    ("支蜡烛", "candles", "辆自行车", "bicycles"),
    ("把勺子", "spoons", "把钥匙", "keys"),
    ("只手表", "watches", "个盘子", "plates"),
    ("把吉他", "guitars", "个气球", "balloons"),
    ("个西瓜", "watermelons", "个盒子", "boxes"),
    ("支毛笔", "brushes", "个橘子", "oranges"),
    ("只海螺", "seashells", "个瓶子", "bottles"),
    ("只兔子", "rabbits", "个网球", "tennis balls"),
]
DEV = [
    ("个草莓", "strawberries", "把铲子", "shovels"),
    ("个相机", "cameras", "只袜子", "socks"),
    ("把锁", "locks", "个桃子", "peaches"),
    ("个蘑菇", "mushrooms", "只闹铃", "alarm bells"),
]
COLORS = [
    ("蓝", "blue"),
    ("黄", "yellow"),
    ("红", "red"),
    ("绿", "green"),
    ("紫", "purple"),
    ("橙", "orange"),
]


def grid(train):
    rows = []
    base = TRAIN if train else DEV
    rng = random.Random(915 if train else 1021)
    for i in range(len(base)):
        for j in range(6 if train else 2):
            a, b = base[i][:2], base[(i + j) % len(base)][2:]
            if (i + j) % 2:
                a, b = b, a
            c, d = rng.sample(COLORS, 2)
            for lang in ("zh", "en"):
                form = ["plain", "pad", "rows", "named"][(i + j + (lang == "en")) % 4]
                for x, y in product(range(2), repeat=2):
                    q = make((*a, *b, *c, *d), lang, x, y)
                    q["prompt"] = q.pop("variants")[form]
                    q.update(
                        id=("t" if train else "d") + str(len(rows)), family=i, form=form
                    )
                    rows.append(q)
    if len({q["prompt"] for q in rows}) != len(rows):
        raise ValueError("duplicate training item")
    return rows


def spans(row, offsets, prefix):
    """First mention only, using token overlaps. Returns owner, noun-mask and count code."""
    result = [[0, 0, 0] for _ in offsets]
    for i, (noun, phrase, n) in enumerate(
        zip(row["nouns"], row["phrases"], row["counts"], strict=True), 1
    ):
        a = prefix + row["prompt"].index(phrase)
        b = a + len(phrase)
        c = b - len(noun)
        if not phrase.endswith(noun):
            raise ValueError("phrase")
        for j, (lo, hi) in enumerate(offsets):
            if max(a, lo) < min(b, hi):
                if result[j][0]:
                    raise ValueError("overlap")
                result[j] = [i, int(hi > c), n - 1]
        if not any(o == i and flag for o, flag, _ in result):
            raise ValueError("no noun")
    return result
