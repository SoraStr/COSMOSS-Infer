"""Bilingual row placement on new object pairs, two independent noise seeds."""

from itertools import product
from moss_ops4_grid import make

SEEDS = [13711, 24593]
FORMS = ["rows", "named"]
MODELS = ["Qwen", "Liquid"]
ARMS = [m + "-" + f for m in MODELS for f in FORMS]
FAMILIES = [
    ("个风筝", "kites", "只茶壶", "teapots", "红", "red", "蓝", "blue"),
    ("根香蕉", "bananas", "辆滑板车", "scooters", "黄", "yellow", "绿", "green"),
    ("个信封", "envelopes", "颗纽扣", "buttons", "蓝", "blue", "黄", "yellow"),
    ("根胡萝卜", "carrots", "只手提包", "handbags", "橙", "orange", "紫", "purple"),
]


def roster():
    rows = []
    for i, lang, x, y in product(
        range(len(FAMILIES)), ["zh", "en"], range(2), range(2)
    ):
        q = make(FAMILIES[i], lang, x, y)
        q["variants"] = {k: q["variants"][k] for k in FORMS}
        q.update(id=f"r{len(rows):03d}", family=i, prompt=q["variants"]["rows"])
        rows.append(q)
    return rows
