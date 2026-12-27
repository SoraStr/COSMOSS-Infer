"""H7 development grid. Four corners per subject family. Preserve bilingual pairing."""

from moss_h4_prompts import poster
from moss_h7_format import rewrite

ARMS = ["Qwen", "Qwen-fmt", "H6-key", "H7-fmt"]
SEEDS = [2371, 8179]
POSTERS = [
    (
        "晨露",
        "清泉",
        "浅绿色",
        "墨绿色",
        "一滴水",
        "pale green",
        "dark green",
        "a water drop",
    ),
    (
        "晚霞",
        "暮光",
        "深紫色",
        "白色",
        "一轮橙色落日",
        "dark purple",
        "white",
        "an orange setting sun",
    ),
    (
        "向日葵",
        "太阳花",
        "白色",
        "黑色",
        "一朵黄色向日葵",
        "white",
        "black",
        "a yellow sunflower",
    ),
    (
        "茶时光",
        "一杯茶",
        "米色",
        "棕色",
        "一只白色茶杯",
        "beige",
        "brown",
        "a white teacup",
    ),
    (
        "城市夜色",
        "夜幕降临",
        "深蓝色",
        "黄色",
        "一栋亮着灯的高楼",
        "dark blue",
        "yellow",
        "a tall building with lit windows",
    ),
    (
        "森林来信",
        "林间邮局",
        "浅黄色",
        "绿色",
        "一个绿色邮筒",
        "pale yellow",
        "green",
        "a green mailbox",
    ),
    (
        "橙光",
        "果汁",
        "淡蓝色",
        "红色",
        "半个橙子",
        "pale blue",
        "red",
        "a halved orange",
    ),
    (
        "轻羽",
        "鸟羽",
        "黑色",
        "白色",
        "一根白色羽毛",
        "black",
        "white",
        "a white feather",
    ),
]
# Three quantity pairs across eight object pairs.
BINDINGS = [
    ("个气球", "balloons", "个礼盒", "gift boxes", "红", "red", "蓝", "blue", 2, 3),
    ("支铅笔", "pencils", "本笔记本", "notebooks", "黄", "yellow", "绿", "green", 2, 4),
    ("把钥匙", "keys", "把挂锁", "padlocks", "紫", "purple", "橙", "orange", 3, 4),
    ("只碗", "bowls", "只杯子", "cups", "蓝", "blue", "红", "red", 2, 3),
    ("个圆球", "spheres", "个立方体", "cubes", "绿", "green", "黄", "yellow", 2, 4),
    ("只袜子", "socks", "顶帽子", "hats", "橙", "orange", "紫", "purple", 3, 4),
    ("个盘子", "plates", "把勺子", "spoons", "红", "red", "绿", "green", 2, 3),
    (
        "辆玩具车",
        "toy cars",
        "架玩具飞机",
        "toy airplanes",
        "蓝",
        "blue",
        "黄",
        "yellow",
        2,
        4,
    ),
]


def roster():
    out = []

    def add(task, lang, i, x, y, prompt, checks, title=""):
        alt = rewrite(prompt)
        if alt == prompt or rewrite(alt) != alt:
            raise ValueError((prompt, alt))
        out.append(
            {
                "id": f"r{len(out):03d}",
                "category": task,
                "lang": lang,
                "family": i,
                "x": x,
                "y": y,
                "prompt": prompt,
                "alternate": alt,
                "checks": checks,
                "text": title,
            }
        )

    for i, rec in enumerate(POSTERS):
        t1, t2, bg, fg, obj, back, ink, depict = rec
        for x, title in enumerate((t1, t2)):
            for y in range(2):
                where, rel = ("上方", "above") if y else ("下方", "below")
                tb, ob = (
                    ([-208, -214, -97, 214], [-62, -133, 211, 133])
                    if y
                    else ([101, -214, 209, 214], [-207, -133, 70, 133])
                )
                desc = f"简明的{bg}海报。{obj}的{where}是标题「{title}」。图片里只有这个标题和图案。"
                p = poster(title, desc, obj, tb, ob, fg + "标题，单行")
                add(
                    "layout",
                    "zh",
                    i,
                    x,
                    y,
                    p,
                    [
                        "Exact main title.",
                        f"The title is in {ink} lettering on a single line {rel} the main graphic.",
                        f"The main graphic shows {depict}.",
                        f"The background is {back}.",
                    ],
                    title,
                )
    for i, (a, ae, b, be, c, ce, d, de, n, m) in enumerate(BINDINGS):
        for x in range(2):
            for y in range(2):
                u, v = (n, m) if not x else (m, n)
                ca, cb = (c, d) if not y else (d, c)
                ac, bc = (ce, de) if not y else (de, ce)
                z = "零一两三四"
                e = ["zero", "one", "two", "three", "four"]
                zh = f"白底俯拍，仅有{z[u]}{a}和{z[v]}{b}，前者全是{ca}色，后者全是{cb}色。所有物品互不遮挡。"
                en = f"Overhead view on white. Show only {e[u]} {ae} and {e[v]} {be}. The former are all {ac} and the latter are all {bc}. None overlap."
                checks = [
                    f"There are exactly {u} {ae}.",
                    f"There are exactly {v} {be}.",
                    f"There are {ae} and all of them are {ac}.",
                    f"There are {be} and all of them are {bc}.",
                ]
                for lang, p in [("zh", zh), ("en", en)]:
                    add("binding", lang, i, x, y, p, checks)
    if (
        len(out) != 96
        or len({r[k] for r in out for k in ("prompt", "alternate")}) != 192
    ):
        raise ValueError("bad grid")
    return out
