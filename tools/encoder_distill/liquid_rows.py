"""Explicit, opt-in named rows. Does not edit arbitrary prompts or change the H6 weights."""

import argparse
from pathlib import Path

from liquid_binding import describe


def prompt(lang, first, second):
    if any(str(r[0]).strip() not in ("2", "3") for r in (first, second)):
        raise ValueError("分排模式只测过 2、3 件。")
    a, b = [describe(lang, *r) for r in (first, second)]
    left, right = [r[2].strip()[int(lang == "zh") :] for r in (first, second)]
    if left.casefold() == right.casefold():
        raise ValueError("上下排请使用不同的物品名，避免指代不清。")
    if lang == "zh":
        return f"白底俯拍，仅有{a}、{b}。分成两排，{left}在上排，{right}在下排。所有物品互不遮挡。"
    return f"Overhead view on white. Show only {a} and {b}. Arrange in two rows, the {left} on top and the {right} below. None overlap."


def main():
    p = argparse.ArgumentParser(
        description="用物品名称指定上下两排。仅用于两类不同物品。"
    )
    p.add_argument("--lang", choices=["zh", "en"])
    for k in ("top", "bottom"):
        p.add_argument(
            "--" + k, nargs=3, metavar=("件数", "颜色", "带量词的物品名或英文复数")
        )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    lang = args.lang or input("提示语言（zh 或 en，回车默认 zh）  ").strip() or "zh"
    if lang not in ("zh", "en"):
        p.error("请选择 zh 或 en。")

    def ask(label):
        print(label)
        n = input("数量（2 或 3）  ")
        colour = input("颜色（例如蓝色）  " if lang == "zh" else "颜色（例如 blue）  ")
        noun = input(
            "量词和物品名（例如个信封）  "
            if lang == "zh"
            else "英文复数（例如 envelopes）  "
        )
        return n, colour, noun

    try:
        text = prompt(lang, args.top or ask("上排"), args.bottom or ask("下排"))
    except ValueError as e:
        p.error(str(e))
    if args.output:
        if args.output.suffix != ".txt":
            p.error("提示文件扩展名应为 .txt。")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text)


if __name__ == "__main__":
    main()
