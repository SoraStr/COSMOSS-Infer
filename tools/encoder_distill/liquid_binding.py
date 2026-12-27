"""Opt-in generator for two coloured groups. The original H6 input path stays unchanged."""

import argparse
import re
from pathlib import Path

ZH_NUM = {"2": "两", "3": "三", "4": "四"}
EN_NUM = {"2": "two", "3": "three", "4": "four"}


def describe(lang, count, colour, noun):
    n = str(count).strip()
    colour = colour.strip()
    noun = noun.strip()
    if n not in ZH_NUM:
        raise ValueError("数量请选择 2、3 或 4。")
    if lang == "zh":
        if not re.fullmatch("[\u4e00-\u9fff]{1,6}", colour) or colour == "色":
            raise ValueError("请填写中文颜色，例如红色。")
        if not re.fullmatch(
            "[个只把本枚支顶双盏辆颗条朵张架件台块盒瓶套棵匹座串根杯盘份盆袋面][\u4e00-\u9fff]{1,18}",
            noun,
        ):
            raise ValueError("物品请以量词开头，例如“个气球”“本笔记本”。")
        return ZH_NUM[n] + noun[0] + colour.removesuffix("色") + "色" + noun[1:]
    if lang != "en" or not all(
        re.fullmatch("[A-Za-z]+(?:[ -][A-Za-z]+){0,4}", s) for s in (colour, noun)
    ):
        raise ValueError("请填写英文颜色与复数物品名称。")
    return " ".join((EN_NUM[n], colour, noun))


def prompt(lang, first, second):
    a, b = (describe(lang, *item) for item in (first, second))
    if lang == "zh":
        return f"白底俯拍，仅有{a}和{b}。所有物品互不遮挡。"
    return f"Overhead view on white. Show only {a} and {b}. None overlap."


def main():
    p = argparse.ArgumentParser(description="两组物品的独立构图，适用于白底俯拍。")
    p.add_argument("--lang", choices=["zh", "en"])
    for key in ("first", "second"):
        p.add_argument(
            "--" + key, nargs=3, metavar=("数量", "颜色", "量词与物品或英文复数")
        )
    p.add_argument("--output", type=Path)
    opts = p.parse_args()
    lang = opts.lang or input("提示语言（zh 或 en，回车默认 zh）  ").strip() or "zh"
    if lang not in ("zh", "en"):
        p.error("请选择 zh 或 en。")

    def ask(label):
        print(label)
        n = input("数量（2、3 或 4）  ")
        colour = input("颜色（例  红色）  " if lang == "zh" else "颜色（例  red）  ")
        noun = input(
            "量词和名称（例  个气球）  "
            if lang == "zh"
            else "英文复数（例  balloons）  "
        )
        return n, colour, noun

    try:
        text = prompt(lang, opts.first or ask("第一组"), opts.second or ask("第二组"))
    except ValueError as e:
        p.error(str(e))
    if opts.output:
        if opts.output.suffix != ".txt":
            p.error("提示词文件扩展名应为 .txt。")
        opts.output.parent.mkdir(exist_ok=True, parents=True)
        with opts.output.open("x", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
