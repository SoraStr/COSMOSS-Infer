"""Optional single-title Chinese poster template for the offline H6 package."""

import argparse
import json
from datetime import datetime
from pathlib import Path


def template(title, background, colour, subject, above):
    if not all(
        isinstance(s, str) and s.strip() for s in (title, background, colour, subject)
    ):
        raise ValueError("请填写标题、背景色、文字颜色和主图。")
    if any(c in title for c in ("\n", "\r")):
        raise ValueError("此模板只支持单行标题。")
    position = "上方" if above else "下方"
    tb, ob = (
        ([-208, -214, -97, 214], [-62, -133, 211, 133])
        if above
        else ([101, -214, 209, 214], [-207, -133, 70, 133])
    )
    spec = {
        "summary": {
            "meta": ["poster"],
            "canvas": "single",
            "caption": f"简明的{background}海报。{subject}的{position}是标题「{title}」。图片里只有这个标题和图案。",
        },
        "items": [
            {
                "label": "text",
                "text": title,
                "caption": f"one line，{colour}标题",
                "bbox": tb,
            },
            {"label": "object", "caption": subject, "bbox": ob},
        ],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }
    return json.dumps(spec, ensure_ascii=False, separators=(",", ":"))


def main():
    p = argparse.ArgumentParser(
        description="生成单行中文标题的结构化提示，支持导出为 JSON。"
    )
    p.add_argument("--title")
    p.add_argument("--background")
    p.add_argument("--colour")
    p.add_argument("--subject")
    p.add_argument("--position", choices=["above", "below"])
    p.add_argument("-o", "--output", type=Path)
    opts = p.parse_args()
    title = (
        opts.title
        if opts.title is not None
        else input("标题文字（示例  星河）  ").strip()
    )
    subject = (
        opts.subject
        or input("主图（默认  一颗黄色五角星）  ").strip()
        or "一颗黄色五角星"
    )
    background = (
        opts.background or input("背景色（默认  深蓝色）  ").strip() or "深蓝色"
    )
    colour = opts.colour or input("标题颜色（默认  白色）  ").strip() or "白色"
    if not opts.position:
        answer = input("标题放在图案上方或下方？回车默认下方  ").strip()
        if answer not in ("上方", "上", "下", "下方", ""):
            p.error("请输入上方或下方。")
        opts.position = "above" if answer.startswith("上") else "below"
    try:
        prompt = template(title, background, colour, subject, opts.position == "above")
    except ValueError as exc:
        p.error(str(exc))
    target = opts.output or Path("outputs") / datetime.now().strftime(
        "poster-%Y%m%d-%H%M%S-%f.json"
    )
    if target.suffix != ".json":
        p.error("输出文件应为 .json。")
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("x", encoding="utf-8") as f:
        f.write(prompt)
    print("已保存海报提示", target)


if __name__ == "__main__":
    main()
