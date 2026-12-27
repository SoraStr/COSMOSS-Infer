"""Conservative, opt-in rewrites. No model, examples, answer key or benchmark import."""

import json
import re

ZH = re.compile(
    r"(?P<n1>[一二两三四])(?P<a>[^，。、和]+)和(?P<n2>[一二两三四])(?P<b>[^，。、和]+)，前者全是(?P<c>[^，。]+色)，后者全是(?P<d>[^，。]+色)。"
)
EN = re.compile(
    r"(?P<n1>two|three|four) (?P<a>[a-z ]+?) and (?P<n2>two|three|four) (?P<b>[a-z ]+?)\. The former are all (?P<c>[a-z]+) and the latter are all (?P<d>[a-z]+)\."
)
SINGLE = re.compile(r"([\u4e00-\u9fff]{1,5}色标题)，单行")


def rewrite(prompt):
    """Only change supported patterns. Leave unrelated user material untouched."""
    if prompt.lstrip().startswith("{"):
        try:
            data = json.loads(prompt)
        except ValueError:
            return prompt
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            return prompt
        changed = False
        for item in data["items"]:
            if (
                not isinstance(item, dict)
                or item.get("label") != "text"
                or not isinstance(item.get("text"), str)
            ):
                continue
            cap = item.get("caption")
            m = SINGLE.fullmatch(cap) if isinstance(cap, str) else None
            if m and item["text"] and "\n" not in item["text"]:
                item["caption"] = "one line，" + m[1]
                changed = True
        return (
            json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            if changed
            else prompt
        )
    if any(c in prompt for c in ("「", "」", "“", "”", '"', "'")):
        return prompt

    def zh(m):
        a, b = m["a"], m["b"]
        if (
            a[0] not in "个只把本枚支顶双盏辆颗条朵张架"
            or b[0] not in "个只把本枚支顶双盏辆颗条朵张架"
            or min(len(a), len(b)) < 2
        ):
            return m[0]
        return f"{m['n1']}{a[0]}{m['c']}{a[1:]}和{m['n2']}{b[0]}{m['d']}{b[1:]}。"

    def en(m):
        return f"{m['n1']} {m['c']} {m['a']} and {m['n2']} {m['d']} {m['b']}."

    return EN.sub(en, ZH.sub(zh, prompt))
