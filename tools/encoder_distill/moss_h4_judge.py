"""Blinded, absolute questions on pixels. Never receives arm, prompt, paired image or hidden features."""

from __future__ import annotations

import re
import unicodedata

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
ASK = "Examine only what is visible in the picture. Is the following visual claim fully correct? Require all stated details, count carefully, and use left and right from the viewer's perspective. Answer Yes or No only. If uncertain, answer No. Claim: "
QUALITY = "Does this picture have a coherent, visually intelligible composition without major corruption such as random noise, severe distortion, or broken subjects? Judge visual integrity only. Ignore any text spelling. Answer Yes or No only."
OCR = "Transcribe only the most prominent lettering or main title in the picture, from left to right, then top to bottom. Keep the exact characters, language, case and spelling, even if misspelled. Do not translate or describe. If illegible or absent, output <none>."


def clean(text):
    s = unicodedata.normalize("NFKC", text).strip().strip("\"'“”‘’「」『』`")
    return re.sub(r"\s+", "", s)


def similarity(actual, ref):
    a, b = clean(actual), clean(ref)
    row = list(range(len(a) + 1))
    for i, letter in enumerate(b, 1):
        prev = row
        row = [i]
        for j, c in enumerate(a, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + int(letter != c)))
    return max(0.0, 1.0 - row[-1] / max(len(b), 1))


def metrics(row, answers):
    if len(row["checks"]) != 4:
        raise ValueError("Need four assertions")
    checks = []
    text = row.get("text", "")
    ocr = answers.get("ocr")
    for i in range(4):
        if i == 0 and text:
            checks.append(int(clean(ocr) == clean(text)))
        else:
            checks.append(int(answers["q" + str(i)]["margin"] > 0))
    q = int(answers["quality"]["margin"] > 0)
    detail = sum(checks) / 4 if not text else (sum(checks) + checks[0]) / 5
    return dict(
        checks=checks,
        detail=detail,
        quality=q,
        score=detail * q,
        strict=int(all(checks) and q),
        usable=int(checks[0] and sum(checks) >= 3 and q),
        exact=checks[0] if text else None,
        similarity=similarity(ocr, text) if text else None,
    )


def questions(row):
    for j, s in enumerate(row["checks"]):
        if row.get("text") and j == 0:
            yield "ocr", OCR
        else:
            yield "q" + str(j), ASK + s
    yield "quality", QUALITY
