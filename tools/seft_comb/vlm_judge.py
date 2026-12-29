"""Blinded VLM judge for the SEFT 12-13 factorial + wild evaluation suite.

Reuses the exact pinned `Qwen/Qwen3-VL-8B-Instruct` judge protocol (never receives arm,
prompt, paired image, or latent features), enhanced with:
- Continuous sigmoid(Yes-No logit margin) soft scores for high-SNR Walsh-Fourier analysis.
- Structured sub-scores: count_ok, color_ok, placement_ok, banner_ok, bg_ok, binding_strict, strict.
- Batched GPU evaluation + resumable progress persistence.
"""

from __future__ import annotations

import math
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .batched_render import sha256_file, write_json

JUDGE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
JUDGE_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

ASK_PREFIX = (
    "Examine only what is visible in the picture. Is the following visual claim fully correct? "
    "Require all stated details, count carefully, and use left/right/top/bottom from the viewer's "
    "perspective. Answer Yes or No only. If uncertain, answer No. Claim: "
)
QUALITY_PROMPT = (
    "Does this picture have a coherent, visually intelligible composition without major corruption "
    "such as random noise, severe distortion, or broken subjects? Judge visual integrity only. "
    "Ignore any text spelling. Answer Yes or No only."
)
OCR_PROMPT = (
    "Transcribe only the most prominent lettering, sign, or main title in the picture, "
    "from left to right, then top to bottom. Keep the exact characters, language, case and spelling, "
    "even if misspelled. Do not translate or describe. If illegible or absent, output <none>."
)
FOIL_PROMPT = ASK_PREFIX + "A large purple submarine is clearly visible in the picture."


# Built-in zero-dependency Traditional -> Simplified equivalence table for diagnostic OCR triage
# (never alters strict `banner_ok` / `ocr_exact`, only adds `ocr_s2t_equiv` & `ocr_status`!).
_TRAD_TO_SIMP = str.maketrans(
    {
        "嵐": "岚",
        "紙": "纸",
        "鳶": "鸢",
        "驛": "驿",
        "雲": "云",
        "瀾": "澜",
        "鶴": "鹤",
        "實": "实",
        "風": "风",
        "錦": "锦",
        "繡": "绣",
        "園": "园",
        "書": "书",
        "畫": "画",
        "燈": "灯",
        "壺": "壶",
        "鐘": "钟",
        "銀": "银",
        "藍": "蓝",
        "紅": "红",
        "綠": "绿",
        "黃": "黄",
        "點": "点",
        "語": "语",
        "開": "开",
        "門": "门",
        "東": "东",
        "國": "国",
        "學": "学",
        "時": "时",
        "華": "华",
        "龍": "龙",
        "鳳": "凤",
        "靜": "静",
        "韻": "韵",
        "廣": "广",
        "樓": "楼",
        "橋": "桥",
        "島": "岛",
        "嶺": "岭",
        "峽": "峡",
        "灣": "湾",
        "濱": "滨",
        "濤": "涛",
        "漁": "渔",
        "葉": "叶",
        "蓮": "莲",
        "蘭": "兰",
        "藝": "艺",
        "館": "馆",
    }
)


def clean_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).strip().strip("\"'“”‘’「」『』`")
    return re.sub(r"\s+", "", s)


def normalize_cjk_s2t(text: str) -> str:
    return clean_text(text).translate(_TRAD_TO_SIMP)


def edit_similarity(actual: str, ref: str) -> float:
    a, b = clean_text(actual), clean_text(ref)
    if not b:
        return 1.0 if not a or a.lower() == "<none>" else 0.0
    row = list(range(len(a) + 1))
    for i, ch_b in enumerate(b, 1):
        prev = row
        row = [i]
        for j, ch_a in enumerate(a, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + int(ch_b != ch_a)))
    return max(0.0, 1.0 - row[-1] / max(len(b), 1))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def build_questions_for_row(row: dict[str, Any]) -> list[tuple[str, str, bool]]:
    """Return list of (q_name, prompt_text, is_ocr) for a factorial or wild row."""
    qs: list[tuple[str, str, bool]] = []
    has_text = bool(row.get("text"))
    for name, claim in row["checks"]:
        if name == "banner" and has_text:
            qs.append(("ocr", OCR_PROMPT, True))
        else:
            qs.append((name, ASK_PREFIX + claim, False))
    qs.append(("quality", QUALITY_PROMPT, False))
    qs.append(("foil", FOIL_PROMPT, False))
    return qs


def score_row_answers(row: dict[str, Any], answers: dict[str, Any]) -> dict[str, Any]:
    """Compute binary pass flags AND continuous soft probability score for Walsh-Fourier analysis."""
    has_text = bool(row.get("text"))
    target_text = row.get("text", "")
    per_check_bin: dict[str, int] = {}
    per_check_soft: dict[str, float] = {}

    for name, _ in row["checks"]:
        if name == "banner" and has_text:
            ocr_out = str(answers["ocr"])
            sim = edit_similarity(ocr_out, target_text)
            per_check_bin[name] = int(clean_text(ocr_out) == clean_text(target_text))
            per_check_soft[name] = float(sim)
        else:
            margin = float(answers[name]["margin"])
            per_check_bin[name] = int(margin > 0.0)
            per_check_soft[name] = sigmoid(margin)

    q_margin = float(answers["quality"]["margin"])
    q_ok = int(q_margin > 0.0)
    foil_hit = int(float(answers["foil"]["margin"]) > 0.0)

    n_checks = len(per_check_bin)
    detail_bin = sum(per_check_bin.values()) / max(n_checks, 1)
    detail_soft = sum(per_check_soft.values()) / max(n_checks, 1)
    strict = int(all(per_check_bin.values()) and q_ok)

    out: dict[str, Any] = {
        "checks": per_check_bin,
        "soft_checks": per_check_soft,
        "detail": detail_bin,
        "soft_score": detail_soft * sigmoid(q_margin),
        "quality": q_ok,
        "foil_hit": foil_hit,
        "score": detail_bin * q_ok,
        "strict": strict,
    }
    if row.get("kind") == "factorial":
        out["count_ok"] = int(per_check_bin["count_a"] and per_check_bin["count_b"])
        out["color_ok"] = int(per_check_bin["color_a"] and per_check_bin["color_b"])
        out["placement_ok"] = per_check_bin["placement"]
        out["banner_ok"] = per_check_bin["banner"]
        out["bg_ok"] = per_check_bin["bg"]
        out["binding_strict"] = int(
            out["count_ok"] and out["color_ok"] and out["placement_ok"] and q_ok
        )
    if has_text:
        ocr_raw = str(answers.get("ocr", ""))
        exact = int(per_check_bin.get("banner", 0))
        s2t_ok = int(normalize_cjk_s2t(ocr_raw) == normalize_cjk_s2t(target_text))
        out["ocr_exact"] = exact
        out["ocr_s2t_equiv"] = s2t_ok
        out["ocr_status"] = "exact" if exact else ("s2t_equiv" if s2t_ok else "corrupt")
        out["ocr_sim"] = per_check_soft.get("banner", 0.0)
    return out


class BlindVLMJudge:
    """Pinned Qwen3-VL-8B-Instruct blinded judge."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        print(f"Loading blinded judge {JUDGE_MODEL}@{JUDGE_REV[:10]}", flush=True)
        self.device = device
        self.proc = AutoProcessor.from_pretrained(
            JUDGE_MODEL, revision=JUDGE_REV, trust_remote_code=False
        )
        self.proc.tokenizer.padding_side = "left"
        self.model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                JUDGE_MODEL,
                revision=JUDGE_REV,
                dtype=torch.bfloat16,
                device_map={"": device},
                use_safetensors=True,
            )
            .eval()
            .requires_grad_(False)
        )
        opt = [self.proc.tokenizer.encode(w, add_special_tokens=False) for w in ("Yes", "No")]
        if not all(len(ids) == 1 for ids in opt):
            raise RuntimeError(f"Expected single-token Yes/No, got {opt}")
        self.yes_no_ids = [ids[0] for ids in opt]

    @torch.no_grad()
    def ask_batch(self, pairs: list[tuple[Path, str]], *, ocr: bool = False) -> list[Any]:
        images = []
        texts = []
        for path, question in pairs:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
            msg = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": question}],
                }
            ]
            texts.append(
                self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            )
        inputs = self.proc(images=images, text=texts, return_tensors="pt", padding=True).to(
            self.device
        )
        if ocr:
            gen = self.model.generate(**inputs, max_new_tokens=32, do_sample=False, use_cache=True)
            decoded = self.proc.batch_decode(
                gen[:, inputs["input_ids"].size(1) :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return [s.strip() for s in decoded]

        logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        selected = logits[:, self.yes_no_ids]
        total = logits.logsumexp(-1)
        scores = torch.stack(
            [selected[:, 0] - selected[:, 1], (selected.logsumexp(-1) - total).exp()],
            dim=-1,
        )
        if not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite judge logits")
        return [{"margin": float(m), "mass": float(p)} for m, p in scores.tolist()]


def evaluate_render_dir(
    render_dir: Path,
    rows: list[dict[str, Any]],
    arms: list[str],
    seeds: list[int],
    *,
    judge_batch: int = 24,
    judge: BlindVLMJudge | None = None,
) -> tuple[dict[str, Any], BlindVLMJudge | None]:
    """Run blinded VLM evaluation over rendered PNGs with resumable progress."""
    img_dir = render_dir / "images"
    progress_path = render_dir / "judge_progress.json"
    lookup: dict[str, tuple[Path, dict[str, Any], int, str]] = {}
    todo: list[tuple[str, str, str, bool]] = []

    for row in rows:
        qs = build_questions_for_row(row)
        for seed in seeds:
            for arm in arms:
                key = f"{row['id']}_{seed}_{arm}"
                png = img_dir / f"{key}.png"
                if not png.is_file():
                    raise FileNotFoundError(f"Missing rendered image: {png}")
                lookup[key] = (png, row, seed, arm)
                for q_name, q_text, is_ocr in qs:
                    todo.append((key, q_name, q_text, is_ocr))

    rng = random.Random(4409)
    rng.shuffle(todo)

    if progress_path.is_file():
        import json

        answers_by_key = json.loads(progress_path.read_text(encoding="utf-8"))
    else:
        answers_by_key = {k: {} for k in lookup}
    for k in lookup:
        answers_by_key.setdefault(k, {})

    t0 = time.perf_counter()
    for is_ocr in (False, True):
        pending = [
            item
            for item in todo
            if item[3] == is_ocr and item[1] not in answers_by_key[item[0]]
        ]
        if pending and judge is None:
            judge = BlindVLMJudge()
        for start in range(0, len(pending), judge_batch):
            window = pending[start : start + judge_batch]
            out = judge.ask_batch([(lookup[k][0], q) for k, _, q, _ in window], ocr=is_ocr)
            for (k, q_name, _, _), val in zip(window, out, strict=True):
                answers_by_key[k][q_name] = val
            if start % (judge_batch * 6) == 0 or start + judge_batch >= len(pending):
                write_json(progress_path, answers_by_key)
                done = min(start + judge_batch, len(pending))
                tag = "OCR" if is_ocr else "VQA"
                print(
                    f"JUDGE_{tag} {done}/{len(pending)} | elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    ratings: dict[str, Any] = {}
    for key, (png, row, seed, arm) in lookup.items():
        ans = answers_by_key[key]
        metrics = score_row_answers(row, ans)
        ratings[key] = {
            "id": row["id"],
            "kind": row["kind"],
            "seed": int(seed),
            "arm": arm,
            "png_sha": sha256_file(png),
            "answers": ans,
            **metrics,
        }
    write_json(render_dir / "ratings.json", ratings)
    return ratings, judge
