"""Disjoint evaluation process. Uses only pixel files and pre-specified atomic checklists."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from PIL import Image

import moss_h4_judge as judge
from moss_h4_data import HERE, cell, gd, require, runtime


class Judge:
    def __init__(self):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        print("Blind evaluator loading", judge.MODEL, judge.REV, flush=True)
        self.proc = AutoProcessor.from_pretrained(
            judge.MODEL, revision=judge.REV, trust_remote_code=False
        )
        self.proc.tokenizer.padding_side = "left"
        self.model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                judge.MODEL,
                revision=judge.REV,
                dtype=torch.bfloat16,
                device_map={"": "cuda"},
                use_safetensors=True,
            )
            .eval()
            .requires_grad_(False)
        )
        opt = [
            self.proc.tokenizer.encode(x, add_special_tokens=False)
            for x in ("Yes", "No")
        ]
        require(all(len(l) == 1 for l in opt), "Yes/No are not one token")
        self.ids = [q[0] for q in opt]
        print("Evaluator token IDs", self.ids, flush=True)

    @torch.no_grad()
    def batch(self, pairs, ocr=False):
        images = []
        texts = []
        for path, q in pairs:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
            msg = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": q}],
                }
            ]
            texts.append(
                self.proc.apply_chat_template(
                    msg, tokenize=False, add_generation_prompt=True
                )
            )
        x = self.proc(images=images, text=texts, return_tensors="pt", padding=True).to(
            "cuda"
        )
        if ocr:
            out = self.model.generate(
                **x, max_new_tokens=40, do_sample=False, use_cache=True
            )
            pred = self.proc.batch_decode(
                out[:, x["input_ids"].size(1) :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return [q.strip() for q in pred]
        logits = (
            self.model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        )
        selected = logits[:, self.ids]
        total = logits.logsumexp(-1)
        scores = torch.stack(
            [selected[:, 0] - selected[:, 1], (selected.logsumexp(-1) - total).exp()],
            -1,
        )
        require(torch.isfinite(scores).all().item(), "invalid evaluator logits")
        return [dict(margin=m, mass=t) for m, t in scores.tolist()]


def evaluate(root, run, batch, judge_net=None):
    src = root / "h4-renders-v1" / run
    spec = gd._read(src / "manifest.json")
    require(
        cell.signature(spec) == run and spec["split"] in ("dev", "test"),
        "image metadata mismatch",
    )
    todo = []
    rows = spec["rows"]
    notes = {}
    lookup = {}
    for row in rows:
        require(len(row["checks"]) == 4, "Incomplete rubric")
        for seed in spec["seeds"]:
            for arm in spec["arms"]:
                k = f"{row['id']}_{seed}_{arm}"
                meta = gd._read(src / "images" / (k + ".json"))
                path = src / "images" / (k + ".png")
                require(
                    meta["key"] == k
                    and meta["id"] == row["id"]
                    and meta["seed"] == seed
                    and meta["arm"] == arm
                    and meta["run"] == run
                    and meta["sha"] == gd._digest(path),
                    "image digest mismatch",
                )
                lookup[k] = (path, row)
                notes[k] = {j: meta[j] for j in ("seed", "id", "arm", "sha", "noise")}
                for name, text in judge.questions(row):
                    todo.append((k, name, text))
                # Explicit negative control. These objects are absent from our prompt construction.
                todo.append(
                    (
                        k,
                        "foil",
                        judge.ASK
                        + "A large purple submarine is clearly visible in the picture.",
                    )
                )
    ident = dict(
        images=run,
        source=spec,
        records=notes,
        batch=batch,
        runtime=runtime(),
        model=judge.MODEL,
        revision=judge.REV,
        code={
            f: gd._digest(HERE / f) for f in ("moss_h4_judge.py", "moss_h4_score.py")
        },
        seed=4409,
    )
    dst = root / "h4-vqa-v1" / cell.signature(ident)
    dst.mkdir(exist_ok=True, parents=True)
    if (dst / "manifest.json").exists():
        require(gd._read(dst / "manifest.json") == ident, "different evaluation")
    else:
        cell.record(dst / "manifest.json", ident)
    print("H4_SCORE", dst, len(notes), "images", len(todo), "questions", flush=True)
    rng = random.Random(4409)
    rng.shuffle(todo)
    progress = dst / "progress.json"
    values = gd._read(progress) if progress.is_file() else {k: {} for k in lookup}
    require(set(values) == set(lookup), "partial set mismatch")
    start = time.monotonic()
    for ocr in (False, True):
        pending = [
            j for j in todo if (j[1] == "ocr") == ocr and j[1] not in values[j[0]]
        ]
        if pending and judge_net is None:
            judge_net = Judge()
        for idx in range(0, len(pending), batch):
            window = pending[idx : idx + batch]
            results = judge_net.batch(
                [(lookup[k][0], q) for k, _, q in window], ocr=ocr
            )
            for (k, name, _), result in zip(window, results, strict=True):
                values[k][name] = result
            if idx % (batch * 8) == 0 or idx + batch >= len(pending):
                cell.record(progress, values)
                print(
                    "OCR" if ocr else "VQA",
                    min(idx + batch, len(pending)),
                    "/",
                    len(pending),
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
    assessed = {}
    for k, item in notes.items():
        ans = values[k]
        require(len(ans) == 6, "missing answers")
        assessed[k] = dict(**item, answers=ans, **judge.metrics(lookup[k][1], ans))
    cell.record(dst / "ratings.json", assessed)
    for arm in spec["arms"]:
        subset = [v for v in assessed.values() if v["arm"] == arm]
        brief = {
            key: round(sum(s[key] for s in subset) / len(subset), 4)
            for key in ("score", "detail", "quality", "strict", "usable")
        }
        print(
            arm,
            brief,
            "foil",
            sum(s["answers"]["foil"]["margin"] > 0 for s in subset),
            "/",
            len(subset),
            flush=True,
        )
    target = Path("/content") / f"H4-scores-{dst.name[:10]}.zip"

    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for f in ("manifest.json", "ratings.json"):
                z.write(dst / f, f)

    cell.atomic(target, write)
    cell.atomic(dst / target.name, lambda tmp: tmp.write_bytes(target.read_bytes()))
    print("H4_SCORE_RESULT", target, gd._digest(target), flush=True)
    return dst, judge_net


def main(args, extra):
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--size", type=int, default=16)
    opts = p.parse_args(extra)
    net = None
    for run in opts.images:
        require(
            len(run) == 20 and all(c in "abcdef0123456789" for c in run),
            "Invalid run ID",
        )
        _, net = evaluate(args.root, run, opts.size, net)
