"""Read frozen H1/H2 checkpoints. Only dev and newly generated probes enter the cache."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

import moss_corpus as mc
import moss_downstream as gd
import moss_fusion as mf
import moss_h1_cache as hc
import moss_h1a as h1
import moss_h2 as heads
import moss_h2_pairs as hp
import moss_h2_quads as hq
import moss_h2_train as ht
import moss_mix as mix
import moss_ops22_cell as cell

ROOT = "/content/drive/MyDrive/moss-distill"
H1 = "aa078b3374dcb1cf9a87"
H2 = "b9faa4f9aba53625121a"
ARMS = (ht.BASE, *ht.ARMS)
ALL = (*ARMS, "E-json", "E-local")
SCENES = (
    ("灯芯作坊", "a candlewick workshop"),
    ("茶叶拍卖厅", "a tea auction hall"),
    ("沙滩救援站", "a beach rescue station"),
    ("索道检修库", "a cableway repair shed"),
    ("老式照相馆", "a vintage photo studio"),
    ("瓷砖样品店", "a tile showroom"),
    ("海洋档案室", "a maritime archive"),
    ("雪山缆车内", "a snowy mountain gondola"),
    ("剧团道具库", "a theatrical prop room"),
    ("古籍装订室", "a bookbinding room"),
    ("雨伞寄存处", "an umbrella checkroom"),
    ("丝绸仓库", "a silk warehouse"),
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def token_error(pred, target):
    p, t = pred.float(), target.float()
    return (
        torch.nn.functional.cosine_similarity(p, t, dim=-1),
        (p - t).square().mean(-1) / t.square().mean(-1).clamp_min(1e-6),
    )


def restore(root, baseline):
    base = Path(root) / h1.VERSION / H1
    folder = base / ht.VERSION / H2
    first, second = gd._read(base / "run.json"), gd._read(folder / "config.json")
    expected = baseline["weights"]
    for doc, name in ((first, H1), (second, H2)):
        require(
            cell.signature(doc["config"]) == name
            and cell.signature(doc["features"]) == doc["config"]["features"],
            f"{name} 训练来源或特征签名不匹配",
        )
        for key in ("teacher", "student"):
            item = doc["features"][key]
            require(cell.model_spec(item["name"]) == item, key + " 编码器版本改变")
    cfg = second["config"]
    require(
        cfg["base"] == H1
        and cfg["base_digest"] == expected[ht.BASE]
        and gd._digest(base / "best.safetensors") == expected[ht.BASE]
        and second["features"]["pipeline"] == gd.PIPELINE_SHA256,
        "基线、教师管线或 H1-A 权重不匹配",
    )
    for name, digest in cfg["code"].items():
        require(gd._digest(Path(__file__).with_name(name)) == digest, "原训练代码有变化 " + name)
    ctx = NS(**{k: v for k, v in vars(cell).items() if not k.startswith("_")})
    ctx.Adapter = lambda cfg: mix._model(cfg, cell.Adapter)
    ctx.errors = token_error

    class Base:
        _fresh, _best = h1.Study._fresh, h1.Study._best

    class Study:
        _read, best = ht.Study._read, ht.Study.best

    run = Base()
    run.ctx, run.root, run.cfg, run.weights = ctx, base, first["config"], base / "best.safetensors"
    study = Study()
    study.ctx, study.run_h1, study.root, study.cfg = ctx, run, folder, cfg
    study.features = second["features"]
    for arm in ARMS:
        saved = study._read(arm)
        epoch = 0 if arm == ht.BASE else 18
        require(
            saved["best_epoch"] == epoch
            and saved["weights"] == expected[arm]
            and saved["completed"] == (0 if arm == ht.BASE else 20),
            arm + " 检查点已变化",
        )
        require(saved["scores"]["all"] == baseline["dev"][arm], arm + " 历史记录不一致")
    return study


def activate(study):
    cell.ALLOW_LIQUID_CODE = True
    api = gd._pipeline()
    gd._parity(torch, api)
    study.run_h1.exp = NS(api=api, ctx=study.ctx, mf=mf, grid=cell.load_tokenizer(hc.TEACHER))
    study.run_h1.cache = NS(tokenizer=cell.load_tokenizer(hc.STUDENT))


def legacy(cfg):
    # Rebuild only to verify both file digests. No train rows enter the bank.
    p = hp._generate(dict(per_cell=dict(train=256, dev=48), seed=42), set())
    blocked = {mc._fingerprint(r["prompt"]) for r in p}
    q = hq._generate(dict(train=64, dev=12), 42, blocked)
    for name, rows in [("pairs", p), ("quads", q)]:
        require(
            mc._sha("".join(mc._json(r) + "\n" for r in rows).encode()) == cfg["source"][name],
            "重建语料摘要不符 " + name,
        )
    blocked.update(mc._fingerprint(r["prompt"]) for r in q)
    rows = [dict(r, idx=i, scene=-1) for i, r in enumerate(p + q) if r["split"] == "dev"]
    require(len(rows) == 1536, "历史开发集数量不符")
    return rows, blocked


def fresh(blocked):
    """12 scenes. Two languages and all four tasks share a block. Keep the
    operation labels fixed across scenes for mean / residual diagnostics."""
    seen = set(blocked)
    result = []
    for scene_id, scene in enumerate(SCENES):
        for index, lang in enumerate(hp.LANGUAGES):
            zh = lang == "zh"
            loc = scene[index]
            title = ["曙羽", "曙雨"] if zh else ["QUILL", "QUILT"]
            caption = "横排题签" if zh else "Horizontal heading"
            obj = "琥珀色指南针" if zh else "amber compass"
            boxes = [mc._json([-205, a, -102, a + 144]) for a in (-210, 54)]
            moves = [mc._json([18, a, 148, a + 96]) for a in (-210, 54)]
            prefix = "为" + loc + "制作装饰卡。" if zh else "Make a decorative card for " + loc + ". "
            p1 = hq._poster(prefix, "@X@", obj, "@BOX@", [10, -55, 140, 55], caption).replace(
                "@BOX@", "@Y@"
            )
            p2 = hq._poster(
                prefix + "@Y@", title[0], obj, [-205, -182, -106, 182], "@BOX@", caption
            ).replace("@BOX@", "@X@")
            prefix = "地点为" + loc + "。" if zh else "Inside " + loc + ". "
            specs = [
                (p1, title, boxes),
                (
                    p2,
                    moves,
                    ["朱砂纸底，篆刻质感", "浅灰亚麻底，炭笔纹理"]
                    if zh
                    else ["Vermilion paper, engraved motif", "Pale linen, charcoal grain"],
                ),
                (
                    prefix
                    + (
                        "铜铃的@Y@放一件@X@，两个物体互不遮挡。"
                        if zh
                        else "Place a @X@ to the @Y@ of the brass bell. Keep them apart."
                    ),
                    ["怀表", "骰子"] if zh else ["pocket watch", "die"],
                    ["左侧", "右侧"] if zh else ["left", "right"],
                ),
                (
                    prefix
                    + (
                        "排成一列的@Y@个@X@色信封，正面朝上。"
                        if zh
                        else "A row of @Y@ @X@ envelopes, face up."
                    ),
                    ["赭石", "松绿"] if zh else ["ochre", "pine green"],
                    ["四", "七"] if zh else ["four", "seven"],
                ),
            ]
            for kind, (template, a, b) in zip(hq.KINDS, specs, strict=True):
                group = f"fresh:{scene_id:02d}:{lang}:{kind}"
                for side, (x, y) in enumerate(hq.CORNERS):
                    prompt, spans = hq._render(template, a[x], b[y])
                    key = mc._fingerprint(prompt)
                    require(key not in seen, "新题重复或与历史语料重合")
                    seen.add(key)
                    result.append(
                        dict(
                            idx=len(result),
                            scene=scene_id,
                            group=group,
                            side=side,
                            language=lang,
                            split="dev",
                            kind=kind,
                            source="h2_quad",
                            prompt=prompt,
                            spans=spans,
                            synthetic=True,
                        )
                    )
    hq._validate(result, {"dev": len(SCENES)}, blocked)
    return result


def real(root, source):
    paths = [
        p.parent / "corpus.jsonl"
        for p in (Path(root) / "h1a-corpus").glob("*/manifest.json")
        if gd._read(p).get("corpus_sha256") == source
    ]
    if not paths:
        raise FileNotFoundError("未找到 H1-A 语料，可用 --profile core 只复核合成开发集和新题")
    require(gd._digest(paths[0]) == source, "H1-A 语料文件摘要不符")
    rows = []
    with paths[0].open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if row["split"] != "dev":
                continue
            require(not row["synthetic"] and row["span"] is None, "真实开发集含合成编辑")
            rows.append(
                dict(
                    prompt=row["prompt"],
                    idx=i,
                    group=f"real:{i}",
                    language=row["language"],
                    scene=-1,
                    kind=row["source"],
                    side=0,
                    split="dev",
                )
            )
    require(len(rows) == 1626, "真实开发集数量不符")
    return rows


def datasets(study, profile, root):
    old, blocked = legacy(study.cfg)
    extra = fresh(blocked)
    data = dict(legacy=old, fresh=extra)
    if profile == "all":
        dev = real(root, study.run_h1.cfg["source"])
        require(
            not {r["prompt"] for r in dev}.intersection(r["prompt"] for r in extra),
            "新题与自然语料开发集冲突",
        )
        data["real"] = dev
    return data


class Features(hc.Features):
    """Reuse the original ragged encoder path and index JSONL positions before sorting."""

    def __init__(self, study, data, local, identity, baseline):
        self.ctx, self.exp = ctx, exp = study.ctx, study.run_h1.exp
        self.tokenizer = study.run_h1.cache.tokenizer
        self.rows = []
        self.meta, self.regions, self.sizes, self.links = [], [], {}, []
        self.inputs = {k: [] for k in hc.WIDTHS}
        self.groups = {}
        self.shards = {"train": [], "dev": []}
        self.limit, self.liquid_batch = 16, 1
        for split, rows in data.items():
            begin = len(self.rows)
            groups = {}
            for row in rows:
                require(row["split"] == "dev", "拒绝编码非开发数据")
                i = len(self.rows)
                groups.setdefault(row["group"], []).append(i)
                self.rows.append(dict(row, cohort=split))
                prompt = row["prompt"]
                text = ctx.moss_text(prompt)
                seq, offset = ctx.tokenize(exp.grid, hc.TEACHER, text)
                src, origins = ctx.tokenize(self.tokenizer, hc.STUDENT, text)
                links = ctx.token_links(text, offset, origins)
                pos = len(ctx.PREFIX)
                m = heads._metadata(prompt, pos, seq, offset, origins, links)
                if split == "real":
                    mask = np.zeros(len(seq), bool)
                else:
                    spans = row["spans"] if "spans" in row else [row["span"]]
                    mask = np.array(
                        [[max(a + pos, x) < min(b + pos, y) for x, y in offset] for a, b in spans], bool
                    )
                    require(
                        mask.any(1).all()
                        and not (mask.sum(0) > 1).any()
                        and not (mask & ~m.body).any()
                        and (m.body & ~mask.any(0)).any(),
                        "编辑区域丢失或重叠 " + row["group"],
                    )
                self.sizes[i] = len(seq)
                self.inputs[hc.TEACHER].append(seq)
                self.inputs[hc.STUDENT].append(src)
                self.links.append(links)
                self.meta.append(m)
                self.regions.append(mask)
            checks = []
            for g in groups.values():
                require(
                    [self.rows[i]["side"] for i in g] == list(range(len(g))) and len(g) in (1, 2, 4),
                    "组内角点错误",
                )
            self.groups[split] = list(groups.values())
            for j, (ids, total) in enumerate(hc._chunks(range(begin, len(self.rows)), self.sizes)):
                key = ctx.signature(
                    [
                        (
                            self.rows[i]["idx"],
                            self.inputs[hc.TEACHER][i],
                            self.inputs[hc.STUDENT][i],
                            self.links[i],
                            self.meta[i].body.tolist(),
                            self.regions[i].tolist(),
                        )
                        for i in ids
                    ]
                )
                checks.append(key)
                self.shards["dev"].append(NS(key=f"{split}-{j:04d}", ids=ids, total=total, grid=key))
            if split == "legacy":
                require(
                    checks == study.features["grids"][-len(checks) :],
                    "H2 原教师/学生分词、区域或顺序已变更",
                )
            if split == "real":
                require(checks == baseline["real_grids"], "H1-A 开发分词或正文偏移不符")
            print(f"{split} · {len(rows)} 条 / {len(groups)} 组，分词检查通过", flush=True)
        self.spec = self.teacher_spec = dict(
            identity=identity,
            grids=[s.grid for s in self.shards["dev"]],
            teacher_batch=self.limit,
            liquid_batch=self.liquid_batch,
        )
        self.key = ctx.signature(self.spec)
        self.folder = self.teacher_folder = Path(local) / self.key
        self.folder.mkdir(parents=True, exist_ok=True)

    def load(self, device):
        values = {}
        for name in hc.WIDTHS:
            for s in self.shards["dev"]:
                source = self._read(name, s).to(device)
                parts = source.split([self.sizes[i] for i in s.ids])
                for i, x in zip(s.ids, parts, strict=True):
                    values.setdefault(i, {})[name] = x
        meta, pools = [], []
        for i, m in enumerate(self.meta):
            meta.append(
                replace(
                    m,
                    **{
                        k: torch.as_tensor(getattr(m, k), device=device)
                        for k in ("body", "byte_ids", "numbers", "roles")
                    },
                )
            )
            if self.regions[i].ndim == 2:
                pools.append(ht.response.masks(torch, m.body, self.regions[i], device)[1])
            else:
                pools.append(None)
        return NS(data=values, meta=meta, pools=pools)
