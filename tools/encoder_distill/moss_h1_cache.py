"""H1-A 的变长特征缓存。由 moss_h1a.prepare 创建，不修改原 Notebook 的全局状态。"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import hashlib
import shutil
from types import SimpleNamespace

import numpy as np

import moss_corpus as corpus
import moss_downstream as gd


VERSION = 'h1-packed-v1'
TEACHER, STUDENT = 'teacher', 'liquid230'
WIDTHS = {TEACHER: 4096, STUDENT: 6 * 1024}
SPLITS = ('train', 'dev', 'test')
SHARD_TOKENS = 16384
GIB = 2**30


def _corpus(exp, h1):
    import json
    path = Path(h1.path)
    doc = gd._read(Path(h1.manifest))
    cfg, stats = doc['config'], doc['stats']
    if (cfg['version'] != corpus.VERSION or path.parent != Path(h1.manifest).parent or
            corpus._sha(corpus._json(cfg).encode())[:20] != path.parent.name or
            gd._digest(path) != doc['corpus_sha256']):
        raise ValueError('H1-A 语料目录、版本或 JSONL 摘要与清单不符')
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    # 不依赖生成语料时是否导入了 OOD 模块，开训前再对照实际会话的保留集。
    fusion = exp.study.study.fusion
    blocked = {corpus._fingerprint(t) for t in gd.CASES.values()}
    for old in (exp.ctx.ROWS, fusion.reference, fusion.challenge):
        blocked.update(corpus._fingerprint(r['prompt']) for r in old)
    corpus._validate(rows, cfg, blocked)
    counts = Counter(r['split'] for r in rows)
    pairs = Counter(r['kind'] for r in rows if r['synthetic'])
    if (len(rows) != stats['total'] or counts != stats['by_split'] or pairs != stats['pairs'] or
            not pairs or any(r['language'] not in ('zh', 'en') for r in rows)):
        raise ValueError('语料的分区、语言或差分组与 H1-A 要求不符')
    return rows, doc['corpus_sha256']


def _batches(indices, inputs, limit):
    # Qwen Gated DeltaNet 不补齐；Liquid 有自己的分词长度，不能按教师长度合批。
    length = lambda i: len(inputs[i])
    for size, group in groupby(sorted(indices, key=length), key=length):
        members = list(group)
        count = min(limit, max(1, 2048 // size))
        for start in range(0, len(members), count):
            yield members[start:start+count]


def _chunks(indices, sizes):
    block, total = [], 0
    for i in sorted(indices, key=sizes.__getitem__):
        if block and total + sizes[i] > SHARD_TOKENS:
            yield block, total
            block, total = [], 0
        block.append(i)
        total += sizes[i]
    if block:
        yield block, total


def _aligned(ctx, ids, values, sizes, links):
    # 以批中原始行号分别偏移两个网格，避免重采样时跨句混合。
    mapping, total = [], 0
    for j, i in enumerate(ids):
        mapping.extend((total+a, j*values.shape[1]+b, w) for a, b, w in links[i])
        total += sizes[i]
    return ctx.resample(values.flatten(0, 1), mapping, total)


def _forward(cache, name, model, taps, ids):
    ctx, mf = cache.ctx, cache.exp.mf
    torch = ctx.torch
    x = torch.tensor([cache.inputs[name][i] for i in ids], device=ctx.DEVICE, dtype=torch.long)
    taps.clear()
    final = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False,
                  return_dict=True).last_hidden_state
    if name == STUDENT:
        taps[mf.TAPS[-1]] = final
        if any(k not in taps or tuple(taps[k].shape) != (*x.shape, mf.DIM) for k in mf.TAPS):
            raise ValueError('Liquid 六层批量输出的层号或形状不符')
        final = torch.cat([taps[k] for k in mf.TAPS], dim=-1)
        taps.clear()
    gd._validate(torch, final, (*x.shape, WIDTHS[name]), f'{name} 第 {ids[0]} 条所在批次')
    values = final.to('cpu', dtype=torch.bfloat16)
    if name == TEACHER:
        return values.flatten(0, 1)
    return _aligned(ctx, ids, values, cache.sizes, cache.links)


def _parity(cache, name, model, taps, ids, values):
    ctx, mf = cache.ctx, cache.exp.mf
    worst = 0.
    for i, row in zip((ids[0], ids[-1]), (values[:cache.sizes[ids[0]]], values[-cache.sizes[ids[-1]]:])):
        if name == TEACHER:
            reference = ctx.encode_row(model, name, cache.inputs[name][i])
        else:
            text = ctx.moss_text(cache.rows[i]['prompt'])
            reference = mf._encode(ctx, model, taps, cache.tokenizer, cache.exp.grid, text)
        width = WIDTHS[name] if name == TEACHER else mf.DIM
        for start in range(0, WIDTHS[name], width):
            block = slice(start, start+width)
            error = mf._relative_l2(row[:, block].float(), reference[:, block].float(), i, '逐条编码')
            worst = max(worst, error)
    print(f'{name} 首个多样本批次对照：最大分层相对 L2 = {worst:.6g}', flush=True)
    if worst > mf._LAST_RTOL:
        option = 'liquid_batch=1（保持 encode_batch 不变，复用教师分片）' if name == STUDENT else 'encode_batch=1'
        raise ValueError(f'{name} 批量偏差超过 {mf._LAST_RTOL}，停止写入。请用 {option} 重新 prepare。')


def _checksum(torch, value):
    return hashlib.sha256(value.view(torch.uint8).numpy()).hexdigest()


class Features:
    def __init__(self, exp, h1, local, encode_batch, *, liquid_batch=None):
        if liquid_batch is None:
            liquid_batch = encode_batch
        if any(type(n) is not int or n < 1 for n in (encode_batch, liquid_batch)):
            raise ValueError('encode_batch 和 liquid_batch 必须是正整数')
        self.exp, self.ctx, self.limit = exp, exp.ctx, encode_batch
        self.liquid_batch = liquid_batch
        ctx, m = self.ctx, exp.manifest
        self.rows, digest = _corpus(exp, h1)
        self.tokenizer = ctx.load_tokenizer(STUDENT)
        self.inputs = {name: [] for name in WIDTHS}
        self.positions, self.sizes, self.links = {}, {}, []
        self.groups = {s: defaultdict(list) for s in SPLITS}
        for i, row in enumerate(ctx.tqdm(self.rows, desc='核对双分词网格和变化区间')):
            try:
                self._index(i, row)
            except ValueError as exc:
                raise ValueError(f"语料第 {i} 条（{row['source']} / {row['source_id']}）：{exc}") from exc
        self.groups = {s: list(groups.values()) for s, groups in self.groups.items()}
        self.spec = dict(version=VERSION, corpus=digest, dtype='bfloat16', taps=list(exp.mf.TAPS),
                         teacher=m['teacher'], student=m['student'], torch=m['torch'],
                         transformers=m['transformers'], grid=ctx.FEATURE_VERSION,
                         prefix=ctx.PREFIX, suffix=ctx.SUFFIX, max_tokens=ctx.MAX_TOKENS,
                         shard_tokens=SHARD_TOKENS, encode_batch=encode_batch)
        if Path(local).is_relative_to('/content/drive'):
            raise ValueError('请将特征缓存放在运行时本地磁盘，不要写入 Drive')
        self.shards = {}
        for split, groups in self.groups.items():
            chunks = _chunks((i for g in groups for i in g), self.sizes)
            self.shards[split] = []
            for j, (ids, total) in enumerate(chunks):
                grid = ctx.signature([(i, self.inputs[TEACHER][i], self.inputs[STUDENT][i], self.links[i],
                                       self.positions[i][0].tolist(), self.positions[i][1].tolist()) for i in ids])
                self.shards[split].append(SimpleNamespace(key=f'{split}-{j:04d}', ids=ids, total=total, grid=grid))
        self.spec['grids'] = [s.grid for split in SPLITS for s in self.shards[split]]
        # 原版缓存签名包含 encode_batch。仅调整 Liquid 时，教师仍按原清单和原签名校验。
        self.teacher_spec = self.spec
        self.teacher_key = ctx.signature(self.teacher_spec)
        if liquid_batch != encode_batch:
            self.spec = dict(self.teacher_spec, liquid_batch=liquid_batch)
        self.key = ctx.signature(self.spec)
        self.folder = Path(local)/self.key
        self.teacher_folder = Path(local)/self.teacher_key
        total = sum(self.sizes.values())
        print(f'{len(self.rows):,} 条，教师网格 {total:,} Token，BF16 约 {total*sum(WIDTHS.values())*2/GIB:.2f} GiB')
        print(f'教师批量 {self.limit}，Liquid 批量 {self.liquid_batch}')
        print('教师特征目录：', self.teacher_folder)
        print('Liquid 特征目录：', self.folder)

    def _index(self, i, row):
        ctx = self.ctx
        text = ctx.moss_text(row['prompt'])
        target, spans, body = ctx.grid_info(self.exp.grid, text)
        student, offsets = ctx.tokenize(self.tokenizer, STUDENT, text)
        self.links.append(ctx.token_links(text, spans, offsets))
        self.inputs[TEACHER].append(target)
        self.inputs[STUDENT].append(student)
        body = body.numpy()
        changed = np.zeros(len(target), dtype=bool)
        if row['span'] is not None:
            lo, hi = (len(ctx.PREFIX)+a for a in row['span'])
            changed[:] = [max(lo, a) < min(hi, b) for a, b in spans]
            if not changed.any() or not body[changed].all():
                raise ValueError('变化区间没有对齐到正文 Token')
        if not body.any():
            raise ValueError('正文掩码为空')
        self.positions[i] = body, changed
        self.sizes[i] = len(target)
        self.groups[row['split']][row['group']].append(i)

    def _path(self, name, shard):
        folder = self.teacher_folder if name == TEACHER else self.folder
        return folder/name/(shard.key+'.safetensors')

    def _read(self, name, shard):
        from safetensors import safe_open
        path, torch = self._path(name, shard), self.ctx.torch
        with safe_open(str(path), framework='pt', device='cpu') as sf:
            meta = sf.metadata() or {}
            if (meta.get('cache'), meta.get('name'), meta.get('grid')) != (path.parent.parent.name, name, shard.grid):
                raise ValueError(f'分片来源或分词签名不一致：{path}')
            value = sf.get_tensor('features')
            if (tuple(value.shape) != (shard.total, WIDTHS[name]) or value.dtype != torch.bfloat16
                    or meta.get('sha256') != _checksum(torch, value)):
                raise ValueError(f'分片已损坏或规格不符：{path}。移走该片后重新提取。')
            return value

    def _extract_source(self, name, pending):
        from contextlib import nullcontext
        ctx, torch = self.ctx, self.ctx.torch
        model = ctx.load_encoder(name)
        limit = self.liquid_batch if name == STUDENT else self.limit
        check = limit > 1
        with (self.exp.mf._capture(model) if name == STUDENT else nullcontext({})) as taps:
            for shard in ctx.tqdm(pending, desc=f'{name} · 等长合批'):
                packed = torch.empty((shard.total, WIDTHS[name]), dtype=torch.bfloat16, device='cpu')
                rows = {}
                for ids in _batches(shard.ids, self.inputs[name], limit):
                    if name == STUDENT and limit == 1:
                        # 用下游生成条件和批量校验共用的逐条参考路径，不接受超差批次的输出。
                        text = ctx.moss_text(self.rows[ids[0]]['prompt'])
                        values = self.exp.mf._encode(ctx, model, taps, self.tokenizer, self.exp.grid, text)
                    else:
                        values = _forward(self, name, model, taps, ids)
                    if check and len(ids) > 1:
                        _parity(self, name, model, taps, ids, values)
                        check = False
                    rows.update(zip(ids, values.split([self.sizes[i] for i in ids]), strict=True))
                torch.cat([rows[i] for i in shard.ids], out=packed)
                path = self._path(name, shard)
                meta = dict(cache=path.parent.parent.name, grid=shard.grid, name=name, sha256=_checksum(torch, packed))
                ctx.dump_tensors(path, {'features': packed}, meta)
                del packed, rows

    def extract(self, *, include_test=True):
        """按来源顺序加载冻结骨干。只补缺片；测试分片独立保存，不参与训练或选模。"""
        for folder, spec in {self.teacher_folder: self.teacher_spec, self.folder: self.spec}.items():
            manifest = folder/'features.json'
            if manifest.exists():
                if gd._read(manifest) != spec:
                    raise ValueError(f'本地特征配置不一致，拒绝覆盖：{manifest}')
            else:
                self.ctx.record(manifest, spec)
        pending = {name: [] for name in WIDTHS}
        splits = SPLITS if include_test else ('train', 'dev')
        for name in WIDTHS:
            for split in splits:
                for shard in self.shards[split]:
                    if self._path(name, shard).is_file():
                        self._read(name, shard)
                    else:
                        pending[name].append(shard)
        needed = sum(s.total*WIDTHS[n]*2 for n, shards in pending.items() for s in shards)
        if needed > shutil.disk_usage(self.folder).free:
            raise OSError(f'本地磁盘不足，缺片至少需要 {needed/GIB:.2f} GiB，未加载模型')
        for name, tasks in pending.items():
            if tasks:
                with gd._stage(self.ctx.torch):
                    self._extract_source(name, tasks)
            else:
                print(name, '所需分片均已校验，跳过模型加载')

    def bank(self, split):
        """按分区一次分配连续 BF16 存储，避免 torch.cat 造成双倍显存峰值。"""
        names = ('train', 'dev') if split == 'train' else (split,)
        shards = [s for k in names for s in self.shards[k]]
        ctx, torch = self.ctx, self.ctx.torch
        slices, total = {}, 0
        for shard in shards:
            for i in shard.ids:
                slices[i] = slice(total, total+self.sizes[i])
                total += self.sizes[i]
            for name in WIDTHS:
                if not self._path(name, shard).is_file():
                    raise FileNotFoundError(f'缺少 {name}/{shard.key}，请先执行 extract()')
        needed = total*sum(WIDTHS.values())*2
        if ctx.DEVICE == 'cuda' and torch.cuda.mem_get_info()[0] < needed:
            raise RuntimeError(f'特征本身需要 {needed/GIB:.2f} GiB，当前空闲显存不足，请先释放其他模型')
        data = {}
        for name, width in WIDTHS.items():
            values = torch.empty((total, width), dtype=torch.bfloat16, device=ctx.DEVICE)
            for shard in ctx.tqdm(shards, desc=f'{name} · 校验并装入显存'):
                start = slices[shard.ids[0]].start
                values[start:start+shard.total].copy_(self._read(name, shard))
            data[name] = values
        return SimpleNamespace(data=data, slices=slices, positions={i: self.positions[i] for i in slices})
