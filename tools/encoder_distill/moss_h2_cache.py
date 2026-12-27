"""H2 的独立分片。复用 H1-A 编码器校验和逐句 Liquid 路径，不写旧实验目录。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

import moss_downstream as gd
import moss_h1_cache as hc
import moss_h2 as h2
import moss_h2_response as response


VERSION = 'h2-bank-v1'
REF = 'teacher-refined'
REF_DIM = 3072
SPLITS = ('train', 'dev')


def _groups(rows):
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row['group']].append(i)
    result = {s: [] for s in SPLITS}
    for key, ids in grouped.items():
        ids.sort(key=lambda i: rows[i]['side'])
        first = rows[ids[0]]
        size = 4 if first['source'] == 'h2_quad' else 2
        if (first['split'] not in result or [rows[i]['side'] for i in ids] != list(range(size)) or
                any(rows[i][k] != first[k] for i in ids for k in ('kind', 'language', 'split', 'source'))):
            raise ValueError(f'{key} 存在缺角、错序或跨分区样本')
        result[first['split']].append(tuple(ids))
    return result


class Features(hc.Features):
    """teacher/Liquid 先后提取。Refiner 单独按教师分片写入，训练只驻留区域池化结果。"""
    def __init__(self, run, rows, source, local, encode_batch):
        if type(encode_batch) is not int or encode_batch < 1:
            raise ValueError('教师 batch 必须为正整数')
        if Path(local).resolve().is_relative_to('/content/drive'):
            raise ValueError('H2 特征请写入本地磁盘，检查点另存 Drive')
        self.exp, self.ctx, self.rows = run.exp, run.ctx, rows
        self.groups = _groups(rows)
        self.limit, self.liquid_batch = encode_batch, 1
        self.tokenizer = run.cache.tokenizer
        self.inputs = {k: [] for k in hc.WIDTHS}
        self.sizes, self.links, self.metadata, self.regions = {}, [], [], []
        ctx = self.ctx
        for i, row in enumerate(ctx.tqdm(rows, desc='H2 · 对齐独立编辑区域')):
            prompt = row['prompt']
            text = ctx.moss_text(prompt)
            target, offsets = ctx.tokenize(self.exp.grid, hc.TEACHER, text)
            student, source_offsets = ctx.tokenize(self.tokenizer, hc.STUDENT, text)
            links = ctx.token_links(text, offsets, source_offsets)
            prefix = len(ctx.PREFIX)
            meta = h2._metadata(prompt, prefix, target, offsets, source_offsets, links)
            spans = row['spans'] if 'spans' in row else [row['span']]
            masks = np.array([[max(lo+prefix,a) < min(hi+prefix,b) for a,b in offsets]
                              for lo,hi in spans], dtype=bool)
            if (not masks.any(axis=1).all() or (masks.sum(axis=0)>1).any() or
                    (masks & ~meta.body).any() or not (meta.body & ~masks.any(axis=0)).any()):
                raise ValueError(f"{row['group']} 第 {i} 行编辑区为空、重叠或无剩余正文")
            self.inputs[hc.TEACHER].append(target)
            self.inputs[hc.STUDENT].append(student)
            self.metadata.append(meta)
            self.regions.append(masks)
            self.sizes[i] = len(target)
            self.links.append(links)
        self.shards = {k: [] for k in SPLITS}
        for split in SPLITS:
            indices = [i for group in self.groups[split] for i in group]
            for j,(ids,total) in enumerate(hc._chunks(indices, self.sizes)):
                grid = ctx.signature([(i,self.inputs[hc.TEACHER][i],self.inputs[hc.STUDENT][i],self.links[i],
                                       self.metadata[i].body.tolist(),self.regions[i].tolist()) for i in ids])
                self.shards[split].append(SimpleNamespace(key=f'{split}-{j:04d}', ids=ids, total=total, grid=grid))
        m = self.exp.manifest
        self.spec = dict(version=VERSION, data=source, teacher=m['teacher'], student=m['student'],
                         feature=ctx.FEATURE_VERSION, pipeline=m['pipeline_sha256'], revision=m['revision'],
                         prefix=ctx.PREFIX, suffix=ctx.SUFFIX, max_tokens=ctx.MAX_TOKENS,
                         teacher_batch=self.limit, liquid_batch=1, taps=list(self.exp.mf.TAPS),
                         torch=m['torch'], transformers=m['transformers'], shard_tokens=hc.SHARD_TOKENS,
                         grids=[s.grid for s in self.all_shards()])
        self.teacher_spec = self.spec
        self.key = ctx.signature(self.spec)
        self.folder = self.teacher_folder = Path(local)/self.key
        total = sum(self.sizes.values())
        disk = total*2*(sum(hc.WIDTHS.values())+REF_DIM)/hc.GIB
        print(f'H2 共 {len(rows):,} 行，正文及模板 {total:,} Token，三种 BF16 分片约 {disk:.2f} GiB。')
        print('本地特征：', self.folder)

    def all_shards(self):
        return [s for split in SPLITS for s in self.shards[split]]

    def extract(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        widths = {**hc.WIDTHS, REF: REF_DIM}
        required = sum(s.total*2*w for s in self.all_shards() for name,w in widths.items()
                       if not self._path(name,s).is_file())
        if required > shutil.disk_usage(self.folder).free:
            raise OSError(f'H2 缺少的缓存至少需要 {required/hc.GIB:.2f} GiB，未加载骨干')
        super().extract(include_test=False)

    def _refined(self, shard, parent, refine):
        from safetensors import safe_open
        torch, ctx = self.ctx.torch, self.ctx
        file = self._path(REF, shard)
        meta = dict(cache=self.key, grid=shard.grid, teacher=hc._checksum(torch, parent))
        if file.is_file():
            with safe_open(str(file), framework='pt', device='cpu') as sf:
                value = sf.get_tensor('features')
                if (value.dtype != torch.bfloat16 or tuple(value.shape) != (shard.total, REF_DIM) or
                        sf.metadata() != dict(meta,sha256=hc._checksum(torch, value))):
                    raise ValueError(f'{file} 教师 Refiner 缓存损坏或不匹配')
                return value
        output = torch.empty((shard.total, REF_DIM), dtype=torch.bfloat16, device='cpu')
        cursor = 0
        with torch.no_grad():
            for i in shard.ids:
                sl = slice(cursor, cursor+self.sizes[i])
                output[sl].copy_(refine(parent[sl].to(ctx.DEVICE)))
                cursor += self.sizes[i]
        gd._validate(torch, output, (shard.total, REF_DIM), shard.key)
        ctx.dump_tensors(file, {'features': output}, dict(meta,sha256=hc._checksum(torch, output)))
        return output

    def bank(self, refine):
        ctx, torch = self.ctx, self.ctx.torch
        total = sum(self.sizes.values())
        need = 2*total*sum(hc.WIDTHS.values())
        if ctx.DEVICE == 'cuda' and torch.cuda.mem_get_info()[0] < need:
            raise RuntimeError(f'仅双编码器特征就需 {need/hc.GIB:.2f} GiB；请先释放无关模型')
        def allocate(name):
            return torch.empty((total, hc.WIDTHS[name]), dtype=torch.bfloat16, device=ctx.DEVICE)
        bank = SimpleNamespace(teacher=allocate(hc.TEACHER), liquid=allocate(hc.STUDENT),
                               meta={}, slices={}, masks={}, targets={})
        def device(x):
            return torch.as_tensor(x,device=ctx.DEVICE)
        cursor = 0
        for shard in ctx.tqdm(self.all_shards(), desc='H2 · 校验并缓存真实教师 Refiner'):
            teacher = self._read(hc.TEACHER,shard)
            sl = slice(cursor,cursor+shard.total)
            bank.teacher[sl].copy_(teacher)
            bank.liquid[sl].copy_(self._read(hc.STUDENT,shard))
            ref = self._refined(shard,teacher,refine).to(ctx.DEVICE)
            start = cursor
            for i in shard.ids:
                m, n = self.metadata[i], self.sizes[i]
                bank.slices[i] = slice(cursor,cursor+n)
                bank.meta[i] = replace(m,byte_ids=device(m.byte_ids), numbers=device(m.numbers),
                                       roles=device(m.roles), body=device(m.body))
                bank.masks[i] = response.masks(torch,m.body,self.regions[i],ctx.DEVICE)
                bank.targets[i] = bank.masks[i][1] @ ref[cursor-start:cursor-start+n].float()
                cursor += n
            del ref, teacher
        if cursor != total or len(bank.slices) != len(self.rows):
            raise ValueError('分片行数或 Token 长度与清单不符')
        return bank
