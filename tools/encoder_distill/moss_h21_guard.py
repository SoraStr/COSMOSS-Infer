"""H2.1-D：只读 H1-A 真实 dev，逐句对比修正前后。封存独立 test。"""
from __future__ import annotations

from collections import defaultdict
from copy import copy
import math
from pathlib import Path
import shutil

import numpy as np

import moss_downstream as gd
import moss_h1_cache as hc
import moss_h1a as h1
import moss_h2 as h2


def partitions(run):
    cache = run.cache
    parts = {'dev-'+s.key: s for s in cache.shards['dev']}
    expected = {i for i, row in enumerate(cache.rows) if row['split'] == 'dev'}
    indices = [i for s in parts.values() for i in s.ids]
    if (not expected or len(parts) != len(cache.shards['dev']) or len(indices) != len(expected)
            or set(indices) != expected or any(cache.rows[i]['synthetic'] for i in indices)):
        raise ValueError('H1-A dev 分片含重复、缺失、合成或跨分区文本，拒绝评测')
    return parts


def prepare(run, pending, local):
    """缺片只补到独立本地目录；不调用会连带准备训练集的 cache.extract。"""
    cache = run.cache
    view = copy(cache)
    view.folder = Path(local)/'h1-dev'/cache.key
    view.teacher_folder = Path(local)/'h1-dev'/cache.teacher_key
    sources, missing = {}, defaultdict(list)
    for name in hc.WIDTHS:
        for shard in pending.values():
            owner = cache if cache._path(name, shard).is_file() else view
            sources[name, shard.key] = owner
            if not owner._path(name, shard).is_file():
                missing[name].append(shard)
    if missing:
        view.folder.mkdir(parents=True, exist_ok=True)
        need = sum(2*s.total*hc.WIDTHS[name] for name, group in missing.items() for s in group)
        if need > shutil.disk_usage(view.folder).free:
            raise OSError('本地磁盘无法容纳 H1-A 缺失的 dev 分片')
        for name, group in missing.items():
            print(f'H2.1 · 仅补 {name} 的 {len(group)} 个 dev 分片，不动原缓存。', flush=True)
            with gd._stage(run.ctx.torch):
                view._extract_source(name, group)
    return sources


def _metadata(run, i):
    cache, ctx = run.cache, run.ctx
    prompt = cache.rows[i]['prompt']
    text = ctx.moss_text(prompt)
    ids, offsets = ctx.tokenize(run.exp.grid, hc.TEACHER, text)
    src, src_offsets = ctx.tokenize(cache.tokenizer, hc.STUDENT, text)
    links = ctx.token_links(text, offsets, src_offsets)
    meta = h2._metadata(prompt, len(ctx.PREFIX), ids, offsets, src_offsets, links)
    if (ids != cache.inputs[hc.TEACHER][i] or src != cache.inputs[hc.STUDENT][i]
            or links != cache.links[i] or not np.array_equal(meta.body, cache.positions[i][0])):
        raise ValueError(f'H1-A dev 第 {i} 行当前网格或正文与原缓存不符')
    return meta


def score(run, shard, sources, models, refine):
    ctx, torch, cache = run.ctx, run.ctx.torch, run.cache
    data = {name: sources[name,shard.key]._read(name,shard).to(ctx.DEVICE) for name in hc.WIDTHS}
    meta_rows, values = [], []
    start = 0
    for i in ctx.tqdm(shard.ids, desc='H2.1 · 真实 '+shard.key):
        row = cache.rows[i]
        meta = _metadata(run, i)
        span = slice(start, start+len(meta.ids))
        start = span.stop
        mask = torch.as_tensor(meta.body, device=ctx.DEVICE)
        x, y = data[hc.STUDENT][span], data[hc.TEACHER][span].float()
        target = refine(y)
        for arm, model in models.items():
            pred = model(x, meta)
            for stage, out, ref in [('raw', pred, y), ('refined', refine(pred), target)]:
                cos, rel = ctx.errors(out, ref)
                # 仅输出匿名行号与正文统计，避免在结果包中复制真实语料。
                values.append(torch.stack(((cos*mask).sum(), (rel*mask).sum())))
                meta_rows.append(dict(row=i, source=row['source'], language=row['language'],
                                      stage=stage, arm=arm, tokens=int(meta.body.sum())))
    if start != shard.total:
        raise ValueError(f'{shard.key} Token 总数与原清单不符')
    totals = torch.stack(values).cpu().tolist()
    for rec, (cos, sse) in zip(meta_rows, totals, strict=True):
        rec.update(cos_sum=cos, sse=sse)
    return meta_rows


def summarize(records, baseline):
    """同时报告按 Token 与按样本加权的误差、逐句相对 H1-A 的改善和胜率。"""
    import pandas as pd
    df = pd.DataFrame(records)
    ref = df[df.arm=='H2-0'][['row','stage','sse','tokens']].rename(columns={'sse':'baseline_sse'})
    df = df.merge(ref, on=['row','stage','tokens'], how='left', validate='many_to_one')
    if df.baseline_sse.isna().any() or (df.sse < 0).any():
        raise ValueError('真实 dev 的配对基线缺失或平方误差无效')
    df['sample_gain'] = (np.sqrt(df.baseline_sse/df.tokens)-np.sqrt(df.sse/df.tokens))
    results = []
    subsets = [('all', df)]
    for field in ('language','source'):
        subsets.extend((field+':'+key, rows) for key, rows in df.groupby(field))
    for subset, part in subsets:
        for (stage, arm), rows in part.groupby(['stage','arm']):
            stats = h1._summary(rows[['tokens','cos_sum','sse']].to_numpy())
            base = math.sqrt(rows.baseline_sse.sum()/stats['tokens'])
            results.append(dict(subset=subset, stage=stage, arm=arm, **stats,
                                token_gain=base-stats['token_rmse'], wins=int((rows.sample_gain>0).sum()),
                                ties=int((rows.sample_gain==0).sum()), median_gain=float(rows.sample_gain.median())))
            if (stage, arm)==('raw','H2-0'):
                if subset=='all':
                    previous = baseline
                else:
                    field, value = subset.split(':',1)
                    previous = baseline['by_'+field][value]
                # H1-A 原评分使用拼接批，这里逐句计算，允许 FP32 求和次序带来的微小差异。
                if (any(stats[k]!=previous[k] for k in ('tokens','samples')) or
                        any(not math.isclose(stats[k],previous[k],rel_tol=1e-4,abs_tol=1e-5)
                            for k in ('token_rmse','token_cosine','sample_rmse','sample_cosine'))):
                    raise ValueError(f'H1-A 原始 dev 指标复算未通过：{subset}，请核对缓存和权重')
    return df, pd.DataFrame(results)
