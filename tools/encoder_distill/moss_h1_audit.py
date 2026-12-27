"""H1-A.1：同句内逐 Token 映射的信息损失诊断，不训练、不运行编码器。

    import moss_h1_audit as audit
    report = audit.audit(run_h1)                 # dev
    train_report = audit.audit(run_h1, 'train')  # 可选，分片流式读取

只统计正文。输入相同指缓存的全部 6144 个 BF16 分量逐字节相同。
下界允许每句的每个碰撞组自由取最优向量，不是所有结构限制的估计值。
"""
from __future__ import annotations

from collections import defaultdict
import math
import re
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import moss_downstream as gd
from moss_h1_cache import STUDENT, TEACHER


VERSION = 'h1-collision-v1'
QUOTED = re.compile(r'「([^」]+)」|“([^”]+)”|《([^》]+)》|"([^"]+)"|‘([^’]+)’|(?<!\w)\x27([^\x27]+)\x27(?!\w)')
NUMBER = re.compile(r'\d+(?:[.,]\d+)*|[零〇一二两三四五六七八九十百千万]+(?=[只个张艘本辆棵头位名座架])')
# 这里只做可复核的拼写筛选，不把专名候选当作 NER 真值。
NAME_HINT = re.compile(r'\b(?:[A-Z]{2,}|[A-Z][a-z]+(?: [A-Z][a-z]+)+)\b|《([^》]+)》')


def _spans(pattern, prompt, prefix):
    for m in pattern.finditer(prompt):
        a, b = m.span(m.lastindex or 0)
        yield prefix+a, prefix+b


def _segments(prompt, offsets, prefix):
    result = {}
    for tag, pattern in [('quoted', QUOTED), ('number', NUMBER), ('name_hint', NAME_HINT)]:
        spans = list(_spans(pattern, prompt, prefix))
        result[tag] = np.array([any(max(lo, a) < min(hi, b) for a, b in spans) for lo, hi in offsets], dtype=bool)
    return result


def _duplicates(keys):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    return [v for v in groups.values() if len(v) > 1]


def _mask(n, groups):
    mask = np.zeros(n, dtype=bool)
    for indices in groups:
        mask[indices] = True
    return mask


def _links(links, positions):
    # 每条提示重新分组。相邻的两个句子即使都使用源位置 0，也不属于同一个输入。
    weights = defaultdict(list)
    for dst, src, w in links:
        weights[dst].append((int(src), float(np.float32(w))))
    keys = [tuple(sorted(weights[int(i)])) for i in positions]
    if any(not k for k in keys):
        raise ValueError('正文包含没有源位置的重采样行')
    return keys


def _floor(targets):
    """返回同一输入只允许一个输出时，逐 Token 相对 MSE 之和的最小值。"""
    y = np.asarray(targets, dtype=np.float64)
    # ctx.errors 的分母是 mean(y²).clamp_min(1e-6)，所以不同位置的最优权重不相等。
    weight = 1.0 / np.maximum(np.mean(y*y, axis=1), 1e-6)
    center = np.average(y, axis=0, weights=weight)
    return float(np.dot(weight, np.mean((y-center)**2, axis=1)))


def _stats(select, errors, targets, flags, groups):
    hit = select & flags['collision']
    single = select & ~flags['collision']
    lower, count = 0., 0
    # 引号、数字等子集可能截断一组。对子集重新求加权中心，不能照搬全句均值。
    for indices in groups:
        kept = [j for j in indices if select[j]]
        if len(kept) > 1:
            lower += _floor(targets[kept])
            count += 1
    return dict(samples=1, tokens=int(select.sum()), groups=count, affected=int(hit.any()),
                **{key: int((select & value).sum()) for key, value in flags.items()},
                hit_sse=float(errors[hit].sum()), single_sse=float(errors[single].sum()), floor_sse=lower)


def _add(total, part):
    for key, value in part.items():
        total[key] = total.get(key, 0) + value


def _sentence(row, offsets, keys, packed, targets, errors, prefix):
    """packed、targets、errors、offsets、keys 均已经去除模板，保持同一顺序。"""
    n = len(keys)
    if not n or not (n == len(offsets) == len(packed) == len(targets) == len(errors)):
        raise ValueError('正文、误差与缓存长度不一致')
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError('相对平方误差无效')
    owners = defaultdict(list)
    for j, key in enumerate(keys):
        for src, _ in key:
            owners[src].append(j)
    # 比较字节本身，不以相近的余弦、相同索引或哈希摘要代替输入相等。
    collisions = _duplicates(x.tobytes() for x in packed)
    same_map = _duplicates(keys)
    flags = dict(shared_source=_mask(n, [g for g in owners.values() if len(g) > 1]),
                 same_map=_mask(n, same_map), collision=_mask(n, collisions))
    flags['same_single'] = flags['same_map'] & np.array([len(k) == 1 for k in keys])
    flags['map_only'] = flags['same_map'] & ~flags['collision']
    full = _stats(np.ones(n, dtype=bool), errors, targets, flags, collisions)
    parts = {'all': full, 'lang:'+row['language']: full, 'source:'+row['source']: full}
    for tag, select in _segments(row['prompt'], offsets, prefix).items():
        if select.any():
            parts['region:'+tag] = _stats(select, errors, targets, flags, collisions)
    return parts, collisions


def _finish(name, raw):
    n, hit = raw['tokens'], raw['collision']
    err = raw['hit_sse']+raw['single_sse']
    floor = raw['floor_sse']
    if floor > raw['hit_sse'] + 1e-5*max(1., raw['hit_sse']):
        raise ValueError(f'{name} 的理论下界超过实际碰撞误差，请检查模型是否仍为逐 Token E1')
    return dict(subset=name, samples=raw['samples'], affected_samples=raw['affected'], tokens=n,
                shared_source_tokens=raw['shared_source'], same_single_tokens=raw['same_single'],
                same_map_tokens=raw['same_map'], map_without_collision=raw['map_only'],
                collision_groups=raw['groups'], collision_tokens=hit, collision_rate=hit/n,
                collision_rmse=math.sqrt(raw['hit_sse']/hit) if hit else None,
                other_rmse=math.sqrt(raw['single_sse']/(n-hit)) if n > hit else None,
                token_rmse=math.sqrt(err/n), floor_rmse=math.sqrt(floor/n),
                floor_mse_share=floor/err if err else None, collision_mse_share=raw['hit_sse']/err if err else None)


def _scan(run, model, shard, split):
    cache, ctx = run.cache, run.ctx
    if any(cache.rows[i]['split'] != split for i in shard.ids):
        raise ValueError(f'{shard.key} 含其他分区，未读取张量')
    x = cache._read(STUDENT, shard)
    y = cache._read(TEACHER, shard)
    rel = []
    for first in range(0, shard.total, 4096):
        batch = slice(first, first+4096)
        pred = model(x[batch].to(ctx.DEVICE), None)[0]
        _, mse = ctx.errors(pred, y[batch].to(ctx.DEVICE))
        rel.append(mse.float().cpu().numpy())
    rel = np.concatenate(rel).astype(np.float64)
    bits = x.view(ctx.torch.uint8).numpy()
    totals, examples = defaultdict(dict), []
    start = 0
    for i in shard.ids:
        row = cache.rows[i]
        target, offsets = ctx.tokenize(run.exp.grid, TEACHER, ctx.moss_text(row['prompt']))
        if target != cache.inputs[TEACHER][i]:
            raise ValueError(f'第 {i} 条教师分词与缓存不符')
        body = cache.positions[i][0]
        indices = np.flatnonzero(body)
        keys = _links(cache.links[i], indices)
        spans = [offsets[j] for j in indices]
        sl = slice(start, start+len(body))
        parts, groups = _sentence(row, spans, keys, bits[sl][body], y[sl].float().numpy()[body],
                                  rel[sl][body], len(ctx.PREFIX))
        for name, part in parts.items():
            _add(totals[name], part)
        if groups:
            # 报告只存行号和原始网格索引，不导出训练文本或模型特征。
            examples.append(dict(row=i, source=row['source'], language=row['language'],
                                 groups=[[int(indices[k]) for k in g] for g in groups],
                                 floor_sse=parts['all']['floor_sse'], hit_sse=parts['all']['hit_sse']))
        start += len(body)
    if start != shard.total:
        raise ValueError(f'{shard.key} 的行号与 Token 总数不一致')
    return dict(key=shard.key, grid=shard.grid, totals=dict(totals), collisions=examples)


def _scan_pending(run, pending, split, folder, digest):
    model, dev = run._best()
    if dev['weights'] != digest:
        raise ValueError('审计过程中权重已发生变化')
    for shard in run.ctx.tqdm(pending, desc=f'H1-A.1 · {split} 碰撞审计'):
        data = _scan(run, model, shard, split)
        run.ctx.record(folder/'parts'/(shard.key+'.json'), data)


def _bundle(path, files):
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as z:
        for file in files:
            z.write(file, file.name)


def _identity(run):
    run.exp._check()
    ctx, cache = run.ctx, run.cache
    dev = gd._read(run.root/'dev.json')
    if (ctx.signature(run.cfg) != run.root.name or dev['config'] != run.root.name or
            run.cfg['adapter']['label'] != 'E1-scalar' or run.cfg['features'] != cache.key or
            ctx.signature(cache.spec) != cache.key or gd._digest(run.weights) != dev['weights']):
        raise ValueError('不是当前 H1-A 的 E1 配置、特征网格或最佳权重')
    return dev


def audit(run, split='dev'):
    """只接受 dev 或 train；读取已校验分片，不调用 bank('train') 和 test()。"""
    import pandas as pd
    if split not in ('dev', 'train'):
        raise ValueError('诊断只允许 dev 或 train，保留独立测试集')
    dev = _identity(run)
    ctx, cache = run.ctx, run.cache
    spec = dict(version=VERSION, training=run.root.name, split=split, cache=cache.key,
                weights=dev['weights'], best_epoch=dev['best_epoch'], scope='within-prompt, content only',
                criterion='identical packed BF16 input; inverse clamped teacher mean square',
                name_hint='capitalized multiword, uppercase or Chinese book-title marks; heuristic only',
                regions='overlapping subsets; group centers refit inside each subset')
    folder = run.root/VERSION/ctx.signature(spec)
    manifest = folder/'audit-manifest.json'
    if manifest.exists() and gd._read(manifest) != spec:
        raise ValueError('审计来源变化，未覆盖旧结果')
    ctx.record(manifest, spec)
    shards = cache.shards[split]
    pending = [s for s in shards if not (folder/'parts'/(s.key+'.json')).is_file()]
    if pending:
        with gd._stage(ctx.torch):
            _scan_pending(run, pending, split, folder, dev['weights'])
    totals, examples = defaultdict(dict), []
    for shard in shards:
        part = gd._read(folder/'parts'/(shard.key+'.json'))
        if (part['key'], part['grid']) != (shard.key, shard.grid):
            raise ValueError(f'{shard.key} 的审计记录与当前缓存不符')
        for label, values in part['totals'].items():
            _add(totals[label], values)
        examples.extend(part['collisions'])
    records = [_finish(name, totals[name]) for name in sorted(totals)]
    overall = next(r for r in records if r['subset'] == 'all')
    if overall['samples'] != sum(len(g) for g in cache.groups[split]):
        raise ValueError('审计的样本数不完整')
    if split == 'dev':
        old = dev['scores']
        if (overall['tokens'] != old['tokens'] or not math.isclose(overall['token_rmse'], old['token_rmse'],
                                                                  rel_tol=1e-4, abs_tol=1e-5)):
            raise ValueError(f"复算 dev RMSE={overall['token_rmse']:.6g}，与已保存的 {old['token_rmse']:.6g} "
                             '或正文 Token 数不一致，请检查模型与特征来源')
    table = pd.DataFrame(records).set_index('subset')
    csv = folder/f'collision-{split}.csv'
    detail = folder/f'collision-{split}.json'
    ctx.atomic(csv, lambda p: table.to_csv(p))
    ctx.record(detail, dict(summary=records, rows=sorted(examples, key=lambda e: -e['floor_sse'])))
    archive = folder/f'H1-A1-{split}.zip'
    ctx.atomic(archive, lambda p: _bundle(p, [manifest, csv, detail]))
    print(table[['tokens','collision_tokens','collision_rate','collision_rmse','other_rmse',
                 'token_rmse','floor_rmse','floor_mse_share']].round(6).to_string())
    print('floor_mse_share 是确定碰撞造成的相对平方误差下界占比，不是可恢复的 RMSE 百分比。')
    print('审计报告：', archive)
    return SimpleNamespace(root=folder, table=table, archive=archive, overall=overall)
