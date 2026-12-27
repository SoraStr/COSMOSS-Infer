"""OPS-1 的可复算读出。用响应能量的比值聚合，绝不把 0/0 当成命中。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import moss_ops_design as design


BLOCKS = len(design.HOLDOUT)
DRAWS = 10000
PARTS = ('error', 'energy', 'protected_error', 'edited_error', 'self_error', 'self_energy')


def measure(actual, target, command, reencoded):
    """Refiner 输入四行分别对应三个因素和其余正文；DiT 读出只传一维向量。"""
    a, t = np.asarray(actual, dtype=np.float64), np.asarray(target, dtype=np.float64)
    own = np.asarray(reencoded, dtype=np.float64)
    if a.shape != t.shape or a.shape != own.shape or a.ndim not in (1, 2) or (a.ndim == 2 and len(a) != 4):
        raise ValueError('师生操作的读出空间不相同')
    if not all(np.isfinite(v).all() for v in (a,t,own)):
        raise ValueError('操作响应含非有限值')
    errors = np.mean((a-t)**2, axis=-1)
    energy = float(np.mean(t*t))
    # 受保护区域要复制教师的联动，不是假设它们永远不应变化。
    edit = guard = None
    if a.ndim == 2:
        changed = np.array([bool(command & (1 << k)) for k in range(3)]+[False])
        edit = float(errors[changed].sum()/4)
        guard = float(errors[~changed].sum()/4)
    return dict(error=float(np.mean(errors)), energy=energy, protected_error=guard, edited_error=edit,
                self_error=float(np.mean((a-own)**2)), self_energy=float(np.mean(own**2)))


def _ratio(a, b):
    return float(a/b) if b > 0 else None


def spectrum(teacher, student):
    """分离跨场景共有的系数误差和去均值后的语境差异，不用留出集去修正字典。"""
    t, s = (np.stack([design.walsh(c) for c in cubes]).astype(np.float64) for cubes in (teacher,student))
    if s.shape != t.shape or len(t) != BLOCKS:
        raise ValueError('响应谱要求所有留出语境配对')
    for order in range(4):
        target = t[:, design.ORDERS == order]
        residual = s[:, design.ORDERS == order] - target
        def split(x):
            mean = x.mean(0)
            return float(np.mean(mean**2)), float(np.mean((x-mean)**2))
        em, ec = split(residual)
        tm, tc = split(target)
        if not np.isclose(em+ec, np.mean(residual**2), rtol=1e-10, atol=1e-13):
            raise ValueError('响应谱的均值与中心化分解不守恒')
        yield dict(order=order, terms=int((design.ORDERS == order).sum()),
                   shared_error=em, context_error=ec, shared_energy=tm, context_energy=tc,
                   shared_relative=_ratio(em,tm), context_relative=_ratio(ec,tc))


def validate(rows, stage, arm, lang, family):
    """恢复和导出都要求各场景、操作、种子和对照齐备，防止部分完成时报告偏高。"""
    expected = set()
    for block in range(BLOCKS):
        if stage == 'refiner':
            edges, seeds = design.SINGLES+design.JOINT, (None,)
        elif stage == 'dit1':
            edges, seeds = (design.dit_edge(family,block),), design.SEEDS
        else:
            raise ValueError('未知读出')
        expected.update((block,i,j,seed,m) for i,j in edges for seed in seeds for m in design.METHODS)
    seen, energies = set(), {}
    for r in rows:
        key = tuple(r[k] for k in ('block','source','target','seed','method'))
        if ((r['stage'],r['arm'],r['language'],r['family']) != (stage,arm,lang,family)
                or key not in expected or key in seen):
            raise ValueError('同一块内存在未计划或重复的读出')
        seen.add(key)
        for k in PARTS:
            if stage=='dit1' and k in ('protected_error','edited_error'):
                if r[k] is not None:
                    raise ValueError('DiT 没有文本区域读出')
            elif not np.isfinite(r[k]) or r[k] < 0:
                raise ValueError('响应误差或能量不合法')
        pair = (r['energy'],r['self_energy'])
        if energies.setdefault(key[:-1],pair) != pair:
            raise ValueError('配对方法使用了不同目标')
        if r['method']=='reencode' and r['self_error']!=0:
            raise ValueError('学生重编码参照未被精确复现')
        if r['method']=='zero' and r['self_error']!=r['self_energy']:
            raise ValueError('学生不干预对照不一致')
        if r['method']=='zero' and not np.isclose(r['error'],r['energy'],rtol=1e-10,atol=1e-13):
            raise ValueError('不干预对照的误差不等于教师响应能量')
        if stage=='refiner' and not np.isclose(r['error'],r['protected_error']+r['edited_error']):
            raise ValueError('目标区和保护区的误差分解不守恒')
    if seen != expected:
        raise ValueError('场景、干预或对照未完成')


def summarize(frame, keys):
    groups = frame.groupby(keys, dropna=False, sort=True)
    table = groups[list(PARTS)].sum(min_count=1)
    table['comparisons'] = groups.size()
    table['blocks'] = groups.block.nunique()
    den = table.energy.where(table.energy > 0)
    table['skill'] = 1-table.error/den
    table['self_skill'] = 1-table.self_error/table.self_energy.where(table.self_energy>0)
    table['protected_cost'] = table.protected_error/den
    table['edited_cost'] = table.edited_error/den
    return table.reset_index()


def contrasts(frame):
    """先按场景汇总，再同步重采样所有方法，保留双语和重复噪声间的相关性。"""
    if frame.stage.nunique()!=1 or set(frame.block) != set(range(BLOCKS)):
        raise ValueError('配对区间必须在单个阶段的全部留出场景上计算')
    stage = frame.stage.iloc[0]
    sums = frame.groupby(['block','method'])[list(PARTS)].sum(min_count=1).unstack('method')
    rng = np.random.default_rng(1729)
    draws = rng.integers(BLOCKS,size=(DRAWS,BLOCKS))
    denom = sums['energy']['zero'].to_numpy()
    rows = []
    def add(name, num, upper_bound=None, *, scale=denom):
        x = num.to_numpy()
        estimate = _ratio(x.sum(),scale.sum())
        d = scale[draws].sum(1)
        lo = hi = None
        ok = False
        if estimate is not None and (d>0).all():
            samples = x[draws].sum(1)/d
            lo, hi = map(float, np.quantile(samples,[.025,.975]))
            ok = bool(lo>0 if upper_bound is None else hi<=upper_bound)
        rows.append(dict(stage=stage,contrast=name,estimate=estimate,low=lo,high=hi,
                         positive_blocks=int((x>0).sum()), blocks=BLOCKS, passed=ok))
    errors = sums['error']
    for control in ('zero','shared','wrong_context','rotated','reverse'):
        add('pair_minus_'+control, errors[control]-errors['pair'])
    own = sums['self_error']
    add('self_pair_minus_zero',own['zero']-own['pair'],scale=sums['self_energy']['zero'].to_numpy())
    if stage=='refiner':
        guard = sums['protected_error']
        add('extra_protected_cost', guard['pair']-guard['shared'], .01)
    return rows


def tables(records, spectra):
    data = pd.DataFrame(records)
    data['command'] = data.source ^ data.target
    data['edit'] = data.command.map(lambda k: 'single' if int(k).bit_count()==1 else 'joint')
    data['operation'] = ['+'.join(name for i,name in enumerate(design.FACTORS[f][0]) if k & (1<<i))
                         for f,k in zip(data.family,data.command,strict=True)]
    keys = ['stage','arm','edit','method']
    main = data[(data.arm==design.PRIMARY)&(data.edit=='single')]
    stats = [r for _,g in main.groupby('stage') for r in contrasts(g)]
    return dict(detail=data, summary=summarize(data,keys),
                operations=summarize(data,keys+['language','family','operation']),
                by_scene=summarize(data,keys+['block']), spectrum=pd.DataFrame(spectra),
                contrasts=pd.DataFrame(stats))
