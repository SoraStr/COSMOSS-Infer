"""OPS-2 只记录响应的充分统计量。抽样单位始终是场景，不能把噪声或操作当重复实验。"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

import moss_ops2_design as p
import moss_ops_scores as base


FIELDS = ('language','family','block','source','target','step','seed')
CAL_KEYS = ('language','family','step')


def key(meta, edge, step, seed):
    return dict(language=meta['language'],family=meta['family'],block=meta['block'],
                source=edge[0],target=edge[1],step=step,seed=seed)


def anchor_key(row):
    return tuple(row[k] for k in (*FIELDS,'method'))


def check_anchor(r, anchors):
    if (r['step'] not in (0,1) or r['method'] not in ('shared','reencode','zero') or
            (r['step']==1 and (r['source'],r['target'])!=p.d.dit_edge(r['family'],r['block']))):
        return
    expected = anchors[anchor_key(r)]
    for name in ('energy','self_energy','error','self_error'):
        if not np.isclose(expected[name],r[name],rtol=.002,atol=1e-7):
            raise ValueError(f'OPS-1 锚点不符：{anchor_key(r)} {name} 原值 {expected[name]:.8g}，当前 {r[name]:.8g}')


def calibration(meta, edge, step, seed, target, own):
    return dict(**key(meta,edge,step,seed), dot=p.inner(target,own),
                energy=p.inner(target,target),self_energy=p.inner(own,own))


def scales(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['step']].append(r)
    values = {}
    for step, records in groups.items():
        if len(records)!=(48 if step==0 else 12):
            raise ValueError('输出缩放拟合的校准样本数不符')
        values[step] = p.gain(sum(r['dot'] for r in records),sum(r['self_energy'] for r in records))
    return values


def measurements(meta, edge, step, seed, responses, scale, anchors):
    """responses 为各原生条件和写入后条件的冻结读出。只有 output 两个参照在读出后缩放。"""
    target = responses['teacher_after']-responses['teacher_before']
    source = responses['zero']
    own = responses['reencode']-source
    for method in p.METHODS:
        if method in ('half_output','fit_output'):
            delta = own*(.5 if method=='half_output' else scale)
        else:
            delta = responses[method]-source
        row = dict(**key(meta,edge,step,seed),method=method,output_scale=scale,
                   **base.measure(delta,target,edge[0]^edge[1],own))
        check_anchor(row,anchors)
        yield row


def validate(doc, family, language, split, block, dit):
    """每块要么完整、能按签名恢复，要么不进入最终表格。"""
    cal = split=='cal'
    methods = (None,) if cal else p.METHODS
    blocks = range(len(p.d.CALIBRATION)) if cal else (block,)
    expected,seen,energies = set(),set(),{}
    for b in blocks:
        for step in (p.STEPS if dit else (0,)):
            edges = p.edges(family,split,b) if step else p.d.SINGLES
            seeds = ((p.CAL_SEED,) if cal else p.d.SEEDS) if step else (0,)
            expected.update((b,a,c,step,seed,m) for a,c in edges for seed in seeds for m in methods)
    for r in doc['rows']:
        idx = tuple(r[k] for k in FIELDS[2:])+(r.get('method'),)
        if (r['family']!=family or r['language']!=language or idx not in expected or idx in seen):
            raise ValueError(f'OPS-2 记录重复或不在计划中：{idx}')
        seen.add(idx)
        en = (r['energy'],r['self_energy'])
        if not np.isfinite(en).all() or min(en)<0 or energies.setdefault(idx[:-1],en)!=en:
            raise ValueError('候选未共享同一对照或响应能量无效')
        if cal:
            if not np.isfinite(r['dot']):
                raise ValueError('校准内积非有限')
            continue
        if not np.isfinite([r['error'],r['self_error'],r['output_scale']]).all() or min(r['error'],r['self_error'])<0:
            raise ValueError('误差或校准值不合法')
        if r['step']==0:
            if not np.isclose(r['protected_error']+r['edited_error'],r['error'],atol=1e-12,rtol=1e-10):
                raise ValueError('目标区与保护区的误差不守恒')
        elif any(r[n] is not None for n in ('protected_error','edited_error')):
            raise ValueError('DiT 无正文区域评分')
        if r['method']=='zero' and not np.allclose([r['error'],r['self_error']],en,atol=1e-12,rtol=1e-10):
            raise ValueError('零操作参照不符')
        if r['method']=='reencode' and r['self_error']!=0:
            raise ValueError('学生重编码自复现不精确')
    if seen!=expected:
        raise ValueError('OPS-2 分块中有缺失的场景、种子、操作或对照')
    if cal:
        scales(doc['rows'])
        if doc['raw']:
            raise ValueError('校准块不应包含留出数据')
    elif dit:
        if doc['raw']:
            raise ValueError('输入分解仅在 Refiner 块保存一次')
    elif (len(doc['raw'])!=len(p.d.SINGLES) or
          {(r['source'],r['target']) for r in doc['raw']}!=set(p.d.SINGLES) or
          any((r['wrong_block'],r['random_block'])!=p.donors(family)[block] for r in doc['raw'])):
        raise ValueError('四格输入分解或语境供体不完整')


def contrasts(frame):
    step = int(frame.step.iloc[0])
    sums = frame.groupby(['block','method'])[['error','energy','protected_error']].sum().unstack('method')
    if set(sums.index)!=set(range(p.BLOCKS)) or frame.step.nunique()!=1:
        raise ValueError('缺失场景块或混合了不同时间步')
    rng = np.random.default_rng(1729)
    draws = rng.integers(p.BLOCKS,size=(10000,p.BLOCKS))
    den = sums.energy.zero.to_numpy()
    boot_den = den[draws].sum(1)
    result = []
    def add(name, values, *, gate=False, guard=False):
        num = values.to_numpy()
        lo = hi = estimate = None
        passed = False
        if den.sum()>0:
            estimate = float(num.sum()/den.sum())
        if (boot_den>0).all():
            lo,hi = map(float,np.quantile(num[draws].sum(1)/boot_den,[.025,.975]))
            passed = bool(hi<=.01 if guard else lo>0)
        result.append(dict(step=step,contrast=name,estimate=estimate,low=lo,high=hi,
                           positive_blocks=int((num>0).sum()),blocks=p.BLOCKS,
                           required=gate and step in (0,1),passed=passed if gate else None))
    e = sums.error
    for name in ('zero','SS','mean_S','wrong','random','norm_SS','fit_SS'):
        add('ST_minus_'+name,e[name]-e.ST,gate=True)
    add('TT_minus_TS',e.TS-e.TT,gate=True)
    if not step:
        add('extra_protected_cost',sums.protected_error.ST-sums.protected_error.SS,gate=True,guard=True)
    add('interaction',(e.SS-e.ST)-(e.TS-e.TT))
    for lhs,rhs in [('TS','SS'),('TT','ST'),('SS','mean_S'),('SS','reencode'),('ST','reencode'),
                    ('ST','half_SS'),('ST','fit_output'),('shared','fit_output'),('fit_output','reencode'),
                    ('half_output','reencode'),('norm_SS','SS'),('ST','shared')]:
        add(lhs+'_minus_'+rhs,e[rhs]-e[lhs])
    return result


def tables(rows,calibration_rows,raw):
    data = pd.DataFrame(rows)
    data['operation'] = [p.d.FACTORS[f][0][int(i^j).bit_length()-1]
                         for i,j,f in zip(data.source,data.target,data.family,strict=True)]
    data['old_edge'] = [(i,j)==p.d.dit_edge(f,b) for i,j,f,b in
                        zip(data.source,data.target,data.family,data.block,strict=True)]
    selected = data[data.old_edge]
    matched = data[[((i,j) in p.edges(f,'held',b)) for i,j,f,b in
                    zip(data.source,data.target,data.family,data.block,strict=True)]]
    keys = ['step','method']
    ci = pd.DataFrame(r for _,part in data.groupby('step') for r in contrasts(part))
    calibrations = pd.DataFrame(calibration_rows)
    for (lang,fam,step),g in calibrations.groupby(list(CAL_KEYS)):
        fitted = p.gain(g['dot'].sum(),g.self_energy.sum())
        sub = data[(data.language==lang)&(data.family==fam)&(data.step==step)]
        if not len(sub) or not np.allclose(sub.output_scale,fitted,rtol=1e-10,atol=1e-12):
            raise ValueError('校准输出系数与实际应用值不匹配')
    return dict(detail=data,calibration=calibrations,decomposition=pd.DataFrame(raw),
                summary=base.summarize(data,keys),by_scene=base.summarize(data,keys+['block']),
                by_family=base.summarize(data,keys+['family']),
                operations=base.summarize(data,keys+['language','family','operation']),
                ops1_matched=base.summarize(selected,keys),dit_matched=base.summarize(matched,keys),contrasts=ci)
