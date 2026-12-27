"""配对信号、数值误差与可分辨阈值。不可用的方向和非有限值不冒充零收益。"""
from __future__ import annotations

from collections import Counter
import json

import numpy as np
import pandas as pd

import moss_ops22_design as d


GROUP = ['cohort','step','mode','level']


def validate(case,body):
    keys = list(d.expected(case))
    found = set()
    for row in body['rows']:
        key = row['step'],row['mode'],row['level']
        _,mode,level = key
        if key in found:
            raise ValueError(f'{key} 重复')
        found.add(key)
        if row['invalid']:
            if mode!='fp16' or 'signals' in row or not set(row['invalid'].split(','))<=set(d.old.BASE):
                raise ValueError('只有 FP16 非有限结果可标记缺测')
            continue
        names = set(d.SIGNALS if level==1 else d.SIGNALS[2:])
        if set(row['signals'])!=names or not np.isclose(row['geometric']+row['nonlinear'],row['total'],rtol=1e-8,atol=1e-11):
            raise ValueError('信号缺失或交互分解不守恒')
        for rec in row['signals'].values():
            e,y,a,err = (rec[k] for k in ('signal','observed','dot','error'))
            if min(e,y,err)<0 or not np.isclose(e+y-2*a,err,atol=1e-10,rtol=1e-8):
                raise ValueError('信号和差分统计不一致')
            if mode=='fp32_same' and err!=0:
                raise ValueError('同输入参考自比较不为零')
    if found!=set(keys):
        raise ValueError('步骤、分层路径或幅度不完整')
    expected = Counter()
    for _,mode,level in keys:
        expected[mode] += 8 if level==1 else 3
    expected['negative'] = 19
    if case['cohort']=='legacy':
        expected['native_check'] = 2
    else:
        expected['advance'] = 17
    if dict(expected)!=body['calls'] or body['elapsed_s']<0:
        raise ValueError('前向调用次数或计时不符')
    json.dumps(body,allow_nan=False)


def metrics(frame):
    x = frame.copy()
    valid = x.signal>0
    x['relative_rms'] = np.sqrt(x.error/x.signal.where(valid))
    x['cosine'] = (x['dot']/np.sqrt(x.signal*x.observed).where(valid & (x.observed>0))).clip(-1,1)
    x['exact'] = valid & (x.error==0)
    x['snr_db'] = -20*np.log10(x.relative_rms.where(x.relative_rms>0))
    x['resolved'] = (x.cosine>=d.COS_MIN)&(x.relative_rms<=d.REL_MAX)
    return x


def thresholds(frame):
    """每个样本独立检查高幅度尾部，不按最佳点挑选；无效点和零信号均不能算通过。"""
    focus = frame[frame.step.isin(d.PROBES) & frame['mode'].isin(['bf16','fp16']) & frame.kind.isin(d.SIGNALS[2:])]
    keys = ['cohort','id','language','family','operation','block','step','mode','kind']
    rows = []
    for key,g in focus.groupby(keys):
        g = g.sort_values('level')
        if tuple(g.level)!=d.LEVELS:
            raise ValueError('七档幅度缺失')
        ok = g.resolved.to_numpy(dtype=bool)
        tail = np.logical_and.accumulate(ok[::-1])[::-1]
        idx = np.flatnonzero(tail)
        threshold = d.LEVELS[int(idx[0])] if len(idx) else None
        rows.append(dict(**dict(zip(keys,key,strict=True)),minimum=threshold,
                         isolated=int((ok & ~tail).sum()),unresolved=threshold is None,
                         missing=int(g.signal.isna().sum()),zero_signal=int((g.signal==0).sum())))
    return pd.DataFrame(rows)


def _ci(num,den,draw):
    sums = den[draw].sum(1)
    if den.sum()<=0 or (sums<=0).any():
        return None,None,None
    lo,hi = np.percentile(num[draw].sum(1)/sums,[2.5,97.5])
    return float(num.sum()/den.sum()),float(lo),float(hi)


def paired(frame):
    """只对共同有效的原始行做配对，保留缺测计数；不把两个语种视为两个独立场景。"""
    data = frame[(frame.level==1)&frame.step.isin(d.PROBES)]
    rows = []
    for (cohort,step,kind),g in data.groupby(['cohort','step','kind']):
        errors = g.pivot(index=['block','id'],columns='mode',values='error')
        energy = g[g['mode']=='bf16'].set_index(['block','id']).signal.reindex(errors.index)
        for name in (*d.LIFT,'fp16'):
            diff = pd.DataFrame(dict(gain=errors.bf16-errors[name],energy=energy)).dropna()
            b = diff.groupby(level='block').sum()
            estimate=lo=hi=None
            if len(b)>1:
                draw = np.random.default_rng(1729).integers(len(b),size=(10000,len(b)))
                estimate,lo,hi = _ci(b.gain.to_numpy(),b.energy.to_numpy(),draw)
            rows.append(dict(cohort=cohort,step=step,kind=kind,mode=name,pairs=len(diff),
                             missing=len(energy)-len(diff),blocks=len(b),gain=estimate,low=lo,high=hi))
    return pd.DataFrame(rows)


def primary(frame):
    """新场景的预设教师终点；不要用探索组先导替代。"""
    g = frame[(frame.cohort=='fresh')&(frame['mode']=='bf16')&(frame.kind=='teacher')]
    if g.empty:
        return dict(status='pending',reason='尚未执行独立新题')
    if len(g)!=54 or g.block.nunique()!=9 or g.groupby(['block','step']).id.nunique().ne(2).any():
        raise ValueError('主对照没有完整覆盖九个新场景')
    b = g.groupby(['block','step'])[['error','signal']].sum().unstack()
    draw = np.random.default_rng(1729).integers(len(b),size=(10000,len(b)))
    values = {}
    for step in (1,20):
        x = b.error[step].to_numpy()
        y = b.signal[step].to_numpy()
        if (y<=0).any() or not np.isfinite(x+y).all():
            return dict(status='undefined',reason='新题含无效参考或零信号')
        values[step] = np.sqrt(np.r_[x.sum(),x[draw].sum(1)]/np.r_[y.sum(),y[draw].sum(1)])
    gain = values[20]-values[1]
    low,high = np.percentile(gain[1:],[2.5,97.5])
    return dict(status='evaluated',blocks=len(b),pairs=18,step1=float(values[1][0]),step20=float(values[20][0]),
                difference=float(gain[0]),low=float(low),high=float(high),passed=bool(low>0))


def tables(parts):
    details,signals,costs = [],[],[]
    for case,body in parts:
        meta = {k:case[k] for k in ('id','cohort','language','family','operation','block','seed','source','target')}
        costs.append(dict(**meta,elapsed_s=body['elapsed_s'],calls=sum(body['calls'].values()),
                          **{f'calls_{k}':v for k,v in body['calls'].items()},
                          **{f'seconds_{k}':v for k,v in body['cost_s'].items()}))
        for r in body['rows']:
            details.append(dict(**meta,**{k:v for k,v in r.items() if k!='signals'}))
            for kind in (d.SIGNALS if r['level']==1 else d.SIGNALS[2:]):
                value = r.get('signals',{}).get(kind,{})
                signals.append(dict(**meta,step=r['step'],mode=r['mode'],level=r['level'],
                                    invalid=r['invalid'],kind=kind,**value))
    detail = pd.DataFrame(details)
    signal = metrics(pd.DataFrame(signals))
    by = signal.groupby(GROUP+['kind'])
    totals = by[['signal','observed','dot','error']].sum(min_count=1)
    totals['valid'] = by.signal.count()
    totals['expected'] = by.size()
    totals['resolved_cases'] = by.resolved.sum()
    totals['blocks'] = by.block.nunique()
    summary = metrics(totals.reset_index())
    th = thresholds(signal)
    limits = th.groupby(['cohort','step','mode','kind']).agg(cases=('minimum','size'),
        valid=('minimum','count'),median_among_resolved=('minimum','median'),
        isolated=('isolated','sum'),missing_levels=('missing','sum'),zero_levels=('zero_signal','sum')).reset_index()
    # 用现有四格定义计算师生语义余弦，不能将其与同模型的跨精度余弦混为同一个量。
    task = []
    for cohort,g in detail[(detail.level==1)&(detail.invalid=='')].groupby('cohort'):
        task.append(d.old.summarize(g,intervals=True).assign(cohort=cohort))
    return dict(detail=detail,signals=signal,summary=summary,thresholds=th,limits=limits,
                layer_pairs=paired(signal),semantic=pd.concat(task,ignore_index=True),timing=pd.DataFrame(costs)),primary(signal)
