"""OPS-2.3：留出预测、按场景配对的不确定性、位宽和层误差表。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import moss_ops23_design as d


LABELS, ROWS = d.faces()
W = np.asarray(ROWS, dtype=np.float64)
GROUPS = [np.flatnonzero(np.array([label[0] for label in LABELS]) == r) for r in range(1, 5)]
POWERS = np.array([2., 4., 8., 16.])
DRAWS = 10000
SEED = 1729
SLOPE_BAND = (-1.15, -.85)


def _orders(gram):
    terms = ((W @ gram)*W).sum(-1)
    return np.stack([terms[..., ids].mean(-1) for ids in GROUPS], axis=-1)


def _metrics(err, signal, dot):
    observed = max(0., signal+err+2*dot)
    return dict(error=err, signal=signal, cross=dot, error_rms=math.sqrt(err), signal_rms=math.sqrt(signal),
                snr_db=10*math.log10(signal/err) if err and signal else None,
                cosine=(signal+dot)/math.sqrt(signal*observed) if signal and observed else None,
                noise_cosine=dot/math.sqrt(signal*err) if signal and err else None,
                uncorrelated_cosine=math.sqrt(signal/(signal+err)) if signal+err else None)


def _primary(detail):
    subset = detail[(detail.split=='held') & (detail.arm=='teacher') & (detail['mode']=='bf16') & (detail.step==20)]
    groups = subset.groupby(['block','order'])['error']
    energy = groups.mean().unstack().to_numpy()
    if energy.shape!=(12,4) or not groups.size().eq(4).all():
        raise ValueError('主检验必须有 12 个场景，每个场景两个语种和两个种子')
    if not (energy>0).all():
        return dict(status='undefined',reason='有场景误差能量为零，不能求对数比')
    # 目标是各阶合并 RMS 之比；抽整行使四个阶次共享同一个重采样索引。
    ix = np.random.default_rng(SEED).integers(len(energy),size=(DRAWS,len(energy)))
    expected = POWERS[1:]/2
    def offset(v):
        return 10*np.log10(v[...,1:]/v[...,:1]/expected)
    means = energy.mean(0)
    delta = offset(means)
    tail = .05/(2*len(expected))
    lo,hi = np.quantile(offset(energy[ix].mean(1)),[tail,1-tail],axis=0)
    tests = []
    for j in range(3):
        tests.append(dict(order=j+2,expected_rms_ratio=math.sqrt(expected[j]),rms_ratio=math.sqrt(means[j+1]/means[0]),
                          offset_db=float(delta[j]),low_db=float(lo[j]),high_db=float(hi[j]),
                          equivalent=bool(lo[j]>=-1 and hi[j]<=1)))
    return dict(status='equivalent' if all(t['equivalent'] for t in tests) else 'not_established',
                blocks=len(energy),draws=DRAWS,seed=SEED,confidence=1-2*tail,tests=tests)


def _widths(detail):
    # 同一输入上的各位宽配对。内部路径仅教师、首种子及每个场景预选的语种。
    rows = []
    keys = ['split','block','family','language','seed','step','arm','order']
    for kind,bits in [('out',d.BITS),('block',d.INTERNAL)]:
        names = [kind+str(b) for b in bits]
        sub = detail[detail['mode'].isin(names)]
        if sub.empty:
            continue
        p = sub.pivot(index=keys,columns='mode',values='error_rms').reindex(columns=names)
        for idx,vals in zip(p.index,p.to_numpy(),strict=True):
            row = dict(zip(keys,idx,strict=True),path=kind)
            if (vals>0).all():
                x,y = np.asarray(bits,dtype=float),np.log2(vals)
                dx,dy = x-x.mean(),y-y.mean()
                slope = float((dx@dy)/(dx@dx))
                row.update(slope=slope,r2=float((dx@dy)**2/((dx@dx)*(dy@dy))) if dy@dy else None,
                           in_band=SLOPE_BAND[0]<=slope<=SLOPE_BAND[1])
            else:
                row.update(slope=None,r2=None,in_band=None)
            rows.append(row)
    return pd.DataFrame(rows)


def _predict(cal,detail):
    # 只用校准场景估计矩阵；另列以留出一阶为输入的条件预测，不当成全盲预测。
    rows = []
    for (arm,step,mode),matrices in cal.items():
        expected = 6 if mode.startswith('block') else 24
        if len(matrices)!=expected:
            continue
        g = np.mean(matrices,axis=0)
        full = np.maximum(0.,_orders(g))
        diag = POWERS*np.diag(g).mean()
        sub = detail[(detail.split=='held') & (detail.arm==arm) & (detail.step==step) & (detail['mode']==mode)]
        for block,group in sub.groupby('block'):
            if len(group)!=(4 if mode.startswith('block') else 16):
                continue
            actual = group.groupby('order')['error'].mean().to_numpy()
            for r,a in enumerate(actual):
                row = dict(arm=arm,step=step,mode=mode,block=block,order=r+1,actual_rms=math.sqrt(a))
                for name,value in [('cal_gram',full[r]),('cal_diagonal',diag[r]),('cal_first',full[0]*2**r),
                                   ('held_first',actual[0]*2**r if r else None)]:
                    row[name+'_rms'] = math.sqrt(value) if value is not None else None
                    row[name+'_bias_db'] = 10*math.log10(value/a) if value and a else None
                rows.append(row)
    return pd.DataFrame(rows)


def _layers(meta,arrays):
    for j,mode in enumerate(('bf16','fp16')):
        if not arrays['layer_valid'][j]:
            continue
        g = arrays['layer_gram'][j]
        error = _orders(g)
        signal = _orders(arrays['layer_ref'][j])
        total = np.trace(g,axis1=-2,axis2=-1)
        for i,energy in enumerate(total):
            lag = arrays['layer_lag'][j,i].sum() if i else None
            for r in range(4):
                yield dict(**meta,mode=mode,layer=i+1,order=r+1,
                           signal_rms=math.sqrt(max(0.,signal[i,r])),error_rms=math.sqrt(max(0.,error[i,r])),
                           endpoint_rms=math.sqrt(energy/16),
                           lag_cosine=lag/math.sqrt(total[i-1]*energy) if i and total[i-1] and energy else None,
                           increment_rms=math.sqrt(max(0.,(total[i-1]+energy-2*lag)/16)) if i else None)


def report(parts,profile):
    """按段流式读取；只保留校准矩阵和小表。原始 65 面统计与每层矩阵随包导出。"""
    detail,layers,paired,amplitude,timing,missing = [],[],[],[],[],[]
    calibration = {}
    for cube,arrays,meta in parts:
        case = {k:cube[k] for k in ('id','split','block','language','family')}
        timing.append(dict(**case,seconds=meta['seconds'],peak_gib=meta['peak_gib'],path=meta['path']['path'],
                           calls=sum(meta['calls'].values()),**meta['calls']))
        amplitude.extend(dict(**case,**a) for a in meta['amplitudes'])
        for arm in ('teacher','student'):
            for step in d.STEPS:
                common = dict(**case,arm=arm,step=step)
                for i,seed in enumerate(d.SEEDS[cube['split']]):
                    prefix = f'{arm}_{i}_{step}_'
                    data = {k[len(prefix):]:v for k,v in arrays.items() if k.startswith(prefix)}
                    base = dict(**common,seed=seed)
                    if 'layer_valid' in data:
                        layers.extend(_layers(base,data))
                    if 'fp16' not in data['modes']:
                        missing.append(dict(**base,mode='fp16'))
                    for j,mode in enumerate(data['modes'].tolist()):
                        g = data['gram'][j]
                        if cube['split']=='cal':
                            calibration.setdefault((arm,step,mode),[]).append(g.copy())
                        for r,ids in enumerate(GROUPS,1):
                            e,s,c = data['faces'][j,ids].mean(0)
                            diag = 2**r*np.diag(g).mean()
                            detail.append(dict(**base,mode=mode,order=r,faces=len(ids),diagonal=diag,
                                               off_diagonal=e-diag,**_metrics(e,s,c)))
                for mode in ('bf16','fp16'):
                    g = arrays.get(f'{arm}_paired_{step}_{mode}')
                    if g is not None:
                        for r,e in enumerate(_orders(g),1):
                            paired.append(dict(**common,mode=mode,order=r,paired_energy=e))
    detail = pd.DataFrame(detail)
    amp = pd.DataFrame(amplitude)
    timing = pd.DataFrame(timing)
    primary = _primary(detail) if profile=='all' else dict(status='incomplete')
    predictions = _predict(calibration,detail) if profile=='all' else pd.DataFrame()
    group = ['split','arm','step','mode','order']
    summary = detail.groupby(group).agg(n=('error','size'),blocks=('block','nunique'),signal=('signal','mean'),
                                       error=('error','mean'),cross=('cross','mean'),diagonal=('diagonal','mean')).reset_index()
    metrics = pd.DataFrame([_metrics(r.error,r.signal,r.cross) for r in summary.itertuples()])
    for name in metrics:
        summary[name] = metrics[name]
    selected = amp[amp.chosen].copy()
    match = selected[selected.matched].groupby(['split','step']).agg(n=('signal_rms','size'),blocks=('block','nunique'),
                    signal=('signal_rms','mean'),bf16=('bf16_error_rms','mean'),fp16=('fp16_error_rms','mean'),
                    n_fp16=('fp16_error_rms','count')).reset_index()
    result = dict(primary=primary,segments=len(timing),trajectories=2*len(timing),records=len(detail),
                  fp16_missing=len(missing),matched=int(selected.matched.sum()),targets=len(selected),
                  calls=int(timing.calls.sum()),seconds=float(timing.seconds.sum()),peak_gib=float(timing.peak_gib.max()))
    return result,dict(detail=detail,summary=summary,predictions=predictions,widths=_widths(detail),
                       layers=pd.DataFrame(layers),paired=pd.DataFrame(paired),amplitudes=amp,matched=match,
                       timing=timing,missing=pd.DataFrame(missing,columns=['id','split','block','language','family','arm','step','seed','mode']))
