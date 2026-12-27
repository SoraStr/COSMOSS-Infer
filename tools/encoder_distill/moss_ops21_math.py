"""OPS-2.1：在向量空间拆分四格交互，并独立使用 OPS-2 的两套距离约束其下界。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import moss_ops2_design as p


VERSION = 'ops-2.1-v1'
CORNERS = ('SS','ST','TS','TT')
NATIVE = ('teacher_before','teacher_after','zero','reencode')
BASE = NATIVE + CORNERS
LEVELS = (.25,.5,1.)
PRECISION_STEPS = (1,10,20)
QUANTIZED = 'fp32_rounded'
FIELDS = ['language','family','block','source','target','step','seed']
PROTOCOL = {
    'scope': 'OPS-2 已看过的样本，机制审计，不用于选模，不当成独立泛化验证。全部探针锁定原 H2-E、教师源轨迹与空负向。',
    'selection': 'Refiner 全部 576 条边；DiT 每语言×任务族×场景取 1 条单编辑和一个 OPS-2 原种子。每语言×任务族×因素各一例做精度和幅度审计。按编号选取，先于本轮结果。',
    'sign': 'K=err(ST)+err(TS)-err(SS)-err(TT)，正值表示联合改善，和 OPS-2 contrasts 中 interaction 符号相反。每个误差是相对教师编辑增量的 MSE，汇总时除以教师能量总和。',
    'identity': 'a=TS-SS, b=ST-SS, q=TT-TS-ST+SS, r=SS-教师响应。K=-2<a,b>-2<r+a+b,q>-||q||²。第一项是加性输出也会产生的几何项；后两项为非加性对得分的净贡献。',
    'bound': '旧双参照的 (K_teacher-K_self)/2=<teacher-self,q>。以逐条投影平方除以参照差能量得到下界，再按样本加总。零分母无信息，下界置零。只约束记录到的数值输出。',
    'precision': 'BF16 单句官方路径，1/10/20 步重复相同输入。FP32 逐层展开同一份 BF16 权重，关闭 TF32，固定 BF16 教师轨迹 x_t。fp32_same 保留量化条件；fp32_raw 使用原始写入条件；fp32_rounded 仅将 fp32_same 的最终读出舍入 BF16 后再差分（Refiner 为池化后）。不是恢复原始高精度权重。',
    'scale': '在 SS 点以 0.25/0.5/1 倍同时缩放更换共同项和残差的方向；分别测单方向、联合及混合差分。记录实际输入的舍入与非加性。',
    'metrics': '预先报告末步与第 1、10 步的响应余弦、重复与精度误差、四格交互分解及方向增益。按场景配对 bootstrap 10000 次，种子 1729。子集和图像仅作诊断。',
    'images': '每个语言各测 3 个固定任务，逐个候选独立采样，同一初始噪声。按图记录目标与保留因素，使用盲码评分，未知不可填成失败。',
}


def cases():
    result = []
    for li,lang in enumerate(p.d.LANGS):
        for fi,family in enumerate(p.d.FACTORS):
            for block in range(p.BLOCKS):
                axis = (block+fi)%3
                a,b = p.edges(family,'held',block)[axis]
                seed = p.d.SEEDS[(block//3+fi+li)%3]
                # 对每个因素固定选择一个场景；同一因素中英文句式不同。
                first = (axis-fi)%3
                # 各种子在精度子集中各六次，覆盖八个场景；同一操作的两种语言用不同句式。
                cycle = 1 if li else (2 if first==(0 if fi==2 else 1) else 0)
                deep = block==first+3*cycle
                image = deep and axis=={'inventory':0,'relation':1,'lettering':0}[family]
                result.append(dict(id=f'{lang}-{family}-{block}',language=lang,family=family,block=block,
                                   source=a,target=b,seed=seed,operation=p.d.FACTORS[family][0][axis],
                                   precision=deep,image=image))
    return result


def inner(x,y):
    return float(np.mean(np.multiply(x,y,dtype=np.float64)))


def divide(x,y):
    return float(x/y) if y>0 else None


def geometry(out):
    """单位为每元素的能量。先按原实验用 FP32 做条件差，再用 FP64 拆分交互。"""
    data = {k:np.asarray(out[k],np.float32) for k in BASE}
    if len({x.shape for x in data.values()})!=1 or not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError('四格读出形状不符或存在非有限值')
    t = (data['teacher_after']-data['teacher_before']).astype(np.float64)
    own = (data['reencode']-data['zero']).astype(np.float64)
    y = {k:(data[k]-data['zero']).astype(np.float64) for k in CORNERS}
    a,b = y['TS']-y['SS'],y['ST']-y['SS']
    q = y['TT']-y['TS']-y['ST']+y['SS']
    linear = y['SS']+a+b-t
    r = dict(energy=inner(t,t),self_energy=inner(own,own),dot=inner(own,t),
             native_error=inner(own-t,own-t),mean_gain_energy=inner(a,a),context_gain_energy=inner(b,b),
             q2=inner(q,q),geometric=-2*inner(a,b),nonlinear=-2*inner(linear,q)-inner(q,q))
    for key,value in y.items():
        r['err_'+key] = inner(value-t,value-t)
        r['own_'+key] = inner(value-own,value-own)
    def contrast(prefix):
        return r[prefix+'ST']+r[prefix+'TS']-r[prefix+'SS']-r[prefix+'TT']
    r['total'] = contrast('err_')
    r['projection'] = .5*(r['total']-contrast('own_'))
    r['lower2'] = divide(r['projection']**2,r['native_error']) or 0.
    if (not np.isclose(r['total'],r['geometric']+r['nonlinear'],atol=1e-11,rtol=1e-9)
            or not np.isclose(r['projection'],inner(t-own,q),atol=1e-11,rtol=1e-9)
            or r['lower2']>r['q2']*(1+1e-8)+1e-12):
        raise ArithmeticError('平方交互分解或双参照下界不成立')
    return r


def historical(detail):
    """从 OPS-2 的两套距离提取有符号投影。没有完整向量时不试图求出真实混合差分。"""
    keep = detail[detail.method.isin((*CORNERS,'reencode'))]
    wide = keep.pivot(index=FIELDS,columns='method',values=['energy','self_energy','error','self_error'])
    if len(wide)!=1872 or not np.isfinite(wide.to_numpy()).all():
        raise ValueError('OPS-2 的四格或原生参照缺失')
    if (wide.energy.nunique(axis=1)!=1).any() or (wide.self_energy.nunique(axis=1)!=1).any():
        raise ValueError('旧报告的教师或学生参照不一致')
    def interaction(e):
        return e.ST+e.TS-e.SS-e.TT
    table = pd.DataFrame(dict(energy=wide.energy.SS,native_error=wide.error.reencode,
                              total=interaction(wide.error),self_total=interaction(wide.self_error)))
    if (table[['energy','native_error']]<0).any().any():
        raise ValueError('原始能量不合法')
    table['projection'] = (table.total-table.self_total)/2
    table['lower2'] = (table.projection**2/table.native_error.where(table.native_error>0)).fillna(0.)
    return table.reset_index()


def historical_summary(history):
    rows = []
    for step,g in history.groupby('step'):
        den = g.energy.sum()
        rows.append(dict(step=step,n=len(g),blocks=g.block.nunique(),zero_reference=int((g.native_error==0).sum()),
                         signed_gain=divide(g.total.sum(),den),self_gain=divide(g.self_total.sum(),den),
                         relative_rms_lower=float(np.sqrt(g.lower2.sum()/den)) if den>0 else None))
    return pd.DataFrame(rows)


def scaled(states, level):
    if level not in LEVELS:
        raise ValueError('未安排的幅度')
    if level==1.:
        return {k:states[k] for k in BASE}
    origin = states['SS']
    return {k:(origin+level*(states[k]-origin) if k in ('ST','TS','TT') else states[k]) for k in BASE}


def inputs(states):
    x = {k:np.asarray(states[k],np.float64) for k in CORNERS}
    a,b = x['TS']-x['SS'],x['ST']-x['SS']
    q = x['TT']-x['TS']-x['ST']+x['SS']
    return dict(mean_input=inner(a,a),context_input=inner(b,b),input_q2=inner(q,q))


def compare(left,right):
    """对比相同 x_t 下两个执行路径的响应误差，分别保留基线与差分的变化。"""
    result = {}
    for name,plus,minus in [('teacher','teacher_after','teacher_before'),('student','reencode','zero'),
                            ('mean','TS','SS'),('context','ST','SS')]:
        a,b = [np.asarray(v[plus],np.float64)-np.asarray(v[minus],np.float64) for v in (left,right)]
        diff = a-b
        result.update({name+'_err':inner(diff,diff),name+'_ref':inner(b,b),name+'_left':inner(a,a),name+'_dot':inner(a,b)})
    for key in BASE:
        diff = np.asarray(left[key],np.float64)-np.asarray(right[key],np.float64)
        result['abs_'+key] = inner(diff,diff)
    return result


def _metrics(df):
    e = df['energy']
    def ratio(x,y):
        return np.divide(x,y,out=np.full_like(x,np.nan,dtype='d'),where=y>0)
    def root(x,y):
        return np.sqrt(ratio(x,y))
    result = dict(cosine=ratio(df['dot'],np.sqrt(e*df['self_energy'])),
                  ratio=root(df['self_energy'],e),native_skill=1-ratio(df['native_error'],e),
                  q_rms=root(df['q2'],e),projection_floor=root(df['lower2'],e),
                  geometric=ratio(df['geometric'],e),nonlinear=ratio(df['nonlinear'],e),
                  total=ratio(df['total'],e),mean_gain=root(df['mean_gain_energy'],df['mean_input']),
                  context_gain=root(df['context_gain_energy'],df['context_input']),
                  input_defect=root(df['input_q2'],df['mean_input']+df['context_input']))
    result.update({k:1-ratio(df['err_'+k],e) for k in CORNERS})
    return result


def summarize(frame, *, intervals=False):
    rows = []
    for (mode,level,step),g in frame.groupby(['mode','level','step']):
        blocks = g.groupby('block').sum(numeric_only=True)
        x = blocks.to_numpy(dtype=np.float64)
        summed = x.sum(0,keepdims=True)
        if intervals and len(blocks)>1:
            draw = np.random.default_rng(1729).integers(len(x),size=(10000,len(x)))
            counts = np.zeros((len(draw),len(x)),dtype=np.float64)
            np.add.at(counts,(np.arange(len(draw))[:,None],draw),1)
            summed = np.vstack((summed,counts@x))
        all_metrics = _metrics(dict(zip(blocks.columns,summed.T,strict=True)))
        row = dict(mode=mode,level=level,step=step,n=len(g),blocks=len(x))
        for name,values in all_metrics.items():
            row[name] = values[0]
            if len(values)>1 and name in ('cosine','q_rms','geometric','nonlinear','total','native_skill'):
                row[name+'_low'],row[name+'_high'] = np.quantile(values[1:],[.025,.975])
        rows.append(row)
    return pd.DataFrame(rows)


def precision_summary(frame):
    rows = []
    for (comparison,step),g in frame.groupby(['comparison','step']):
        v = g.sum(numeric_only=True)
        row = dict(comparison=comparison,step=step,n=len(g),blocks=g.block.nunique())
        for k in ('teacher','student','mean','context'):
            energy = v[k+'_ref']
            row[k+'_relative_rms'] = float(np.sqrt(v[k+'_err']/energy)) if energy>0 else None
            row[k+'_cosine'] = divide(v[k+'_dot'],np.sqrt(energy*v[k+'_left']))
        rows.append(row)
    return pd.DataFrame(rows)
