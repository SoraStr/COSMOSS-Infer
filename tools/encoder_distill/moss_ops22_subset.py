"""Blackwell 只重算会用到的校准角与操作两端；逐条网格与 OPS-1 的 A100 来源对照。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from moss_ops22 import design, gd, hc, parent


def selection(restored):
    rows = restored.prior.prompts
    cubes = {(c['language'],c['family'],c['split'],c['block']):c['ids'] for c in restored.prior.cubes}
    fresh,extra = design.fresh_design()
    lookup = {(row['case'],row['corner']):i+len(rows) for i,row in enumerate(fresh)}
    cases = design.select('all')
    if extra!=[c for c in cases if c['cohort']=='fresh']:
        raise ValueError('独立新题与锁定顺序不符')
    pairs,cal,by_case = {},{},{}
    for c in cases:
        a,b = c['source'],c['target']
        key = c['language'],c['family']
        def old_pair(split,block):
            ids = cubes[*key,split,block]
            return ids[a],ids[b]
        cal[c['id']] = [old_pair('cal',i) for i in range(len(design.d.CALIBRATION))]
        if c['cohort']=='legacy':
            pairs[c['id']] = old_pair('held',c['block'])
        else:
            pairs[c['id']] = (lookup[c['id'],a],lookup[c['id'],b])
        by_case[c['id']] = sorted({i for pair in [*cal[c['id']],pairs[c['id']]] for i in pair})
    return SimpleNamespace(rows=rows+fresh,cal=cal,pairs=pairs,by_case=by_case,old_count=len(rows))


def make_inputs(plan,local):
    sel = plan.selection
    ctx = plan.ctx
    data = parent.ops.Inputs(plan.study.run_h1,sel.rows,local)
    old = plan.restored.ops1
    n = sel.old_count
    # 只比对分词网格；不能把硬件或 Transformers 版本写成旧版以复用别的设备的特征。
    check = dict(data.spec,grids=data.spec['grids'][:n])
    if check!=old['cache'] or ctx.signature([a.tolist() for a in data.regions[:n]])!=old['masks']:
        raise ValueError('当前两套分词器的网格或编辑区与 OPS-1 不符，停止提取；请检查模型版本')
    data.spec = dict(data.spec,runtime=plan.spec['runtime'],code=plan.spec['code'],source_id=plan.root.name)
    data.key = ctx.signature(data.spec)
    data.folder = data.teacher_folder = Path(local)/data.key
    # 固定增量块，先导、旧题和新题不会重复编码同一个角。原缓存的校验和、读取和写入机制不变。
    seen = set()
    data.shards = {k:[] for k in hc.WIDTHS}
    for c in design.select('all'):
        ids = sorted(set(sel.by_case[c['id']])-seen)
        seen.update(ids)
        if not ids:
            continue
        for name in hc.WIDTHS:
            data.shards[name].append(SimpleNamespace(key=c['id'],ids=ids,total=sum(len(data.inputs[name][i]) for i in ids),
                grid=ctx.signature([data.spec['grids'][i] for i in ids])))
    doc = dict(features=data.spec,grids=ctx.signature([a.tolist() for a in data.regions]),
               indices={s.key:s.ids for s in data.shards[hc.TEACHER]})
    path = plan.root/'grids.json'
    if path.exists():
        if gd._read(path)!=doc:
            raise ValueError('Blackwell 本次分词网格与已有分段不符')
    else:
        ctx.record(path,doc)
    return data


def load(plan,cases,local):
    inputs = make_inputs(plan,local)
    ids = {i for c in cases for i in plan.selection.by_case[c['id']]}
    inputs.shards = {k:[s for s in shards if ids.intersection(s.ids)] for k,shards in inputs.shards.items()}
    order = [i for s in inputs.shards[hc.TEACHER] for i in s.ids]
    print(f'需用 {len(ids)} 句，校验本地分片 {len(order)} 句。先后加载教师和 Liquid，已有分片自动跳过。',flush=True)
    with gd._stage(plan.ctx.torch):
        data = inputs.load()
    aligned = {name:dict(zip(order,values,strict=True)) for name,values in data.items()}
    return SimpleNamespace(inputs=inputs,ctx=plan.ctx,data=aligned,student={})


def conditions(plan,case,model,features):
    masks = features.inputs.regions
    sel = plan.selection
    key = case['id']
    def student(i):
        if i not in features.student:
            features.student[i] = parent.ops._student(features,features.data,model,i)
        return features.student[i]
    def teacher(i):
        return features.data[hc.TEACHER][i].float().numpy()
    def delta(fn,pair):
        a,b = pair
        return design.d.pool(masks[b],fn(b))-design.d.pool(masks[a],fn(a))
    def mean(fn):
        return np.stack([delta(fn,pair) for pair in sel.cal[key]]).mean(0)
    i,j = sel.pairs[key]
    sm,tm = mean(student),mean(teacher)
    s,t = delta(student,(i,j)),delta(teacher,(i,j))
    x = student(i)
    states = dict(teacher_before=teacher(i),teacher_after=teacher(j),zero=x,reencode=student(j))
    values = dict(SS=s,ST=sm+(t-tm),TS=tm+(s-sm),TT=t)
    if not np.allclose(values['SS']+values['TT'],values['ST']+values['TS'],rtol=2e-5,atol=2e-5):
        raise ValueError('共同响应与语境残差的四格分解不守恒')
    if case['cohort']=='legacy':
        # OPS-2 原始旧题按源位置索引广播；新题沿用原 OPS-2.2 乘法路径。
        indices = np.where(masks[i].any(0),masks[i].argmax(0),4)
        for k,v in values.items():
            states[k] = x+np.vstack((v,np.zeros_like(v[:1])))[indices]
    else:
        states.update({k:x+masks[i].T@v for k,v in values.items()})
    return states
