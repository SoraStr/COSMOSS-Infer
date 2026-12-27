"""OPS-2.2：原会话 import moss_ops22 as ops22; result = ops22.run(trial_h2, profile='all')。

pilot、legacy、all 逐级扩展同一实验。复用 OPS-1 到 2.1 的原检查点与缓存，不修改模型。
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

import moss_ops21 as old
from moss_ops21 import parent,gd,p,hc
import moss_ops22_design as design
import moss_ops22_probe as probe
import moss_ops22_scores as scores


VERSION = design.VERSION


def _reference(previous, path):
    if path is None:
        path = previous.root/'OPS-2.1-probes.zip'
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('请传入 reference=ops21_result.archive，或 OPS-2.1-review.zip 的路径')
    with ZipFile(path) as outer:
        nested = io.BytesIO(outer.read('probes.zip')) if 'probes.zip' in outer.namelist() else path
    with ZipFile(nested) as z:
        if len(set(z.namelist()))!=len(z.namelist()):
            raise ValueError('OPS-2.1 压缩包有重复条目')
        doc = json.loads(z.read('manifest.json'))
        info = json.loads(z.read('result.json'))
        raw = z.read('detail.csv')
    if (info['screen'] or not info['precision'] or doc!=previous.spec or info['run']!=previous.root.name
            or previous.ctx.signature(doc)!=info['run']):
        raise ValueError('需要同一检查点、日程、精度和脚本的 OPS-2.1 完整报告，不能用先导报告')
    df = pd.read_csv(io.BytesIO(raw),float_precision='round_trip')
    chosen = df[(df.step>0)&df.precision&df['mode'].isin(['bf16','fp32_same','fp32_raw'])]
    anchors = {(r['id'],r['step'],r['mode'],r['level']):r for r in chosen.to_dict('records')}
    expected = {(c['id'],step,mode,amp) for c in design.legacy_cases() for step,mode,amp in design.expected(c)
                if (mode=='bf16' and amp==1.) or (step in design.PROBES and
                   ((mode in ('bf16','fp32_raw') and amp in (.25,.5,1.)) or (mode=='fp32_same' and amp==1.)))}
    if len(chosen)!=len(expected) or set(anchors)!=expected:
        raise ValueError('OPS-2.1 旧锚点缺失或重复，停止运行')
    return anchors,parent._sha(raw)


def _plan(study,reference,source,archive,local):
    prev = old._plan(study,source,archive,local,True)
    anchors,digest = _reference(prev,reference)
    rows,cases = design.fresh_design()
    fusion = prev.exp.study.study.fusion
    design.exclude(rows,[study.rows,study.run_h1.cache.rows,prev.ctx.ROWS,fusion.reference,fusion.challenge,
                         prev.inputs.rows,[dict(prompt=x) for x in gd.CASES.values()]])
    paths = [Path(k) for k in (__file__,design.__file__,probe.__file__,scores.__file__)]
    spec = dict(version=VERSION,protocol=design.PROTOCOL,previous=prev.root.name,anchors=digest,
                code={x.name:gd._digest(x) for x in paths},checkpoint=prev.spec['checkpoint'],
                old_cases=design.legacy_cases(),fresh_cases=cases,prompts=rows,levels=list(design.LEVELS),
                modes=list(design.MODES),layers={k:list(v) for k,v in design.PROMOTE.items()},
                steps=list(design.STEPS),probes=list(design.PROBES),trajectory=prev.spec['trajectory'],
                criteria=dict(cos_min=design.COS_MIN,relative_max=design.REL_MAX),torch=prev.spec['torch'])
    ctx = prev.ctx
    root = study.root/VERSION/ctx.signature(spec)
    manifest = root/'manifest.json'
    if manifest.is_file():
        if gd._read(manifest)!=spec:
            raise ValueError('OPS-2.2 计划已改变，不能复用当前目录')
    else:
        ctx.record(manifest,spec)
    return SimpleNamespace(root=root,ctx=ctx,exp=prev.exp,study=study,spec=spec,prev=prev,anchors=anchors)


def _part(plan,case):
    path = plan.root/'parts'/(case['id']+'.json')
    if not path.exists():
        return None
    data = gd._read(path)
    if (data['run']!=plan.root.name or data['case']!=case or data['check']!=plan.ctx.signature(data['body'])):
        raise ValueError(f'{path} 分段签名不符，未覆盖')
    body = data['body']
    scores.validate(case,body)
    for row in body['rows']:
        probe._anchor(plan.anchors,case,row['step'],row['level'],row['mode'],row)
    return body


def _store(plan,case,body):
    scores.validate(case,body)
    doc = dict(run=plan.root.name,case=case,body=body,check=plan.ctx.signature(body))
    plan.ctx.record(plan.root/'parts'/(case['id']+'.json'),doc)


def _legacy_states(plan,case,group):
    cube = group.cubes['held'][case['block']]
    return parent._conditions(plan.prev,group,cube,(case['source'],case['target']))[0]


def _fresh_states(case,group,fresh,model,data):
    """新语境只读取与旧题同一条边的共同项；新题永远不参加操作估计。"""
    edge = (case['source'],case['target'])
    i,j = (fresh.indices[case['id'],corner] for corner in edge)
    raw = [parent.ops._student(fresh,data,model,k) for k in (i,j)]
    teacher = [data[hc.TEACHER][k].float().numpy() for k in (i,j)]
    masks = fresh.inputs.regions
    def delta(values):
        return p.d.pool(masks[j],values[1])-p.d.pool(masks[i],values[0])
    a = p.d.SINGLES.index(edge)
    s,t = delta(raw),delta(teacher)
    sm,tm = group.ref.student[a],group.ref.teacher[a]
    changes = dict(SS=s,ST=sm+(t-tm),TS=tm+(s-sm),TT=t)
    if not np.allclose(changes['ST']+changes['TS'],s+t,rtol=2e-5,atol=2e-5):
        raise ValueError('新题四格输入不守恒')
    return dict(teacher_before=teacher[0],teacher_after=teacher[1],zero=raw[0],reencode=raw[1],
                **{k:raw[0]+masks[i].T@v for k,v in changes.items()})


def _new_data(plan,local):
    rows = plan.spec['prompts']
    inputs = parent.ops.Inputs(plan.study.run_h1,rows,local)
    indices = {(row['case'],row['corner']):i for i,row in enumerate(rows)}
    if len(indices)!=len(rows):
        raise ValueError('新语境源句与目标句编号不唯一')
    grid = dict(spec=inputs.spec,key=inputs.key,masks=plan.ctx.signature([m.tolist() for m in inputs.regions]))
    path = plan.root/'fresh-grid.json'
    if path.exists():
        if gd._read(path)!=grid:
            raise ValueError('新题特征或槽位已变化，拒绝混合分段')
    else:
        plan.ctx.record(path,grid)
    print(f'OPS-2.2 · 新题 {len(rows)} 句，按需提取，原缓存不变。',flush=True)
    with gd._stage(plan.ctx.torch):
        data = inputs.load()
    return SimpleNamespace(inputs=inputs,indices=indices,ctx=plan.ctx),data


def _execute(plan,pending,original,fresh_data):
    ctx,torch = plan.ctx,plan.ctx.torch
    reader = old._reader(plan.prev)
    model = old._model(plan.prev)
    current = None
    for case in ctx.tqdm(pending,desc='OPS-2.2 · '+pending[0]['cohort']):
        group_key = case['language'],case['family']
        if current!=group_key:
            group = parent._prepare_group(plan.prev,model,original,*group_key)
            current = group_key
        if case['cohort']=='legacy':
            states = _legacy_states(plan,case,group)
        else:
            fresh,data = fresh_data
            states = _fresh_states(case,group,fresh,model,data)
            seed = case['seed']
            if seed not in reader.noises:
                rng = torch.Generator(device='cpu').manual_seed(seed)
                reader.noises[seed] = torch.randn(gd._shape(),generator=rng,device='cpu',dtype=torch.float32).to(ctx.DEVICE)
        print('开始',case['id'],case['operation'],'种子',case['seed'],flush=True)
        body = probe.trajectory(plan,case,states,reader)
        _store(plan,case,body)
        bad = sum(bool(r['invalid']) for r in body['rows'])
        print(f"已保存 {case['id']}，{body['elapsed_s']:.1f}s，FP16 非有限 {bad} 项。",flush=True)


def _report(plan,cases,profile):
    parts = [(case,_part(plan,case)) for case in cases]
    tables,primary = scores.tables(parts)
    detail = tables['detail']
    result = dict(run=plan.root.name,profile=profile,primary=primary,rows=len(detail),
                  invalid_fp16=int((detail.invalid!='').sum()),cases=len(cases),
                  calls=int(tables['timing'].calls.sum()),seconds=float(tables['timing'].elapsed_s.sum()),
                  notes='relative_rms 比较同一模型的数值路径；semantic.cosine 比较师生。FP16 失效保留在明细，汇总同时报告有效数。')
    archive = plan.root/f'OPS-2.2-{profile}.zip'
    def bundle(path):
        with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
            z.write(plan.root/'manifest.json','manifest.json')
            if profile=='all':
                z.write(plan.root/'fresh-grid.json','fresh-grid.json')
            z.writestr('result.json',json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
            for k,v in tables.items():
                z.writestr(k+'.csv',v.to_csv(index=False))
    plan.ctx.atomic(archive,bundle)
    show = tables['summary']
    show = show[(show.kind=='teacher')&show.step.isin(design.PROBES)&show['mode'].isin(['bf16','fp16'])]
    print('相同输入相对 FP32 的教师响应偏差：')
    print(show[['cohort','step','mode','valid','expected','cosine','relative_rms','snr_db']].round(5).to_string(index=False))
    print('新题主对比：',primary,'\n报告：',archive,flush=True)
    return SimpleNamespace(root=plan.root,archive=archive,result=result,**tables)


def run(trial_h2,*,profile='pilot',reference=None,source=None,archive=None,
        local='/content/moss-ops-features',rebuild=False):
    """同会话逐级执行 pilot、legacy、all。reference/source/archive 依次是 OPS-2.1、2、1。"""
    cases = design.select(profile)
    plan = _plan(trial_h2,reference,source,archive,local)
    pending = [c for c in cases if _part(plan,c) is None]
    print(f'OPS-2.2 {profile} · 待执行 {len(pending)}/{len(cases)} 条轨迹。\n{plan.root}',flush=True)
    if pending:
        original = old._load(plan.prev,rebuild)
        for cohort in ('legacy','fresh'):
            todo = [c for c in pending if c['cohort']==cohort]
            if not todo:
                continue
            # 旧题写完才载入新题骨干；每一阶段结束先释放 DiT，避免双份权重共存。
            fresh_data = _new_data(plan,local) if cohort=='fresh' else None
            with gd._stage(plan.ctx.torch):
                _execute(plan,todo,original,fresh_data)
            del fresh_data
        del original
    return _report(plan,cases,profile)
