"""原 OPS-2 会话的只读诊断：result = moss_ops21.run(trial_h2, source=ops2_result.archive)。"""
from __future__ import annotations

from collections import defaultdict
import io
import json
from pathlib import Path
from types import SimpleNamespace
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

import moss_ops2 as parent
from moss_ops2 import gd, p, swap, hc
import moss_ops21_math as audit
import moss_ops21_probe as probe


def _source(path, ctx):
    with ZipFile(path) as z:
        if len(set(z.namelist()))!=len(z.namelist()):
            raise ValueError('旧报告包含重复条目')
        manifest,result,trajectory = [json.loads(z.read(k+'.json')) for k in ('manifest','result','trajectory')]
        raw = z.read('detail.csv')
        prompts = json.loads(z.read('prompts.json'))
    if (ctx.signature(manifest)!=result['run'] or result['run']!=trajectory['run'] or not result['dit']
            or manifest['protocol']!=p.PROTOCOL or manifest['settings']!=gd.SETTINGS
            or manifest['steps']!=list(audit.PRECISION_STEPS) or manifest['seeds']!=list(p.d.SEEDS)
            or sorted(manifest['code'].values())!=sorted(gd._digest(Path(m.__file__)) for m in (parent,p,parent.scores,swap))):
        raise ValueError('需要与当前脚本一致的 OPS-2 完整轨迹报告')
    detail = pd.read_csv(io.BytesIO(raw),float_precision='round_trip')
    rows,cubes = p.d.design()
    if prompts!=rows or len(detail)!=29952 or detail.duplicated(audit.FIELDS+['method']).any():
        raise ValueError('OPS-2 场景、行数或键不一致')
    history = audit.historical(detail)
    subset = detail[detail.method.isin((*audit.CORNERS,'reencode'))]
    anchors = {tuple(r[k] for k in (*audit.FIELDS,'method')):r for r in subset.to_dict('records')}
    for c in audit.cases():
        for step in p.STEPS:
            for key in (*audit.CORNERS,'reencode'):
                if tuple(c[k] for k in audit.FIELDS[:5])+(step,c['seed'],key) not in anchors:
                    raise ValueError('旧报告缺少一条选定轨迹的校验锚点')
    return SimpleNamespace(manifest=manifest,run=result['run'],trajectory=trajectory,history=history,
                           prompts=prompts,cubes=cubes,anchors=anchors,detail=parent._sha(raw))


def _plan(study, source, archive, local, precision):
    study._check()
    ctx,run = study.ctx,study.run_h1
    if source is None:
        folder = study.root/p.VERSION
        paths = list(folder.glob('*/OPS-2-Fast-with-DiT.zip')) or list(folder.glob('*/OPS-2-with-DiT.zip'))
        if len(paths)!=1:
            raise FileNotFoundError('请传入 source=ops2_result.archive 或原 OPS-2 完整 ZIP 的路径')
        source = paths[0]
    prior = _source(Path(source),ctx)
    old = parent._read_source(parent._archive(study,archive),study)
    m = prior.manifest
    if (m['source']!=old.run or m['anchors']!=old.detail or m['study']!=study.root.name
            or m['checkpoint']!=old.manifest['checkpoints'][p.d.PRIMARY] or m['generator']!=run.exp.root.name):
        raise ValueError('OPS-1、OPS-2 与当前模型并非同一实验来源')
    inputs = parent.ops.Inputs(run,prior.prompts,local)
    if (inputs.key!=m['cache'] or inputs.spec!=old.manifest['cache'] or
            ctx.signature([x.tolist() for x in inputs.regions])!=m['masks']):
        raise ValueError('原特征网格或槽位已更改')
    groups = defaultdict(lambda:{'cal':[], 'held':[]})
    for cube in prior.cubes:
        groups[cube['language'],cube['family']][cube['split']].append(cube)
    spec = dict(version=audit.VERSION,protocol=audit.PROTOCOL,source=prior.run,ops1=old.run,
                detail=prior.detail,trajectory=prior.trajectory,settings=gd.SETTINGS,checkpoint=m['checkpoint'],
                code={Path(x).name:gd._digest(Path(x)) for x in (__file__,audit.__file__,probe.__file__)},
                grid=inputs.key,precision=precision,cases=audit.cases(),levels=list(audit.LEVELS),
                reference_steps=list(audit.PRECISION_STEPS),torch=str(ctx.torch.__version__))
    root = study.root/audit.VERSION/ctx.signature(spec)
    if (root/'manifest.json').exists():
        if gd._read(root/'manifest.json')!=spec:
            raise ValueError('OPS-2.1 清单变化，未复用旧分段')
    else:
        ctx.record(root/'manifest.json',spec)
    return SimpleNamespace(study=study,ctx=ctx,old=old,prior=prior,anchors=prior.anchors,inputs=inputs,
                           exp=run.exp,groups=groups,root=root,spec=spec)


def _reader(plan):
    ctx,torch,exp = plan.ctx,plan.ctx.torch,plan.exp
    trajectory = plan.prior.trajectory
    path = swap._condition_path(exp,gd.NEGATIVE,'G0')
    if (not path.is_file() or gd._digest(path)!=trajectory['negative'] or
            any(trajectory[k]!=exp.manifest[k] for k in ('timesteps','sigmas')) or
            trajectory['noise']!=exp.manifest['noise_digest']):
        raise ValueError('OPS-2 原空负向文件、噪声或采样日程不一致，未启动 DiT')
    ids,offsets = ctx.tokenize(exp.grid,hc.TEACHER,ctx.moss_text(''))
    neg = swap._condition(exp,gd.NEGATIVE,'G0',dict(grid=ctx.signature([ids,offsets]),length=len(ids)))
    noises = {}
    for seed in p.d.SEEDS:
        rng = torch.Generator(device='cpu').manual_seed(seed)
        x = torch.randn(gd._shape(),generator=rng,dtype=torch.float32,device='cpu')
        if seed==gd.SETTINGS['seed'] and parent._sha(x.numpy().tobytes())!=trajectory['noise']:
            raise ValueError('初始噪声无法复现')
        noises[seed] = x.to(ctx.DEVICE)
    return SimpleNamespace(dit=gd._component(exp,'transformer'),neg=neg,noises=noises)


def _load(plan,rebuild):
    if plan.ctx.DEVICE!='cuda' or not plan.ctx.torch.cuda.is_available():
        raise RuntimeError('需要原 Colab GPU 运行时')
    missing = [plan.inputs._path(k,sh) for k,shards in plan.inputs.shards.items()
               for sh in shards if not plan.inputs._path(k,sh).is_file()]
    if missing and not rebuild:
        raise FileNotFoundError(f'缺少 {len(missing)} 片 OPS-1 本地缓存。请检查 local；只有 rebuild=True 才补算。')
    with gd._stage(plan.ctx.torch):
        return plan.inputs.load()


def _jobs(plan,screen):
    # 先完成一份小而覆盖全部因素的核心面板，再补其余完整轨迹和 Refiner 全集。
    for case in plan.spec['cases']:
        if case['precision']:
            yield 'trajectory',case
    if not screen:
        for case in plan.spec['cases']:
            if not case['precision']:
                yield 'trajectory',case
        for case in plan.spec['cases']:
            yield 'refiner',case


def _name(job):
    return job[0]+'-'+job[1]['id']


def _validate(plan,job,body):
    kind,case = job
    expected,checks = set(),set()
    for edge in (p.d.SINGLES if kind=='refiner' else [(case['source'],case['target'])]):
        for step in ([0] if kind=='refiner' else range(1,21)):
            expected.add((*edge,step,'bf16',1.))
            if case['precision'] and edge==(case['source'],case['target']) and step in (0,*audit.PRECISION_STEPS):
                expected.update((*edge,step,'bf16',x) for x in audit.LEVELS)
                checks.add((step,'repeat_vs_bf16'))
                if plan.spec['precision']:
                    expected.update((*edge,step,'fp32_raw',x) for x in audit.LEVELS)
                    expected.add((*edge,step,'fp32_same',1.))
                    expected.add((*edge,step,audit.QUANTIZED,1.))
                    checks.update((step,k) for k in ('bf16_vs_fp32_same','fp32_same_vs_raw',
                                                     'rounded_vs_fp32_same','bf16_vs_rounded'))
    keys = {(r['source'],r['target'],r['step'],r['mode'],r['level']) for r in body['rows']}
    pairs = {(r['step'],r['comparison']) for r in body['pairs']}
    if (keys!=expected or len(keys)!=len(body['rows']) or pairs!=checks or len(pairs)!=len(body['pairs'])
            or any(r['id']!=case['id'] for r in body['rows']+body['pairs'])):
        raise ValueError(f'{_name(job)} 分段缺少幅度、精度或时间步，未写汇总')
    for r in body['rows']:
        if r['mode']=='bf16' and r['level']==1 and r['step'] in (0,*p.STEPS):
            probe._anchor(plan,r,r['step'],r)
    json.dumps(body,allow_nan=False)


def _part(plan,job):
    path = plan.root/'parts'/(_name(job)+'.json')
    if not path.exists():
        return None
    doc = gd._read(path)
    if doc['run']!=plan.root.name or doc['key']!=_name(job) or doc['checksum']!=plan.ctx.signature(doc['body']):
        raise ValueError(f'断点归属或摘要不符，未覆盖：{path}')
    _validate(plan,job,doc['body'])
    return doc['body']


def _model(plan):
    model,doc = plan.study.best(p.d.PRIMARY)
    if any(plan.spec['checkpoint'][k]!=doc[k] for k in plan.spec['checkpoint']):
        raise ValueError('加载期间 H2-E 检查点变化')
    return model


def _execute(plan,pending,data):
    model = _model(plan)
    reader = _reader(plan)
    current = None
    for job in plan.ctx.tqdm(pending,desc='OPS-2.1 · 冻结轨迹与四格分解'):
        kind,case = job
        started = time.monotonic()
        key = (case['language'],case['family'])
        if current!=key:
            group = parent._prepare_group(plan,model,data,*key)
            current = key
        cube = group.cubes['held'][case['block']]
        rows,pairs = [],[]
        edge = (case['source'],case['target'])
        if kind=='trajectory':
            states,_ = parent._conditions(plan,group,cube,edge)
            rows,pairs = probe.trajectory(plan,case,states,reader,plan.spec['precision'])
        else:
            for a,b in p.d.SINGLES:
                op = p.d.FACTORS[key[1]][0][(a^b).bit_length()-1]
                part = dict(case,source=a,target=b,operation=op,seed=0,
                            precision=case['precision'] and (a,b)==edge,image=case['image'] and (a,b)==edge)
                states,_ = parent._conditions(plan,group,cube,(a,b))
                r,c = probe.refiner(plan,group,part,states,reader,plan.spec['precision'])
                rows.extend(r)
                pairs.extend(c)
        body = dict(rows=rows,pairs=pairs,seconds=round(time.monotonic()-started,2))
        _validate(plan,job,body)
        key = _name(job)
        plan.ctx.record(plan.root/'parts'/(key+'.json'),dict(run=plan.root.name,key=key,body=body,
                        checksum=plan.ctx.signature(body)))
        print(f"已保存 {key}，{len(rows)} 条，{body['seconds']} 秒",flush=True)


def _report(plan,jobs,screen):
    rows,pairs,seconds = [],[],{}
    for job in jobs:
        body = _part(plan,job)
        rows.extend(body['rows'])
        pairs.extend(body['pairs'])
        seconds[_name(job)] = body['seconds']
    detail = pd.DataFrame(rows)
    tests = pd.DataFrame(pairs)
    summary = audit.summarize(detail,intervals=True)
    subset = detail[detail.precision & detail.step.isin([0,*audit.PRECISION_STEPS])]
    # Refiner 有 12 倍的编辑数，另给出与 20 步轨迹相同的那一条边，比较时不更换样本。
    chosen = {(c['id'],c['source'],c['target']) for c in plan.spec['cases']}
    keep = [(a,i,j) in chosen for a,i,j in zip(detail.id,detail.source,detail.target,strict=True)]
    tables = dict(detail=detail,summary=summary,matched=audit.summarize(detail[keep]),
                  precision_detail=tests,precision_summary=audit.precision_summary(tests),
                  paired_precision=audit.summarize(subset,intervals=True),
                  historical_bounds=audit.historical_summary(plan.prior.history),
                  by_family=pd.concat([audit.summarize(g).assign(family=k) for k,g in detail.groupby('family')],ignore_index=True))
    result = dict(run=plan.root.name,screen=screen,precision=plan.spec['precision'],seconds=seconds,
                  rows=len(rows),checks=len(pairs),note='0 是 Refiner。只有 paired_precision 使用同一批样本比较精度。')
    archive = plan.root/('OPS-2.1-screen.zip' if screen else 'OPS-2.1-probes.zip')
    def save(path):
        with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
            z.write(plan.root/'manifest.json','manifest.json')
            z.writestr('result.json',json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
            for name,table in tables.items():
                z.writestr(name+'.csv',table.to_csv(index=False))
    plan.ctx.atomic(archive,save)
    print('同一精度子集的满幅读出（0 为 Refiner）：')
    print(tables['paired_precision'].query('level==1')[['step','mode','n','cosine','q_rms','geometric','nonlinear','total']].round(6).to_string(index=False))
    print('探针报告：',archive,flush=True)
    return SimpleNamespace(root=plan.root,archive=archive,screen=screen,result=result,**tables)


def run(trial_h2, *, source=None,archive=None,screen=False,precision=True,
        local='/content/moss-ops-features',rebuild=False):
    """source 是 OPS-2 完整归档，archive 是 OPS-1。screen=True 先跑 18 条轨迹，完整运行自动接续。"""
    plan = _plan(trial_h2,source,archive,local,precision)
    jobs = list(_jobs(plan,screen))
    pending = [job for job in jobs if _part(plan,job) is None]
    print(f'OPS-2.1 · 待运行 {len(pending)}/{len(jobs)} 段，分层 FP32={precision}。\n{plan.root}',flush=True)
    if pending:
        data = _load(plan,rebuild)
        with gd._stage(plan.ctx.torch):
            _execute(plan,pending,data)
        del data
    return _report(plan,jobs,screen)
