"""OPS-2：同一 H2-E 上交换操作的共同项和语境残差。

在原 Colab 中运行 result = moss_ops2.run(trial_h2, dit=True)。无需重训；
默认只读 OPS-1 的原报告和本地特征。缺少分片须明确传入 rebuild=True 才会补算。
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

import moss_downstream as gd
import moss_h1_cache as hc
import moss_h1_swap as swap
import moss_h2_train as ht
import moss_ops as ops
import moss_ops2_design as p
import moss_ops2_scores as scores


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _archive(study, path):
    if path is not None:
        return Path(path)
    found = list((study.root/p.d.VERSION).glob('*/OPS-1-with-DiT.zip'))
    if len(found)!=1:
        raise FileNotFoundError('请用 archive=ops_result.archive 或传入已上传的 OPS-1-with-DiT.zip 路径')
    return found[0]


def _read_source(path, study):
    with ZipFile(path) as z:
        if len(set(z.namelist()))!=len(z.namelist()):
            raise ValueError('OPS-1 报告包含重复条目')
        m = json.loads(z.read('manifest.json'))
        r = json.loads(z.read('result.json'))
        if (study.ctx.signature(m)!=r['run'] or not r['dit_requested'] or m['training']!=study.root.name
                or m['protocol']!=p.d.PROTOCOL or m['training_code']!=study.cfg['code']
                or m['generator']!=study.run_h1.exp.root.name or (m['prompts'],m['cubes'])!=p.d.design()):
            raise ValueError('实验来源、分区、版本或原生成器不匹配，请使用原 OPS-1 完整报告')
        # Colab 重复上传可改变模块文件名；逐个按内容摘要核对。
        for mods,code in [((ht,ht.h2,ht.cache,ht.response),m['training_code']),
                          ((ops,p.d,ops.scores,ops.trace,gd,hc,study.run_h1.exp.mf),m['code'])]:
            if sorted(gd._digest(Path(mod.__file__)) for mod in mods)!=sorted(code.values()):
                raise ValueError('当前代码与 OPS-1 或 H2 实际运行代码不符')
        doc = study._read(p.d.PRIMARY)
        if any(doc[k]!=v for k,v in m['checkpoints'][p.d.PRIMARY].items()):
            raise ValueError('H2-E 权重或选模轮次与 OPS-1 不一致')
        operators = {}
        hashes = {row['operator']:row['sha256'] for row in r['budgets']}
        for lang in p.d.LANGS:
            for f in p.d.FACTORS:
                name = f'{p.d.PRIMARY}-{lang}-{f}'
                raw = z.read(f'operators/{name}.npy')
                if _sha(raw)!=hashes[name]:
                    raise ValueError(f'OPS-1 字典摘要错误：{name}')
                coeff = np.load(io.BytesIO(raw),allow_pickle=False)
                if coeff.shape!=(7,4,4096) or coeff.dtype!=np.float16 or not np.isfinite(coeff).all():
                    raise ValueError(f'OPS-1 字典格式错误：{name}')
                operators[lang,f] = p.d.Dictionary(coeff)
        raw = z.read('detail.csv')
    rows = pd.read_csv(io.BytesIO(raw),float_precision='round_trip')
    rows = rows[(rows.arm==p.d.PRIMARY)&(rows.edit=='single')&rows.method.isin(['zero','reencode','shared'])].copy()
    rows['step'] = rows.stage.map({'refiner':0,'dit1':1})
    rows['seed'] = rows.seed.fillna(0).astype(int)
    anchors = {scores.anchor_key(row):row for row in rows.to_dict('records')}
    expected = {(l,f,b,a,c,step,seed,method) for l,f in operators for b in range(p.BLOCKS)
                for step in (0,1) for a,c in (p.d.SINGLES if step==0 else [p.d.dit_edge(f,b)])
                for seed in ((0,) if step==0 else p.d.SEEDS) for method in ('zero','reencode','shared')}
    if set(anchors)!=expected or len(rows)!=len(expected):
        raise ValueError('缺少 OPS-1 逐条匹配的复现实验对照')
    return SimpleNamespace(manifest=m, run=r['run'], operators=operators, anchors=anchors, detail=_sha(raw))


def _plan(study, archive, local):
    study._check()
    ctx,run = study.ctx,study.run_h1
    old = _read_source(_archive(study,archive),study)
    m = old.manifest
    inputs = ops.Inputs(run,m['prompts'],local)
    if (inputs.spec!=m['cache'] or ctx.signature([a.tolist() for a in inputs.regions])!=m['masks'] or
            run.exp.manifest['timesteps']!=m['timesteps'] or gd.SETTINGS['probes']!=list(p.STEPS)):
        raise ValueError('分词、正文槽位、特征来源或探针时间步已变更')
    groups = defaultdict(lambda: {'cal':[], 'held':[]})
    for cube in m['cubes']:
        groups[cube['language'],cube['family']][cube['split']].append(cube)
    mods = [Path(__file__),*(Path(x.__file__) for x in (p,scores,swap))]
    spec = dict(version=p.VERSION, protocol=p.PROTOCOL, source=old.run, anchors=old.detail,
                code={x.name:gd._digest(x) for x in mods}, study=study.root.name,cache=inputs.key,
                checkpoint=m['checkpoints'][p.d.PRIMARY],generator=m['generator'],
                settings=gd.SETTINGS, steps=list(p.STEPS), seeds=list(p.d.SEEDS),calibration_seed=p.CAL_SEED,
                methods=list(p.METHODS),masks=m['masks'],timestep=m['timesteps'],
                donors={f:[list(x) for x in p.donors(f)] for f in p.d.FACTORS},
                edges={f:{s:[[list(e) for e in p.edges(f,s,i)] for i in range(n)]
                        for s,n in [('cal',len(p.d.CALIBRATION)),('held',p.BLOCKS)]} for f in p.d.FACTORS})
    root = study.root/p.VERSION/ctx.signature(spec)
    file = root/'manifest.json'
    if file.exists():
        if gd._read(file)!=spec:
            raise ValueError('OPS-2 配置与已有分段记录不一致')
    else:
        ctx.record(file,spec)
    return SimpleNamespace(ctx=ctx,study=study,exp=run.exp,inputs=inputs,groups=groups,old=old,spec=spec,root=root)


def _bind_trajectory(plan):
    # 第一步的速度差消掉了空负向，但空负向参与教师推进，必须另行锁定后续轨迹的来源。
    path = swap._condition_path(plan.exp,gd.NEGATIVE,'G0')
    lock = plan.root/'trajectory.json'
    if not path.is_file():
        raise FileNotFoundError(f'缺少原始空负向条件 {path}，未启动模型')
    doc = dict(run=plan.root.name,negative=gd._digest(path),noise=plan.exp.manifest['noise_digest'],
               sigmas=plan.exp.manifest['sigmas'],timesteps=plan.exp.manifest['timesteps'])
    if lock.exists():
        if gd._read(lock)!=doc:
            raise ValueError('空负向、初始噪声或日程发生变化，拒绝混合 DiT 分段；请恢复原始条件')
    elif any((plan.root/'parts').glob('dit-*.json')):
        raise ValueError('已有 DiT 分段缺少轨迹来源，拒绝复用')
    else:
        plan.ctx.record(lock,doc)
    return doc


def _jobs(plan,dit):
    for stage in (['refiner','dit'] if dit else ['refiner']):
        for lang,family in plan.groups:
            for block in range(-1,p.BLOCKS):
                yield stage,lang,family,block


def _name(job):
    stage,language,family,block = job
    return f'{stage}-{language}-{family}-'+('cal' if block==-1 else f'held{block}')


def _validate(body,job):
    stage,lang,family,block = job
    scores.validate(body,family,lang,'cal' if block==-1 else 'held',block,stage=='dit')


def _part(plan,job):
    name = _name(job)
    path = plan.root/'parts'/(name+'.json')
    if not path.exists():
        return None
    doc = gd._read(path)
    if doc['key']!=name or doc['run']!=plan.root.name or doc['checksum']!=plan.ctx.signature(doc['data']):
        raise ValueError(f'分段摘要不匹配，未覆盖：{path}')
    _validate(doc['data'],job)
    return doc['data']


def _save(plan,job,body):
    _validate(body,job)
    name = _name(job)
    plan.ctx.record(plan.root/'parts'/(name+'.json'),dict(key=name,run=plan.root.name,
                    checksum=plan.ctx.signature(body),data=body))


def _prepare_group(plan,model,data,lang,family):
    group = plan.groups[lang,family]
    ids = [i for cubes in group.values() for cube in cubes for i in cube['ids']]
    masks = plan.inputs.regions
    student = {i:ops._student(plan,data,model,i) for i in ids}
    teacher = {i:data[hc.TEACHER][i].float().numpy() for i in ids}
    def pools(source):
        return {i:p.d.pool(masks[i],source[i]) for i in ids}
    s,t = pools(student),pools(teacher)
    ref = p.Reference.fit(group['cal'],plan.inputs.rows,s,t)
    return SimpleNamespace(cubes=group,student=student,teacher=teacher,s=s,t=t,ref=ref,
                           op=plan.old.operators[lang,family],masks=masks)


def _conditions(plan,group,cube,edge):
    a,b = edge
    i,j = cube['ids'][a],cube['ids'][b]
    source,masks = group.student[i],group.masks[i]
    states = dict(teacher_before=group.teacher[i],teacher_after=group.teacher[j],
                  zero=source,reencode=group.student[j])
    raw = None
    if cube['split']=='held':
        writes,raw = p.exchange(group.ref,group.cubes['held'],plan.inputs.rows,group.s,group.t,
                                cube['block'],edge,masks)
        states.update(p.transplant(source,masks,writes))
        states['shared'] = source + masks.T @ group.op.delta(a,a^b,1)
    return states,raw


def _refiner(ctx,group,cube,edge,states,refine):
    i,j = (cube['ids'][k] for k in edge)
    values = {}
    for name,x in states.items():
        # 写入使用源网格。原生目标的 Token 数可能不同，只能用它自己的掩码读取。
        masks = group.masks[j if name in ('teacher_after','reencode') else i]
        weights = ctx.torch.as_tensor(masks/masks.sum(1,keepdims=True),device=ctx.DEVICE)
        y = refine(ctx.torch.as_tensor(x,device=ctx.DEVICE))
        values[name] = (weights @ y.float()).cpu().numpy()
    yield 0,0,values


def _trajectory(plan,states,dit,negative,noises):
    ctx,torch = plan.ctx,plan.ctx.torch
    cond = {name:torch.as_tensor(x,device=ctx.DEVICE,dtype=torch.bfloat16).unsqueeze(0) for name,x in states.items()}
    for seed,noise in noises.items():
        schedule = gd._schedule(plan.exp)
        x = noise.clone()
        for step,t in enumerate(schedule.timesteps,1):
            # 只有原生教师源推进调度器。相同负向的 CFG 差与正向差相差固定倍数。
            pred = gd._predict(dit,x,t,cond['teacher_before'],negative)
            if step in p.STEPS:
                out = {'teacher_before':pred['positive'].flatten().cpu().numpy()}
                for key,h in cond.items():
                    if key!='teacher_before':
                        out[key] = dit(x,t,h).sample.float().flatten().cpu().numpy()
                yield step,seed,out
            if step==p.STEPS[-1]:
                break
            x = schedule.step(pred['cfg'],t,x,return_dict=False)[0]


def _readers(plan,dit):
    ctx,torch = plan.ctx,plan.ctx.torch
    if not dit:
        return SimpleNamespace(refine=ht.response.load_refiner(plan.exp))
    ids,offsets = ctx.tokenize(plan.exp.grid,hc.TEACHER,ctx.moss_text(''))
    grid = dict(grid=ctx.signature([ids,offsets]),length=len(ids))
    neg = swap._condition(plan.exp,gd.NEGATIVE,'G0',grid)
    _bind_trajectory(plan)
    noises = {}
    for seed in (*p.d.SEEDS,p.CAL_SEED):
        rng = torch.Generator(device='cpu').manual_seed(seed)
        noise = torch.randn(gd._shape(),generator=rng,device='cpu',dtype=torch.float32)
        if seed==gd.SETTINGS['seed'] and _sha(noise.numpy().tobytes())!=plan.exp.manifest['noise_digest']:
            raise ValueError('首个噪声种子与原实验不一致')
        noises[seed] = noise.to(ctx.DEVICE)
    return SimpleNamespace(dit=gd._component(plan.exp,'transformer'),neg=neg,noises=noises)


def _evaluate(plan,job,group,reader):
    stage,lang,family,block = job
    cal = block==-1
    cubes = group.cubes['cal'] if cal else [group.cubes['held'][block]]
    if not cal:
        fit = scores.scales(_part(plan,(stage,lang,family,-1))['rows'])
    rows,raw = [],[]
    for cube in cubes:
        edges = p.d.SINGLES if stage=='refiner' else p.edges(family,cube['split'],cube['block'])
        for edge in edges:
            states,detail = _conditions(plan,group,cube,edge)
            if stage=='refiner':
                iterator = _refiner(plan.ctx,group,cube,edge,states,reader.refine)
                if not cal:
                    raw.append(dict(language=lang,family=family,block=block,**detail))
            else:
                noises = {k:reader.noises[k] for k in ((p.CAL_SEED,) if cal else p.d.SEEDS)}
                iterator = _trajectory(plan,states,reader.dit,reader.neg,noises)
            for step,seed,out in iterator:
                if cal:
                    rows.append(scores.calibration(cube,edge,step,seed,out['teacher_after']-out['teacher_before'],
                                                   out['reencode']-out['zero']))
                else:
                    rows.extend(scores.measurements(cube,edge,step,seed,out,fit[step],plan.old.anchors))
    return dict(rows=rows,raw=raw)


def _execute(plan,pending,data,stage):
    reader = _readers(plan,stage=='dit')
    model,doc = plan.study.best(p.d.PRIMARY)
    if any(doc[k]!=v for k,v in plan.spec['checkpoint'].items()):
        raise ValueError('读取期间 H2-E 权重已变化')
    last,group = None,None
    for job in plan.ctx.tqdm(pending,desc='OPS-2 · '+stage):
        start = time.monotonic()
        key = job[1:3]
        if key!=last:
            group = _prepare_group(plan,model,data,*key)
            last = key
        body = _evaluate(plan,job,group,reader)
        body['seconds'] = round(time.monotonic()-start,2)
        _save(plan,job,body)
        print(f"已保存 {_name(job)}，{len(body['rows'])} 条，{body['seconds']} 秒",flush=True)


def _report(plan,jobs,dit):
    rows,cal,raw,times = [],[],[],[]
    for job in jobs:
        block = _part(plan,job)
        (cal if job[-1]==-1 else rows).extend(block['rows'])
        raw.extend(block['raw'])
        times.append(dict(part=_name(job),seconds=block['seconds']))
    tables = scores.tables(rows,cal,raw)
    ci = tables['contrasts']
    gates = ci[ci.required]
    verdict = {int(step):bool(g.passed.all()) for step,g in gates.groupby('step')}
    result = dict(run=plan.root.name,dit=dit,passed_by_step=verdict,
                  primary=all(verdict.values()) if dit else None,parts=times,
                  note='步骤 0 表示 Refiner。仅在完整运行时判断主判据；没有生成图像。')
    archive = plan.root/('OPS-2-with-DiT.zip' if dit else 'OPS-2-refiner.zip')
    def bundle(path):
        with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
            z.write(plan.root/'manifest.json','manifest.json')
            if dit:
                z.write(plan.root/'trajectory.json','trajectory.json')
            z.writestr('result.json',json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
            z.writestr('prompts.json',json.dumps(plan.inputs.rows,ensure_ascii=False))
            for name,df in tables.items():
                z.writestr(name+'.csv',df.to_csv(index=False))
    plan.ctx.atomic(archive,bundle)
    print('步骤 0 为 Refiner；正值表示前者较好，保护区一项是额外代价。')
    print(gates.round(6).to_string(index=False))
    print('主要判据：',result['primary'],'分阶段：',verdict,'\n报告：',archive,flush=True)
    return SimpleNamespace(root=plan.root,archive=archive,result=result,**tables)


def run(trial_h2, *, archive=None, dit=False, local='/content/moss-ops-features', rebuild=False):
    """先执行 Refiner，dit=True 追加完整教师轨迹。缺片默认停止，避免意外重载教师。"""
    plan = _plan(trial_h2,archive,local)
    if dit:
        _bind_trajectory(plan)
    jobs = list(_jobs(plan,dit))
    pending = [j for j in jobs if _part(plan,j) is None]
    print('OPS-2 · H2-E，待完成',len(pending),'/',len(jobs),'块。\n',plan.root,flush=True)
    if pending:
        if plan.ctx.DEVICE!='cuda' or not plan.ctx.torch.cuda.is_available():
            raise RuntimeError('请使用原 Colab GPU 运行时')
        missing = [plan.inputs._path(name,s) for name,shards in plan.inputs.shards.items()
                   for s in shards if not plan.inputs._path(name,s).is_file()]
        if missing and not rebuild:
            raise FileNotFoundError(f'缺少 {len(missing)} 个 OPS-1 特征分片，首个为 {missing[0]}。请核对 local，或明确指定 rebuild=True 补算。')
        with gd._stage(plan.ctx.torch):
            data = plan.inputs.load()
        for stage in ('refiner','dit'):
            todo = [j for j in pending if j[0]==stage]
            if todo:
                with gd._stage(plan.ctx.torch):
                    _execute(plan,todo,data,stage)
        del data
    return _report(plan,jobs,dit)
