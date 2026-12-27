"""OPS-1，原 H2 Colab 追加：import moss_ops as ops; result = ops.run(trial_h2)。

每个臂只在校准句上拟合一份操作字典。对留出句只改 Refiner 之前的条件状态，
不修改模型、原始缓存或检查点。重复调用校验并复用完成的块；可另加 dit=True。
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import moss_corpus as corpus
import moss_downstream as gd
import moss_h1_cache as hc
import moss_h2_train as ht
import moss_h21_trace as trace
import moss_ops_design as design
import moss_ops_scores as scores


class Inputs(trace.Inputs):
    """仅提取新提示，使用现有 H2.1 的逐句六层 BF16 编码和校验。"""
    def __init__(self, run, rows, local):
        super().__init__(run, rows, local)
        self.regions = []
        for row, grid in zip(rows,self.grids,strict=True):
            text = self.ctx.moss_text(row['prompt'])
            _, offsets = self.ctx.tokenize(run.exp.grid, hc.TEACHER, text)
            try:
                masks = design.regions(offsets, len(self.ctx.PREFIX), grid.meta.body, row['spans'])
            except ValueError as exc:
                raise ValueError(f"{row['language']}/{row['family']}/{row['block']}/{row['corner']}: {exc}") from exc
            self.regions.append(masks)


def _plan(study, local):
    study._check()
    ctx, run = study.ctx, study.run_h1
    code = {Path(m.__file__).name:gd._digest(Path(m.__file__)) for m in (ht,ht.h2,ht.cache,ht.response)}
    if code != study.cfg['code'] or run.cache.spec['taps'] != list(run.exp.mf.TAPS):
        raise ValueError('H2 训练脚本或 Liquid 层号与检查点不一致')
    docs = {a:study._read(a) for a in design.ARMS}
    if (docs[ht.BASE]['weights']!=study.cfg['base_digest'] or
            any(d['completed']!=20 or d['best_epoch']!=18 for a,d in docs.items() if a!=ht.BASE)):
        raise ValueError('本实验固定使用 H2 20 轮中选出的第 18 轮检查点和原始 H1-A')
    rows, cubes = design.design()
    keys = {corpus._fingerprint(r['prompt']) for r in rows}
    fusion = run.exp.study.study.fusion
    if (len(keys)!=len(rows) or any(corpus._fingerprint(r['prompt']) in keys
            for group in (study.rows,run.cache.rows,ctx.ROWS,fusion.reference,fusion.challenge) for r in group)
            or keys & {corpus._fingerprint(v) for v in gd.CASES.values()}):
        raise ValueError('新设计与旧语料或回归样本重合，拒绝继续')
    inputs = Inputs(run,rows,local)
    groups = defaultdict(lambda: {'cal':[], 'held':[]})
    for c in cubes:
        groups[c['language'],c['family']][c['split']].append(c)
    modules = [Path(__file__),*(Path(m.__file__) for m in (design,scores,trace,gd,hc,run.exp.mf))]
    spec = dict(protocol=design.PROTOCOL, training=study.root.name, training_code=code,
                checkpoints={a:{k:d[k] for k in ('weights','completed','best_epoch')} for a,d in docs.items()},
                code={m.name:gd._digest(m) for m in modules}, prompts=rows, cubes=cubes,
                cache=inputs.spec, masks=ctx.signature([m.tolist() for m in inputs.regions]),
                timesteps=run.exp.manifest['timesteps'], generator=run.exp.root.name,
                methods=list(design.METHODS), factors={k:list(v[0]) for k,v in design.FACTORS.items()},
                blocks=len(design.HOLDOUT), corners='bit0, bit1, bit2; coefficient order 1,2,3,4,5,6,7',
                dit_edges={f:[list(design.dit_edge(f,b)) for b in range(scores.BLOCKS)] for f in design.FACTORS})
    root = study.root/design.VERSION/ctx.signature(spec)
    path = root/'manifest.json'
    if path.exists():
        if gd._read(path)!=spec:
            raise ValueError('操作实验清单不一致，拒绝覆盖')
    else:
        ctx.record(path,spec)
    return SimpleNamespace(ctx=ctx,study=study,exp=run.exp,inputs=inputs,groups=groups,spec=spec,root=root)


def _key(job):
    return '-'.join(job)


def _files(plan, job):
    return plan.root/'parts'/(_key(job)+'.json'), plan.root/'operators'/(_key(job[1:])+'.npy')


def _part(plan, job):
    path, op = _files(plan,job)
    if not path.is_file():
        return None
    doc = gd._read(path)
    body = doc['body']
    if (doc['run']!=plan.root.name or doc['key']!=_key(job) or doc['check']!=plan.ctx.signature(body)
            or not op.is_file() or body['dictionary']!=gd._digest(op)):
        raise ValueError(f'{path} 分段结果或字典摘要不符，已停止')
    scores.validate(body['rows'],*job)
    if job[0]=='refiner':
        if [v['order'] for v in body['spectrum']] != list(range(4)):
            raise ValueError('分阶响应谱缺项')
    return body


def _save(plan, job, rows, spectrum, operator):
    scores.validate(rows,*job)
    path, op = _files(plan,job)
    if job[0]=='refiner':
        def save(path):
            with path.open('wb') as f:
                np.save(f, operator.coefficients, allow_pickle=False)
        plan.ctx.atomic(op, save)
    body = dict(rows=rows, spectrum=spectrum, dictionary=gd._digest(op),
                bytes_by_order=[operator.budget(i) for i in (1,2,3)])
    doc = dict(run=plan.root.name,key=_key(job),body=body,check=plan.ctx.signature(body))
    json.dumps(doc, allow_nan=False)
    plan.ctx.record(path,doc)


def _student(plan, data, model, i):
    grid, ctx = plan.inputs.grids[i],plan.ctx
    x = ctx.resample(data[hc.STUDENT][i],grid.links,len(grid.meta.ids)).to(ctx.DEVICE)
    return model(x,grid.meta).float().cpu().numpy()


def _fit(plan, data, model, cubes):
    if ([c['block'] for c in cubes]!=list(range(len(design.CALIBRATION))) or
            any(c['split']!='cal' or any(plan.inputs.rows[i]['split']!='cal' for i in c['ids']) for c in cubes)):
        raise ValueError('操作字典只能读取校准场景')
    return design.Dictionary.fit([np.stack([design.pool(plan.inputs.regions[i],_student(plan,data,model,i))
                                            for i in cube['ids']]) for cube in cubes])


def _record(job, block, edge, seed, method, delta, target, own):
    stage,arm,lang,family = job
    i,j = edge
    return dict(stage=stage,arm=arm,language=lang,family=family,block=block,source=i,target=j,
                seed=seed,method=method,**scores.measure(delta,target,i^j,own))


def _refiner_block(plan, job, model, data, refine):
    _,arm,lang,family = job
    group = plan.groups[lang,family]
    op = _fit(plan,data,model,group['cal'])
    ctx = plan.ctx
    def readout(x,mask):
        y = refine(ctx.torch.as_tensor(x,device=ctx.DEVICE))
        weights = ctx.torch.as_tensor(mask/mask.sum(1,keepdims=True),device=ctx.DEVICE)
        return (weights @ y.float()).cpu().numpy()
    records, teachers, students = [], [], []
    for cube in group['held']:
        ids = cube['ids']
        masks = [plan.inputs.regions[i] for i in ids]
        # 每个角可充当不同实验的源。编辑函数看不到其他角或教师状态。
        raw = [_student(plan,data,model,i) for i in ids]
        edited = {}
        for a,b in design.SINGLES+design.JOINT:
            edited[a,b] = {m:readout(x,masks[a]) for m,x in op.interventions(raw[a],masks[a],a,a^b)}
        s = np.stack([readout(x,mask) for x,mask in zip(raw,masks,strict=True)])
        t = np.stack([readout(data[hc.TEACHER][i],mask) for i,mask in zip(ids,masks,strict=True)])
        students.append(s)
        teachers.append(t)
        for (a,b), values in edited.items():
            values.update(zero=s[a],reencode=s[b])
            for method,y in values.items():
                records.append(_record(job,cube['block'],(a,b),None,method,y-s[a],t[b]-t[a],s[b]-s[a]))
    spectrum = [dict(arm=arm,language=lang,family=family,**r) for r in scores.spectrum(teachers,students)]
    _save(plan,job,records,spectrum,op)


def _dit_block(plan, job, model, data, dit, noises, timestep):
    _,arm,lang,family = job
    ref = _part(plan,('refiner',arm,lang,family))
    _,path = _files(plan,job)
    op = design.Dictionary(np.load(path,allow_pickle=False))
    if ref['bytes_by_order']!=[op.budget(k) for k in (1,2,3)]:
        raise ValueError('外部验证未使用原预算字典')
    ctx,torch = plan.ctx,plan.ctx.torch
    def condition(x):
        return torch.as_tensor(x,device=ctx.DEVICE,dtype=torch.bfloat16).unsqueeze(0)
    rows = []
    for c in plan.groups[lang,family]['held']:
        a,b = design.dit_edge(family,c['block'])
        i,j = c['ids'][a],c['ids'][b]
        source = _student(plan,data,model,i)
        candidates = {m:condition(x) for m,x in op.interventions(source,plan.inputs.regions[i],a,a^b)}
        candidates['zero'] = condition(source)
        candidates['reencode'] = condition(_student(plan,data,model,j))
        before,after = (condition(data[hc.TEACHER][k]) for k in (i,j))
        for seed,noise in noises.items():
            def predict(h):
                return dit(noise,timestep,h).sample.float().flatten()
            # 同一噪声、时间和负向下，CFG 的负向项在做差时严格消掉。
            target = (predict(after)-predict(before)).cpu().numpy()
            base = predict(candidates['zero'])
            own = (predict(candidates['reencode'])-base).cpu().numpy()
            for method,h in candidates.items():
                if method=='reencode':
                    delta = own
                else:
                    delta = ((base if method=='zero' else predict(h))-base).cpu().numpy()
                rows.append(_record(job,c['block'],(a,b),seed,method,delta,target,own))
    _save(plan,job,rows,[],op)


def _jobs(plan, dit):
    for arm in (design.PRIMARY,*(a for a in design.ARMS if a!=design.PRIMARY)):
        for lang,family in plan.groups:
            yield 'refiner',arm,lang,family
    if dit:
        for lang,family in plan.groups:
            yield 'dit1',design.PRIMARY,lang,family


def _execute(plan, pending):
    torch = plan.ctx.torch
    data = plan.inputs.load()
    gd._release(torch)
    print('OPS-1 · 加载冻结 MOSS；只做前向，逐臂替换检查点。', flush=True)
    use_dit = any(job[0]=='dit1' for job in pending)
    if use_dit:
        dit = gd._component(plan.exp,'transformer')
        def refine(x):
            return gd._refine(dit,x[None].to(dtype=dit.video_embedder.weight.dtype))[0].float()
        t = gd._schedule(plan.exp).timesteps[0]
        noises = {seed:torch.randn(gd._shape(),generator=torch.Generator(device='cpu').manual_seed(seed),
                                   device='cpu',dtype=torch.float32) for seed in design.SEEDS}
        if hashlib.sha256(noises[gd.SETTINGS['seed']].numpy().tobytes()).hexdigest()!=plan.exp.manifest['noise_digest']:
            raise ValueError('同种子初始噪声不一致')
        noises = {k:v.to(plan.ctx.DEVICE) for k,v in noises.items()}
    else:
        refine = ht.response.load_refiner(plan.exp)
    last,model = None,None
    for job in plan.ctx.tqdm(pending,desc='OPS-1 · 操作移植与证伪对照'):
        stage,arm,_,_ = job
        if last!=arm:
            del model
            model, doc = plan.study.best(arm)
            if any(doc[k]!=v for k,v in plan.spec['checkpoints'][arm].items()):
                raise ValueError(f'{arm} 检查点在实验中途改变')
            last = arm
        if stage=='refiner':
            _refiner_block(plan,job,model,data,refine)
        else:
            _dit_block(plan,job,model,data,dit,noises,t)
        print('已保存',_key(job),flush=True)


def _report(plan, jobs, dit):
    records, spectra, budgets = [], [], []
    for job in jobs:
        part = _part(plan,job)
        records.extend(part['rows'])
        spectra.extend(part['spectrum'])
        if job[0]=='refiner':
            budgets.append(dict(operator=_key(job[1:]),sha256=part['dictionary'],
                                **dict(zip(('first_bytes','pair_bytes','triple_bytes'),part['bytes_by_order'],strict=True))))
    tables = scores.tables(records,spectra)
    table = tables['contrasts']
    verdict = {k:bool(g.loc[~g.contrast.str.startswith('self_'),'passed'].all()) for k,g in table.groupby('stage')}
    self_verdict = {k:bool(g.loc[g.contrast.str.startswith('self_'),'passed'].all()) for k,g in table.groupby('stage')}
    summary = dict(run=plan.root.name,stages=verdict,self_above_zero=self_verdict,dit_requested=dit,
                   interpretation='只有固定场景内的探索性读出；没有测量生图正确率。',budgets=budgets)
    archive = plan.root/('OPS-1-with-DiT.zip' if dit else 'OPS-1-refiner.zip')
    def bundle(path):
        with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
            z.write(plan.root/'manifest.json','manifest.json')
            z.writestr('result.json',json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False))
            for name,df in tables.items():
                z.writestr(name+'.csv',df.to_csv(index=False))
            for b in budgets:
                name = 'operators/'+b['operator']+'.npy'
                z.write(plan.root/name,name)
    plan.ctx.atomic(archive,bundle)
    print('H2-E 单编辑 · 95% 场景块配对区间；末项是保护区代价，其余为收益。')
    print(table.round(6).to_string(index=False))
    print('教师迁移判据：',verdict,'学生自复现优于不动：',self_verdict,'\n报告：',archive,flush=True)
    return SimpleNamespace(root=plan.root,archive=archive,verdict=verdict,self_above_zero=self_verdict,**tables)


def run(trial_h2, *, dit=False, local='/content/moss-ops-features'):
    """默认只测 Refiner。dit=True 追加第一步 DiT；同一份字典和已完成的报告直接复用。"""
    plan = _plan(trial_h2,local)
    jobs = list(_jobs(plan,dit))
    pending = [job for job in jobs if _part(plan,job) is None]
    print(f'OPS-1 · 192 句校准、384 句留出。待完成 {len(pending)}/{len(jobs)} 块。\n{plan.root}',flush=True)
    if pending:
        if plan.ctx.DEVICE!='cuda' or not plan.ctx.torch.cuda.is_available():
            raise RuntimeError('请接入原 Colab GPU 运行时，保留 trial_h2 和训练检查点')
        with gd._stage(plan.ctx.torch):
            _execute(plan,pending)
    return _report(plan,jobs,dit)
