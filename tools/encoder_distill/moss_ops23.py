"""OPS-2.3：在原 Blackwell Colab 会话内运行，Drive 上的历史实验只读。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

import moss_ops22_blackwell as bw
import moss_ops23_design as d
import moss_ops23_seft as seft
import moss_ops23_store as store
from moss_ops23_dit import Evaluator, SAMPLED
from moss_ops23_math import width_check


gd, hc = bw.gd, bw.ops.hc


def _prior(session):
    path = session.root/bw.VERSION/d.PREVIOUS/'OPS-2.2-Blackwell-all.zip'
    if not path.is_file():
        raise FileNotFoundError(f'缺少上轮完整包：{path}。请确认挂载原 Drive，或把原包放回此处。')
    with ZipFile(path) as z:
        spec = json.loads(z.read('manifest.json'))
        result = json.loads(z.read('result.json'))
        excluded = json.loads(z.read('excluded.json'))
    if not (session.ctx.signature(spec)==result['run']==excluded['run']==d.PREVIOUS and
            result['profile']=='all' and result['cases']==len(result['execution'])==36 and
            spec['version']==bw.VERSION and spec['settings']==gd.SETTINGS and
            spec['checkpoint']==session.prior.manifest['checkpoint'] and spec['history']==session.digest and
            spec['trajectory']==session.prior.trajectory and spec['training']==bw.restore.H2 and
            excluded['corpus']==session.study.run_h1.cfg['source']):
        raise ValueError('上轮归档、语料、轨迹或 H2-E 权重来源不符')
    for name,digest in spec['code'].items():
        if gd._digest(Path(__file__).with_name(name))!=digest:
            raise ValueError(f'{name} 与 OPS-2.2 归档不同，请使用配套启动包')
    return spec


def _plan(session,local,fp32,reserve_gib):
    if fp32 not in ('auto','layered') or not np.isfinite(reserve_gib) or reserve_gib<8:
        raise ValueError('只接受 auto 或 layered，常驻预留至少 8 GiB')
    if Path(local).resolve().is_relative_to('/content/drive'):
        raise ValueError('特征缓存只可写在 Colab 本地磁盘')
    previous = _prior(session)
    rows,cubes = d.design()
    code = dict(previous['code'])
    code.update({f.name:gd._digest(f) for f in sorted(Path(__file__).parent.glob('moss_ops23*.py'))})
    spec = dict(version=d.VERSION,previous=d.PREVIOUS,code=code,runtime=session.runtime,
                training=bw.restore.H2,checkpoint=previous['checkpoint'],generator=bw.restore.GEN,
                trajectory=previous['trajectory'],settings=gd.SETTINGS,fp32=fp32,reserve_gib=float(reserve_gib),
                prompts=rows,cubes=cubes,protocol=d.PROTOCOL,faces=d.faces()[0],steps=d.STEPS,seeds=d.SEEDS,
                output_bits=d.BITS,block_bits=d.INTERNAL,amplitudes=d.LEVELS,target=d.TARGET,tolerance=d.TOLERANCE,
                layer_samples=SAMPLED,layer_sample_seed=23031,bootstrap=[store.scores.DRAWS,store.scores.SEED],
                slope_band=store.scores.SLOPE_BAND,seft=dict(fields=seft.FIELDS,substeps=seft.SUBSTEPS,kicks=seft.KICKS,
                    params=seft.PARAMS,seed=seft.SEED,modes=seft.MODES))
    spec = json.loads(json.dumps(spec,allow_nan=False))
    ctx = session.ctx
    root = session.root/d.VERSION/ctx.signature(spec)
    plan = SimpleNamespace(ctx=ctx,study=session.study,restored=session,prior=session.prior,root=root,
                           spec=spec,local=Path(local)/root.name)
    _immutable(plan,'manifest.json',spec)
    _exclude(plan,previous['prompts'])
    return plan


def _immutable(plan,name,doc):
    path = plan.root/name
    if path.exists():
        if gd._read(path)!=doc:
            raise ValueError(f'{path} 与当前运行不符，不覆盖')
    else:
        plan.ctx.record(path,doc)


def _exclude(plan,last):
    import moss_corpus as corpus
    import moss_h2_pairs as pairs
    import moss_h2_quads as quads
    import moss_ood as ood
    import moss_pair as pc

    rows = plan.spec['prompts']
    source = plan.study.run_h1.cfg['source']
    doc = dict(run=plan.root.name,corpus=source,checked=len(rows),previous=d.PREVIOUS)
    if (plan.root/'excluded.json').exists():
        _immutable(plan,'excluded.json',doc)
        return
    root = plan.restored.root
    base = gd._read(root/'c1ca08cdd093dacd01a8'/'data.json')['rows']
    ref = ood.build_rows(base)
    old = pairs._generate(dict(per_cell={'train':256,'dev':48},seed=42),set())
    quads_old = quads._generate({'train':64,'dev':12},42,{corpus._fingerprint(r['prompt']) for r in old})
    for key,items in [('pairs',old),('quads',quads_old)]:
        sha = corpus._sha(''.join(corpus._json(r)+'\n' for r in items).encode())
        bw.restore._same(sha==plan.study.cfg['source'][key],'H2 '+key)
    paths = [m.parent/'corpus.jsonl' for m in (root/'h1a-corpus').glob('*/manifest.json')
             if gd._read(m).get('corpus_sha256')==source]
    if not paths or gd._digest(paths[0])!=source:
        raise FileNotFoundError('原始 H1-A corpus.jsonl 缺失或摘要不符，无法排除重复文本')
    with paths[0].open(encoding='utf-8') as f:
        bw.design.exclude(rows,[base,ref,pc.build_challenge(ood,base,ref),old,quads_old,plan.prior.prompts,
                               last,[dict(prompt=x) for x in gd.CASES.values()],(json.loads(l) for l in f)])
    _immutable(plan,'excluded.json',doc)


def _features(plan,pending):
    ctx = plan.ctx
    data = bw.ops.parent.ops.Inputs(plan.study.run_h1,plan.spec['prompts'],plan.local)
    data.spec = dict(data.spec,source_id=plan.root.name,block=16)
    data.key = ctx.signature(data.spec)
    data.folder = data.teacher_folder = plan.local/data.key
    signatures = data.spec['grids']
    doc = dict(features=data.spec,regions=ctx.signature([m.tolist() for m in data.regions]),
               indices={c['id']:c['ids'] for c in plan.spec['cubes']})
    _immutable(plan,'grids.json',doc)
    for name in hc.WIDTHS:
        data.shards[name] = [SimpleNamespace(key=c['id'],ids=c['ids'],
            total=sum(len(data.inputs[name][i]) for i in c['ids']),
            grid=ctx.signature([signatures[i] for i in c['ids']])) for c in pending]
    order = [i for c in pending for i in c['ids']]
    with gd._stage(ctx.torch):
        values = data.load()
    aligned = {name:dict(zip(order,v,strict=True)) for name,v in values.items()}
    return SimpleNamespace(ctx=ctx,inputs=data,data=aligned)


def _conditions(features,cube,head):
    ctx,ids = features.ctx,cube['ids']
    torch = ctx.torch
    def convert(value):
        return torch.as_tensor(value,device=ctx.DEVICE,dtype=torch.bfloat16).unsqueeze(0)
    teacher = [convert(features.data[hc.TEACHER][i]) for i in ids]
    student = [convert(bw.ops.parent.ops._student(features,features.data,head,i)) for i in ids]
    if any(t.shape!=s.shape or t.ndim!=3 or t.shape[-1]!=4096 for t,s in zip(teacher,student,strict=True)):
        raise ValueError('教师与 H2-E 的角点网格不一致')
    axis = cube['axis']
    def slot(j):
        mask = torch.as_tensor(features.inputs.regions[ids[j]][axis],device=ctx.DEVICE)
        return mask[:,None],(teacher[j][0].float()*mask[:,None]).sum(0)/mask.sum()
    mask,source = slot(0)
    _,target = slot(1<<axis)
    direction = (mask*(target-source)).unsqueeze(0)
    scale = direction.double().square().mean().sqrt().item()
    if not np.isfinite(scale) or scale==0:
        raise ValueError('教师编辑方向为空或非有限，停止当前分段')
    return teacher,student,direction*(.05/scale)


def _control(plan):
    path = plan.root/'controls.json'
    torch,device = plan.ctx.torch,plan.ctx.DEVICE
    check = width_check(torch,device)
    if path.exists():
        doc = gd._read(path)
        if doc['run']!=plan.root.name or doc['check']!=check or doc['digest']!=plan.ctx.signature(doc['seft']):
            raise ValueError('SEFT 或设备自检断点不符，未覆盖')
    else:
        print('Blackwell · 执行 SEFT-12 无墙解析检验和有墙对照',flush=True)
        with gd._stage(torch):
            result = seft.run(torch,device)
        doc = dict(run=plan.root.name,check=check,seft=result,digest=plan.ctx.signature(result))
        plan.ctx.record(path,doc)
    if len(doc['seft']['checks'])!=18 or len(doc['seft']['rows'])!=1440:
        raise ValueError('SEFT 样本不完整')
    return doc


def _execute(plan,pending,features):
    torch = plan.ctx.torch
    head,doc = plan.study.best(bw.restore.ARM)
    bw.restore._same(all(doc[k]==v for k,v in plan.spec['checkpoint'].items()),'H2-E 最佳权重')
    reader = bw.ops.old._reader(plan)
    for seed in (*d.SEEDS['cal'],*d.SEEDS['held']):
        rng = torch.Generator(device='cpu').manual_seed(seed)
        reader.noises[seed] = torch.randn(gd._shape(),generator=rng,device='cpu',dtype=torch.float32).to(plan.ctx.DEVICE)
    evaluator = Evaluator(plan,reader)
    try:
        for n,c in enumerate(pending,1):
            print(f"[{n}/{len(pending)}] {c['id']} · {c['family']} · 深度扫描={c['deep']}",flush=True)
            args = _conditions(features,c,head)
            arrays,meta = evaluator.measure(c,*args)
            store.save(plan,c,arrays,meta)
            print(f"已提交 {c['id']} · {meta['seconds']:.1f}s · {meta['path']['path']} · "
                  f"峰值 {meta['peak_gib']:.2f} GiB · {sum(meta['calls'].values())} 次前向",flush=True)
            del args,arrays,meta
    finally:
        evaluator.close()


def run(*,profile='all',root=bw.restore.ROOT,local='/content/moss-ops23-features',fp32='auto',reserve_gib=10.,
        allow_liquid_code=False,trust_pipeline=False):
    """复用上一轮 Drive 资产。运行 all 时无需手动切换阶段；重跑同一调用自动续接。"""
    import torch
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(12,0) or
            'RTX PRO 6000 Blackwell' not in torch.cuda.get_device_name()):
        raise RuntimeError('仅限 RTX PRO 6000 Blackwell。未加载模型或写入 Drive。')
    d.select(d.design()[1],profile)
    session = bw.prepare(root)
    plan = _plan(session,local,fp32,reserve_gib)
    cubes = d.select(plan.spec['cubes'],profile)
    pending = store.pending(plan,cubes)
    print(f'OPS-2.3 · {profile} · 剩余 {len(pending)}/{len(cubes)} 段\n{plan.root}',flush=True)
    control = _control(plan)
    if pending:
        plan.exp = bw.restore.activate(session,allow_liquid_code=allow_liquid_code,trust_pipeline=trust_pipeline)
        features = _features(plan,pending)
        with gd._stage(torch):
            _execute(plan,pending,features)
        del features
    return store.export(plan,cubes,profile,control)
