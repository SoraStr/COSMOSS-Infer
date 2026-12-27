"""H2.2-D：沿用 H2 原采样日程、三个种子、G0 空负向和已归档的三列基线。"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pandas as pd

import moss_downstream as gd
import moss_h1_cache as hc
import moss_h1_joint as joint
import moss_h1_swap as sw
import moss_h2 as h2
import moss_h2_eval as he
import moss_h22_gates as gates


ANCHORS = ('G0', gates.BASE, gates.FULL)


def source(study, swap, archive):
    """只接受同一 H2 实验的完整旧报告，不在旧实验目录中补图。"""
    ctx = study.ctx
    if swap.run.root != study.run_h1.root or ctx.signature(swap.manifest)!=swap.root.name:
        raise ValueError('swap_study 与 H1-A 来源不一致')
    with ZipFile(archive) as z:
        doc = json.loads(z.read('manifest.json'))
        if (doc['version']!=he.VERSION or doc['training']!=study.root.name or doc['swap']!=swap.root.name
                or doc['source']!=swap.manifest['source'] or doc['source']['source']!=swap.exp.manifest
                or doc['negative']!='G0'):
            raise ValueError('H2 原图包与当前会话的训练、条件或采样设置不一致')
        owner = SimpleNamespace(root=study.root/he.VERSION/ctx.signature(doc),ctx=ctx)
        velocity = pd.read_csv(z.open('velocity.csv'),float_precision='round_trip')
        velocity = velocity[velocity.arm.isin(ANCHORS)].set_index(['seed','case','step','arm'],verify_integrity=True)
        paths = [sw._condition_path(swap.exp,gd.NEGATIVE,'G0')]
        for case in gd.CASES:
            paths.extend((sw._condition_path(swap.exp,case,'G0'),sw._condition_path(swap,case,he.LABEL),
                          sw._condition_path(owner,case,gates.FULL)))
        digests = {p.name:gd._digest(p) for p in paths}
        jobs = []
        for seed in joint.SEEDS:
            exp = joint._seed_exp(swap.exp,seed)
            for case in gd.CASES:
                key = f'{case}-{seed}'
                run = json.loads(z.read(f'runs/{key}.json'))
                names = [paths[0].name,*(f'{case}-{k}.safetensors' for k in ('G0',he.LABEL,gates.FULL))]
                if ((run['seed'],run['case'],run['experiment'],run['noise']) !=
                        (seed,case,owner.root.name,exp.manifest['noise_digest']) or
                        any(run['conditions'][k]!=digests[k] for k in names)):
                    raise ValueError(f'{key} 初始噪声或原始条件不一致，拒绝复用')
                anchors = {}
                for arm in ANCHORS:
                    for step in gd.SETTINGS['probes']:
                        anchors[step,arm] = velocity.loc[(seed,case,step,arm),:].to_dict()
                for arm in ANCHORS:
                    z.getinfo(f'images/{key}-{arm}.png')
                jobs.append(SimpleNamespace(seed=seed,case=case,key=key,exp=exp,anchors=anchors,previous=run))
    return SimpleNamespace(archive=Path(archive),root=owner.root,ctx=ctx,swap=swap,manifest=doc,jobs=jobs,
                           digests=digests,checksum=gd._digest(Path(archive)))


def _encode(out, old, cases):
    ctx, run = out.ctx, out.study.run_h1
    mf = run.exp.mf
    model, report = out.study.best(gates.FULL)
    if report['weights'] != old.manifest['checkpoints'][gates.FULL]['weights']:
        raise ValueError('原图的 H2-E 权重已变更')
    liquid = ctx.load_encoder(mf.NAME)
    with mf._capture(liquid) as taps:
        for case in ctx.tqdm(cases,desc='H2.2 · 构造出图条件'):
            prompt = out.prompts[case]
            x = mf._encode(ctx,liquid,taps,run.cache.tokenizer,out.grid,ctx.moss_text(prompt))
            meta = h2.metadata(run,prompt)
            values, active = gates.outputs(ctx.torch,model,x.to(ctx.DEVICE),meta,prompt,
                                           names=[gates.BASE,*out.arms],check=True)
            grid = out.swap.grids[case]
            for name, owner, label in [(gates.BASE,out.swap,he.LABEL),(gates.FULL,old,gates.FULL)]:
                original = sw._condition(owner,case,label,grid)[0]
                if not ctx.torch.equal(values[name].to(original.dtype),original):
                    raise ValueError(f'{case}/{name} 复算的 BF16 条件与原图不一致，停止采样')
            for arm in out.arms:
                path = sw._condition_path(out,case,arm)
                if not path.is_file():
                    gd._save_condition(out,arm,case,values[arm])
                elif not ctx.torch.equal(sw._condition(out,case,arm,grid)[0],values[arm].to(ctx.torch.bfloat16)):
                    raise ValueError(f'{case}/{arm} 续跑条件与当前模型不符')
            he._record(ctx,out.root/'masks'/f'{case}.json',dict(tokens=int(meta.body.sum()),active=active))


def _aliases(out,case):
    # 同一句的两种门控有时生成完全相同的 BF16 条件，复用同种子结果，不重复消耗 GPU。
    pos = he._conditions(out,case)
    unique, aliases, checks = {}, {}, {}
    for label, value in pos.items():
        digest = hc._checksum(out.ctx.torch,value.cpu().contiguous())
        checks[label] = digest
        aliases[label] = unique.setdefault(digest,label)
    return aliases,checks


def _jobs(out,old):
    with gd._stage(out.ctx.torch):
        identity = {k:_aliases(out,k) for k in gd.CASES}
    jobs = []
    with ZipFile(old.archive) as z:
        for entry in old.jobs:
            key,case = entry.key,entry.case
            aliases,checks = identity[case]
            spec = dict(experiment=out.root.name,case=case,seed=entry.seed,noise=entry.previous['noise'],
                        aliases=aliases,conditions=checks,source=old.root.name)
            job = SimpleNamespace(root=out.root/'runs'/out.ctx.signature(spec),ctx=out.ctx,case=case,
                                  seed=entry.seed,exp=entry.exp,anchors=entry.anchors,spec=spec,aliases=aliases,
                                  originals={},images={},reference={},sample=[],decode=[])
            job.probes = gd._comparison_file(job,case)
            for arm in ANCHORS:
                data = z.read(f'images/{key}-{arm}.png')
                checksum = hashlib.sha256(data).hexdigest()
                if arm in entry.previous['originals'] and checksum!=entry.previous['originals'][arm]:
                    raise ValueError(f'{key}/{arm} 基线图片与记录不符')
                path = gd._png(job,case,arm)
                if path.is_file():
                    if gd._digest(path)!=checksum:
                        raise ValueError(f'{key}/{arm} 已复制的基线图片发生变化')
                else:
                    out.ctx.atomic(path,lambda p:p.write_bytes(data))
                job.images[arm] = job.originals[arm] = path
            for arm in out.arms[1:]:
                owner = aliases[arm]
                if owner!=arm:
                    job.images[arm] = job.images[owner]
                    job.originals[arm] = job.images[owner]
                    continue
                path = job.images[arm] = gd._png(job,case,arm)
                if not path.is_file():
                    job.decode.append(arm)
                    if not gd._latent_path(job,case,arm).is_file():
                        job.sample.append(arm)
            he._record(out.ctx,job.root/'run.json',spec)
            if job.probes.is_file():
                _validate(job,gd._read(job.probes))
            jobs.append(job)
    return jobs


def _validate(job,rows):
    he._validate(job,rows)
    for row in rows:
        old = job.anchors.get((row['step'],job.aliases[row['arm']]))
        if old and any(not math.isclose(row[k],old[k],rel_tol=1e-4,abs_tol=1e-5)
                       for k in ('relative_l2','cosine','sigma','timestep')):
            raise ValueError(f"{job.case}/{job.seed}/{row['arm']} 未复现 H2 教师轨迹，停止混用")


def _infer(out,jobs):
    dit = gd._component(out.swap.exp,'transformer')
    neg = sw._condition(out.swap.exp,gd.NEGATIVE,'G0',out.swap.grids[gd.NEGATIVE])
    for job in out.ctx.tqdm(jobs,desc='H2.2 · 同噪声对照'):
        key = job.case
        pos = he._conditions(out,key)
        if not (out.root/'text'/f'{key}.json').is_file():
            he._text(out,dit,key,pos)
        if not job.probes.is_file():
            conds = {'T' if k=='G0' else k:v for k,v in pos.items()}
            rows,_ = joint._teacher_path(job.exp,dit,conds,neg,key,job.seed)
            for row in rows:
                label = row.pop('cell')
                row['arm'] = 'G0' if label=='T' else label
            _validate(job,rows)
            out.ctx.record(job.probes,rows)
        for arm in job.sample:
            latent,_ = gd._sample(job.exp,dit,pos,{arm:neg},arm)
            gd._save_latent(job,key,arm,latent)


def compare(plan, old, picked):
    spec = dict(screening=plan.root.name,selected=picked,original=old.checksum,negative='G0',
                seeds=list(joint.SEEDS),settings=gd.SETTINGS)
    out = SimpleNamespace(root=plan.root/'images'/plan.ctx.signature(spec),ctx=plan.ctx,study=plan.study,
                          swap=old.swap,prompts=old.swap.prompts,grid=old.swap.grid,
                          arms=[gates.FULL,*(x['arm'] for x in picked)])
    he._record(out.ctx,out.root/'manifest.json',spec)
    pending = [key for key in gd.CASES if not (out.root/'masks'/f'{key}.json').is_file() or
               any(not sw._condition_path(out,key,arm).is_file() for arm in out.arms)]
    if pending:
        with gd._stage(out.ctx.torch):
            _encode(out,old,pending)
    jobs = _jobs(out,old)
    print('H2.2 · 原图',len(jobs)*len(ANCHORS),'同条件复用',sum(len(j.originals)-len(ANCHORS) for j in jobs),
          '待采样',sum(len(j.sample) for j in jobs),'待解码',sum(len(j.decode) for j in jobs),flush=True)
    pending = [j for j in jobs if j.sample or not j.probes.is_file() or not (out.root/'text'/f'{j.case}.json').is_file()]
    if pending:
        with gd._stage(out.ctx.torch):
            _infer(out,pending)
    if any(j.decode for j in jobs):
        with gd._stage(out.ctx.torch):
            joint._decode(out,jobs)
    return _report(out,jobs)


def _report(out,jobs):
    files = {'images-manifest.json':out.root/'manifest.json'}
    velocity, pixels, text, galleries = [],[],[],{}
    for case in gd.CASES:
        files[f'masks/{case}.json'] = out.root/'masks'/f'{case}.json'
        text.extend(gd._read(out.root/'text'/f'{case}.json'))
    for job in jobs:
        rows = gd._read(job.probes)
        _validate(job,rows)
        velocity.extend(rows)
        sheet, records = he._sheet(job)
        stem = f'{job.case}-{job.seed}'
        for row in records:
            row['condition_owner'] = job.aliases[row['arm']]
        pixels.extend(records)
        path = out.root/'galleries'/f'{stem}.png'
        out.ctx.atomic(path,lambda p:sheet.save(p,format='PNG'))
        galleries[stem] = path
        files[f'galleries/{path.name}'] = path
        files[f'runs/{stem}.json'] = job.root/'run.json'
        for arm,image in job.images.items():
            files[f'images/{stem}-{arm}.png'] = image
    velocity = pd.DataFrame(velocity)
    table = velocity.pivot(index=['case','seed','step'],columns='arm',values='relative_l2')
    contrasts = [dict(case=case,seed=seed,step=step,reference=ref,candidate=arm,gain=gain)
                 for ref in (gates.BASE,gates.FULL) for arm in out.arms[1:]
                 for (case,seed,step),gain in (table[ref]-table[arm]).items()]
    tables = dict(velocity=velocity,pixels=pd.DataFrame(pixels),refiner=pd.DataFrame(text),paired=pd.DataFrame(contrasts))
    print('三步教师轨迹 CFG 相对误差；出图结果不参与候选筛选。')
    print(table.groupby(level='step').mean().T.round(6).to_string())
    return SimpleNamespace(files=files,galleries=galleries,tables=tables,root=out.root)
