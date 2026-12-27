"""H2 同噪声评测：只在本轮开发集选模完成后调用，不将六个回归场景用于选模。"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import moss_downstream as gd
import moss_h1_joint as joint
import moss_h1_swap as swap_api
import moss_h2 as h2
from moss_h1a import LABEL
from moss_h2_train import BASE


VERSION = 'h2-eval-v1'
# 站在右侧模型的视角：左模型误差减右模型误差，正数表示该指标下降。
COMPARISONS = (('A','B'), ('A','C'), ('B','D'), ('C','D'), ('D','E'), ('E','F'))


def _record(ctx, path, value):
    if path.is_file():
        if gd._read(path) != value:
            raise ValueError(f'已有结果与输入签名不符：{path}')
    else:
        ctx.record(path,value)


def _joint_root(swap, results):
    if results is None:
        return None
    root = Path(results.root).parent.parent
    doc = gd._read(root/'manifest.json')
    if (doc['version'] != joint.VERSION or doc['swap_run'] != swap.root.name or
            doc['source'] != swap.manifest['source'] or swap.ctx.signature(doc) != root.name):
        raise ValueError('joint_results 并非当前 swap_study 的联合实验')
    for key in [*joint.FACTORS, gd.NEGATIVE]:
        for owner, label in [(swap.exp,'G0'),(swap,LABEL)]:
            if key == gd.NEGATIVE and label == LABEL:
                continue
            path = swap_api._condition_path(owner,key,label)
            if gd._digest(path) != doc['condition_sha256'][path.name]:
                raise ValueError(f'{key}/{label} 条件与 A.3 清单不符')
    return root


def _prepare(study, swap, arms, cases):
    study._check()
    swap._check(cases)
    if study.run_h1.root != swap.run.root or study.cfg['base_digest'] != swap.manifest['weights']:
        raise ValueError('训练基线与 H1-A.2 的权重不一致')
    docs = {arm:study._read(arm) for arm in [BASE,*arms]}
    if len({docs[a]['completed'] for a in arms}) != 1:
        raise ValueError('各训练组已完成轮数不同，请先续训到相同目标轮数')
    spec = dict(version=VERSION, training=study.root.name, source=swap.manifest['source'],
                swap=swap.root.name, negative='G0', groups=['G0',BASE,*arms],
                checkpoints={a:{k:r[k] for k in ('weights','completed','best_epoch')} for a,r in docs.items()})
    ctx = study.ctx
    out = SimpleNamespace(root=study.root/VERSION/ctx.signature(spec),ctx=ctx,study=study,swap=swap,
                          prompts=swap.prompts,grid=swap.grid,manifest=spec,arms=arms,docs=docs)
    _record(ctx,out.root/'manifest.json',spec)
    return out


def _job(out, exp, case, seed, joint_root):
    ctx, swap = out.ctx, out.swap
    spec = dict(case=case, seed=seed, experiment=out.root.name, noise=exp.manifest['noise_digest'])
    job = SimpleNamespace(ctx=ctx, root=out.root/'runs'/ctx.signature(spec), case=case, seed=seed,
                          exp=exp, spec=spec, images={}, originals={}, reference={})
    job.probes = gd._comparison_file(job,case)
    if seed == gd.SETTINGS['seed']:
        job.originals = {'G0':gd._png(swap.exp,case,'G0'), BASE:gd._png(swap.images,case,LABEL)}
        job.reference = swap_api._reference(swap,case)
    elif joint_root is not None and case in joint.FACTORS:
        old_spec = dict(spec,experiment=joint_root.name)
        old = SimpleNamespace(root=joint_root/'runs'/ctx.signature(old_spec))
        if (old.root/'run.json').is_file():
            if gd._read(old.root/'run.json') != dict(old_spec,originals={}):
                raise ValueError('联合实验的种子或来源与当前评测不一致')
            for label, arm in (('T','G0'),('A',BASE)):
                path = gd._png(old,case,label)
                if path.is_file():
                    job.originals[arm] = path
            path = gd._comparison_file(old,case)
            if path.is_file():
                job.reference = {r['step']:r for r in gd._read(path) if r['cell']=='A'}
    for original in job.originals.values():
        if not original.is_file():
            raise FileNotFoundError(f'缺少旧图 {original}，请恢复基线；H2 不会写入旧实验目录')
    for arm in out.manifest['groups']:
        job.images[arm] = job.originals.get(arm,gd._png(job,case,arm))
    job.decode = [a for a,p in job.images.items() if not p.is_file()]
    job.sample = [a for a in job.decode if not gd._latent_path(job,case,a).is_file()]
    return job


def _encode(out, pending):
    # 每个回归提示只让 Liquid 前向一次，六组修正头共享相同的六层输入。
    run, ctx = out.study.run_h1, out.ctx
    mf = run.exp.mf
    liquid = ctx.load_encoder(mf.NAME)
    values = {}
    with mf._capture(liquid) as taps:
        for key in pending:
            text = ctx.moss_text(out.prompts[key])
            x = mf._encode(ctx,liquid,taps,run.cache.tokenizer,out.grid,text)
            meta = h2.metadata(run,out.prompts[key])
            if len(meta.ids) != out.swap.grids[key]['length'] or x.shape[0] != len(meta.ids):
                raise ValueError('下游样本没有对齐到原教师网格')
            values[key] = (x.to(ctx.DEVICE),meta)
    del liquid
    for arm in out.arms:
        keys = [key for key in pending if arm in pending[key]]
        if not keys:
            continue
        model, doc = out.study.best(arm)
        if doc['weights'] != out.docs[arm]['weights']:
            raise ValueError('生成条件期间权重发生改变')
        for key in keys:
            gd._save_condition(out,arm,key,model(*values[key]))
        del model


def _conditions(out, case):
    grid, swap = out.swap.grids[case], out.swap
    pos = {'G0':swap_api._condition(swap.exp,case,'G0',grid), BASE:swap_api._condition(swap,case,LABEL,grid)}
    pos.update({a:swap_api._condition(out,case,a,grid) for a in out.arms})
    return pos


def _text(out, dit, key, pos):
    ctx = out.ctx
    _, _, body = ctx.grid_info(out.grid,ctx.moss_text(out.prompts[key]))
    body = body.to(ctx.DEVICE)
    rows = []
    for stage, values in [('raw4096',pos), ('refined3072',{k:gd._refine(dit,x) for k,x in pos.items()})]:
        for arm, h in values.items():
            error = gd._text_error(ctx.torch,h[:,body],values['G0'][:,body])
            rows.append(dict(case=key,arm=arm,stage=stage,**error))
    ctx.record(out.root/'text'/f'{key}.json',rows)


def _validate(job, rows):
    expected = {(step,arm) for step in gd.SETTINGS['probes'] for arm in job.images}
    if len(rows)!=len(expected) or {(r['step'],r['arm']) for r in rows}!=expected:
        raise ValueError('H2 探针行不全或存在重复')
    for row in rows:
        step = row['step']
        if (row['case']!=job.case or row['seed']!=job.seed or row['sigma']!=job.exp.manifest['sigmas'][step-1]
                or row['timestep']!=job.exp.manifest['timesteps'][step-1]
                or not all(math.isfinite(row[f]) for f in ('relative_l2','cosine'))):
            raise ValueError('H2 探针来源、时间步或数值不符')
        if row['arm']==BASE and job.reference:
            old = job.reference[step]
            if any(not math.isclose(row[f],old[f],rel_tol=1e-4,abs_tol=1e-5) for f in ('cosine','relative_l2')):
                raise ValueError(f'{job.case}/{job.seed} 第 {step} 步未复现原 H1-A')


def _infer(out, jobs):
    swap = out.swap
    dit = gd._component(swap.exp,'transformer')
    neg = swap_api._condition(swap.exp,gd.NEGATIVE,'G0',swap.grids[gd.NEGATIVE])
    for job in jobs:
        key = job.case
        pos = _conditions(out,key)
        if not (out.root/'text'/f'{key}.json').is_file():
            _text(out,dit,key,pos)
        if not job.probes.is_file():
            # 借用 A.3 的教师轨迹，只把该函数的 T 名称映射回 G0。
            conds = {'T' if g=='G0' else g:x for g,x in pos.items()}
            rows, latent = joint._teacher_path(job.exp,dit,conds,neg,key,job.seed)
            for row in rows:
                name = row.pop('cell')
                row['arm'] = 'G0' if name=='T' else name
            _validate(job,rows)
            if 'G0' in job.sample:
                gd._save_latent(job,key,'G0',latent)
                job.sample.remove('G0')
            job.ctx.record(job.probes,rows)
        for arm in out.ctx.tqdm(job.sample, desc=f'H2 · {job.seed} · {key}'):
            latent,_ = gd._sample(job.exp,dit,pos,{arm:neg},arm)
            gd._save_latent(job,key,arm,latent)


def _sheet(job):
    from PIL import Image,ImageFont,ImageDraw
    cols,side,gap,bar = 4,320,6,30
    canvas = Image.new('RGB',(gap+cols*(side+gap),gap+math.ceil(len(job.images)/cols)*(side+bar+gap)),'#151a21')
    draw, font = ImageDraw.Draw(canvas),ImageFont.load_default(size=17)
    stats = []
    for i,(arm,path) in enumerate(job.images.items()):
        with Image.open(path) as im:
            if im.size!=(gd.SETTINGS['width'],gd.SETTINGS['height']):
                raise ValueError(f'{path.name} 分辨率不符')
            rgb = im.convert('RGB')
        x,y = gap+(i%cols)*(side+gap),gap+(i//cols)*(side+bar+gap)
        draw.text((x+2,y+4), f'{job.case}   {job.seed}   {arm}',fill='white',font=font)
        canvas.paste(rgb.resize((side,side),Image.Resampling.LANCZOS),(x,y+bar))
        a = np.asarray(rgb,dtype=np.float32)
        if arm=='G0':
            teacher = a
        delta = a-teacher
        stats.append(dict(case=job.case,seed=job.seed,arm=arm,reused=arm in job.originals,
                          mae_rgb8=float(np.abs(delta).mean()),rmse_rgb8=float(np.sqrt(np.mean(delta**2)))))
    return canvas,stats


def _paired(velocity):
    import pandas as pd
    table = velocity.pivot(index=['case','seed','step'],columns='arm',values='relative_l2')
    rows = []
    for left,right in [('0',k[-1]) for k in table.columns if k not in ('G0',BASE)]+list(COMPARISONS):
        a,b = 'H2-'+left,'H2-'+right
        if a in table and b in table:
            for (case,seed,step),value in (table[a]-table[b]).items():
                rows.append(dict(case=case,seed=seed,step=step,reference=a,candidate=b,gain=float(value)))
    if all('H2-'+k in table for k in 'ABCD'):
        # 增加监督后的结构收益，减去无监督时的结构收益。
        effect = table['H2-C']-table['H2-D']-table['H2-A']+table['H2-B']
        for (case,seed,step),value in effect.items():
            rows.append(dict(case=case,seed=seed,step=step,reference='A-B',candidate='C-D',gain=float(value)))
    return pd.DataFrame(rows)


def _report(out,jobs):
    import pandas as pd
    study,ctx = out.study,out.ctx
    folder = out.root/'reports'/ctx.signature([j.spec for j in jobs])
    files = {'manifest.json':out.root/'manifest.json','config.json':study.root/'config.json',
             'gradient.json':study.root/'gradient.json'}
    galleries, velocity, pixels, text, dev = {},[],[],[],[]
    for arm,doc in out.docs.items():
        files[f'training/{arm}-dev.json'] = study.root/arm/'dev.json'
        if arm!=BASE:
            files[f'training/{arm}-history.json'] = study.root/arm/'history.json'
        dev.extend(dict(arm=arm,subset=k,best_epoch=doc['best_epoch'],params=doc['params'],**v)
                   for k,v in doc['scores'].items())
    for case in dict.fromkeys(j.case for j in jobs):
        text.extend(gd._read(out.root/'text'/f'{case}.json'))
    for job in jobs:
        rows = gd._read(job.probes)
        _validate(job,rows)
        velocity.extend(rows)
        sheet, scores = _sheet(job)
        pixels.extend(scores)
        stem = f'{job.case}-{job.seed}'
        image = folder/f'{stem}.png'
        ctx.atomic(image,lambda p:sheet.save(p,format='PNG'))
        galleries[stem] = image
        files['galleries/'+image.name] = image
        files[f'runs/{stem}.json'] = job.root/'run.json'
        for arm,path in job.images.items():
            files[f'images/{stem}-{arm}.png'] = path
    tables = dict(velocity=pd.DataFrame(velocity),pixels=pd.DataFrame(pixels),refiner=pd.DataFrame(text),dev=pd.DataFrame(dev))
    tables['paired'] = _paired(tables['velocity'])
    tables['summary'] = tables['paired'].groupby(['reference','candidate','step']).gain.agg(
        count='size',mean_gain='mean',wins=lambda x:int((x>0).sum())).reset_index()
    for name,table in tables.items():
        path = folder/f'{name}.csv'
        ctx.atomic(path,lambda p:table.to_csv(p,index=False))
        files[path.name] = path
    def bundle(path):
        with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
            for name,file in files.items():
                z.write(file,name)
    archive = folder/'H2-results.zip'
    ctx.atomic(archive,bundle)
    print('同一教师轨迹 CFG 相对 L2；像素指标只用于诊断，不参与选模。')
    print(tables['velocity'].pivot_table(index='arm',columns='step',values='relative_l2').round(6))
    print('报告与图片：',archive)
    return SimpleNamespace(root=folder,archive=archive,galleries=galleries,**tables)


def evaluate(study, swap, joint_results, *, seeds, cases, arms):
    seeds = list(seeds)
    if not seeds or any(type(s) is not int or not 0<=s<2**63 for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('请选择非空、互异的非负整数种子')
    keys = gd._cases(cases)
    out = _prepare(study,swap,arms,keys)
    joint_root = _joint_root(swap,joint_results)
    jobs = []
    for seed in seeds:
        exp = joint._seed_exp(swap.exp,seed)
        jobs.extend(_job(out,exp,k,seed,joint_root) for k in keys)
    print('总图数',sum(len(j.images) for j in jobs),'引用旧图',sum(len(j.originals) for j in jobs),
          '待采样',sum(len(j.sample) for j in jobs),'待解码',sum(len(j.decode) for j in jobs),flush=True)
    pending = {}
    for key in keys:
        missing = [arm for arm in arms if not swap_api._condition_path(out,key,arm).is_file()]
        if missing:
            pending[key] = missing
    if pending:
        with gd._stage(out.ctx.torch):
            _encode(out,pending)
    for job in jobs:
        files = [swap_api._condition_path(swap.exp,gd.NEGATIVE,'G0'),swap_api._condition_path(swap.exp,job.case,'G0'),
                 swap_api._condition_path(swap,job.case,LABEL)]
        files.extend(swap_api._condition_path(out,job.case,a) for a in arms)
        _record(out.ctx,job.root/'run.json',dict(job.spec,conditions={p.name:gd._digest(p) for p in files},
                                                originals={k:gd._digest(p) for k,p in job.originals.items()}))
        if job.probes.is_file():
            _validate(job,gd._read(job.probes))
    pending = [j for j in jobs if j.sample or not j.probes.is_file() or not (out.root/'text'/f'{j.case}.json').is_file()]
    if pending:
        with gd._stage(out.ctx.torch):
            _infer(out,pending)
    if any(j.decode for j in jobs):
        with gd._stage(out.ctx.torch):
            joint._decode(SimpleNamespace(swap=swap,ctx=out.ctx),jobs)
    return _report(out,jobs)
