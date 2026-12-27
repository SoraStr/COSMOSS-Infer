"""OPS-2.1-F：六个固定同噪声样例。单独交付匿名图包与方法映射，未知不算失败。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import json
import random

import numpy as np
import pandas as pd

import moss_ops21 as run21
from moss_ops21 import audit,gd,parent,p


ARMS = (*audit.BASE,'fit_SS')
RUBRIC = {
    'target':'只评本次改动。count 为目标数量，side 为目标左右关系，title 要求完整且顺序准确的字串。',
    'preserve':'仅在另两个因素和场景都保持要求时给 1，比如改数量须保留颜色和类别。不要因画风相似而给分。',
    'scores':'target 和 preserve 分别填 1（符合）、0（不符合）、?（无法判断）。每行都要填写。禁止根据图号猜测方法。',
    'scope':'六对已固定提示，含源句与目标句对照。应在查看映射表前锁定评分。只描述这批图片，不推断总体正确率。',
}


def _make_plan(plan):
    cases = [case for case in plan.spec['cases'] if case['image']]
    if len(cases)!=6:
        raise ValueError('必须保留六个预设样例')
    spec = dict(parent=plan.root.name,script=gd._digest(Path(__file__)),cases=cases,arms=list(ARMS),rubric=RUBRIC,
                trajectory=plan.spec['trajectory'],settings=gd.SETTINGS)
    ctx = plan.ctx
    root = plan.root/'images'/ctx.signature(spec)
    manifest = root/'manifest.json'
    if manifest.is_file():
        if gd._read(manifest)!=spec:
            raise ValueError('图像实验清单变化')
    else:
        ctx.record(manifest,spec)
    out = SimpleNamespace(ctx=ctx,plan=plan,root=root,spec=spec,cases=cases)
    entries = []
    for case in cases:
        cube = plan.groups[case['language'],case['family']]['held'][case['block']]
        a,b = [plan.inputs.rows[cube['ids'][case[k]]]['prompt'] for k in ('source','target')]
        methods = list(ARMS)
        random.Random(root.name+':'+case['id']).shuffle(methods)
        for i,arm in enumerate(methods):
            code = ctx.signature([root.name,case['id'],i])
            entries.append(dict(image_id=code,case=case['id'],seed=case['seed'],
                                operation=case['operation'],source_prompt=a,target_prompt=b,arm=arm))
    out.entries = entries
    return out


def _paths(out,entry):
    code = entry['image_id']
    return (gd._latent_path(out,code,'sample'),out.root/'png'/(code+'.png'),out.root/'checks'/(code+'.json'))


def _status(out,entry):
    latent,img,path = _paths(out,entry)
    if not path.is_file():
        return 'sample'
    check = gd._read(path)
    if check['run']!=out.root.name or check['entry']!=entry:
        raise ValueError(f'{path.name} 样例身份变化')
    if img.is_file() and check.get('image'):
        if gd._digest(img)!=check['image']:
            raise ValueError(f'{img.name} 已有图片的摘要不匹配')
        return 'done'
    if not latent.is_file():
        return 'sample'
    if gd._digest(latent)!=check['latent']:
        raise ValueError(f'{latent.name} 已有潜变量的摘要不匹配')
    return 'decode'


def _sample(out,pending,data):
    plan = out.plan
    reader = run21._reader(plan)
    model = run21._model(plan)
    for case in out.cases:
        todo = [e for e in pending if e['case']==case['id']]
        if not todo:
            continue
        group = parent._prepare_group(plan,model,data,case['language'],case['family'])
        cube = group.cubes['held'][case['block']]
        states,_ = parent._conditions(plan,group,cube,(case['source'],case['target']))
        exp = SimpleNamespace(noise=reader.noises[case['seed']].cpu(),api=plan.exp.api,
                              manifest=plan.exp.manifest,ctx=plan.ctx)
        for entry in todo:
            # 每条候选均从原始噪声独立采样，不用教师源轨迹的中间 x 偷换图像结果。
            value = plan.ctx.torch.as_tensor(states[entry['arm']],device=plan.ctx.DEVICE,dtype=plan.ctx.torch.bfloat16)
            latent,_ = gd._sample(exp,reader.dit,{'sample':value[None]},{'sample':reader.neg},'sample')
            gd._save_latent(out,entry['image_id'],'sample',latent)
            path,_,stamp = _paths(out,entry)
            out.ctx.record(stamp,dict(run=out.root.name,entry=entry,latent=gd._digest(path)))
            print('已保存独立采样',entry['image_id'],flush=True)


def _decode(out,pending):
    vae = gd._component(out.plan.exp,'vae')
    for entry in out.ctx.tqdm(pending,desc='OPS-2.1 · FP32 图像解码'):
        _,path,stamp = _paths(out,entry)
        image = gd._decode(out.plan.exp,vae,gd._load_latent(out,entry['image_id'],'sample'))
        out.ctx.atomic(path,lambda dst:image.save(dst,format='PNG'))
        check = gd._read(stamp)
        check['image'] = gd._digest(path)
        out.ctx.record(stamp,check)


def _bundle(out,probes):
    if any(_status(out,r)!='done' for r in out.entries):
        raise ValueError('配对图片尚未完成')
    frame = pd.DataFrame(out.entries)
    frame['sha256'] = [gd._digest(_paths(out,r)[1]) for r in out.entries]
    blind = frame.drop(columns=['arm','sha256']).assign(target='',preserve='')
    panel = out.root/'OPS-2.1-blind.zip'
    def package(path):
        with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
            z.writestr('ratings.csv',blind.to_csv(index=False).encode('utf-8-sig'))
            z.writestr('rubric.json',json.dumps(RUBRIC,ensure_ascii=False,indent=2))
            for entry in out.entries:
                z.write(_paths(out,entry)[1],'images/'+entry['image_id']+'.png')
    out.ctx.atomic(panel,package)
    archive = out.root/'OPS-2.1-review.zip'
    def save(path):
        with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
            z.write(out.root/'manifest.json','image_manifest.json')
            z.writestr('mapping.csv',frame.to_csv(index=False))
            z.write(probes.archive,'probes.zip')
            z.write(panel,'blind.zip')
    out.ctx.atomic(archive,save)
    print('评分者只看：',panel,'\n含映射的分析包：',archive,flush=True)
    return SimpleNamespace(root=out.root,blind=panel,archive=archive,probes=probes,mapping=frame)


def render(trial_h2, *, source=None,archive=None,local='/content/moss-ops-features',precision=True,rebuild=False):
    """完成全量探针后再独立采样和解码。未完成时不会暗中启动探针。"""
    plan = run21._plan(trial_h2,source,archive,local,precision)
    jobs = list(run21._jobs(plan,False))
    if any(run21._part(plan,job) is None for job in jobs):
        raise ValueError('需先用相同 precision 完成 OPS-2.1 全量探针')
    probes = run21._report(plan,jobs,False)
    out = _make_plan(plan)
    pending = [e for e in out.entries if _status(out,e)=='sample']
    print(f'OPS-2.1-F：待独立采样 {len(pending)}/{len(out.entries)} 张。',flush=True)
    if pending:
        data = run21._load(plan,rebuild)
        with gd._stage(plan.ctx.torch):
            _sample(out,pending,data)
        del data
    pending = [e for e in out.entries if _status(out,e)=='decode']
    if pending:
        with gd._stage(plan.ctx.torch):
            _decode(out,pending)
    return _bundle(out,probes)


def grade(result,ratings):
    """输入已填写的匿名 CSV，关联对应轨迹的三个评分，输出逐图明细和有明确判定的配对差。"""
    table = pd.read_csv(ratings,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    ids = result.mapping.image_id
    if table.image_id.duplicated().any() or set(table.image_id)!=set(ids):
        raise ValueError('评分 ID 缺失、重复或来自另一批次')
    for k in ('target','preserve'):
        if not table[k].isin(['0','1','?']).all():
            raise ValueError(f'{k} 列只接受 0、1 或 ?，不接受空白')
        table[k] = pd.to_numeric(table[k],errors='coerce')
    merged = result.mapping.merge(table[['image_id','target','preserve']],on='image_id',validate='one_to_one')
    merged['both'] = merged.target * merged.preserve
    # 同图配对，未知项不计入分母；原生教师的表现也保留在明细中。
    summary = merged.groupby('arm')[['target','preserve','both']].agg(['mean','count'])
    scores = result.probes.detail
    scores = scores[(scores.image)&(scores['mode']=='bf16')&(scores.level==1)&scores.step.isin([0,1,10,20])]
    plant = []
    for row in scores.to_dict('records'):
        for method in audit.CORNERS:
            skill = 1-row['err_'+method]/row['energy'] if row['energy']>0 else np.nan
            plant.append(dict(case=row['id'],arm=method,step=row['step'],skill=skill))
    views = pd.DataFrame(plant).pivot(index=['case','arm'],columns='step',values='skill').add_prefix('skill_').reset_index()
    merged = merged.merge(views,on=['case','arm'],how='left',validate='one_to_one')
    pairs = []
    for key in ['target','preserve','both']:
        wide = merged.pivot(index='case',columns='arm',values=key)
        for a,b in [('ST','SS'),('TT','TS'),('TS','SS'),('TT','ST')]:
            delta = (wide[a]-wide[b]).dropna()
            row = dict(metric=key,contrast=a+'-'+b,n=len(delta),wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()))
            for step in [0,1,10,20]:
                w = merged.pivot(index='case',columns='arm',values=f'skill_{step}')
                x = (w[a]-w[b]).reindex(delta.index)
                keep = (delta!=0)&x.notna()&(x!=0)
                row[f'decisive_{step}'] = int(keep.sum())
                row[f'agree_{step}'] = int((x[keep]*delta[keep]>0).sum())
            pairs.append(row)
    return SimpleNamespace(detail=merged,summary=summary,paired=pd.DataFrame(pairs))
