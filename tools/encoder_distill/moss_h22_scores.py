"""H2.2 A–C：单句分解，原 H2.1 双语境探针与真实开发集分开计分。"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

import moss_downstream as gd
import moss_h1_cache as hc
import moss_h21 as prior
import moss_h21_guard as guard
import moss_h21_trace as trace
import moss_h22_gates as gates


LIMIT = .02
DEV_BLOCK = 96


def dev_blocks(dev):
    blocks = {}
    for name, shard in dev.items():
        for start in range(0,len(shard.ids),DEV_BLOCK):
            blocks[f'{name}-{start:04d}'] = (shard, start, shard.ids[start:start+DEV_BLOCK])
    return blocks


def _probe(plan, data, model, refine, chunks):
    ctx, inputs = plan.ctx, plan.inputs
    checked = False
    for key, pairs in ctx.tqdm(chunks, desc='H2.2 · 双语境编辑'):
        states = {}
        for i in sorted({i for pair in pairs for group in pair['contexts'] for i in group}):
            grid, row = inputs.grids[i], inputs.rows[i]
            x = ctx.resample(data[hc.STUDENT][i],grid.links,len(grid.meta.ids)).to(ctx.DEVICE)
            y = data[hc.TEACHER][i].to(ctx.DEVICE)
            values, _ = gates.outputs(ctx.torch,model,x,grid.meta,row['prompt'],check=not checked)
            checked = True
            pool = ctx.torch.as_tensor(grid.aligned, device=ctx.DEVICE)
            def pooled(tensor):
                a = (pool @ tensor.float()).cpu().numpy()
                if not np.isfinite(a).all():
                    raise ValueError(f'探针 {i} 的池化结果非有限')
                return a[0], a[1:3].reshape(-1), a[3]
            state = states[i] = {}
            for stage, arm, pred, target in gates.stages(refine, values, y):
                if (stage,'G0') not in state:
                    state[stage,'G0'] = pooled(target)
                state[stage,arm] = pooled(pred)
        prior._save(plan,key,[r for pair in pairs for r in trace.compare(pair,states)])


def _real(plan, sources, model, refine, blocks):
    ctx, run = plan.ctx, plan.study.run_h1
    cache, torch = run.cache, ctx.torch
    current = None
    for key, (shard, start, ids) in ctx.tqdm(blocks, desc='H2.2 · 真实 dev 分块'):
        if current != shard.key:
            data = {k:sources[k,shard.key]._read(k,shard) for k in hc.WIDTHS}
            current = shard.key
        # 允许一个分片只重算中间某个块，不从上一个待处理块推断偏移。
        cursor = sum(cache.sizes[i] for i in shard.ids[:start])
        records, metrics = [], []
        for i in ids:
            meta = guard._metadata(run,i)
            row = cache.rows[i]
            if len(meta.ids)!=cache.sizes[i]:
                raise ValueError(f'dev 第 {i} 条网格长度与缓存不符')
            sl = slice(cursor,cursor+len(meta.ids))
            cursor = sl.stop
            x, y = (data[k][sl].to(ctx.DEVICE) for k in (hc.STUDENT,hc.TEACHER))
            values, active = gates.outputs(torch,model,x,meta,row['prompt'],check=i==ids[0])
            body = torch.as_tensor(meta.body,device=ctx.DEVICE)
            for stage, arm, pred, target in gates.stages(refine, values, y):
                cos, rel = ctx.errors(pred, target)
                metrics.append(torch.stack(((cos*body).sum(),(rel*body).sum())))
                records.append(dict(row=i,source=row['source'],language=row['language'],stage=stage,
                                    arm=arm,tokens=int(meta.body.sum()),gate_tokens=active[arm]))
        for rec, (cos,sse) in zip(records,torch.stack(metrics).cpu().tolist(),strict=True):
            rec.update(cos_sum=cos,sse=sse)
        prior._save(plan,key,records)


def evaluate(plan):
    chunks = [(k,v) for k,v in plan.parts.items() if prior._part(plan,k) is None]
    blocks = [(k,v) for k,v in plan.blocks.items() if prior._part(plan,k) is None]
    print(f'待计算探针块 {len(chunks)}/{len(plan.parts)}，真实 dev 块 {len(blocks)}/{len(plan.blocks)}。',flush=True)
    if not chunks and not blocks:
        return
    study, ctx = plan.study, plan.ctx
    # 同一路径、同一签名，已有特征只读；只在缺片时顺序加载对应编码器。
    data = plan.inputs.load() if chunks else None
    pending = {shard.key:shard for _,(shard,_,_) in blocks}
    sources = guard.prepare(study.run_h1,pending,plan.local) if pending else None
    with gd._stage(ctx.torch):
        model, doc = study.best(gates.FULL)
        if doc['weights'] != plan.spec['checkpoints'][gates.FULL]['weights']:
            raise ValueError('H2-E 最佳检查点已改变')
        refine = prior.ht.response.load_refiner(study.run_h1.exp)
        if chunks:
            _probe(plan,data,model,refine,chunks)
            del data
        if blocks:
            _real(plan,sources,model,refine,blocks)
        del model,refine


def _prior_check(plan, probe, real):
    """对照原始数值而非 CSV 行序；除端点外，单分支关闭必须复现 H2.1 的干预。"""
    with ZipFile(plan.reference) as z:
        for name, df, keys, metrics in [
            ('probe_detail',probe,['pair','context','stage','region','arm'],['response_mse','match_margin']),
            ('dev_rows',real,['row','source','language','tokens','stage','arm'],['sse','cos_sum'])]:
            old = pd.read_csv(z.open(name+'.csv'))
            mapping = {gates.BASE:gates.BASE,gates.FULL:gates.FULL}
            if name=='probe_detail':
                mapping.update({f'H2-E-no{k}':'no'+k for k in gates.LANES})
            old = old[old.arm.isin(mapping)].copy()
            old['arm'] = old.arm.map(mapping)
            ref = old.set_index(keys,verify_integrity=True)[metrics].sort_index()
            cur = df[df.arm.isin(mapping.values())].set_index(keys,verify_integrity=True)[metrics].sort_index()
            if not ref.index.equals(cur.index) or not np.allclose(ref,cur,rtol=1e-4,atol=1e-5):
                raise ValueError(f'{name} 没有复现 H2.1 对照，暂停筛选和出图，请核对会话与权重')


def _probes(plan):
    data = pd.DataFrame(r for key in plan.parts for r in prior._part(plan,key))
    ids = ['pair','context','stage','region']
    expected = pd.MultiIndex.from_product([range(len(plan.pairs)),[0,1],['raw','refined'],trace.REGIONS,
                                            ['G0',*gates.FAMILIES]],names=ids+['arm'])
    if not expected.sort_values().equals(data.set_index(ids+['arm'],verify_integrity=True).index.sort_values()):
        raise ValueError('探针缺少区域、条件、语境或对照')
    labels = pd.DataFrame(plan.pairs).drop(columns='contexts')
    data = data.merge(labels,on='pair',validate='many_to_one')
    # 复用 H2.1 精确定义。教师变化为零时方向不可辨，单独记录空值而不虚构方向。
    teacher = data[data.arm=='G0'][ids+['shift']].rename(columns={'shift':'teacher_shift'})
    data = data.merge(teacher,on=ids,validate='many_to_one')
    energy = data.teacher_shift**2
    data['parallel_mse'] = (data.match_margin-energy)**2/energy.where(energy>0)
    orth = data.response_mse-data.parallel_mse
    if (orth < -1e-8).any():
        raise ValueError('响应误差分解不一致')
    data['orthogonal_mse'] = orth.clip(lower=0.)
    return data


def _split(row):
    # 行号确定分区，不按模型得分切分。两半仍属于同一真实 dev，非独立测试集。
    return 'screen' if hashlib.sha256(f'h22:{row}'.encode()).digest()[0]<128 else 'check'


def _rank(probe, real, split):
    context = 1 if split=='screen' else 0
    rows = probe[(probe.context==context)&(probe.stage=='refined')&(probe.region=='ordered')&(probe.arm!='G0')]
    # 三类结构题等权，避免 4 个数量对照获得其他类别两倍权重。
    controls = rows[rows.kind=='control'].pivot_table(index='arm',columns='operation',values='response_mse')
    means = rows[rows.kind!='control'].pivot_table(index='arm',columns='kind',values='response_mse')
    metrics = means.join(controls)
    metrics['structure'] = controls[['count','position','bbox']].mean(axis=1)
    part = real[real.partition==split]
    for lang in ['all','zh','en']:
        filtered = part if lang=='all' else part[part.language==lang]
        scores = filtered.groupby(['arm','stage'])[['sse','tokens']].sum()
        vals = np.sqrt(scores.sse/scores.tokens).unstack()
        metrics = metrics.join(vals.add_prefix('dev_'+lang+'_'))
    if not np.isfinite(metrics.to_numpy()).all() or set(metrics.index)!=set(gates.FAMILIES):
        raise ValueError('筛选集不完整，无法按语种比较')
    base = metrics.loc[gates.BASE]
    if (base<=0).any():
        raise ValueError('基线误差为零，不能用相对变化筛选')
    delta = metrics.div(base)-1
    protect = ['text','object',*(k for k in metrics if k.startswith('dev_'))]
    metrics['worst_regression'] = delta[protect].max(axis=1)
    metrics['structure_gain'] = -delta.structure
    metrics['passes'] = (metrics.worst_regression<=LIMIT)&(metrics.structure_gain>0)
    metrics['family'] = metrics.index.map(gates.FAMILIES)
    metrics['partition'] = split
    return metrics.reset_index()


def shortlist(ranking):
    """每族一个对照。未达保护线的族只展示最少越界的诊断样本，不能标为通过。"""
    entries = []
    screen = ranking[ranking.partition=='screen']
    for family in ('scale','region','branch'):
        group = screen[screen.family==family]
        valid = group[group.passes]
        if valid.empty:
            # 不用完全无结构改善的空门控冒充折中方案。
            better = group[group.structure_gain>0]
            pool = group if better.empty else better
            ordered = pool.sort_values(['worst_regression','structure_gain','arm'],ascending=[True,False,True])
        else:
            ordered = valid.sort_values(['structure_gain','worst_regression','arm'],ascending=[False,True,True])
        row = ordered.iloc[0]
        entries.append(dict(family=family,arm=row.arm,screen_pass=bool(row.passes)))
    return entries


def results(plan):
    probe = _probes(plan)
    rows = [r for key in plan.blocks for r in prior._part(plan,key)]
    expected = {(i,stage,arm) for shard in plan.dev.values() for i in shard.ids
                for stage in ('raw','refined') for arm in gates.FAMILIES}
    if len(rows)!=len(expected) or {(r['row'],r['stage'],r['arm']) for r in rows}!=expected:
        raise ValueError('真实开发集各条件未完全配对')
    real, dev_summary = guard.summarize(rows,plan.spec['dev_reference'])
    _prior_check(plan,probe,real)
    real['partition'] = real.row.map(_split)
    ranking = pd.concat([_rank(probe,real,s) for s in ('screen','check')],ignore_index=True)
    picked = shortlist(ranking)
    ranking['selected'] = ranking.arm.isin([r['arm'] for r in picked])
    summary = probe.groupby(['arm','stage','region','kind']).agg(
        comparisons=('pair','size'),response_mse=('response_mse','mean'),delta_cos=('delta_cos','mean'),
        strength_ratio=('strength_ratio','median'),parallel_mse=('parallel_mse','mean'),
        orthogonal_mse=('orthogonal_mse','mean'),match_rate=('matched','mean')).reset_index()
    tables = dict(probe_detail=probe,summary=summary,dev_rows=real,dev_summary=dev_summary,ranking=ranking)
    print('端点及单路关闭已复现 H2.1。每族一个出图对照，screen 未过线的只供诊断。')
    cols = ['arm','partition','structure_gain','worst_regression','passes']
    print(ranking[ranking.selected][cols].round(5).to_string(index=False),flush=True)
    return SimpleNamespace(tables=tables,picked=picked)
