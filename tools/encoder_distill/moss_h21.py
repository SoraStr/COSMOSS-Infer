"""H2.1：在原 H2 Colab 运行时追加 `result = moss_h21.run(trial_h2)`。

只读已选出的 H1-A、H2-C/E/F 权重。独立测试集不用于架构诊断。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import moss_downstream as gd
import moss_h2_train as ht
import moss_h21_guard as guard
import moss_h21_probes as probes
import moss_h21_trace as trace


VERSION = 'h2.1-audit-v1'
NOTES = {
    'purpose': '固定检查点的特征诊断，不训练、不采样图片。G0 是教师，H2-0 是冻结 H1-A。',
    'probe': '一个 pair 是一个编辑，context 0/1 是两个语境，同词和同一模板共享参照句。不是独立训练重复。',
    'region': 'word 是目标词，ordered 是字符区间左右两半分别池化后拼接，rest 是与目标词无重叠的正文 Token。',
    'layers': 'native 和 aligned 分别为重采样前后；mixed 为 E1 的标量混合。只在各自空间内衡量区分度。',
    'shift': '编辑两端的距离除以两端均方根能量尺度。池化后相同不表示整个序列相同。',
    'transfer_cos': '不同语境下同一编辑的方向余弦，按 pair 统计一次。零向量无方向，记为空。',
    'response_mse': '学生编辑增量减去同阶段教师增量，平方范数除以两端教师平均能量。越低越好。',
    'delta_cos': '编辑方向相对教师的余弦；strength_ratio 是增量模长比，目标 1。零分母留空。',
    'matched': '学生与教师的两端按原顺序匹配，平方距离和严格小于互换时记为 1；平局单列。这不是 OCR 正确率。',
    'ablation': '关闭 L/N/S 单个输出，或只将注意力消息置零。harm=关闭后 response_mse 减完整模型，正值表示该路径有帮助。',
    'guard': '仅 H1-A 真实 dev；token_gain 为 H2-0 的 RMSE 减当前模型 RMSE，正值改善。按句胜率用 wins/samples。',
    'scope': '多层距离和词区均值不是信息论下界。不可直接用不同层的 shift 排名，也不可将匹配率等同于生成质量。',
}


def _plan(study, local):
    study._check()
    ctx, run = study.ctx, study.run_h1
    if ctx.DEVICE != 'cuda' or not ctx.torch.cuda.is_available():
        raise RuntimeError('请在保留 trial_h2 的原 Colab GPU 运行时中运行')
    code = {Path(m.__file__).name: gd._digest(Path(m.__file__)) for m in (ht, ht.h2, ht.cache, ht.response)}
    if code != study.cfg['code'] or run.cache.spec['taps'] != list(run.exp.mf.TAPS):
        raise ValueError('H2 模型、训练器、缓存或层号与检查点版本不一致')
    docs = {arm: study._read(arm) for arm in trace.ARMS}
    if (docs[ht.BASE]['weights'] != study.cfg['base_digest'] or
            len({doc['completed'] for arm, doc in docs.items() if arm != ht.BASE}) != 1):
        raise ValueError('H2 各组完成轮数或冻结基线不一致')
    rows, pairs = probes.design()
    inputs = trace.Inputs(run, rows, local)
    dev = guard.partitions(run)
    baseline = gd._read(run.root/'dev.json')['scores']
    parts = {f'probe-{i:04d}': pairs[i:i+trace.CHUNK] for i in range(0,len(pairs),trace.CHUNK)}
    modules = [Path(__file__), *(Path(m.__file__) for m in (probes, trace, guard, guard.hc, guard.h1, gd, run.exp.mf))]
    spec = dict(version=VERSION, training=study.root.name, train_code=code,
                diagnostic_code={f.name: gd._digest(f) for f in modules},
                checkpoints={a:{k:d[k] for k in ('weights','best_epoch','completed')} for a,d in docs.items()},
                h1=run.root.name, dev_reference=baseline, dev_grids={k:s.grid for k,s in dev.items()},
                probe_cache=inputs.spec, design=ctx.signature([rows,pairs]), regions=list(trace.REGIONS),
                disabled=list(trace.OFF), split='dev', notes=NOTES)
    root = study.root/VERSION/ctx.signature(spec)
    return SimpleNamespace(ctx=ctx, study=study, inputs=inputs, pairs=pairs, parts=parts, dev=dev,
                           spec=spec, root=root, local=local)


def _save(plan, key, rows):
    doc = dict(run=plan.root.name, key=key, rows=rows, check=plan.ctx.signature(rows))
    json.dumps(doc, allow_nan=False)
    plan.ctx.record(plan.root/'parts'/(key+'.json'), doc)


def _part(plan, key):
    path = plan.root/'parts'/(key+'.json')
    if not path.is_file():
        return None
    doc = gd._read(path)
    if (doc['run'] != plan.root.name or doc['key'] != key or not doc['rows'] or
            doc['check'] != plan.ctx.signature(doc['rows'])):
        raise ValueError(f'分段记录不完整或来源变化，停止复用：{path}')
    return doc['rows']


def _evaluate(plan, chunks, shards):
    study = plan.study
    # 9B 教师、Liquid 和 DiT 依次加载；已完成的阶段完全跳过，不要求其本地缓存仍在。
    sources = guard.prepare(study.run_h1, shards, plan.local) if shards else None
    data = plan.inputs.load() if chunks else None
    print('H2.1 · 加载冻结 Refiner 和四组检查点，仅前向。', flush=True)
    refine = ht.response.load_refiner(study.run_h1.exp)
    models = {}
    for arm, expected in plan.spec['checkpoints'].items():
        model, doc = study.best(arm)
        if any(doc[k] != v for k,v in expected.items()):
            raise ValueError(f'{arm} 权重或轮次在评测期间发生变化')
        models[arm] = model
    if chunks:
        trace.trace(plan.inputs, data, chunks, models, refine, lambda key, rows: _save(plan, key, rows))
        del data
    for key, shard in shards.items():
        _save(plan, key, guard.score(study.run_h1, shard, sources, models, refine))


def _tables(plan):
    import pandas as pd
    detail = pd.DataFrame(row for key in plan.parts for row in _part(plan,key))
    ids = ['pair','context','stage','arm','region']
    variants = [*trace.ARMS, *(f'{a}-no{k}' for a in ht.h2.CROSS for k in trace.OFF)]
    levels = [('mixed','E1')]
    levels.extend((s, f'layer{n}') for s in ('native','aligned') for n in plan.inputs.spec['taps'])
    levels.extend((s,a) for s in ('raw','refined') for a in ('G0',*variants))
    expected = {(i,c,s,a,r) for i in range(len(plan.pairs)) for c in (0,1)
                for s,a in levels for r in trace.REGIONS}
    if (len(detail) != len(expected) or set(detail[ids].itertuples(index=False,name=None)) != expected or
            not np.isfinite(detail['shift']).all()):
        raise ValueError('探针的配对、语境、区域、层号或干预结果不完整')
    labels = pd.DataFrame(plan.pairs).drop(columns='contexts')
    detail = detail.merge(labels, on='pair', validate='many_to_one')
    group = ['kind','language','operation','stage','arm','region']
    # 两种语境共享一个编辑方向一致性分数。以编辑为单位，避免把相同的余弦重复计为两次观测。
    layers = detail[detail.context==0].groupby(group).agg(
        pairs=('pair','size'), valid=('transfer_cos','count'), transfer_cos=('transfer_cos','mean')).reset_index()
    shifts = detail.groupby(group).agg(shift=('shift','mean'), equal_pools=('identical_pool','sum')).reset_index()
    layers = layers.merge(shifts, on=group, validate='one_to_one')
    heads = detail[detail.stage.isin(['raw','refined']) & (detail.arm!='G0')].copy()
    if not np.isfinite(heads[['response_mse','match_margin']].to_numpy()).all():
        raise ValueError('学生响应含非有限数值')
    full = heads[heads.arm.isin(trace.ARMS)]
    def summary(keys):
        return full.groupby(keys).agg(pairs=('pair','nunique'), comparisons=('context','size'),
            response_mse=('response_mse','mean'), delta_cos=('delta_cos','mean'), valid=('delta_cos','count'),
            strength_ratio=('strength_ratio','median'), match_rate=('matched','mean'), ties=('tied','sum')).reset_index()
    off = heads[~heads.arm.isin(trace.ARMS)].copy()
    off[['arm','disabled']] = off.arm.str.split('-no', n=1, expand=True)
    off = off.merge(full[ids+['response_mse','matched']].rename(columns={'response_mse':'full_mse','matched':'full_match'}),
                    on=ids, how='left', validate='many_to_one')
    off['harm'] = off.response_mse-off.full_mse
    off['match_drop'] = off.full_match-off.matched
    ablations = off.groupby(group+['disabled']).agg(pairs=('pair','nunique'),
        harm=('harm','mean'), median_harm=('harm','median'), match_drop=('match_drop','mean'),
        helped=('harm',lambda v:int((v>0).sum())), comparisons=('harm','size')).reset_index()
    real = [r for key in plan.dev for r in _part(plan,key)]
    expected = {(i,s,a) for shard in plan.dev.values() for i in shard.ids for s in ('raw','refined') for a in trace.ARMS}
    if len(real)!=len(expected) or {(r['row'],r['stage'],r['arm']) for r in real}!=expected:
        raise ValueError('真实开发集配对数量不符，未生成最终报告')
    rows, guard_summary = guard.summarize(real, plan.spec['dev_reference'])
    return dict(probe_detail=detail, layers=layers, by_operation=summary(group),
                summary=summary(['kind','stage','arm','region']), ablations=ablations,
                dev_rows=rows, dev_summary=guard_summary)


def _report(plan):
    tables = _tables(plan)
    archive = plan.root/'H2.1-results.zip'
    def bundle(path):
        with ZipFile(path, 'w', compression=ZIP_DEFLATED) as z:
            z.write(plan.root/'manifest.json', 'manifest.json')
            design = dict(prompts=plan.inputs.rows, pairs=plan.pairs)
            z.writestr('probes.json', json.dumps(design, ensure_ascii=False, indent=2))
            for name, table in tables.items():
                z.writestr(name+'.csv', table.to_csv(index=False))
    plan.ctx.atomic(archive, bundle)
    overview = tables['summary'].query("stage == 'refined' and region == 'ordered'")
    real = tables['dev_summary'].query("subset == 'all'")
    print('Refiner · 目标词前后半区，match_rate 是配对方向命中率，不是文字识别准确率。')
    print(overview[['kind','arm','pairs','response_mse','delta_cos','match_rate','ties']].round(5).to_string(index=False))
    print('H1-A 真实 dev · token_gain 正值表示相对冻结基线改善。')
    print(real[['stage','arm','samples','token_rmse','token_gain','wins','ties']].round(6).to_string(index=False))
    print('H2.1 诊断报告：', archive, flush=True)
    return SimpleNamespace(root=plan.root, archive=archive, **tables)


def run(trial_h2, *, local='/content/moss-h21-features'):
    """在原运行时执行 A–D。中断后以相同参数重跑，按已核验的分段记录恢复。"""
    plan = _plan(trial_h2, local)
    manifest = plan.root/'manifest.json'
    if manifest.is_file():
        if gd._read(manifest) != plan.spec:
            raise ValueError('已有诊断与本次清单不一致，拒绝覆盖')
    else:
        plan.ctx.record(manifest, plan.spec)
    chunks = [(key, group) for key, group in plan.parts.items() if _part(plan,key) is None]
    shards = {key:s for key,s in plan.dev.items() if _part(plan,key) is None}
    print(f'H2.1 · {len(plan.pairs)} 组双语境编辑，{len(plan.inputs.rows)} 条不同提示，'
          f'真实 dev {sum(len(s.ids) for s in plan.dev.values())} 条。', flush=True)
    print(f'待完成探针 {len(chunks)}/{len(plan.parts)} 块，真实 dev {len(shards)}/{len(plan.dev)} 片。'
          f'\n报告：{plan.root}', flush=True)
    if chunks or shards:
        with gd._stage(plan.ctx.torch):
            _evaluate(plan, chunks, shards)
    return _report(plan)
