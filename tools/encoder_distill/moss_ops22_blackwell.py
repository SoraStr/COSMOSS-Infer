"""OPS-2.2 冷恢复入口。先 prepare() 只读核对，再 run(session, profile='pilot', ...)。"""
from __future__ import annotations

from pathlib import Path
import json
from types import SimpleNamespace
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
import pandas as pd

import moss_ops22 as ops
import moss_ops22_restore as restore
import moss_ops22_subset as subset
import moss_ops22_resident as memory
from moss_ops22_restore import prepare
from moss_ops22 import design,gd


VERSION = 'ops-2.2-device-v1'
FIELDS = ('energy','self_energy','dot','native_error','q2','err_SS','err_ST','err_TS','err_TT')


def _plan(session,local,fp32,reserve):
    if fp32 not in ('auto','layered') or not np.isfinite(reserve) or reserve<8:
        raise ValueError('fp32 仅允许 auto 或 layered，显存预留至少 8 GiB')
    ctx = session.ctx
    files = sorted(Path(__file__).parent.glob('moss_*.py'))
    code = {x.name:gd._digest(x) for x in files}
    selection = subset.selection(session)
    runtime = session.runtime
    spec = dict(version=VERSION,protocol=design.PROTOCOL,runtime=runtime,code=code,
                reference_runtime={k:session.gen[k] for k in ('gpu','torch','transformers','diffusers')},
                training=restore.H2,base=restore.H1,checkpoint=session.prior.manifest['checkpoint'],
                sources=[restore.OPS1,restore.OPS2,restore.OPS21],history=session.digest,
                generator=restore.GEN,trajectory=session.prior.trajectory,cache=session.prior.manifest['cache'],
                cases=design.select('all'),settings=gd.SETTINGS,levels=list(design.LEVELS),modes=list(design.MODES),
                scale_steps=list(design.PROBES),criteria=dict(cos_min=design.COS_MIN,relative_max=design.REL_MAX),
                prompts=selection.rows[selection.old_count:],calibration=selection.cal,pairs=selection.pairs,
                fp32=fp32,reserve_gib=float(reserve),
                comparison='独立设备重复；旧 A100 参照单列，不合并样本。重新提取的编码和轨迹以及库版本也可能改变，不能单独归因于 GPU。')
    # 规范化元组，确保重启时按 JSON 内容精确比较。
    spec = json.loads(json.dumps(spec,allow_nan=False))
    root = session.root/VERSION/ctx.signature(spec)
    path = root/'manifest.json'
    if path.exists():
        restore._same(gd._read(path)==spec,'Blackwell 运行清单')
    else:
        ctx.record(path,spec)
    return SimpleNamespace(ctx=ctx,study=session.study,root=root,restored=session,spec=spec,
                           selection=selection,local=Path(local)/root.name,prior=session.prior)


def _check_new(plan):
    """仅在使用新题时核对旧文本，原有语料不被重编码或写回。"""
    import moss_corpus as corpus
    import moss_ood as ood
    import moss_pair as pc
    import moss_h2_pairs as pairs
    import moss_h2_quads as quads
    target = plan.root/'excluded.json'
    if target.exists():
        doc = gd._read(target)
        if doc.get('run')!=plan.root.name or doc.get('checked')!=36:
            raise ValueError('新题排重记录不完整')
        return
    current = plan.restored
    root = current.root
    rows = gd._read(root/'c1ca08cdd093dacd01a8'/'data.json')['rows']
    cfg = current.study.cfg['source']
    h1source = current.study.run_h1.cfg['source']
    candidates = [m.parent/'corpus.jsonl' for m in (root/'h1a-corpus').glob('*/manifest.json')
                  if gd._read(m).get('corpus_sha256')==h1source]
    if not candidates or gd._digest(candidates[0])!=h1source:
        raise FileNotFoundError('新题排重需要原 h1a-corpus 的 corpus.jsonl；已完成的旧题保留')
    old_pairs = pairs._generate(dict(per_cell={'train':256,'dev':48},seed=42),set())
    old_quads = quads._generate({'train':64,'dev':12},42,{corpus._fingerprint(r['prompt']) for r in old_pairs})
    for k,items in [('pairs',old_pairs),('quads',old_quads)]:
        restore._same(corpus._sha(''.join(corpus._json(r)+'\n' for r in items).encode())==cfg[k],'H2 '+k)
    reference = ood.build_rows(rows)
    challenge = pc.build_challenge(ood,rows,reference)
    with candidates[0].open(encoding='utf-8') as stream:
        design.exclude(plan.spec['prompts'],[rows,reference,challenge,old_pairs,old_quads,
                      current.prior.prompts,[dict(prompt=x) for x in gd.CASES.values()],(json.loads(line) for line in stream)])
    plan.ctx.record(target,dict(run=plan.root.name,checked=36,corpus=h1source))


def _cross(session,case,body):
    out = []
    if case['cohort']=='fresh':
        return out
    for row in body['rows']:
        k = case['id'],row['step'],row['mode'],row['level']
        if k not in session.history:
            continue
        ref = session.history[k]
        for field in FIELDS:
            value,old = row[field],ref[field]
            out.append(dict(id=case['id'],step=k[1],mode=k[2],level=k[3],field=field,
                            a100=old,current=value,change=value-old,
                            within_original_tolerance=bool(np.isclose(value,old,rtol=.002,atol=1e-7))))
    if len(out)!=38*len(FIELDS):
        raise ValueError('历史对照未覆盖 38 条重叠读出')
    return out


def _part(plan,case):
    path = plan.root/'parts'/(case['id']+'.json')
    if not path.is_file():
        return None
    doc = gd._read(path)
    body = doc['body']
    if (doc['case']!=case or doc['run']!=plan.root.name or doc['check']!=plan.ctx.signature(body)
            or not body['local_reference'] or 'execution' not in body):
        raise ValueError(f'{path.name} 断点损坏，未覆盖')
    ops.scores.validate(case,body)
    memory.verify(body)
    _cross(plan.restored,case,body)
    return body


def _measure(plan,pending,features):
    reader = ops.old._reader(plan)
    model,doc = plan.study.best(restore.ARM)
    restore._same(all(doc[k]==v for k,v in plan.spec['checkpoint'].items()),'H2-E 最佳权重')
    torch = plan.ctx.torch
    for case in pending:
        seed = case['seed']
        if seed not in reader.noises:
            rng = torch.Generator(device='cpu').manual_seed(seed)
            reader.noises[seed] = torch.randn(gd._shape(),generator=rng,device='cpu',dtype=torch.float32).to(plan.ctx.DEVICE)
    engine = memory.Engine(plan,reader)
    try:
        _segments(plan,pending,model,features,engine)
    finally:
        engine.close()


def _segments(plan,pending,model,features,engine):
    for case in plan.ctx.tqdm(pending,desc='OPS-2.2 · 设备独立复测'):
        print('开始',case['id'],case['operation'],'seed',case['seed'],flush=True)
        states = subset.conditions(plan,case,model,features)
        body = engine.measure(case,states)
        ops.scores.validate(case,body)
        memory.verify(body)
        diff = _cross(plan.restored,case,body)
        ops._store(plan,case,body)
        print(f"已保存 {case['id']}，{body['elapsed_s']:.1f}s，{body['execution']['path']}，"
              f"A100 参照超差 {sum(not r['within_original_tolerance'] for r in diff)}/{len(diff)}，"
              f"FP16 非有限 {sum(bool(r['invalid']) for r in body['rows'])}。",flush=True)


def _export(plan,cases,profile):
    parts = [(c,_part(plan,c)) for c in cases]
    tables,primary = ops.scores.tables(parts)
    pairs = pd.DataFrame(r for case,b in parts for r in _cross(plan.restored,case,b))
    tables['a100_comparison'] = pairs
    tables['a100_summary'] = pairs.groupby(['step','mode','level','field']).agg(
        n=('change','size'),within=('within_original_tolerance','sum'),mean_change=('change','mean'),
        max_abs=('change',lambda v:v.abs().max())).reset_index()
    archive = plan.root/f'OPS-2.2-Blackwell-{profile}.zip'
    result = dict(run=plan.root.name,profile=profile,primary=primary,rows=len(tables['detail']),
                  cases=len(parts),calls=int(tables['timing'].calls.sum()),raw_seconds=float(tables['timing'].elapsed_s.sum()),
                  anchors=len(pairs)//len(FIELDS),above_tolerance=int((~pairs.within_original_tolerance).sum()),
                  scalar_comparisons=len(pairs),invalid_fp16=int((tables['detail'].invalid!='').sum()),
                  execution={c['id']:dict(engine=b['execution'],local_reference=b['local_reference']) for c,b in parts})
    def bundle(path):
        with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
            for file in ['manifest.json','grids.json']+(['excluded.json'] if profile=='all' else []):
                z.write(plan.root/file,file)
            z.writestr('result.json',json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
            for k,t in tables.items():
                z.writestr(k+'.csv',t.to_csv(index=False))
    plan.ctx.atomic(archive,bundle)
    print('本机完成',len(parts),'条；A100 重叠读出',result['anchors'],'条。新题主判据：',primary)
    print('归档：',archive,flush=True)
    return SimpleNamespace(root=plan.root,archive=archive,result=result,**tables)


def run(session, *, profile='pilot',allow_liquid_code=False,trust_pipeline=False,fp32='auto',
        reserve_gib=8.,local='/content/moss-ops22-device'):
    """先导只补 30 句。完整阶段沿用同一签名与本机分段，不继承其他硬件的未完成读出。"""
    cases = design.select(profile)
    plan = _plan(session,local,fp32,reserve_gib)
    pending = [c for c in cases if _part(plan,c) is None]
    print(f'OPS-2.2 Blackwell · 剩余 {len(pending)}/{len(cases)} 条。\n{plan.root}',flush=True)
    if pending:
        # 启动前先排除本地磁盘路径踩到历史 Drive 的风险。
        if plan.local.resolve().is_relative_to('/content/drive'):
            raise ValueError('模型特征缓存仅使用 Colab 本地存储')
        if profile=='all':
            _check_new(plan)
        plan.exp = restore.activate(session,allow_liquid_code=allow_liquid_code,trust_pipeline=trust_pipeline)
        features = subset.load(plan,pending,plan.local)
        with gd._stage(plan.ctx.torch):
            _measure(plan,pending,features)
    return _export(plan,cases,profile)
