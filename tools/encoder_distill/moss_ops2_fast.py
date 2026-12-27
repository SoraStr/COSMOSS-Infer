"""OPS-2 Fast。原会话 import moss_ops2_fast as fast2; result = fast2.run(trial_h2)。
不修改原运行器、调度器或模型。只对未完成的 DiT 分段选择执行引擎。
"""
from __future__ import annotations

from dataclasses import asdict, replace
import math
from pathlib import Path
import statistics
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import moss_ops2_kernel as kernel
from moss_ops2_kernel import base, gd, p, scores, Reject, Policy, Forward, GIB


VERSION = 'ops-2-fast-v1'
REFERENCE = {
    'moss_ops2.py':'5e4bd6f1f4761006475f1541aa156f84dbc2c8665505d1c7bc9105c54ed169a1',
    'moss_ops2_design.py':'96da9ce29bc652feecf18bcc661ee8312bba0efbe3c51e52c392279d76d16398',
    'moss_ops2_scores.py':'e9b73495fc71df6fd747d93c0f32f5cb10d2c5d8cd007ec128c2a3e0944d436e',
}
LIMITS = dict(relative_l2=.0005, score_rtol=.002, score_atol=1e-7)
CANDIDATES = (2,4,8,12)


def _check():
    if (p.VERSION!='ops-2-v1' or gd.PIPELINE_SHA256!='1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31'
            or {Path(m.__file__).name:gd._digest(Path(m.__file__)) for m in (base,p,scores)}!=REFERENCE):
        raise ValueError('OPS-2 或 MOSS 版本不匹配，未改动原实验。请使用原 OPS-2 v1 包')


def _timed(cuda, work, repeats):
    # 同时计入实际调度、拼接与算子时间。每次计时前先同步，不将前一个候选的工作计入本次。
    times = []
    for _ in range(repeats):
        cuda.synchronize()
        start = time.perf_counter()
        work()
        cuda.synchronize()
        times.append((time.perf_counter()-start)*1000.)
    return statistics.median(times)


def _costs(cost, gain):
    """按实际 12 条件开销选择。8+4 或 8+4×1 的尾部也必须分别通过校验。"""
    choices = [(12*cost[1],(1,))]
    for b in CANDIDATES:
        if b not in cost:
            continue
        count,tail = divmod(12,b)
        for rest in (1,2,4):
            if rest not in cost or tail%rest:
                continue
            sizes = tuple(dict.fromkeys([b]+([rest] if tail else [])+[1]))
            choices.append((count*cost[b]+tail//rest*cost[rest],sizes))
    best,selected = min(choices,key=lambda v:v[0])
    return selected if best < choices[0][0]*(1-gain) else (1,)


def _difference(torch,actual,reference,*,exact):
    if actual.shape!=reference.shape:
        raise Reject('预测形状变化')
    if exact and not torch.equal(actual,reference):
        raise Reject('教师轨迹需要逐元素相同，拒绝存在舍入差异的路径')
    a,b = actual.flatten(1).float(),reference.flatten(1).float()
    rel = float(((a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-12)).max().item())
    if not math.isfinite(rel) or rel>LIMITS['relative_l2']:
        raise Reject(f'单条预测相对 L2 {rel:.7g} 超限')
    return rel


def _score_check(got,ref):
    if not np.isfinite(got).all() or not np.allclose(got,ref,rtol=LIMITS['score_rtol'],atol=LIMITS['score_atol']):
        raise Reject('响应差分后的评分与原版不一致')


def _direct_scores(out,scale):
    v = {k:t.cpu().numpy() for k,t in out.items()}
    target = v['teacher_after']-v['teacher_before']
    own = v['reencode']-v['zero']
    records = []
    for method in p.METHODS:
        delta = own*(.5 if method=='half_output' else scale) if method.endswith('_output') else v[method]-v['zero']
        r = scores.base.measure(delta,target,1,own)
        records.append([r[n] for n in ('error','energy','self_error','self_energy')])
    return np.asarray(records)


def _free(cuda):
    return cuda.mem_get_info()[0]/GIB


def _trial(cuda,report,name,reserve,fn,*,workspace=0.):
    cuda.synchronize()
    cuda.empty_cache()
    free = _free(cuda)
    initial = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    row = dict(name=name,free_gib=free)
    report.append(row)
    try:
        if free<reserve+workspace:
            raise Reject(f'可用 {free:.2f} GiB，不足以保留 {reserve:.1f} GiB 及候选临时空间')
        result = fn()
        cuda.synchronize()
        peak = cuda.max_memory_allocated()
        spare = min(free-(peak-initial)/GIB,_free(cuda))
        row.update(result,peak_gib=peak/GIB,spare_gib=spare)
        if spare<reserve:
            raise Reject(f'实测显存余量 {spare:.2f} GiB 低于预留值')
    except (RuntimeError,ValueError,TypeError,AttributeError,AssertionError,NotImplementedError) as exc:
        if _fatal(exc):
            raise
        row.update(ok=False,reason=f'{type(exc).__name__}: {str(exc)[:260]}')
        print(name,'不启用：',row['reason'],flush=True)
    else:
        row['ok'] = True
        print(name, '通过', (f"{result['ms']:.2f} ms/批" if 'ms' in result else ''),
              f'峰值 {peak/GIB:.2f} GiB',flush=True)
        return result
    cuda.empty_cache()
    return None


def _fatal(exc):
    return any(x in str(exc).lower() for x in ('illegal memory access','device-side assert','unspecified launch failure'))


def _tune(plan,reader,group,block,gain,reserve):
    """用真实留出条件比较逐样本响应，不从候选的实验成绩挑选引擎。"""
    torch = plan.ctx.torch
    cuda = torch.cuda
    cube = group.cubes['held'][block]
    edge = p.d.dit_edge(cube['family'],block)
    states,_ = base._conditions(plan,group,cube,edge)
    reference = Forward(plan,reader,Policy())
    cond = {k:reference.condition(v) for k,v in states.items()}
    seeds = p.d.SEEDS
    seed = seeds[0]
    a = edge[0]
    points = reference.trajectory(a,cond['teacher_before'],(seed,))
    t0 = points[seed,1][1]
    entries = [((edge,m),cond[m]) for m in kernel.WRITTEN]
    policy = Policy(cached=True)
    fast = Forward(plan,reader,policy)
    print('OPS-2 Fast · 取同一源轨迹上的 1/10/20 步，分别核验条件批与三种子批。',flush=True)
    rows, samples = [],{}
    for step in p.STEPS:
        x,t,_ = points[seed,step]
        out = kernel._responses(reference,points,edge,cond,{},seed,step)
        samples[step] = (x,t,out,_direct_scores(out,.73))
    def stats_test():
        for _,_,out,cpu in samples.values():
            _score_check(kernel.compact(torch,out,.73).cpu().numpy(),cpu)
        return {}
    policy.gpu_stats = _trial(cuda,rows,'GPU 统计',reserve,stats_test) is not None
    x0 = points[seed,1][0]
    def scalar():
        for step,(x,t,out,_) in samples.items():
            for name in ('teacher_before','zero','shared'):
                v = fast.predict([x],step,t,[(name,cond[name])])
                _difference(torch,v,out[name].view_as(v),exact=True)
            neg = fast.predict([x],step,t,[('negative',reader.neg)],negative=True)
            neg0 = reference.predict([x],step,t,[('negative',reader.neg)],negative=True)
            _difference(torch,neg,neg0,exact=True)
        return dict(ms=_timed(cuda,lambda:fast.predict([x0],1,t0,entries[:1]),3))
    original_ms = _timed(cuda,lambda:reference.predict([x0],1,t0,entries[:1]),3)
    tested = _trial(cuda,rows,'逐句缓存',reserve,scalar,workspace=.25)
    policy.cached = bool(tested and tested['ms']<original_ms*(1-gain))
    times = {1:tested['ms'] if policy.cached else original_ms}
    def conditions(n):
        worst = 0.
        for step,(x,t,out,cpu) in samples.items():
            # 1 和 20 步覆盖首尾两种组分。长度相同不意味着向量数值相近。
            start = 12-n if step==20 else 0
            batch = entries[start:start+n]
            y = fast.predict([x]*n,step,t,batch)
            names = kernel.WRITTEN[start:start+n]
            expected = torch.stack([out[m] for m in names]).view_as(y)
            worst = max(worst,_difference(torch,y,expected,exact=False))
            updated = dict(out)
            updated.update((k,v.flatten()) for k,v in zip(names,y.unbind(0),strict=True))
            _score_check(_direct_scores(updated,.73),cpu)
        return dict(ms=_timed(cuda,lambda:fast.predict([x0]*n,1,t0,entries[:n]),2),relative_l2=worst)
    for size in CANDIDATES:
        item = _trial(cuda,rows,f'条件 B={size}',reserve,lambda:conditions(size),workspace=.25*size)
        if item:
            times[size] = item['ms']
    policy.batches = _costs(times,gain)
    def seed_test():
        # 保持调度器状态独立；不让负向跳层或时间调制在批维中改变教师基准。
        xs = [reader.noises[s] for s in seeds]
        pairs = [((('T',a),cond['teacher_before']),False),(('negative',reader.neg),True)]
        def run(engine,batched):
            return [engine.predict(xs,1,t0,[entry]*3,negative=neg) if batched else
                    torch.cat([engine.predict([x],1,t0,[entry],negative=neg) for x in xs],0)
                    for entry,neg in pairs]
        for pred,expected in zip(run(fast,True),run(reference,False),strict=True):
            _difference(torch,pred,expected,exact=True)
        single = _timed(cuda,lambda:run(fast,False),2)
        batch = _timed(cuda,lambda:run(fast,True),2)
        if batch>=single*(1-gain):
            raise Reject(f'三种子 {single:.1f} → {batch:.1f} ms，没有达到加速门槛')
        probe = Forward(plan,reader,replace(policy,seeds=True))
        multi = probe.trajectory(a,cond['teacher_before'],seeds)
        for s in seeds:
            oracle = points if s==seed else reference.trajectory(a,cond['teacher_before'],(s,))
            for step in p.STEPS:
                for i in (0,2):
                    _difference(torch,multi[s,step][i],oracle[s,step][i],exact=True)
        return dict(ms=batch,serial_ms=single)
    policy.seeds = _trial(cuda,rows,'三种子 B=3',reserve,seed_test,workspace=.75) is not None
    return policy,dict(reference_ms=original_ms,tests=rows,case=_case(cube),policy=asdict(policy))


def _case(cube):
    return {k:cube[k] for k in ('language','family','block')}


def _downgrade(policy,component):
    if component=='stats' and policy.gpu_stats:
        return replace(policy,gpu_stats=False)
    if component=='seeds' and policy.seeds:
        return replace(policy,seeds=False)
    if component=='scalar' and policy.cached:
        return replace(policy,cached=False)
    if isinstance(component,int) and component in policy.batches and component>1:
        return replace(policy,batches=tuple(k for k in policy.batches if k!=component))
    if policy.batches!=(1,):
        return replace(policy,batches=(1,))
    if policy.seeds:
        return replace(policy,seeds=False)
    if policy.cached:
        return replace(policy,cached=False)
    if policy.gpu_stats:
        return replace(policy,gpu_stats=False)
    return None


def _attempt(engine,job,group,reserve):
    cuda = engine.torch.cuda
    cuda.synchronize()
    free = _free(cuda)+(cuda.memory_reserved()-cuda.memory_allocated())/GIB
    if free<reserve:
        raise Reject('当前可用显存低于预留线')
    start_bytes = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    body = kernel.evaluate(engine,job,group)
    base._validate(body,job)
    cuda.synchronize()
    peak = cuda.max_memory_allocated()
    if free-(peak-start_bytes)/GIB<reserve:
        raise Reject('本块的峰值分配越过预留线')
    return body,peak/GIB


def _execute(plan,pending,data,*,gain,reserve,tune,report,log):
    torch = plan.ctx.torch
    reader = base._readers(plan,True)
    model,doc = plan.study.best(p.d.PRIMARY)
    if any(doc[k]!=v for k,v in plan.spec['checkpoint'].items()):
        raise ValueError('加载期间 H2-E 检查点发生变化')
    active = Policy(gpu_stats=False)
    log['tuning'] = '仅复用轨迹'
    if tune:
        job = next((j for j in pending if j[-1]>=0),None)
        if job:
            group = base._prepare_group(plan,model,data,*job[1:3])
            started = time.monotonic()
            try:
                active,log['tuning'] = _tune(plan,reader,group,job[-1],gain,reserve)
            except torch.cuda.OutOfMemoryError:
                log['tuning'] = '测速时显存不足，仅复用轨迹'
            del group
            gd._release(torch)
            log['tuning_seconds'] = round(time.monotonic()-started,3)
    plan.ctx.record(report,log)
    print('当前执行配置：',asdict(active),'测速记录：',report,flush=True)
    engine = Forward(plan,reader,active)
    group,last = None,None
    for job in plan.ctx.tqdm(pending,desc='OPS-2 Fast · dit'):
        start = time.monotonic()
        if last!=job[1:3]:
            group = base._prepare_group(plan,model,data,*job[1:3])
            last = job[1:3]
        fallback = []
        while engine is not None:
            calls = engine.calls
            try:
                body,peak = _attempt(engine,job,group,reserve)
                body['fast'] = dict(run=report.stem,policy=asdict(active),calls=engine.calls-calls,peak_gib=peak)
                break
            except (RuntimeError,ValueError,TypeError,AttributeError,AssertionError,NotImplementedError) as exc:
                if _fatal(exc):
                    raise
                reason = f'{type(exc).__name__}: {str(exc)[:240]}'
                if isinstance(exc, ValueError) and 'OPS-1 锚点' in reason:
                    # 锚点比较发生在聚合后，先排除批量预测，再排除轨迹或统计路径。
                    component = None
                elif isinstance(exc,ValueError) and engine.component is None:
                    raise
                else:
                    component = engine.component
                fallback.append(dict(policy=asdict(active),component=component,reason=reason))
                active = _downgrade(active,component)
                engine = None
            gd._release(torch)
            if active is not None:
                engine = Forward(plan,reader,active)
            print(base._name(job),'未写入：',reason,'改用',asdict(active) if active else '原版',flush=True)
        else:
            body = base._evaluate(plan,job,group,reader)
            body['fast'] = dict(run=report.stem,policy='original')
        body['fast']['fallback'] = fallback
        body['seconds'] = round(time.monotonic()-start,2)
        base._save(plan,job,body)
        print('已保存',base._name(job),len(body['rows']),'条，',body['seconds'],'秒，DiT 调用',
              body['fast'].get('calls','原版'),flush=True)


def _export(plan,jobs):
    result = base._report(plan,jobs,True)
    parts,logs = [],{}
    for job in jobs:
        body = base._part(plan,job)
        info = body.get('fast')
        parts.append(dict(key=base._name(job),seconds=body['seconds'],engine=info or 'original'))
        if info and info['run'] not in logs:
            key = info['run']
            if not key.isdecimal():
                raise ValueError('执行记录编号不合法')
            logs[key] = gd._read(plan.root/'fast-execution'/(key+'.json'))
    archive = plan.root/'OPS-2-Fast-with-DiT.zip'
    import json
    def bundle(path):
        with ZipFile(result.archive) as src,ZipFile(path,'w',compression=ZIP_DEFLATED) as dest:
            for name in src.namelist():
                dest.writestr(name,src.read(name))
            dest.writestr('execution.json',json.dumps(dict(parts=parts,runs=logs),ensure_ascii=False,allow_nan=False))
    plan.ctx.atomic(archive,bundle)
    result.archive = archive
    print('含各分段执行与测速记录：',archive,flush=True)
    return result


def run(trial_h2,*,archive=None,local='/content/moss-ops-features',rebuild=False,
        tune=True,min_gain=.05,reserve_gib=6.):
    """继续原实验。只加速剩余 DiT 块；tune=False 只用官方前向和精确去重，不跑测速。"""
    _check()
    if not math.isfinite(reserve_gib) or reserve_gib<6 or not 0<=min_gain<1:
        raise ValueError('reserve_gib 至少为 6，min_gain 在 [0,1) 内')
    plan = base._plan(trial_h2,archive,local)
    base._bind_trajectory(plan)
    jobs = list(base._jobs(plan,True))
    pending = [j for j in jobs if base._part(plan,j) is None]
    print('OPS-2 Fast · 复用',len(jobs)-len(pending),'块；剩余 DiT',sum(j[0]=='dit' for j in pending),'块。',flush=True)
    if not pending:
        return _export(plan,jobs)
    ctx,torch = plan.ctx,plan.ctx.torch
    if ctx.DEVICE!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('需要原 Colab GPU 运行时')
    missing = [plan.inputs._path(k,s) for k,shards in plan.inputs.shards.items() for s in shards
               if not plan.inputs._path(k,s).is_file()]
    if missing and not rebuild:
        raise FileNotFoundError(f'缺少 {len(missing)} 个特征分片，首个 {missing[0]}；未自动重建')
    log = dict(version=VERSION,experiment=plan.root.name,limits=LIMITS,gain=min_gain,reserve_gib=reserve_gib,
               device=torch.cuda.get_device_name(),torch=str(torch.__version__),
               code={k.name:gd._digest(k) for k in (Path(__file__),Path(kernel.__file__))},
               remaining=[base._name(j) for j in pending])
    report = plan.root/'fast-execution'/f'{time.time_ns()}.json'
    with gd._stage(torch):
        data = plan.inputs.load()
    ref = [j for j in pending if j[0]=='refiner']
    if ref:
        with gd._stage(torch):
            base._execute(plan,ref,data,'refiner')
    dit = [j for j in pending if j[0]=='dit']
    if dit:
        with gd._stage(torch):
            _execute(plan,dit,data,gain=min_gain,reserve=reserve_gib,tune=tune,report=report,log=log)
    del data
    return _export(plan,jobs)
