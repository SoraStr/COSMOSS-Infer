"""H2 可选加速：保留原脚本、实验签名、学习率、样本顺序及选模标准。

原训练单元退出后，在同一个 Colab 内运行：
    import moss_h2_fast as fast
    report = fast.train(trial_h2, epochs=20)
    images = trial_h2.evaluate(swap_study, joint_results)

不并发启动第二个训练器。测试用临时模型，不更新存档；正式更新仍写原 resume.pt，
每轮记录 engine，详细数值检查与测速另存 fast-execution/。不启用自动混精或稀疏监督。
"""
from __future__ import annotations

from collections import defaultdict
from copy import copy
from pathlib import Path
from statistics import median
import json
import math
import time

import moss_downstream as gd
import moss_h2_batch as kernel
import moss_h2_train as train_ref


VERSION = 'h2-fast-v3'
# 针对已发布的六组训练器。代码版本不一致时须重新审核批处理等价性。
REFERENCE = {
    'moss_h2_train.py': '2708e195ca4a3ea9dcb9afe6ba5dce27dd32db2ac4b634d54fc7962dd99a7b27',
    'moss_h2.py': '20615337aeadb3a46e2ff7fa46647611cab41540b67fe53fc9a4e63f95d7d0c1',
    'moss_h2_cache.py': '729e3b604e8354adb240174b246077080c90e156c6e305011e44fdbb4ad1f3d5',
    'moss_h2_response.py': 'c16d5f879cb0ad2383929245233aa318073f22210de186f3d469346642aea21d',
}
LIMITS = dict(raw=2e-4, refined=.01, loss=.002, response=.02, grad=.02, cosine=.9995)


class Mismatch(ValueError):
    """仅表示快速路径的数值校验失败。"""


def _check(study):
    study._check()
    if (study.cfg['code'] != REFERENCE or any(gd._digest(Path(m.__file__)) != REFERENCE[Path(m.__file__).name]
            for m in (train_ref, train_ref.h2, train_ref.cache, train_ref.response))):
        raise ValueError('原训练器与本次校验的 H2 版本不同，未修改任何检查点')
    if study.ctx.DEVICE != 'cuda' or not study.ctx.torch.cuda.is_available():
        raise RuntimeError('需要原 Colab CUDA 会话')
    if not (study.root/'gradient.json').is_file() or gd._read(study.root/'gradient.json')['config'] != study.root.name:
        raise ValueError('请在原 H2 训练器已完成真实梯度自检的会话中续跑')


def _reference(model, ctx, bank, groups, refine, *, compare=False):
    """原版的逐组反向。仅在数值核对时捕获中间值，不干预训练器或全局模块。"""
    torch = ctx.torch
    raw, refined, stats = [], [], []
    def observe(module, inputs, result):
        raw.append(result.detach())
    def observed_refine(x):
        y = refine(x)
        refined.append(y.detach())
        return y
    handle = model.register_forward_hook(observe) if compare else None
    try:
        for ids in groups:
            result = train_ref.response.group_loss(model,ctx,bank,ids,observed_refine if compare else refine)
            (result.loss/len(groups)).backward()
            if compare:
                stats.append(torch.cat((result.loss.detach().reshape(1),result.terms)))
    finally:
        if handle is not None:
            handle.remove()
    if compare:
        return raw, refined, torch.stack(stats)


def _error(torch, x, y):
    # 矩阵的最后一维为通道。每个位置单独检查，避免平均值掩盖局部偏差。
    x, y = x.detach().float(), y.detach().float()
    if x.shape != y.shape:
        raise Mismatch(f'输出形状不符：{x.shape} 和 {y.shape}')
    return ((x-y).norm(dim=-1)/y.norm(dim=-1).clamp_min(1e-6)).max()


def _parity(study, model, bank, fixed, groups, refine, mode):
    ctx, torch = study.ctx, study.ctx.torch
    model.train()
    model.zero_grad(set_to_none=True)
    raw, features, old = _reference(model,ctx,bank,groups,refine,compare=True)
    params = train_ref._parameters(model)
    grads = {k:p.grad.detach().clone() for k,p in params.items() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    result = kernel.batch(model,ctx,bank,fixed,groups,refine,mode=mode,inspect=True)
    result.loss.backward()
    ids = [i for group in groups for i in group]
    if len(raw)!=len(ids) or len(features)!=len(result.refined):
        raise Mismatch('实际前向次数与句子数不同')
    if set(grads) != {k for k,p in params.items() if p.grad is not None} or set(grads)!=set(params):
        raise Mismatch('可训练参数的梯度缺失')
    def worst(a,b):
        return torch.stack([_error(torch,a[i],y) for i,y in zip(ids,b,strict=True)]).max() if b else old.new_zeros(())
    new = torch.cat((result.losses[:,None],result.terms),dim=1)
    change = (new-old).abs()/old.abs().clamp_min(1e-4)
    err = torch.stack((worst(result.raw,raw),worst(result.refined,features),change[:,:4].max(),
                       change[:,4].max(),change[:,5].max())).tolist()
    report = dict(zip(('raw','refined','loss','first','second'),err,strict=True))
    stats = []
    for key,ref in grads.items():
        x, y = params[key].grad.detach().float().flatten(),ref.float().flatten()
        nx, ny = x.norm(),y.norm()
        diff = (x-y).norm()/ny.clamp_min(1e-7)
        cosine = torch.where((nx<1e-7)&(ny<1e-7),nx.new_ones(()),
                             (x@y)/(nx*ny).clamp_min(1e-30))
        stats.append(torch.stack((diff,cosine)))
    report['parameters'] = {k:dict(relative_l2=d,cosine=c) for k,(d,c) in
                            zip(grads,torch.stack(stats).tolist(),strict=True)}
    report['grad'] = max(v['relative_l2'] for v in report['parameters'].values())
    report['cosine'] = min(v['cosine'] for v in report['parameters'].values())
    model.zero_grad(set_to_none=True)
    return report


def _accept(report, arm):
    """非有限值总是阻断。C/D/E 的二阶值仅记录，不参与损失、梯度或选模。"""
    for k in ('raw','refined','loss','first','second','grad','cosine'):
        v = report[k]
        if not math.isfinite(v):
            raise Mismatch(f'{k} 非有限')
        if k == 'second' and arm in ('H2-C','H2-D','H2-E'):
            continue
        bound = LIMITS['response' if k in ('first','second') else k]
        failed = v < bound if k == 'cosine' else v > bound
        if failed:
            raise Mismatch(f'{k}={v:.6g} 未通过门槛 {bound}')
    if any(not math.isfinite(x) for row in report['parameters'].values() for x in row.values()):
        raise Mismatch('参数梯度非有限')


def _shapes(study, bank, epoch_no, samples):
    size = study.cfg['accumulate']
    batches = list(train_ref._batches(study.cache.groups['train'],study.cfg['seed']+epoch_no,size))
    if not batches:
        raise ValueError('空训练集')
    def volume(batch):
        return sum(bank.slices[i].stop-bank.slices[i].start for g in batch for i in g)
    def repeats(batch):
        return max(len(ids) for _,ids in kernel._buckets(bank,batch))
    ordered = sorted(batches,key=volume)
    # 这些是真实更新单元，包含短对、长四元组和同长度合并最多的一批。
    check = [ordered[0],ordered[-1],max(batches,key=repeats)]
    for count in (2,4):
        if not any(len(g)==count for batch in check for g in batch):
            check.append(next(b for b in batches if any(len(g)==count for g in b)))
    bench = [ordered[int((k+.5)*len(ordered)/samples)] for k in range(samples)]
    return check, bench, len(batches)


def _trial_model(study, arm, state, bank, groups, refine):
    model, _ = train_ref._new_model(study,arm)
    if state is not None:
        train_ref._restore(model,state['model'])
    else:
        # 新组零初始化时前级梯度全零。仅在一次性副本上做一步，检查所有可训练层。
        torch = study.ctx.torch
        optimizer = torch.optim.AdamW(train_ref._parameters(model).values(),lr=study.cfg['lr'])
        _reference(model,study.ctx,bank,groups,refine)
        torch.nn.utils.clip_grad_norm_(list(train_ref._parameters(model).values()),1.,error_if_nonfinite=True)
        optimizer.step()
    model.zero_grad(set_to_none=True)
    return model


def _dev_check(study, model, bank, fixed, refine, mode):
    # 相同的评测窗口既要验证误差，也要覆盖比训练更大的长度桶。
    torch = study.ctx.torch
    groups = study.cache.groups['dev']
    windows = list(kernel.windows(bank,groups))
    chosen = [max(windows,key=lambda b:max(len(ids) for _,ids in kernel._buckets(bank,b))),
              max(windows,key=lambda b:max(bank.slices[i].stop-bank.slices[i].start for g in b for i in g))]
    model.eval()
    scoring = 'batch'
    with torch.no_grad():
        for window in chosen:
            out = kernel.batch(model,study.ctx,bank,fixed,window,refine,mode=mode,evaluate=True)
            old = [train_ref.response.group_loss(model,study.ctx,bank,g,refine,evaluate=True) for g in window]
            reference = torch.stack([r.terms for r in old])
            if not (torch.isfinite(out.terms).all() and torch.isfinite(reference).all() and
                    torch.allclose(out.metrics,torch.cat([r.metrics for r in old]),atol=1e-5,rtol=1e-4) and
                    torch.allclose(out.terms[:,:4],reference[:,:4],atol=2e-6,rtol=LIMITS['response'])):
                raise Mismatch('开发集窗口的局部指标或一阶响应误差不符')
            if not torch.allclose(out.terms[:,4],reference[:,4],atol=2e-6,rtol=LIMITS['response']):
                if model.arm not in ('H2-C','H2-D','H2-E'):
                    raise Mismatch('开发集二阶响应误差不符')
                # 开发集仍报告二阶响应，不能用超差的批量值替代参考值。
                scoring = 'original'
    return scoring


def _measure(study, model, bank, fixed, refine, batches, mode):
    """同一副本、同一输入。测前反向和裁剪，不执行 AdamW.step，不写入训练状态。"""
    ctx, torch = study.ctx, study.ctx.torch
    model.train()
    params = list(train_ref._parameters(model).values())
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for groups in batches:
        model.zero_grad(set_to_none=True)
        if mode=='original':
            _reference(model,ctx,bank,groups,refine)
        else:
            kernel.batch(model,ctx,bank,fixed,groups,refine,mode=mode).loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    model.zero_grad(set_to_none=True)
    return 1000*elapsed/len(batches), torch.cuda.max_memory_allocated()/kernel.GIB


def _choose(study, arm, state, bank, fixed, refine, samples, min_gain):
    done = len(state['history']) if state else 0
    print(f"{arm} 从第 {done} 轮断点检查加速路径，E1：{'按批计算' if fixed is None else '显存缓存'}",flush=True)
    checks, bench, updates = _shapes(study,bank,done,samples)
    model = _trial_model(study,arm,state,bank,checks[1],refine)
    torch = study.ctx.torch
    report = dict(selected='original',from_epoch=done+1,limits=LIMITS,min_gain=min_gain,updates=updates,
                  sampled_updates=len(bench),timing='forward + backward + clipping only',candidates={})
    for mode in ('batch','serial_refiner'):
        info = dict(parity=[])
        report['candidates'][mode] = info
        try:
            for groups in checks:
                result = _parity(study,model,bank,fixed,groups,refine,mode)
                info['parity'].append(result)
                _accept(result,arm)
            scoring = _dev_check(study,model,bank,fixed,refine,mode)
            info['max_second'] = max(row['second'] for row in info['parity'])
            info['second_in_loss'] = arm == 'H2-F'
            if arm in ('H2-C','H2-D','H2-E') and info['max_second'] > LIMITS['response']:
                scoring = 'original'
            info['scoring'] = scoring
            timings = defaultdict(list)
            peaks = []
            for name in ('original',mode,mode,'original'):
                ms, peak = _measure(study,model,bank,fixed,refine,bench,name)
                timings[name].append(ms)
                peaks.append(peak)
            ref, fast = median(timings['original']),median(timings[mode])
            gain = 1-fast/ref
            info.update(reference_ms=ref,fast_ms=fast,gain=gain,peak_gib=max(peaks),
                        reference_peak_gib=max(peaks[0],peaks[3]),fast_peak_gib=max(peaks[1:3]),
                        projected_train_seconds=fast*updates/1000)
            if gain >= min_gain:
                report['selected'] = mode
                report['scoring'] = scoring
                if scoring == 'original':
                    print(f'{arm} 二阶仅诊断，训练检查最大偏差 {info["max_second"]:.3%}，开发集按原版逐句评测。',flush=True)
                print(f'{arm} {mode} 校验通过，每次更新前反向 {ref:.1f} → {fast:.1f} ms，'
                      f'快速路径峰值 {info["fast_peak_gib"]:.2f} GiB',flush=True)
                break
            info['reason'] = f'实测降幅 {gain:.1%} 低于 {min_gain:.1%}'
        except torch.cuda.OutOfMemoryError:
            # 让外层释放整个预缓存和校验副本，再以按批路径从相同断点重新检查。
            raise
        except (RuntimeError,ValueError,AssertionError,TypeError) as exc:
            # 绝不带着失败副本继续训练；第二候选仍按原版逐句运行 Refiner。
            info['reason'] = f'{type(exc).__name__}: {str(exc)[:300]}'
        print(f"{arm} 不采用 {mode}：{info['reason']}",flush=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    if report['selected'] == 'original':
        report['reason'] = '；'.join(f"{k}: {v['reason']}" for k,v in report['candidates'].items())
    return report


def _finite_report(data):
    # 失败报告中的 NaN、Inf 必须能写进严格 JSON，但绝不能通过校验。
    if isinstance(data,dict):
        return {k:_finite_report(v) for k,v in data.items()}
    if isinstance(data,list):
        return [_finite_report(v) for v in data]
    return str(data) if isinstance(data,float) and not math.isfinite(data) else data


class _Runner(train_ref.Study):
    """独立运行器；原 Study 和模块函数不被替换。原来的 train/evaluate 仍可直接使用。"""
    def __init__(self, study, samples, min_gain, reserve_gib, benchmark_only):
        self.__dict__.update(vars(study))
        self.samples, self.min_gain, self.reserve_gib = samples,min_gain,reserve_gib
        self.benchmark_only = benchmark_only
        self.decisions = {}
        self.execution = dict(version=VERSION,training=self.root.name,
                              implementation=gd._digest(Path(__file__)),kernel=gd._digest(Path(kernel.__file__)),
                              reserve_gib=reserve_gib)
        self.log = self.root/'fast-execution'/f'{time.time_ns()}-{self.ctx.signature(self.execution)}'

    def _accelerated(self,arm,bank,refine,epochs,state,fixed,decision):
        # 除了运行内核及记录引擎名称，沿用 H2 原始优化器、选择准则、权重和断点格式。
        torch = self.ctx.torch
        mode = decision['selected']
        model, params = train_ref._new_model(self,arm)
        optimizer = torch.optim.AdamW(train_ref._parameters(model).values(),lr=self.cfg['lr'])
        if state is None:
            state = dict(config=self.root.name,arm=arm,params=params,history=[],best_epoch=0)
        else:
            train_ref._restore(model,state.pop('model'))
            optimizer.load_state_dict(state.pop('optimizer'))
        history = state['history']
        for idx in range(len(history),epochs):
            start = time.monotonic()
            losses = kernel.epoch(self,model,optimizer,bank,refine,idx,fixed,mode)
            if decision['scoring'] == 'original':
                scores = train_ref._score(self,model,bank,refine)
            else:
                scores = kernel.score(self,model,bank,refine,fixed,mode)
            rec = dict(epoch=idx+1,train=losses,dev=scores,seconds=round(time.monotonic()-start,2),
                       engine=mode,scoring=decision['scoring'],e1=decision['e1'],execution=self.log.name)
            json.dumps(rec,allow_nan=False)
            metric = scores['all']['token_rmse']
            if not history or metric < history[state['best_epoch']-1]['dev']['all']['token_rmse']:
                state.update(best_epoch=idx+1,best_weights=train_ref._snapshot(model))
            history.append(rec)
            payload = dict(state,model=train_ref._snapshot(model),optimizer=optimizer.state_dict())
            self.ctx.atomic(self.root/arm/'resume.pt',lambda p:torch.save(payload,p))
            print(f"{arm} {idx+1}/{epochs} [{mode}] loss={losses['loss']:.5f} dev={metric:.5f} "
                  f"edit={scores['all']['local_rmse']:.5f} best={state['best_epoch']} {rec['seconds']:.1f}s",flush=True)
        return self._publish(arm,state)

    def _execute(self, pending, epochs, reports):
        self.cache.extract()
        refine = kernel.Refiner(self.run_h1.exp)
        torch = self.ctx.torch
        gd._release(torch)
        bank = self.cache.bank(refine)
        # 原 _validation 会写 gradient.json。只给它独立的输出目录，不替换原训练器的方法或记录。
        check = copy(self)
        check.root = self.log/self.root.name
        train_ref._validation(check,bank,refine)
        if train_ref.BASE not in reports and not self.benchmark_only:
            baseline, _ = train_ref._new_model(self,train_ref.BASE)
            reports[train_ref.BASE] = dict(arm=train_ref.BASE,config=self.root.name,params=0,
                                           weights=self.cfg['base_digest'],completed=0,best_epoch=0,
                                           scores=train_ref._score(self,baseline,bank,refine))
            self.ctx.record(self.root/train_ref.BASE/'dev.json',reports[train_ref.BASE])
            del baseline
        # 先清掉自检的临时分配，再读驱动可用显存，避免把 PyTorch 保留块算成在用张量。
        gd._release(torch)
        free, total = torch.cuda.mem_get_info()
        memory = dict(free_gib=free/kernel.GIB,total_gib=total/kernel.GIB,
                      allocated_gib=torch.cuda.memory_allocated()/kernel.GIB,
                      reserved_gib=torch.cuda.memory_reserved()/kernel.GIB,
                      minimum_cache_gib=len(bank.liquid)*(train_ref.h2.OUT+train_ref.h2.DIM)*4/kernel.GIB)
        print('执行报告：',self.log,flush=True)
        fixed = None
        if self.precompute:
            base, _ = self.run_h1._best()
            try:
                fixed = kernel.freeze(self,bank,base,self.reserve_gib)
                cache_reason = '自动选择' if fixed is not None else '全量缓存超出可用预算'
            except torch.cuda.OutOfMemoryError:
                cache_reason = '分配全量缓存时显存不足'
            finally:
                del base
            gd._release(torch)
        else:
            cache_reason = '用户指定不预存 E1'
        if fixed is None:
            print(f'{cache_reason}，使用按批 E1 继续校验，不跳过测速。',flush=True)
        for arm in pending:
            state = self._resume(arm,epochs)
            if state and 'completed' in state:
                reports[arm] = state
                continue
            while True:
                try:
                    decision = _choose(self,arm,state,bank,fixed,refine,self.samples,self.min_gain)
                    break
                except torch.cuda.OutOfMemoryError:
                    if fixed is None:
                        decision = dict(selected='original',reason='按批 E1 校验时显存不足')
                        break
                    fixed = None
                    cache_reason = '带缓存校验时显存不足，释放缓存后改为按批 E1'
                    print(arm,cache_reason,flush=True)
                gd._release(torch)
            gd._release(torch)
            decision.update(self.execution,arm=arm,e1='on_demand' if fixed is None else 'cached',
                            cache_reason=cache_reason,memory=memory,resumed_epochs=len(state['history']) if state else 0,
                            benchmark_only=self.benchmark_only,device=torch.cuda.get_device_name())
            decision = _finite_report(decision)
            self.ctx.record(self.log/f'{arm}.json',decision)
            self.decisions[arm] = decision
            if self.benchmark_only:
                continue
            if decision['selected']=='original':
                print(f"{arm} 保持原始逐组执行：{decision['reason']}。不改变目标轮数。",flush=True)
                reports[arm] = super()._fit(arm,bank,refine,epochs,state)
            else:
                reports[arm] = self._accelerated(arm,bank,refine,epochs,state,fixed,decision)


def train(study, epochs=20, *, arms=train_ref.ARMS, samples=16, min_gain=.05, reserve_gib=6., benchmark_only=False, precompute=True):
    """原训练单元已退出时调用。自动跳过完成组；每组校验和测速均通过才启用批处理。"""
    _check(study)
    if (type(samples) is not int or samples < 4 or not 0 < min_gain < 1 or
            not math.isfinite(reserve_gib) or reserve_gib < 1 or type(epochs) is not int or epochs < 1):
        raise ValueError('samples 至少 4，min_gain 在 0 到 1 之间，reserve_gib 至少 1，epochs 为正整数')
    arms = train_ref._checked_arms(arms)
    runner = _Runner(study,samples,min_gain,reserve_gib,benchmark_only)
    runner.precompute = precompute
    if benchmark_only:
        pending = []
        for arm in arms:
            path = study.root/arm/'resume.pt'
            if path.is_file():
                saved = study.ctx.torch.load(path,map_location='cpu',weights_only=True)
                if len(saved['history']) >= epochs:
                    continue
            elif (study.root/arm/'dev.json').is_file():
                continue
            pending.append(arm)
        if pending:
            try:
                runner._execute(pending,epochs,{})
            finally:
                gd._release(study.ctx.torch)
        return runner.decisions
    return runner.train(epochs=epochs,arms=arms)
