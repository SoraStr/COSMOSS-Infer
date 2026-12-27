"""OPS-2.2 设备复测：同一份低精度权重提升为 FP32。保留官方逐层路径作为本机基准。"""
from __future__ import annotations

import math
import statistics
import time

import numpy as np

import moss_ops22 as ops


GIB = 2**30
STEPS = ops.design.PROBES
NAMES = ('energy','self_energy','dot','native_error','q2','err_SS','err_ST','err_TS','err_TT')


def _free(torch):
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]/GIB


def _required(dit):
    return sum(4*v.numel() if v.is_floating_point() else v.numel()*v.element_size()
               for tensors in (dit.parameters(),dit.buffers()) for v in tensors)/GIB


def _promote(dit):
    # 不 deepcopy 原始网络，不将正在使用的 BF16 模型原地提精度。临时开销至多一份 FP32 参数。
    params = {k:v.detach().float() for k,v in dit.named_parameters()}
    buffers = {k:(v.detach().float() if v.is_floating_point() else v.detach()) for k,v in dit.named_buffers()}
    return params,buffers


def _resident(torch,model,weights,x,t,h):
    y = torch.func.functional_call(model,weights,(x.float(),t,h.float()),strict=True).sample
    if y.dtype!=torch.float32:
        raise ValueError('常驻 FP32 输出精度错误')
    return y


def _ms(torch,work):
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.monotonic()
        work()
        torch.cuda.synchronize()
        times.append(1000*(time.monotonic()-start))
    return statistics.median(times)


def _test(torch,reader,weights,exp,states,case):
    """先比较同硬件逐层和常驻的单样本输出；即使通过，正式分段仍以本机逐层锚点复核。"""
    prior = ops.probe.prior
    cond = prior._conditions(exp.ctx,states,quantize=True)
    model = reader.dit
    x = reader.noises[case['seed']].clone()
    t = ops.gd._schedule(exp).timesteps[0]
    for h in (cond['teacher_before'],cond['reencode'],cond['ST']):
        expected = prior.forward32(torch,model,x,t,h)
        actual = _resident(torch,model,weights,x,t,h)
        if not torch.equal(expected,actual) or not bool(torch.isfinite(actual).all()):
            raise ValueError('三项首步校验中有输出与本机逐层 FP32 不同')
    if model.video_embedder.weight.dtype!=torch.bfloat16:
        raise RuntimeError('原始模型未恢复 BF16，停止测量')
    h = cond['ST']
    ref = _ms(torch,lambda:prior.forward32(torch,model,x,t,h))
    candidate = _ms(torch,lambda:_resident(torch,model,weights,x,t,h))
    return ref,candidate


def _reference(plan,reader,case,states):
    """同机独立重放 BF16 教师轨迹。在三个锚点计算单句原版 BF16 及逐层 FP32 四格。"""
    ctx,torch,dit = plan.ctx,plan.ctx.torch,reader.dit
    schedule = ops.gd._schedule(plan.exp)
    x = reader.noises[case['seed']].clone()
    prior = ops.probe.prior
    cond = prior._conditions(ctx,states,quantize=True)
    raw = prior._conditions(ctx,states,quantize=False)
    result = {}
    for step,t in enumerate(schedule.timesteps,1):
        source = dit(x,t,cond['teacher_before']).sample.float()
        if step in STEPS:
            bf = {k:prior._to_cpu(source if k=='teacher_before' else dit(x,t,h).sample) for k,h in cond.items()}
            result[case['id'],step,'bf16',1.] = ops.probe.geometry(bf)
            for mode,inputs in (('fp32_same',cond),('fp32_raw',raw)):
                y = {k:prior._to_cpu(prior.forward32(torch,dit,x,t,h)) for k,h in inputs.items()}
                result[case['id'],step,mode,1.] = ops.probe.geometry(y)
        if step<20:
            neg = dit(x,t,reader.neg,skip_layers=ops.gd.SETTINGS['skip_negative']).sample.float()
            x = schedule.step(neg+ops.gd.SETTINGS['cfg']*(source-neg),t,x,return_dict=False)[0]
    return result


def verify(body):
    local = body['local_reference']
    required = {(step,name) for step in STEPS for name in ('bf16','fp32_same','fp32_raw')}
    observed = {(r['step'],r['mode']):r for r in body['rows'] if r['level']==1 and (r['step'],r['mode']) in required}
    if len(local)!=len(required) or {(r['step'],r['mode']) for r in local}!=required or set(observed)!=required:
        raise ValueError('本机精度锚点不完整')
    for anchor in local:
        measured = observed[anchor['step'],anchor['mode']]
        for k in NAMES:
            if not math.isclose(measured[k],anchor[k],rel_tol=.002,abs_tol=1e-7):
                raise ValueError(f"本机 {anchor['mode']} 第 {anchor['step']} 步 {k} 超差")


class Engine:
    def __init__(self,plan,reader):
        self.plan,self.reader,self.torch = plan,reader,plan.ctx.torch
        self.weights = None
        self.reserve = plan.spec['reserve_gib']
        self.decision = None

    def _forward(self,torch,dit,x,t,h):
        return _resident(torch,dit,self.weights,x,t,h)

    def _release(self,reason):
        self.weights = None
        self.reader.forward32 = ops.probe.prior.forward32
        self.decision.update(path='layered',reason=reason)
        print('使用逐层 FP32：',reason,flush=True)

    def _choose(self,case,states):
        torch,reader = self.torch,self.reader
        ops.gd._release(torch)
        need,free = _required(reader.dit),_free(torch)
        self.decision = dict(path='layered',required_gib=need,free_gib=free,selection_case=case['id'])
        if self.plan.spec['fp32']=='layered':
            self._release('用户指定')
        elif free<need+self.reserve+3.:
            self._release(f'可用 {free:.2f} GiB，权重约 {need:.2f} GiB，预留 {self.reserve:.2f} GiB 外还需 3 GiB 工作空间')
        else:
            try:
                print(f'尝试常驻 FP32，权重约 {need:.2f} GiB，当前空闲 {free:.2f} GiB。',flush=True)
                self.weights = _promote(reader.dit)
                ref,actual = _test(torch,reader,self.weights,self.plan.exp,states,case)
                self.decision.update(layered_ms=ref,resident_ms=actual)
                if _free(torch)<self.reserve or actual>=.95*ref:
                    self._release('实测显存余量不足或耗时降幅小于 5%')
                else:
                    reader.forward32 = self._forward
                    self.decision.update(path='resident',reason='首步逐值一致，测速通过')
                    print(f'常驻 FP32 通过：逐层 {ref:.1f} ms，常驻 {actual:.1f} ms。',flush=True)
            except torch.cuda.OutOfMemoryError:
                self._release('常驻副本显存不足')
            except (ValueError,TypeError,NotImplementedError) as exc:
                self._release(f'常驻校验未通过：{exc}')
        ops.gd._release(torch)

    def measure(self,case,states):
        torch = self.torch
        start = time.monotonic()
        with ops.probe.prior.ieee(torch):
            if self.decision is None:
                self._choose(case,states)
            try:
                anchors = _reference(self.plan,self.reader,case,states)
            except torch.cuda.OutOfMemoryError:
                if self.weights is None:
                    raise
                self._release('本机独立参照显存不足')
                anchors = None
            if anchors is None:
                ops.gd._release(torch)
                anchors = _reference(self.plan,self.reader,case,states)
        self.plan.anchors = anchors
        for attempt in range(2):
            try:
                torch.cuda.reset_peak_memory_stats()
                body = ops.probe.trajectory(self.plan,case,states,self.reader)
                body['local_reference'] = [dict(step=step,mode=mode,**{k:g[k] for k in NAMES})
                                           for (_,step,mode,_),g in anchors.items()]
                verify(body)
                free = _free(torch)+(torch.cuda.memory_reserved()-torch.cuda.memory_allocated())/GIB
                if self.weights is not None and free<self.reserve:
                    raise torch.cuda.OutOfMemoryError('量测完成后显存低于预留线')
                body['execution'] = dict(self.decision,peak_gib=torch.cuda.max_memory_allocated()/GIB,
                                         free_gib_after=free,wall_s=time.monotonic()-start)
                return body
            except (torch.cuda.OutOfMemoryError,ValueError,FloatingPointError) as exc:
                if self.weights is None or attempt:
                    raise
                self._release('当前分段未写入，撤销常驻后重算：'+str(exc)[:180])
            ops.gd._release(torch)

    def close(self):
        # 断开 reader 与绑定方法的环，下一次调用只恢复已完成的结果块。
        self.reader.forward32 = ops.probe.prior.forward32
        self.weights = None
