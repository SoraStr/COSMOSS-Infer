"""OPS-2.3：每个源只推进两条固定轨迹；角点、位宽和层抽样均不改变调度器。"""
from __future__ import annotations

from contextlib import contextmanager
from collections import Counter
import time

import numpy as np

import moss_ops22_blackwell as bw
import moss_ops23_design as d
from moss_ops23_math import Geometry,as_arrays,round_bits,validate_arrays


SAMPLED = 8192
LAYER_MODES = ('bf16','fp16')


@contextmanager
def _hooks(torch,model,ids,trace,bits):
    handles = []
    def apply(module,args,value):
        if bits is not None:
            value = round_bits(torch,value,bits)
        if trace is not None:
            # 只抽取 1024 个图像 Token 的固定通道坐标，绝不将变长文本打平混入。
            trace.append(value[0,:1024].reshape(-1).index_select(0,ids).float())
        return value
    try:
        for layer in model.layers:
            handles.append(layer.register_forward_hook(apply))
        yield
        if trace is not None and len(trace)!=42:
            raise ValueError('未完整读出 42 个图像块')
    finally:
        for h in handles:
            h.remove()


class Evaluator:
    def __init__(self,plan,reader):
        self.plan,self.reader,self.torch = plan,reader,plan.ctx.torch
        self.geo = Geometry(self.torch,plan.ctx.DEVICE)
        self.engine = bw.memory.Engine(plan,reader)
        self.calls = Counter()
        self.idxs = self.torch.randperm(1024*3072,generator=self.torch.Generator(device='cpu').manual_seed(23031))[:SAMPLED].to(plan.ctx.DEVICE)
        self.checked = False
        self.hook_status = {}

    def start(self,cond):
        # 沿用旧版 3 条输入的常驻/分层精度比较，不复用正式测量的噪声。
        states = {k:cond[i][0].float().cpu().numpy() for i,k in enumerate(('teacher_before','reencode','ST'))}
        with bw.ops.probe.prior.ieee(self.torch):
            self.engine._choose({'id':'ops23-preflight','seed':42},states)
        return self.engine.decision

    def predict(self,x,t,cond,mode,*,capture=False,bits=None):
        torch,model = self.torch,self.reader.dit
        trace = [] if capture else None
        self.calls[mode if bits is None else f'block{bits}'] += 1
        def compute():
            if mode=='bf16':
                return model(x,t,cond).sample.float()
            if mode=='fp16':
                return bw.ops.probe.mixed_forward(torch,model,x,t,cond,'fp16').float()
            if mode!='fp32':
                raise ValueError('未知模型计算路径')
            return self.reader.forward32(torch,model,x,t,cond)
        if capture or bits is not None:
            with _hooks(torch,model,self.idxs,trace,bits):
                y = compute()
        else:
            y = compute()
        return y.flatten(),torch.stack(trace) if capture else None

    def matrix(self,x,t,conds,mode,*,trace=False,bits=None):
        torch = self.torch
        results,features = [],[]
        for cond in conds:
            y,layers = self.predict(x,t,cond,mode,capture=trace,bits=bits)
            results.append(y)
            if trace:
                features.append(layers)
        signal = torch.stack(results)
        intermediates = torch.stack(features,1) if trace else None
        if not torch.isfinite(signal).all().item() or (trace and not torch.isfinite(intermediates).all().item()):
            if mode=='fp16':
                return None,None
            raise FloatingPointError(f'非有限读出：{mode} bits={bits}')
        return signal,intermediates

    def sample(self,x,t,conds,trace,source):
        torch = self.torch
        ref,layers = self.matrix(x,t,conds,'fp32',trace=trace)
        records,errors,layer_records = {},{},[]
        for mode in d.methods(trace):
            if mode.startswith('out'):
                y = round_bits(torch,ref,int(mode[3:]))
            elif mode.startswith('block'):
                y,_ = self.matrix(x,t,conds,'fp32',bits=int(mode[5:]))
            else:
                y,h = self.matrix(x,t,conds,mode,trace=trace)
                if y is None:
                    if trace:
                        # 允许 FP16 失效，保留其他精度，但不能将失败向量作为零误差。
                        layer_records.append(None)
                    records[mode] = None
                    continue
                if mode=='bf16' and not torch.equal(y[0],source.flatten()):
                    raise ValueError('重放首角点未复现官方教师速度，停止当前分段')
                if trace:
                    err = h.double()-layers.double()
                    g = err@err.transpose(1,2)/SAMPLED
                    means = err.mean(-1)
                    # 相邻层同一残差流坐标的误差内积。首层没有前驱，单独置零且不参与相关性汇总。
                    lag = torch.zeros_like(means)
                    lag[1:] = (err[1:]*err[:-1]).mean(-1)
                    re = layers.double()
                    layer_records.append(dict(layer_gram=g,layer_ref=re@re.transpose(1,2)/SAMPLED,
                                              layer_lag=lag,layer_mean=means))
                    del h,err,re
            record,err = self.geo.record(ref,y)
            if mode in LAYER_MODES:
                errors[mode] = err
            records[mode] = record
            del err,y
        arr = as_arrays(records,self.geo)
        if trace:
            valid = [r is not None for r in layer_records]
            if not valid[0]:
                raise ValueError('BF16 层读出缺失')
            if not valid[1]:
                layer_records[1] = {k:torch.zeros_like(v) for k,v in layer_records[0].items()}
            arr.update(self.geo.collect(layer_records))
            arr['layer_valid'] = np.asarray(valid)
        validate_arrays(arr,trace)
        return arr,errors,ref[0].clone()

    def amplitude(self,x,t,source,direction,reference):
        """校准只看 FP32，不读取低精度误差。实际施加的是 BF16 端点，保留名义与实际幅度。"""
        torch = self.torch
        base = {name:self.predict(x,t,source,name)[0] for name in LAYER_MODES}
        tested = {}
        def target(alpha):
            edited = (source.float()+direction*alpha).bfloat16()
            v = (self.predict(x,t,edited,'fp32')[0].double()-reference.double())
            rms = float(v.square().mean().sqrt().item())
            if not np.isfinite(rms):
                raise FloatingPointError('幅度标定获得非有限教师响应')
            tested[alpha] = (rms,edited,v)
            return rms
        levels = d.levels()
        for a in levels:
            target(a)
        # 不假设全程单调。在首个向上穿越区间局部二分，并记录所有试探，不在界外外推。
        grid = (0.,*levels)
        for lo,hi in zip(grid,grid[1:]):
            if (not lo or tested[lo][0]<d.TARGET) and tested[hi][0]>=d.TARGET:
                for _ in range(8):
                    if abs(min((v[0] for v in tested.values()),key=lambda v:abs(v-d.TARGET))-d.TARGET)<=d.TOLERANCE*d.TARGET:
                        break
                    mid = (lo+hi)/2
                    if target(mid)<d.TARGET:
                        lo = mid
                    else:
                        hi = mid
                break
        choice = min(tested,key=lambda a:abs(tested[a][0]-d.TARGET))
        rows = []
        for a,(rms,h,v) in sorted(tested.items()):
            entry = dict(alpha=a,signal_rms=rms,grid=a in levels,chosen=a==choice,
                         matched=bool(a==choice and abs(rms-d.TARGET)<=d.TARGET*d.TOLERANCE),
                         input_rms=float((h.float()-source.float()).double().square().mean().sqrt().item()))
            if a in levels or a==choice:
                for mode in LAYER_MODES:
                    y = self.predict(x,t,h,mode)[0].double()-base[mode].double()
                    rms_err = float((y-v).square().mean().sqrt().item())
                    if not np.isfinite(rms_err) and mode!='fp16':
                        raise FloatingPointError('幅度扫描 BF16 结果非有限')
                    entry[mode+'_error_rms'] = rms_err if np.isfinite(rms_err) else None
            rows.append(entry)
        return rows

    def _fallback(self,reason):
        self.engine._release(reason)
        self.checked = False
        bw.gd._release(self.torch)

    def measure(self,job,teacher,student,direction):
        """只有常驻路径显存不足时才撤销副本，整个双种子段只重试一次。"""
        torch = self.torch
        try:
            data,meta = self.trajectory(job,teacher,student,direction)
            free = bw.memory._free(torch)+(torch.cuda.memory_reserved()-torch.cuda.memory_allocated())/2**30
            if self.engine.weights is None or free>=self.engine.reserve:
                return data,meta
            del data,meta
        except torch.cuda.OutOfMemoryError:
            if self.engine.weights is None:
                raise
        self._fallback('常驻 FP32 显存不足，改用逐层路径重算当前段')
        return self.trajectory(job,teacher,student,direction)

    def trajectory(self,job,teacher,student,direction):
        torch = self.torch
        start = time.monotonic()
        self.calls.clear()
        if self.engine.decision is None:
            self.start(teacher)
        if not self.checked:
            self._check_hook(teacher[0])
            self.checked = True
        torch.cuda.reset_peak_memory_stats()
        schedules = [bw.gd._schedule(self.plan.exp) for _ in d.SEEDS[job['split']]]
        xs = [self.reader.noises[s].clone() for s in d.SEEDS[job['split']]]
        tensors,amplitudes = {},[]
        with bw.ops.probe.prior.ieee(torch):
            for step,t in enumerate(schedules[0].timesteps,1):
                if step in d.STEPS:
                    print(f"  {job['id']} · 第 {step}/20 步，双种子教师和 H2-E 读出",flush=True)
                pair = {}
                for i,(x,sch) in enumerate(zip(xs,schedules,strict=True)):
                    src = self.reader.dit(x,t,teacher[0]).sample.float()
                    self.calls['teacher_source'] += 1
                    if step in d.STEPS:
                        for arm,conds in (('teacher',teacher),('student',student)):
                            # 学生的首角点另行核对；所有模型共用教师源的同一个 x_t。
                            check = src
                            if arm=='student':
                                check = self.reader.dit(x,t,conds[0]).sample.float()
                                self.calls['student_check'] += 1
                            deep = job['deep'] and i==0 and arm=='teacher'
                            arr,err,ref = self.sample(x,t,conds,deep,check)
                            tensors.update({f'{arm}_{i}_{step}_{k}':v for k,v in arr.items()})
                            if i==0:
                                pair[arm] = err
                            else:
                                for mode in LAYER_MODES:
                                    if mode in pair[arm] and mode in err:
                                        diff = err[mode]-pair[arm][mode]
                                        tensors[f'{arm}_paired_{step}_{mode}'] = (self.geo.gram(diff)*.5).cpu().numpy()
                            if arm=='teacher':
                                amplitudes.extend(dict(seed=d.SEEDS[job['split']][i],step=step,**q)
                                                  for q in self.amplitude(x,t,teacher[0],direction,ref))
                            del arr,err,ref
                    if step<20:
                        neg = self.reader.dit(x,t,self.reader.neg,skip_layers=bw.gd.SETTINGS['skip_negative']).sample.float()
                        self.calls['negative'] += 1
                        cfg = neg+bw.gd.SETTINGS['cfg']*(src-neg)
                        xs[i] = sch.step(cfg,t,x,return_dict=False)[0]
        torch.cuda.synchronize()
        return tensors,dict(amplitudes=amplitudes,calls=dict(self.calls),path=self.engine.decision.copy(),
                            hook_status=self.hook_status.copy(),
                            seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)

    def _check_hook(self,h):
        torch = self.torch
        x = self.reader.noises[d.SEEDS['cal'][0]]
        t = bw.gd._schedule(self.plan.exp).timesteps[0]
        with bw.ops.probe.prior.ieee(torch):
            for mode in ('bf16','fp32','fp16'):
                y,_ = self.predict(x,t,h,mode)
                v,z = self.predict(x,t,h,mode,capture=True)
                finite = bool(torch.isfinite(v).all() and torch.isfinite(z).all())
                if mode=='fp16' and not finite:
                    self.hook_status[mode] = 'nonfinite'
                    continue
                if not finite or not torch.equal(y,v):
                    raise ValueError('逐层采样改变了输出或产生非有限值：'+mode)
                self.hook_status[mode] = 'ok'
            raw,_ = self.predict(x,t,h,'fp32')
            changed,_ = self.predict(x,t,h,'fp32',bits=7)
            repeat,_ = self.predict(x,t,h,'fp32')
            if not torch.isfinite(changed).all() or torch.equal(raw,changed) or not torch.equal(raw,repeat):
                raise ValueError('内部舍入未生效或 hook 未完全移除')

    def close(self):
        self.engine.close()
