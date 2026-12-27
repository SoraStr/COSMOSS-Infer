"""OPS-2.2：所有条件使用同一个教师源 x_t。每次只在 GPU 上临时提升一个模块。"""
from __future__ import annotations

from collections import Counter
import time

import numpy as np

import moss_ops22_design as design
from moss_ops21 import gd, probe as prior
from moss_ops21_math import BASE, CORNERS, geometry, inner, inputs


def _half(torch, module, *args):
    # functional_call 不改原模型；替换所有浮点参数和 buffer，不量化整数索引。
    def cast(items):
        return {k:(v.to(torch.float16) if v.is_floating_point() else v) for k,v in items}
    return torch.func.functional_call(module,(cast(module.named_parameters()),cast(module.named_buffers())),
                                      args,strict=True)


def mixed_forward(torch, model, x, t, condition, mode):
    """固定官方单样本前向，BF16 重写等价性用作分区试验的阳性对照。"""
    if (len(x)!=1 or len(condition)!=1 or len(model.layers)!=42 or
            gd.PIPELINE_SHA256!='1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31'):
        raise ValueError('OPS-2.2 的分区实现只接受固定版本的单样本 MOSS DiT')
    if mode not in (*design.LIFT,'fp16','native_check'):
        raise ValueError('未知精度路径')
    h,w = x.shape[-2:]
    dtype = torch.float16 if mode=='fp16' else torch.bfloat16
    def low(module,*args):
        return _half(torch,module,*args) if mode=='fp16' else module(*args)
    half = model.config.freq_dim//2
    freq = 10000**(-torch.arange(half,device=x.device,dtype=torch.float64)/half)
    phase = torch.as_tensor(t,device=x.device,dtype=torch.float32).reshape(1,1).double()*freq
    vector = torch.cat((phase.cos(),phase.sin()),-1).float()
    time_code = low(model.time_embedding,vector.to(dtype)).float()
    mod = low(model.shared_block_modulation,time_code.to(dtype)).view(1,6,-1)
    head = low(model.video_head_modulation,time_code.to(dtype)).view(1,2,-1)
    video = low(model.video_embedder,x.flatten(2).transpose(1,2).to(dtype).contiguous())
    rope = model.rope(h,w,condition.shape[1],x.device).to(dtype)
    if mode=='refiner':
        text = prior._block32(torch,model.text_embedder,condition.float(),rope[:,h*w:].float()).to(dtype)
    else:
        text = low(model.text_embedder,condition.to(dtype),rope[:,h*w:])
    states = torch.cat((video,text),1)
    begin,end = design.PROMOTE.get(mode,(-1,-1))
    for index,layer in enumerate(model.layers):
        if begin<=index<end:
            # 区域内始终保留高精度残差流；边界不偷偷提升上游 RoPE 与时间调制。
            states = prior._block32(torch,layer,states.float(),rope.float(),mod.float())
            if index+1==end:
                states = states.to(dtype)
        else:
            states = low(layer,states,rope,mod)
    video = states[:,:h*w]
    if mode=='head':
        video = prior._block32(torch,model.final_norm_video,video.float())
        video = video*(1+head[:,1,None].float())+head[:,0,None].float()
        out = prior._block32(torch,model.final_linear_video,video)
    else:
        video = low(model.final_norm_video,video.to(dtype))
        video = video*(1+head[:,1,None])+head[:,0,None]
        out = low(model.final_linear_video,video.to(dtype))
    return out.transpose(1,2).reshape(1,-1,h,w)


def scaled(states,level):
    if level not in design.LEVELS:
        raise ValueError('未锁定的干预幅度')
    base = states['SS']
    # level=1 必须直接使用 OPS-2.1 原值，避免 X+(Y-X) 引入额外舍入。
    return {k:(states[k] if level==1. or k not in CORNERS[1:] else base+level*(states[k]-base)) for k in BASE}


def vectors(y):
    # 统一采用 OPS-2.1 的运算顺序：相对学生源的差先在 FP32 求得，四格组合使用 FP64。
    ss,st,ts,tt = [(y[k]-y['zero']).astype(np.float64) for k in CORNERS]
    return dict(teacher=(y['teacher_after']-y['teacher_before']).astype(np.float64),
                student=(y['reencode']-y['zero']).astype(np.float64),mean=ts-ss,context=st-ss,
                joint=tt-ss,mixed=tt-ts-st+ss)


def _anchor(anchors,case,step,level,mode,geom):
    if case['cohort']!='legacy':
        return
    key = (case['id'],step,mode,level)
    expected = anchors.get(key)
    if expected is None:
        return
    for k in ('energy','self_energy','dot','native_error','q2','err_SS','err_ST','err_TS','err_TT'):
        if not np.isclose(geom[k],expected[k],rtol=.002,atol=1e-7):
            raise ValueError(f'OPS-2.1 锚点 {key} 的 {k} 不符，未写入本段')


def measure(values, reference, level):
    """只比较同一向量空间，保存独立复算 SNR 和方向所需的充分统计量。"""
    actual = vectors(values)
    stats = {}
    for k,ref in reference.items():
        if level!=1 and k in ('teacher','student'):
            continue
        v = actual[k]
        stats[k] = dict(signal=inner(ref,ref),observed=inner(v,v),dot=inner(v,ref),error=inner(v-ref,v-ref))
    return stats


def _run_step(plan,case,states,reader,x,t,step):
    ctx,torch,dit = plan.ctx,plan.ctx.torch,reader.dit
    detailed = step in design.PROBES
    levels = (1.,*(a for a in design.LEVELS if a!=1.)) if detailed else (1.,)
    modes = design.MODES if detailed else ('bf16','fp32_same')
    records,counts,times = [],Counter(),Counter()
    baseline = {}
    teacher = None
    for level in levels:
        args = scaled(states,level)
        cond = prior._conditions(ctx,args,quantize=True)
        # 只在非单位幅度复用不变的源、目标、SS；参考值按幅度分别重算。
        results = {}
        for mode in modes:
            if level!=1 and mode in design.LIFT:
                continue
            update = BASE if level==1 else CORNERS[1:]
            out = {} if level==1 else {k:baseline[mode][k] for k in (*design.old.NATIVE,'SS')}
            inp = prior._conditions(ctx,args,quantize=False) if mode=='fp32_raw' else cond
            start = time.monotonic()
            for k in update:
                if mode=='bf16':
                    y = dit(x,t,inp[k]).sample.float()
                    if k=='teacher_before':
                        teacher = y
                elif mode in ('fp32_same','fp32_raw'):
                    # 只有恢复运行器显式提供常驻副本时才切换；原实验仍走逐层 FP32 参照。
                    forward32 = getattr(reader,'forward32',prior.forward32)
                    y = forward32(torch,dit,x,t,inp[k])
                else:
                    y = mixed_forward(torch,dit,x,t,inp[k],mode)
                out[k] = prior._to_cpu(y)
                counts[mode] += 1
            times[mode] += time.monotonic()-start
            if level==1:
                baseline[mode] = out
            results[mode] = out
        if step==1 and case['cohort']=='legacy' and level==1:
            # 分层路径未升精度时必须逐值等于官方路径，否则不能将变化归因于选中的层。
            for name in ('zero','SS'):
                check = mixed_forward(torch,dit,x,t,cond[name],'native_check')
                if not np.array_equal(prior._to_cpu(check),results['bf16'][name]):
                    raise ValueError('分区前向没有逐值复现官方 BF16，请核对固定模型和算子设置')
                counts['native_check'] += 1
        reference = vectors(results['fp32_same'])
        quantized = prior._rounded(cond)
        for mode,out in results.items():
            bad = [k for k,v in out.items() if not np.isfinite(v).all()]
            head = dict(step=step,level=level,mode=mode,invalid=','.join(bad))
            if bad:
                if mode!='fp16':
                    raise FloatingPointError(f"{case['id']} {step}/{mode}/{level} 非有限：{bad}")
                records.append(head)
                continue
            geom = geometry(out)
            _anchor(plan.anchors,case,step,level,mode,geom)
            actual_input = args if mode=='fp32_raw' else quantized
            stats = measure(out,reference,level)
            records.append(dict(**head,**geom,**inputs(actual_input),signals=stats))
    return teacher,records,counts,times


def trajectory(plan,case,states,reader):
    torch = plan.ctx.torch
    schedule = gd._schedule(plan.exp)
    x = reader.noises[case['seed']].clone()
    rows,counts,times = [],Counter(),Counter()
    start = time.monotonic()
    with prior.ieee(torch):
        for step,t in enumerate(schedule.timesteps,1):
            if step in design.steps(case):
                before,values,ran,seconds = _run_step(plan,case,states,reader,x,t,step)
                counts.update(ran)
                times.update(seconds)
                rows.extend(values)
            else:
                source = torch.as_tensor(states['teacher_before'],device=plan.ctx.DEVICE,dtype=torch.bfloat16)
                before = reader.dit(x,t,source[None]).sample.float()
                counts['advance'] += 1
            if step<20:
                negative = reader.dit(x,t,reader.neg,skip_layers=gd.SETTINGS['skip_negative']).sample.float()
                cfg = negative+gd.SETTINGS['cfg']*(before-negative)
                x = schedule.step(cfg,t,x,return_dict=False)[0]
                counts['negative'] += 1
    return dict(rows=rows,calls=dict(counts),cost_s=dict(times),elapsed_s=time.monotonic()-start)
