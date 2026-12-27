"""OPS-2.1 的物理读出。BF16 教师独占调度器，FP32 只重放相同位置的正向探针。"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

import moss_downstream as gd
import moss_ops21_math as audit


@contextmanager
def ieee(torch):
    """关闭自动混精和 TF32；异常与用户中断后均恢复外层数值设置。"""
    backend = torch.backends.cuda.matmul
    old = backend.fp32_precision
    try:
        backend.fp32_precision = 'ieee'
        with torch.autocast(device_type='cuda',enabled=False):
            yield
    finally:
        backend.fp32_precision = old


def _block32(torch, module, *args):
    # A100 40G 无法同时放下完整 BF16 与 FP32 副本。一次只提升一个子模块，原参数不变。
    params = {k:v.float() for k,v in module.named_parameters()}
    buffers = {k:(v.float() if v.is_floating_point() else v) for k,v in module.named_buffers()}
    return torch.func.functional_call(module,(params,buffers),args,strict=True)


def forward32(torch, model, x, t, condition):
    """固定版官方无掩码、单样本正向。使用已有权重的数值，不重新估计被 BF16 舍弃的位。"""
    if gd.PIPELINE_SHA256!='1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31':
        raise ValueError('尚未校验该 MOSS 版本的分层 FP32 参照')
    if len(x)!=1 or len(condition)!=1 or len(model.layers)!=42:
        raise ValueError('FP32 参照只支持固定版 42 层单样本 DiT')
    h,w = x.shape[-2:]
    half = model.config.freq_dim//2
    freq = 10000**(-torch.arange(half,device=x.device,dtype=torch.float64)/half)
    phase = torch.as_tensor(t,device=x.device,dtype=torch.float32).reshape(1,1).double()*freq
    vector = torch.cat((phase.cos(),phase.sin()),-1).float()
    time = _block32(torch,model.time_embedding,vector)
    mod = _block32(torch,model.shared_block_modulation,time).view(1,6,-1)
    head = _block32(torch,model.video_head_modulation,time).view(1,2,-1)
    video = _block32(torch,model.video_embedder,x.float().flatten(2).transpose(1,2).contiguous())
    rope = model.rope(h,w,condition.shape[1],x.device).float()
    text = _block32(torch,model.text_embedder,condition.float(),rope[:,h*w:])
    states = torch.cat((video,text),1)
    for layer in model.layers:
        states = _block32(torch,layer,states,rope,mod)
    video = _block32(torch,model.final_norm_video,states[:,:h*w])
    video = video*(1+head[:,1,None])+head[:,0,None]
    out = _block32(torch,model.final_linear_video,video)
    if out.dtype!=torch.float32:
        raise ValueError('FP32 参照意外降精度')
    return out.transpose(1,2).reshape(1,-1,h,w)


def _to_cpu(tensor):
    return tensor.float().flatten().cpu().numpy()


def _lookup(plan, case, step, key):
    i = (case['language'],case['family'],case['block'],case['source'],case['target'],
         step,case['seed'] if step else 0,key)
    return plan.anchors[i]


def _anchor(plan,case,step,values):
    # 必须同时复现两套距离。旧数值不能用新实验的再拟合结果代替。
    for name in (*audit.CORNERS,'reencode'):
        r = _lookup(plan,case,step,name)
        got = [values['energy'],values['self_energy']]
        got += [values['native_error'],0.] if name=='reencode' else [values['err_'+name],values['own_'+name]]
        expected = [r[k] for k in ('energy','self_energy','error','self_error')]
        if not np.allclose(got,expected,rtol=.002,atol=1e-7):
            raise ValueError(f"{case['id']} 第 {step} 步 {name} 未复现 OPS-2，当前分段不保存")


def _row(case,step,level,mode,values,inputs):
    return dict(**case,step=step,level=level,mode=mode,**audit.geometry(values),**audit.inputs(inputs))


def _conditions(ctx, states, *, quantize):
    dtype = ctx.torch.bfloat16 if quantize else ctx.torch.float32
    return {name:ctx.torch.as_tensor(value,device=ctx.DEVICE,dtype=dtype).unsqueeze(0)
            for name,value in states.items() if name in audit.BASE}


def _rounded(cond):
    return {k:cond[k][0].float().cpu().numpy() for k in audit.CORNERS}


def refiner(plan, group, case, states, reader, precision):
    """Refiner 的统计是四个区域的均值。所有四格共用原句掩码，完整目标句用目标句掩码。"""
    torch = plan.ctx.torch
    cube = group.cubes['held'][case['block']]
    ids = cube['ids']
    m = {side:group.masks[ids[case[side]]] for side in ('source','target')}
    weights = {k:torch.as_tensor(v/v.sum(1,keepdims=True),device=plan.ctx.DEVICE) for k,v in m.items()}
    def call(cond,fp32):
        out = {}
        for name,x in cond.items():
            if fp32:
                _,_,h,w = gd._shape()
                rope = reader.dit.rope(h,w,x.shape[1],x.device).float()
                value = _block32(torch,reader.dit.text_embedder,x.float(),rope[:,h*w:])
            else:
                value = gd._refine(reader.dit,x)
            key = 'target' if name in ('teacher_after','reencode') else 'source'
            out[name] = (weights[key] @ value[0].float()).cpu().numpy()
        return out
    return _probe(plan,case,states,0,call,precision)


def _probe(plan,case,states,step,call,precision):
    primary = audit.scaled(states,1.)
    cond = _conditions(plan.ctx,primary,quantize=True)
    bf = call(cond,False)
    rows = [_row(case,step,1.,'bf16',bf,_rounded(cond))]
    if step==0 or step in audit.PRECISION_STEPS:
        _anchor(plan,case,step,rows[0])
    pairs = []
    def difference(name,left,right):
        pairs.append(dict(**case,step=step,comparison=name,**audit.compare(left,right)))
    if case['precision'] and (step==0 or step in audit.PRECISION_STEPS):
        difference('repeat_vs_bf16',call(cond,False),bf)
        # 其余幅度只改三个角，原生参照和 SS 基点复用。测量实际写入的量化后输入缺陷。
        for level in audit.LEVELS[:-1]:
            cols = _conditions(plan.ctx,audit.scaled(states,level),quantize=True)
            update = call({k:cols[k] for k in ('TS','ST','TT')},False)
            rows.append(_row(case,step,level,'bf16',{**bf,**update},_rounded(cols)))
        if precision:
            with ieee(plan.ctx.torch):
                same = call(cond,True)
                rows.append(_row(case,step,1.,'fp32_same',same,_rounded(cond)))
                difference('bf16_vs_fp32_same',bf,same)
                # 不量化响应差本身：先逐端点舍入，再相减，才会暴露小差分被截断的问题。
                torch = plan.ctx.torch
                rounded = {k:torch.as_tensor(v,dtype=torch.bfloat16).float().numpy() for k,v in same.items()}
                rows.append(_row(case,step,1.,audit.QUANTIZED,rounded,_rounded(cond)))
                difference('rounded_vs_fp32_same',rounded,same)
                difference('bf16_vs_rounded',bf,rounded)
                raw = call(_conditions(plan.ctx,primary,quantize=False),True)
                rows.append(_row(case,step,1.,'fp32_raw',raw,primary))
                difference('fp32_same_vs_raw',same,raw)
                for level in audit.LEVELS[:-1]:
                    cols = audit.scaled(states,level)
                    update = call(_conditions(plan.ctx,{k:cols[k] for k in ('ST','TS','TT')},quantize=False),True)
                    rows.append(_row(case,step,level,'fp32_raw',{**raw,**update},cols))
    return rows,pairs


def trajectory(plan,case,states,reader,precision):
    """完整 20 步。同一步的高精度、重复、缩放读出均不影响下一个 x。"""
    schedule = gd._schedule(plan.exp)
    x = reader.noises[case['seed']].clone()
    rows,pairs = [],[]
    for step,t in enumerate(schedule.timesteps,1):
        def call(cond,fp32):
            if fp32:
                return {k:_to_cpu(forward32(plan.ctx.torch,reader.dit,x,t,h)) for k,h in cond.items()}
            return {k:_to_cpu(reader.dit(x,t,h).sample) for k,h in cond.items()}
        # 教师正向直接用于推进，避免再算一遍；重复推理必须独立调用。
        before = []
        def capture(cond,fp32):
            if not before and not fp32:
                y = reader.dit(x,t,cond['teacher_before']).sample.float()
                before.append(y)
                return dict(teacher_before=_to_cpu(y),**call({k:v for k,v in cond.items() if k!='teacher_before'},False))
            return call(cond,fp32)
        records,checks = _probe(plan,case,states,step,capture,precision)
        for row in records:
            row.update(timestep=float(t),sigma=float(schedule.sigmas[step-1]))
        rows.extend(records)
        pairs.extend(checks)
        if step<len(schedule.timesteps):
            neg = reader.dit(x,t,reader.neg,skip_layers=gd.SETTINGS['skip_negative']).sample.float()
            cfg = neg+gd.SETTINGS['cfg']*(before[0]-neg)
            x = schedule.step(cfg,t,x,return_dict=False)[0]
    return rows,pairs
