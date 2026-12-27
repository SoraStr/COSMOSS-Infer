"""OPS-2 DiT 的逐源轨迹和等长执行器。只在 ops2_fast 的签名、精度、速度校验下启用。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

import moss_ops2 as base
from moss_ops2 import gd, p, scores


GIB = 1 << 30
# shared 与所有写入共享源网格。完整重编码和教师目标可以使用不同长度，始终单独前向。
WRITTEN = ('shared', *p.WRITES)


class Reject(RuntimeError):
    """只表示快速路径不可用；不能把输入或旧分段损坏视为一次降级。"""


@dataclass
class Policy:
    cached: bool = False
    seeds: bool = False
    batches: tuple = (1,)
    gpu_stats: bool = True


class Forward:
    """仅实现固定版 MOSS 无 padding、等长、同一时间步的推理路径。无跨调用模型修改。"""
    def __init__(self, plan, reader, policy):
        self.plan, self.reader, self.policy = plan,reader,policy
        self.torch, self.dit = plan.ctx.torch,reader.dit
        self.times, self.first_negative = {},{}
        self.reset_cube()
        self.calls = 0
        self.component = None

    def reset_cube(self):
        # 名称中的角点号只在当前八角组内唯一；不同场景绝不能复用同名条件。
        self.ropes, self.text, self.first = {},{},{}

    def condition(self, x):
        return self.torch.as_tensor(x,device=self.plan.ctx.DEVICE,dtype=self.torch.bfloat16).unsqueeze(0)

    def _modulation(self, step, t):
        if step not in self.times:
            torch,model = self.torch,self.dit
            times = torch.as_tensor(t,device=self.plan.ctx.DEVICE,dtype=torch.float32).reshape(1)
            half = model.config.freq_dim//2
            freq = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64)/half)
            phase = times.double()[:,None]*freq
            emb = torch.cat((phase.cos(),phase.sin()),-1).float()
            time = model.time_embedding(emb.to(model.time_embedding[0].weight.dtype)).float()
            def project(layer, n):
                return layer(time.to(layer.weight.dtype)).view(1,n,-1)
            self.times[step] = (project(model.shared_block_modulation,6),project(model.video_head_modulation,2))
        return self.times[step]

    def predict(self, xs, step, t, entries, *, negative=False):
        """entries 是 (立方体内唯一键, [1,L,D])。允许多个噪声或多个等长条件，禁止序列拼接。"""
        torch,model = self.torch,self.dit
        n = len(entries)
        if (len(xs)!=n or not n or len({tuple(h.shape) for _,h in entries})!=1
                or any(h.shape[0]!=1 for _,h in entries)):
            raise Reject('仅允许等长独立样本，拒绝补齐或跨句拼接')
        self.calls += 1
        self.component = 'seeds' if n==3 else (n if n>1 else 'scalar')
        skip = gd.SETTINGS['skip_negative'] if negative else ()
        if n==1 and not self.policy.cached:
            kwargs = {'skip_layers':skip} if negative else {}
            return model(xs[0],t,entries[0][1],**kwargs).sample.float()
        h,w = xs[0].shape[-2:]
        length = entries[0][1].shape[1]
        mod,head = self._modulation(step,t)
        dtype = model.video_embedder.weight.dtype
        if length not in self.ropes:
            self.ropes[length] = model.rope(h,w,length,xs[0].device).to(dtype)
        rope = self.ropes[length]
        # 文本投影逐句计算一次。改变 B 不改变 Refiner 的矩阵形状、旋转位置或掩码。
        for key,condition in entries:
            if key not in self.text:
                self.text[key] = model.text_embedder(condition,rope[:,h*w:])
        texts = [self.text[k] for k,_ in entries]
        same_x = all(x is xs[0] for x in xs)
        image = xs[0] if same_x else torch.cat(xs,0)
        video = model.video_embedder(image.flatten(2).transpose(1,2).to(dtype).contiguous())
        if n>1 and same_x:
            video = video.expand(n,-1,-1)
        states = torch.cat((video,texts[0] if n==1 else torch.cat(texts,0)),1)
        # 官方 forward 逐样本调用所有层。相同 L 与 t 允许广播 RoPE、modulation，注意力仍按 B 隔离。
        for index,layer in enumerate(model.layers):
            if index not in skip:
                states = layer(states,rope,mod)
        video = model.final_norm_video(states[:,:h*w].to(model.final_norm_video.weight.dtype))
        video = video*(1+head[:,1,None])+head[:,0,None]
        out = model.final_linear_video(video.to(model.final_linear_video.weight.dtype))
        return out.transpose(1,2).reshape(n,-1,h,w).float()

    def trajectory(self, source, cond, seeds):
        """一个教师源的所有探针。各个 seed 保留自己的调度器，负向仅首步可跨源共享。"""
        r = self.reader
        schedules = [gd._schedule(self.plan.exp) for _ in seeds]
        xs = [r.noises[s].clone() for s in seeds]
        result = {}
        def predict_all(entry,negative):
            if self.policy.seeds and len(xs)==3:
                self.component = 'seeds'
                return list(self.predict(xs,step,t,[entry]*3,negative=negative).split(1,dim=0))
            return [self.predict([x],step,t,[entry],negative=negative) for x in xs]
        for step,t in enumerate(schedules[0].timesteps,1):
            # 某条边的教师目标可以是另一条边的教师源。只有首步的 x 尚未受文本影响。
            if step==1 and all((s,'T',source) in self.first for s in seeds):
                pos = [self.first[s,'T',source] for s in seeds]
            else:
                pos = predict_all((('T',source),cond),False)
            if step in p.STEPS:
                for s,x,y in zip(seeds,xs,pos,strict=True):
                    result[s,step] = (x.clone(),t,y)
                    if step==1:
                        self.first[s,'T',source] = y
            if step==p.STEPS[-1]:
                # 此处只读取正向速度，不再推进，末步无需负向。
                break
            if step==1 and all(s in self.first_negative for s in seeds):
                neg = [self.first_negative[s] for s in seeds]
            else:
                neg = predict_all(('negative',r.neg),True)
                if step==1:
                    self.first_negative.update(zip(seeds,neg,strict=True))
            updated = []
            for sch,x,y,z in zip(schedules,xs,pos,neg,strict=True):
                cfg = z+gd.SETTINGS['cfg']*(y-z)
                updated.append(sch.step(cfg,t,x,return_dict=False)[0])
            xs = updated
        return result

    def native(self,x,step,t,seed,role,corner,condition):
        key = (seed,role,corner)
        if step==1 and key in self.first:
            return self.first[key]
        value = self.predict([x],step,t,[((role,corner),condition)])
        if step==1:
            self.first[key] = value
        return value

    def written(self,x,step,t,entries):
        parts = []
        start = 0
        for size in self.policy.batches:
            while len(entries)-start>=size:
                self.component = size if size>1 else 'scalar'
                chunk = entries[start:start+size]
                parts.append(self.predict([x]*size,step,t,chunk))
                start += size
        if start!=len(entries):
            raise Reject('有未获准的合批尾部')
        return parts[0] if len(parts)==1 else self.torch.cat(parts,0)


def _responses(engine, points, edge, states, zero_cache, seed, step):
    a,b = edge
    x,t,before = points[seed,step]
    out = {'teacher_before':before.flatten()}
    for name,role,corner in (('teacher_after','T',b),('zero','S',a),('reencode','S',b)):
        if name=='zero' and (seed,step) in zero_cache:
            y = zero_cache[seed,step]
        else:
            y = engine.native(x,step,t,seed,role,corner,states[name])
            if name=='zero':
                zero_cache[seed,step] = y
        out[name] = y.flatten()
    if 'shared' in states:
        ys = engine.written(x,step,t,[((edge,m),states[m]) for m in WRITTEN])
        out.update((m,v.flatten()) for m,v in zip(WRITTEN,ys.unbind(0),strict=True))
    return out


def compact(torch,out,scale):
    """先按原版在 FP32 做差，再用 FP64 归约；只传送每个方法的四个统计量。"""
    target = (out['teacher_after']-out['teacher_before']).double()
    own = out['reencode']-out['zero']
    delta = [out[k]-out['zero'] for k in p.FORWARD]
    delta = torch.stack([*delta,own*.5,own*scale]).double()
    own = own.double()
    errors = (delta-target).square().mean(-1)
    self_errors = (delta-own).square().mean(-1)
    # 不动行的误差就是响应能量。两者复用同一次 FP64 归约，避免 CUDA 跨行与单行舍入次序不同。
    zero = p.METHODS.index('zero')
    return torch.stack((errors,errors[zero:zero+1].expand_as(errors),
                        self_errors,self_errors[zero:zero+1].expand_as(errors)),dim=1)


def _records(meta,edge,step,seed,scale,values,anchors):
    for m,v in zip(p.METHODS,values,strict=True):
        error,energy,self_error,self_energy = map(float,v)
        row = dict(**scores.key(meta,edge,step,seed),method=m,output_scale=scale,
                   error=error,energy=energy,protected_error=None,edited_error=None,
                   self_error=self_error,self_energy=self_energy)
        scores.check_anchor(row,anchors)
        yield row


def evaluate(engine, job, group):
    """校准保持原始统计函数；留出按源复用，按原来的边、种子、步和方法顺序提交。"""
    plan = engine.plan
    stage,lang,family,block = job
    cal = block==-1
    cubes = group.cubes['cal'] if cal else [group.cubes['held'][block]]
    seeds = (p.CAL_SEED,) if cal else p.d.SEEDS
    if not cal:
        fit = scores.scales(base._part(plan,(stage,lang,family,-1))['rows'])
    rows = []
    for cube in cubes:
        engine.reset_cube()
        edges = p.edges(family,cube['split'],cube['block'])
        by_source = defaultdict(list)
        for edge in edges:
            by_source[edge[0]].append(edge)
        packets = defaultdict(list)
        for source,subset in by_source.items():
            points, zero_cache = None,{}
            for edge in subset:
                engine.component = None
                states,_ = base._conditions(plan,group,cube,edge)
                states = {k:engine.condition(v) for k,v in states.items()}
                if points is None:
                    points = engine.trajectory(source,states['teacher_before'],seeds)
                stats = []
                for seed in seeds:
                    for step in p.STEPS:
                        out = _responses(engine,points,edge,states,zero_cache,seed,step)
                        engine.component = None
                        if cal:
                            target = (out['teacher_after']-out['teacher_before']).cpu().numpy()
                            own = (out['reencode']-out['zero']).cpu().numpy()
                            packets[edge].append(scores.calibration(cube,edge,step,seed,target,own))
                        elif engine.policy.gpu_stats:
                            engine.component = 'stats'
                            stats.append(compact(engine.torch,out,fit[step]))
                        else:
                            cpu = {k:y.cpu().numpy() for k,y in out.items()}
                            packets[edge].extend(scores.measurements(cube,edge,step,seed,cpu,fit[step],plan.old.anchors))
                if stats:
                    packed = engine.torch.stack(stats).cpu().numpy()
                    engine.component = None
                    for i,values in enumerate(packed):
                        seed,step = seeds[i//len(p.STEPS)],p.STEPS[i%len(p.STEPS)]
                        packets[edge].extend(_records(cube,edge,step,seed,fit[step],values,plan.old.anchors))
        for edge in edges:
            rows.extend(packets[edge])
    engine.reset_cube()
    return dict(rows=rows,raw=[])
