"""H2 等长批处理内核。只在一次 AdamW 更新内合批，不按句长重新抽样。

使用原始 BF16 输入、FP32 冻结头和 FP32 修正头。仅 Refiner 内部沿用原权重精度。
不依赖 torch.compile、全局自动混精、额外的模型下载或自定义 CUDA 扩展。
"""
from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import moss_downstream as gd
import moss_h2 as heads
import moss_h2_train as train


GIB = 2**30


class Refiner:
    """保留真实的 text_embedder 和 RoPE，与原版单句计算共用同一实例。"""
    def __init__(self, exp):
        dit = gd._component(exp, 'transformer')
        self.text = dit.text_embedder.eval().requires_grad_(False)
        self.rope = dit.rope
        self.dtype = dit.video_embedder.weight.dtype
        self.torch = exp.ctx.torch
        self.positions = {}

    def _position(self, x):
        n = x.shape[-2]
        if n not in self.positions:
            _, _, h, w = gd._shape()
            with self.torch.no_grad():
                rope = self.rope(h, w, n, x.device).to(self.dtype)
                self.positions[n] = rope[:, h*w:].clone()
        return self.positions[n]

    def __call__(self, x):
        return self.text(x[None].to(dtype=self.dtype), self._position(x))[0].float()

    def batch(self, x):
        # 序列维严格等长，位置不随 batch 改变。不能把不同句拼成一个长序列。
        if len(x) == 1:
            return self(x[0])[None]
        value = self.text(x.to(dtype=self.dtype), self._position(x)).float()
        if value.shape != (*x.shape[:2], 3072):
            raise ValueError('Refiner 不支持当前等长批量形状')
        return value


def freeze(study, bank, base, reserve_gib):
    """按原句长一次性计算 E1，保留原 FP32 数值；不足时不挤占反向显存。"""
    ctx, torch = study.ctx, study.ctx.torch
    total = len(bank.liquid)
    width = heads.OUT + heads.DIM
    free = torch.cuda.mem_get_info()[0]
    budget = free - int(reserve_gib*GIB)
    print(f'空闲 {free/GIB:.2f} GiB，预留 {reserve_gib:.2f} GiB，E1 最小缓存 {total*width*4/GIB:.2f} GiB', flush=True)
    if budget < total*width*4:
        return None
    # 宽裕时也缓存两层浅层特征。旧 liquid 留给同一权重上的原路径数值对照。
    shallow = budget >= total*(width+2*heads.DIM)*4
    if shallow:
        width += 2*heads.DIM
    print(f'冻结 E1 只算一次：{total*width*4/GIB:.2f} GiB，浅层缓存={shallow}', flush=True)
    cache = torch.empty((total, width), device=ctx.DEVICE, dtype=torch.float32)
    with torch.no_grad():
        for i in ctx.tqdm(bank.slices, desc='H2 fast · 冻结 E1'):
            sl = bank.slices[i]
            x = bank.liquid[sl]
            mixed = base.mix(x)
            origin = base.head(mixed, None)[0].float()
            row = cache[sl]
            row[:, :heads.OUT].copy_(origin)
            row[:, heads.OUT:heads.OUT+heads.DIM].copy_(mixed)
            if shallow:
                row[:, heads.OUT+heads.DIM:].copy_(_shallow(torch, x))
    return cache


def _shallow(torch, x):
    dim = heads.DIM
    y = x[:, :2*dim].float().reshape(len(x), 2, dim)
    return torch.nn.functional.layer_norm(y, (dim,)).reshape(len(x), 2*dim)


def _buckets(bank, groups):
    bins = defaultdict(list)
    for ids in groups:
        for i in ids:
            sl = bank.slices[i]
            bins[sl.stop-sl.start].append(i)
    return list(bins.items())


def _forward(torch, model, bank, fixed, buckets):
    # 逐位置投影可以合并全部 Token；卷积和注意力必须恢复 [句, 长度, 通道]。
    ids = [i for _, entries in buckets for i in entries]
    sizes = [n*len(entries) for n, entries in buckets]
    dim, out = heads.DIM, heads.OUT
    if fixed is None:
        # E1 是逐 Token 的冻结投影。仅对本次更新中已有的 Token 计算一次，不需要常驻全量副本。
        with torch.no_grad():
            liquid = torch.cat([bank.liquid[bank.slices[i]] for i in ids])
            mixed = model.base.mix(liquid)
            origin = model.base.head(mixed, None)[0].float()
            shallow = _shallow(torch, liquid)
    else:
        cached = torch.cat([fixed[bank.slices[i]] for i in ids])
        origin = cached[:, :out]
        mixed = cached[:, out:out+dim]
        shallow = cached[:, out+dim:]
        if not shallow.shape[1]:
            shallow = _shallow(torch, torch.cat([bank.liquid[bank.slices[i], :2*dim] for i in ids]))
    def meta(name):
        return torch.cat([getattr(bank.meta[i], name) for i in ids])
    body = meta('body')
    roles = model.role(meta('roles'))
    nums = model.num(meta('numbers'))
    lexical = model.bytes(meta('byte_ids')).flatten(1)
    contexts, messages = [], []
    if model.arm in heads.CROSS:
        queries = model.down(torch.cat((mixed, roles), dim=1)).split(sizes)
        valid = body.split(sizes)
    for k, ((n, entries), part) in enumerate(zip(buckets, mixed.split(sizes), strict=True)):
        b = len(entries)
        x = part.reshape(b,n,dim).transpose(1,2)
        contexts.append(model.local(x).transpose(1,2).reshape(-1,dim))
        if model.arm in heads.CROSS:
            q = queries[k].reshape(b,n,-1)
            msg = model.attn(q,q,q,key_padding_mask=~valid[k].reshape(b,n),need_weights=False)[0]
            messages.append(msg.reshape(b*n,-1))
    context = torch.cat(contexts)
    if messages:
        msg = torch.cat(messages)
        nums = nums + model.to_num(msg)
        context = context + model.to_context(msg)
    inputs = (torch.cat((shallow[:, :dim], lexical), dim=1),
              torch.cat((shallow[:, dim:], nums), dim=1), torch.cat((context, roles), dim=1))
    lanes = [x*torch.sigmoid(gate(x)) for x,gate in zip(inputs,model.gate,strict=True)]
    if model.split:
        delta = sum(model.branches[k](v) for k,v in zip(heads.LANES,lanes,strict=True))
    else:
        delta = model.dense(torch.cat(lanes,dim=1))
    return ids, sizes, origin + body[:,None]*delta


def _diff(student, teacher):
    """沿第 1 维做组内差分，保持 00、10、01、11 顺序；每组一个标量。"""
    residual = student-teacher
    scale = teacher.square().mean(dim=-1)
    def edge(i,j):
        norm = ((scale[:,i]+scale[:,j])*.5).clamp_min(1e-6)
        return ((residual[:,j]-residual[:,i]).square().mean(dim=-1)/norm).mean(dim=-1)
    if student.shape[1] == 2:
        return edge(0,1), student.new_zeros((len(student),))
    first = sum(edge(i,j) for i,j in train.response.EDGES)/4
    mixed = residual[:,3]-residual[:,1]-residual[:,2]+residual[:,0]
    second = (mixed.square().mean(dim=-1)/scale.mean(dim=1).clamp_min(1e-6)).mean(dim=-1)
    return first,second


def batch(model, ctx, bank, fixed, groups, refine, *, mode, evaluate=False, inspect=False):
    """一次更新或开发集窗口。算完后按原顺序返回，不把长句、四元组额外加权。"""
    torch = ctx.torch
    responses = model.response or evaluate
    buckets = _buckets(bank,groups)
    ids, sizes, pred = _forward(torch,model,bank,fixed,buckets)
    target = torch.cat([bank.teacher[bank.slices[i]] for i in ids]).float()
    cosine, mse = ctx.errors(pred,target)
    errors = torch.stack((1-cosine+mse,cosine,mse),dim=-1)
    # 两条样本各有 2 个区域，四元组有 3 个；补齐的是池化矩阵，绝不补齐模型输入。
    base, pooled, raw, refined = {}, {}, {}, {}
    pieces = zip(buckets,pred.split(sizes),errors.split(sizes),strict=True)
    for (n, entries), output, err in pieces:
        b = len(entries)
        weights = torch.stack([bank.masks[i][0] for i in entries])
        values = torch.bmm(weights,err.reshape(b,n,3))
        base.update(zip(entries,values.unbind(),strict=True))
        if inspect:
            raw.update(zip(entries,output.reshape(b,n,-1).unbind(),strict=True))
        if not responses:
            continue
        X = output.reshape(b,n,-1)
        features = refine.batch(X) if mode == 'batch' else torch.stack([refine(x) for x in X.unbind()])
        if not evaluate and not features.requires_grad:
            raise RuntimeError('加速路径中 Refiner 输入梯度断开')
        if inspect:
            refined.update(zip(entries,features.unbind(),strict=True))
        # 切分相同长度、不同区域数的池化矩阵，统一用 3 行，恢复组内顺序时去掉补行。
        masks = [bank.masks[i][1] for i in entries]
        if any(len(m)!=len(masks[0]) for m in masks):
            masks = [torch.cat((m,m[:1]),dim=0) if len(m)==2 else m for m in masks]
        stack = torch.bmm(torch.stack(masks),features)
        pooled.update(zip(entries,stack.unbind(),strict=True))
    order = [i for group in groups for i in group]
    terms = torch.stack([base[i] for i in order])
    counts = [len(g) for g in groups]
    base_terms = torch.stack([g.mean(0) for g in terms[:,:,0].split(counts)])
    first = second = base_terms.new_zeros((len(groups),))
    if responses:
        scores = {}
        for size in (2,4):
            selected = [(k,g) for k,g in enumerate(groups) if len(g)==size]
            if not selected:
                continue
            original = [i for _,g in selected for i in g]
            shape = (len(selected),size,1+size//2,-1)
            student = torch.stack([pooled[i][:shape[2]] for i in original]).reshape(shape)
            teacher = torch.stack([bank.targets[i] for i in original]).reshape(shape)
            one,two = _diff(student,teacher)
            scores.update((k,(a,b)) for (k,_),a,b in zip(selected,one.unbind(),two.unbind(),strict=True))
        first,second = (torch.stack([scores[i][k] for i in range(len(groups))]) for k in (0,1))
    losses = base_terms[:,0]+.5*base_terms[:,1]+.25*base_terms[:,2]
    if model.response:
        losses = losses+.25*first
    if model.arm == 'H2-F':
        losses = losses+.25*second
    stats = torch.cat((base_terms.detach(),first.detach()[:,None],second.detach()[:,None]),dim=1)
    metrics = None
    if evaluate or inspect:
        metrics = torch.stack((terms[:,0,1],terms[:,0,2],terms[:,1,2]),dim=1).detach()
    return SimpleNamespace(loss=losses.mean(), losses=losses.detach(), terms=stats, metrics=metrics,
                           first=first,second=second,raw=raw,refined=refined)


def epoch(study,model,optimizer,bank,refine,epoch_no,fixed,mode):
    ctx, cfg = study.ctx, study.cfg
    torch = ctx.torch
    model.train()
    params = list(train._parameters(model).values())
    total = torch.zeros(6,device=ctx.DEVICE,dtype=torch.float64)
    count = steps = quads = 0
    for groups in train._batches(study.cache.groups['train'],cfg['seed']+epoch_no,cfg['accumulate']):
        optimizer.zero_grad(set_to_none=True)
        out = batch(model,ctx,bank,fixed,groups,refine,mode=mode)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        total[0] += out.losses.double().sum()
        total[1:] += out.terms.double().sum(0)
        count += len(groups)
        quads += sum(len(g)==4 for g in groups)
        steps += 1
    values = total.tolist()
    parts = {k:v/(quads if k=='second' else count) for k,v in zip(train.response.TERMS,values[1:],strict=True)}
    return dict(loss=values[0]/count,steps=steps,groups=count,quads=quads,**parts)


def windows(bank, groups, *, max_groups=16, tokens=2048):
    window, size = [], 0
    for group in groups:
        n = sum(bank.slices[i].stop-bank.slices[i].start for i in group)
        if window and (len(window)>=max_groups or size+n>tokens):
            yield window
            window, size = [],0
        window.append(group)
        size += n
    if window:
        yield window


def score(study,model,bank,refine,fixed,mode):
    torch = study.ctx.torch
    model.eval()
    stats = defaultdict(list)
    with torch.no_grad():
        for groups in windows(bank,study.cache.groups['dev']):
            out = batch(model,study.ctx,bank,fixed,groups,refine,mode=mode,evaluate=True)
            data = out.metrics.cpu().numpy()
            responses = out.terms[:,3:].cpu().numpy()
            cursor = 0
            for ids, (first,second) in zip(groups,responses,strict=True):
                size = len(ids)
                cos, mse, local = data[cursor:cursor+size].T
                cursor += size
                counts = [int(study.cache.metadata[i].body.sum()) for i in ids]
                row = study.rows[ids[0]]
                stat = [size,sum(counts),cos@counts,mse@counts,local.sum(),first,second,int(size==4)]
                for label in ('all','lang:'+row['language'],'task:'+row['kind']):
                    stats[label].append(stat)
    return {k:train._reduce(values) for k,values in stats.items()}
