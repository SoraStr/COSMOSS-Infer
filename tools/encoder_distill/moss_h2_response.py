"""H2 的分组损失。四角固定为 00、10、01、11；先各自池化，再比较响应。"""
from __future__ import annotations

from types import SimpleNamespace

import moss_downstream as gd


# 两因素的四条有向边，均从该因素的 0 水平指向 1 水平。
EDGES = ((0, 1), (2, 3), (0, 2), (1, 3))
TERMS = ('base', 'local', 'preserve', 'first', 'second')


def load_refiner(exp):
    """只保留文本模块和各长度的文本 RoPE，不持有 42 个图像块。"""
    dit = gd._component(exp, 'transformer')
    text = dit.text_embedder.eval().requires_grad_(False)
    rope, dtype = dit.rope, dit.video_embedder.weight.dtype
    _, _, height, width = gd._shape()
    positions = {}
    torch = exp.ctx.torch

    def refine(x):
        n = len(x)
        if n not in positions:
            with torch.no_grad():
                value = rope(height, width, n, x.device).to(dtype)
                positions[n] = value[:, height*width:].clone()
        # 参数冻结不等于切断输入梯度。与 gd._refine 保持同一 dtype 和单句路径。
        return text(x[None].to(dtype=dtype), positions[n])[0].float()

    return refine


def masks(torch, body, spans, device):
    """分别保留各因子的编辑区和剩余正文；span 只参与监督，不给模型使用。"""
    select = torch.as_tensor(spans, device=device, dtype=torch.bool)
    edit = select.any(dim=0)
    keep = torch.as_tensor(body, device=device, dtype=torch.bool) & ~edit
    regions = torch.cat((select, keep[None, :]), dim=0).float()
    pooling = regions / regions.sum(dim=1, keepdim=True)
    weights = torch.stack((edit | keep, edit, keep)).float()
    return weights / weights.sum(dim=1, keepdim=True), pooling


def differences(student, teacher):
    """[角点, 区域, 通道]。分母只用教师绝对能量，保留近零改写的约束。"""
    count = len(teacher)
    if count not in (2, 4) or student.shape != teacher.shape:
        raise ValueError('响应需要一对或四角形状一致的池化特征')
    residual = student-teacher
    scale = teacher.square().mean(dim=-1)
    def edge(i, j):
        norm = ((scale[i]+scale[j])*.5).clamp_min(1e-6)
        return ((residual[j]-residual[i]).square().mean(dim=-1)/norm).mean()
    if count == 2:
        return edge(0, 1), residual.new_zeros(())
    first = sum(edge(i,j) for i,j in EDGES)/len(EDGES)
    mixed = residual[3]-residual[1]-residual[2]+residual[0]
    second = (mixed.square().mean(dim=-1)/scale.mean(dim=0).clamp_min(1e-6)).mean()
    return first, second


def group_loss(model, ctx, bank, ids, refine, *, evaluate=False):
    """返回每组平均损失和按正文 Token 汇总的统计，不按文本长度截断或跨句拼接。"""
    torch = ctx.torch
    responses = model.response or evaluate
    terms, metrics, pooled, targets = [], [], [], []
    for i in ids:
        sl = bank.slices[i]
        y = bank.teacher[sl].float()
        pred = model(bank.liquid[sl], bank.meta[i])
        weights, regions = bank.masks[i]
        cos, mse = ctx.errors(pred, y)
        terms.append(weights @ (1-cos+mse))
        metrics.append(torch.stack((weights[0] @ cos, weights[0] @ mse, weights[1] @ mse)))
        if responses:
            features = refine(pred)
            if not evaluate and not features.requires_grad:
                raise RuntimeError('冻结 Refiner 已切断学生梯度，停止更新')
            pooled.append(regions @ features)
            targets.append(bank.targets[i])
    base, local, preserve = torch.stack(terms).mean(0).unbind()
    first = second = base.new_zeros(())
    if responses:
        first, second = differences(torch.stack(pooled), torch.stack(targets))
    loss = base + .5*local + .25*preserve
    if model.response:
        loss = loss + .25*first
    if model.arm == 'H2-F' and len(ids) == 4:
        loss = loss + .25*second
    return SimpleNamespace(loss=loss, first=first, second=second,
                           terms=torch.stack((base, local, preserve, first, second)).detach(),
                           metrics=torch.stack(metrics).detach())


def check_grad(model, ctx, bank, ids, refine):
    """在真实四元组上验证响应路径本身，避免基础损失的梯度掩盖断链。无优化器更新。"""
    torch = ctx.torch
    if len(ids) != 4 or model.arm != 'H2-F':
        raise ValueError('梯度检查需要 H2-F 和完整四元组')
    with torch.enable_grad():
        pred = group_loss(model, ctx, bank, ids, refine)
        outputs = [layer[-1].weight for layer in model.branches.values()]
        result = {}
        for name, term in [('first', pred.first), ('second', pred.second)]:
            grads = torch.autograd.grad(term, outputs, retain_graph=name == 'first')
            norms = [float(g.detach().float().norm()) for g in grads]
            if not all(0 < n < float('inf') for n in norms):
                raise RuntimeError(f'真实 Refiner {name} 响应的输出投影梯度为零或非有限，未启动六组训练')
            result[name] = norms
    if any(p.grad is not None for p in model.base.parameters()):
        raise RuntimeError('冻结基线意外收到梯度')
    print('真实 Refiner 的一阶、二阶响应梯度范数（L/N/S）：', result, flush=True)
    return result
