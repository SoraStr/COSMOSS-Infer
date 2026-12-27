"""H2.2 的推理对照。只看输入与冻结 H2-E，禁止使用探针的编辑标注或教师特征。"""
from __future__ import annotations

from contextlib import ExitStack
import json

import numpy as np

from moss_h2 import LANES


BASE, FULL = 'H2-0', 'H2-E'
SCALES = {BASE: 0., 's125': .125, 's250': .25, 's500': .5, 's750': .75, FULL: 1.}
# 取出注意力交互之后的三路投影。仅变更分支的输出，不改变其他分支的输入。
BRANCHES = {prefix+key: [scale if lane == key else other for lane in LANES]
            for key in LANES for prefix, scale, other in [('no',0.,1.), ('half',.5,1.), ('only',1.,0.)]}
REGIONS = ('letters', 'quoted', 'numbers', 'position', 'bbox', 'json-frame', 'local', 'soft-local')
FAMILIES = {**{k:'endpoint' if k in (BASE,FULL) else 'scale' for k in SCALES},
            **dict.fromkeys(REGIONS,'region'), **dict.fromkeys(BRANCHES,'branch')}


def masks(prompt, meta):
    """以完整 Token 为最小单位。有重叠即命中，JSON 字面量优先于同一 Token 上的语法标记。"""
    body, roles, nums = meta.body, meta.roles, meta.numbers
    layout = False
    if prompt.lstrip().startswith('{'):
        try:
            value = json.loads(prompt)
        except json.JSONDecodeError:
            value = None
        layout = isinstance(value, dict) and isinstance(value.get('items'), list)
    numeric = body & (nums[:, :22] > 0).any(1)
    position = body & (roles[:, 19:24] > 0).any(1)
    letters = body & (roles[:, 0] > 0)
    quote = body & (roles[:, 6] > 0)
    empty = np.zeros_like(body)
    if layout:
        # text 和 caption 字段的值受保护；字段名、分隔符、框和元数据仍可修正。
        literal = (roles[:, 8:10] > 0).any(1)
        quote = body & (roles[:, 8] > 0)
        box = body & (roles[:, 11] > 0) & ~literal
        frame = body & ~literal
        local = frame
    else:
        box = frame = empty
        local = (numeric | position) & ~quote
    return dict(zip(REGIONS, (letters, quote, numeric, position, box, frame, local, local), strict=True))


def _parts(torch, model, x, meta, check):
    if model.arm != FULL or model.training:
        raise ValueError('需要冻结的 H2-E 评测副本')
    captured = {}
    def capture(key):
        def hook(module, args, output):
            captured[key] = output[0].float() if key == BASE else output
        return hook
    with ExitStack() as stack:
        for key, layer in [(BASE, model.base), *((k, model.branches[k]) for k in LANES)]:
            stack.callback(layer.register_forward_hook(capture(key)).remove)
        full = model(x, meta)
    base = captured[BASE]
    body = torch.as_tensor(meta.body, device=x.device)[:,None]
    lanes = [captured[k]*body for k in LANES]
    if check:
        # E1 全关及全开都必须复现原路径；S 的原生 disable 同时关注意力，不能用于纯分支消融。
        if (not torch.equal(base, model.base(x, None)[0].float()) or
                not torch.equal(full, base + (lanes[0]+lanes[1]+lanes[2]))):
            raise ValueError('冻结头或分支的重构没有逐元素复现原路径')
    return base, full, lanes


def outputs(torch, model, x, meta, prompt, *, names=None, check=False):
    """一次前向产生所有候选。相同区域共享张量，便于跳过重复的 Refiner 调用。"""
    names = tuple(FAMILIES if names is None else names)
    base, full, lanes = _parts(torch, model, x, meta, check)
    regions = masks(prompt, meta)
    n = int(meta.body.sum())
    values, active = {BASE:base, FULL:full}, {BASE:0, FULL:n}
    cache = {(np.zeros_like(meta.body).tobytes(),0.):base, (meta.body.tobytes(),0.):full}
    for key in names:
        if key in values:
            continue
        if key in SCALES:
            values[key] = base + SCALES[key]*(full-base)
            active[key] = n
        elif key in BRANCHES:
            delta = sum(v*w for v,w in zip(lanes, BRANCHES[key], strict=True) if w)
            values[key] = base+delta
            active[key] = n
        else:
            mask = regions[key]
            floor = .125 if key == 'soft-local' else 0.
            identity = (mask.tobytes(), floor)
            if identity not in cache:
                fallback = values['s125'] if floor and 's125' in values else base+floor*(full-base)
                cache[identity] = torch.where(torch.as_tensor(mask, device=x.device)[:,None], full, fallback)
            values[key] = cache[identity]
            active[key] = int(mask.sum())
    return {a:values[a] for a in names}, {a:active[a] for a in names}


def stages(refine, values, teacher):
    """每一条提示独立通过冻结 Refiner。原始条件相同时复用同一次计算。"""
    for stage, target in [('raw', teacher.float()), ('refined', refine(teacher))]:
        memo = {}
        for arm, value in values.items():
            if id(value) not in memo:
                memo[id(value)] = value if stage == 'raw' else refine(value)
            yield stage, arm, memo[id(value)], target
