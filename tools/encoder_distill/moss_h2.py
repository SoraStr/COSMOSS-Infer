"""H2 对照结构和损失接口。只准备模型，不启动训练或加载教师。

    import moss_h2 as h2
    checks = h2.self_check(run_h1, pairs)
    model = h2.prepare(run_h1, 'H2-D')

每次 forward 只接受一条完整提示的 [S,6144] 对齐特征和对应的 metadata。
标签、配对关系、变化区间只用于 loss，不能参与路由。所有变体固定同一 E1。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

import numpy as np

import moss_downstream as gd
from moss_h1_cache import STUDENT, TEACHER


VERSION = 'h2-heads-v2'
# (分支结构, 响应监督)。两种结构各自的有监督/无监督组同种子初始化。
ARMS = {'H2-0': (False, False), 'H2-A': (False, False), 'H2-B': (True, False),
        'H2-C': (False, True), 'H2-D': (True, True),
        'H2-E': (True, True), 'H2-F': (True, True)}
CROSS = ('H2-E', 'H2-F')
LANES = ('L', 'N', 'S')
DIM, SIDE, OUT = 1024, 128, 4096
LANE_WIDTH, DENSE_WIDTH = 295, 615
NUM_DIM, ROLE_DIM = 32, 24


@dataclass(frozen=True)
class Metadata:
    ids: tuple
    byte_ids: np.ndarray
    numbers: np.ndarray
    roles: np.ndarray
    body: np.ndarray
    focus: np.ndarray


def _fields(prompt):
    """按原始字符串定位字段，不重新序列化 JSON，避免改动字符偏移。"""
    numbers = np.zeros((len(prompt), NUM_DIM), np.float32)
    roles = np.zeros((len(prompt), ROLE_DIM), np.float32)
    for m in re.finditer(r'[-+]?\d+(?:\.\d+)?', prompt):
        raw = m.group()
        digits = [j for j, ch in enumerate(raw) if ch.isdecimal()]
        point = raw.find('.') if '.' in raw else len(raw)
        for n, j in enumerate(digits):
            v = numbers[m.start()+j]
            v[int(raw[j])] = 1
            v[10:19] = (1, raw.startswith('-'), raw.startswith('+'), j > point,
                        n/max(1, len(digits)-1), min(1, len(digits)/10),
                        np.clip(point-j-int(j < point), -8, 8)/8, n == 0, n == len(digits)-1)
        if raw[0] in '+-':
            numbers[m.start(), 19] = 1
        if '.' in raw:
            numbers[m.start()+point, 20] = 1
    for m in re.finditer(r'\b(two|three|four|five|six|seven|eight|nine)\b|[一二两三四五六七八九](?=[个只头张辆艘位棵])', prompt, re.I):
        s = m.group().lower()
        digit = ('一二三四五六七八九'.index(s.replace('两', '二'))+1 if len(s) == 1 else
                 'two three four five six seven eight nine'.split().index(s)+2)
        numbers[m.start():m.end(), digit] = 1
        numbers[m.start():m.end(), 21] = 1
    for box in re.finditer(r'"bbox"\s*:\s*\[([^\]]+)\]', prompt):
        for j, m in enumerate(re.finditer(r'[-+]?\d+(?:\.\d+)?', box[1])):
            if j >= 4:
                break
            loc = slice(box.start(1)+m.start(), box.start(1)+m.end())
            numbers[loc, 22+j] = 1
            numbers[loc, 26] = np.clip(float(m.group())/256., -4., 4.)
    for i, ch in enumerate(prompt):
        roles[i, :6] = (ch.isalpha(), ch.isdigit(), ch.isspace(), ch in '{}[],:', ch in '"「」“”',
                        i/max(1, len(prompt)-1))
    for m in re.finditer(r'「[^」]*」|“[^”]*”|"(?:\\.|[^"\\])*"', prompt):
        roles[m.start():m.end(), 6] = 1
    for m in re.finditer(r'"(text|caption|label|bbox|summary|items|bbox_format|bbox_coord_space)"\s*:\s*("(?:\\.|[^"\\])*"|\[[^\[\]{}]*\]|[\[{])', prompt):
        key = ('text','caption','label','bbox','summary','items','bbox_format','bbox_coord_space').index(m[1])
        roles[m.start():m.start(2), 7] = 1
        roles[m.start(2):m.end(2), 8+key] = 1
    # 标注当前 MOSS 的扁平 items。方括号内的 bbox 数字与对象共享同一对象序号。
    items = re.search(r'"items"\s*:\s*\[', prompt)
    if items:
        for j, m in enumerate(re.compile(r'\{(?:"(?:\\.|[^"\\])*"|[^{}"])*\}').finditer(prompt, items.end())):
            loc = slice(m.start(), m.end())
            roles[loc, 16:19] = (1, min(j+1, 32)/32, bool(re.search(r'"label"\s*:\s*"text"', m.group())))
    for j, pattern in enumerate((r'上方|顶部|\b(?:above|top)\b', r'下方|底部|\b(?:below|bottom)\b',
                                 r'左[侧边]|\bleft\b', r'右[侧边]|\bright\b', r'中间|中央|\b(?:center|middle)\b')):
        for m in re.finditer(pattern, prompt, re.I):
            roles[m.start():m.end(), 19+j] = 1
    return numbers, roles


def _metadata(prompt, prefix, ids, offsets, source, links, span=None):
    length = len(ids)
    byte_ids = np.zeros((length, 16), np.int64)
    numbers = np.zeros((length, NUM_DIM), np.float32)
    roles = np.zeros((length, ROLE_DIM), np.float32)
    body, focus = np.zeros(length, bool), np.zeros(length, bool)
    chars, fields = _fields(prompt)
    by_row = defaultdict(list)
    for i, j, weight in links:
        by_row[i].append((weight, j))
    if span is not None and not 0 <= span[0] < span[1] <= len(prompt):
        raise ValueError('编辑区间越过正文')
    for i, (token, (a, b)) in enumerate(zip(ids, offsets, strict=True)):
        lo, hi = max(0, a-prefix), min(len(prompt), b-prefix)
        if lo >= hi:
            continue
        body[i] = True
        focus[i] = span is not None and max(lo, span[0]) < min(hi, span[1])
        # 固定槽位保留 UTF-8 字节顺序。额外三字节是教师分词 ID，不使用教师模型嵌入。
        raw = prompt[lo:hi].encode('utf-8')
        if len(raw) > 13:
            raw = raw[:7]+raw[-6:]
        byte_ids[i, :len(raw)] = [v+1 for v in raw]
        byte_ids[i, 13:] = [v+1 for v in int(token).to_bytes(3, 'little')]
        numbers[i] = chars[lo:hi].mean(axis=0)
        roles[i] = fields[lo:hi].mean(axis=0)
        if not by_row[i]:
            raise ValueError('缺失 Liquid 对齐位置')
        mass, src = max(by_row[i])
        left, right = source[src]
        width = max(1, right-left)
        numbers[i, 27:] = (np.clip((a-left)/width, 0, 1), np.clip((b-left)/width, 0, 1),
                           min(1., (b-a)/width), mass, min(1., len(by_row[i])/8))
    if not body.any() or (span is not None and not focus.any()):
        raise ValueError('正文或编辑目标没有对齐到 Token')
    return Metadata(tuple(ids), byte_ids, numbers, roles, body, focus)


def metadata(run_h1, prompt, span=None):
    """span 仅构造损失掩码。推理时省略它，模型特征完全不变。"""
    ctx = run_h1.ctx
    text = ctx.moss_text(prompt)
    ids, offsets = ctx.tokenize(run_h1.exp.grid, TEACHER, text)
    _, source = ctx.tokenize(run_h1.cache.tokenizer, STUDENT, text)
    return _metadata(prompt, len(ctx.PREFIX), ids, offsets, source, ctx.token_links(text, offsets, source), span)


def _build(torch, base, arm):
    nn, F = torch.nn, torch.nn.functional
    split, response = ARMS[arm]
    width = DIM+SIDE

    def projection(input_dim, bottleneck):
        layer = nn.Sequential(nn.Linear(input_dim, bottleneck, bias=False), nn.SiLU(),
                              nn.Linear(bottleneck, OUT, bias=False))
        nn.init.zeros_(layer[-1].weight)
        return layer

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.arm, self.split, self.response = arm, split, response
            self.base = base.requires_grad_(False).eval()
            if arm == 'H2-0':
                return
            self.bytes = nn.Embedding(257, 8, padding_idx=0)
            self.num, self.role = nn.Linear(NUM_DIM, SIDE), nn.Linear(ROLE_DIM, SIDE)
            self.local = nn.Conv1d(DIM, DIM, 3, padding=1, groups=DIM)
            self.gate = nn.ModuleList(nn.Linear(width, 1) for _ in LANES)
            if split:
                self.branches = nn.ModuleDict({k: projection(width, LANE_WIDTH) for k in LANES})
            else:
                self.dense = projection(3*width, DENSE_WIDTH)
            # 在 D 的全部参数初始化后再建跨区模块。E/F 共用同一初始化和参数预算。
            if arm in CROSS:
                self.down = nn.Linear(width, SIDE)
                self.attn = nn.MultiheadAttention(SIDE, 4, dropout=0., batch_first=True)
                self.to_num = nn.Linear(SIDE, SIDE, bias=False)
                self.to_context = nn.Linear(SIDE, DIM, bias=False)

        def train(self, mode=True):
            super().train(mode)
            self.base.eval()
            return self

        def forward(self, x, meta, *, disable=()):
            if x.ndim != 2 or tuple(x.shape) != (len(meta.ids), 6*DIM):
                raise ValueError('请按提示逐条传入 [S,6144] 对齐特征，不能把多句拼进一次局部卷积')
            if disable and (not split or not set(disable) <= set(LANES)):
                raise ValueError('分支消融只适用于 H2-B/D/E/F，名称为 L、N、S')
            with torch.no_grad():
                origin = self.base(x, None)[0].float()
            if arm == 'H2-0':
                return origin
            def tensor(a):
                return torch.as_tensor(a, device=x.device)
            shallow = F.layer_norm(x[:, :2*DIM].float().reshape(len(x), 2, DIM), (DIM,))
            mixed = self.base.mix(x.detach()).float()
            context = self.local(mixed.T.unsqueeze(0)).squeeze(0).T
            nums = self.num(tensor(meta.numbers))
            roles = self.role(tensor(meta.roles))
            if arm in CROSS and 'S' not in disable:
                # 只在单句内部交互；数值路径可读取远处的物体、字段和画布信息。
                z = self.down(torch.cat((mixed, roles), dim=1)).unsqueeze(0)
                msg = self.attn(z, z, z, key_padding_mask=~tensor(meta.body)[None, :], need_weights=False)[0][0]
                nums = nums + self.to_num(msg)
                context = context + self.to_context(msg)
            inputs = (torch.cat((shallow[:, 0], self.bytes(tensor(meta.byte_ids)).flatten(1)), dim=1),
                      torch.cat((shallow[:, 1], nums), dim=1),
                      torch.cat((context, roles), dim=1))
            # 普通头也接收全部信息和同一组门控，唯一结构变量是跨通道共享或分开投影。
            lanes = [z*torch.sigmoid(g(z)) for z, g in zip(inputs, self.gate)]
            if split:
                delta = torch.zeros_like(origin)
                for k, z in zip(LANES, lanes):
                    if k not in disable:
                        delta = delta+self.branches[k](z)
            else:
                delta = self.dense(torch.cat(lanes, dim=1))
            return origin + tensor(meta.body)[:, None]*delta

    return Residual()


def prepare(run_h1, arm, *, seed=42):
    """每组单独加载同一份 H1-A 最佳头。优化器只应接收 requires_grad 的参数。"""
    if arm not in ARMS:
        raise ValueError(f'可用组别：{list(ARMS)}')
    torch = run_h1.ctx.torch
    with torch.random.fork_rng():
        base, dev = run_h1._best()
        torch.manual_seed(seed)
        model = _build(torch, base, arm).to(run_h1.ctx.DEVICE)
    model.source_digest = dev['weights']
    return model


def frozen_refiner(dit):
    """冻结参数但保留输入梯度。调用配对损失时不能包在 no_grad 或 gd._stage 中。"""
    dit.requires_grad_(False).eval()
    def refine(x):
        h = x.unsqueeze(0).to(dtype=dit.video_embedder.weight.dtype)
        return gd._refine(dit, h)[0].float()
    return refine


def pair_loss(model, ctx, pair, *, refine=None, local_weight=.5, preserve_weight=.25, response_weight=.25):
    """pair 的两端均为 (原记录, metadata, Liquid[S,6144], 教师[S,4096])，张量在同一设备。

    先在各自网格池化再作差，允许编辑引起分词长度变化。改写对也以教师实际变化为目标。
    不用变化量作分母，以免把几乎不变的响应无限放大。
    """
    torch = ctx.torch
    if model.arm == 'H2-0':
        raise ValueError('H2-0 是只读推理基线')
    if model.response and refine is None:
        raise ValueError('H2-C/D 需要可对输入求导的冻结 Refiner')
    if len(pair) != 2 or {p[0]['side'] for p in pair} != {0, 1} or any(
            pair[0][0][k] != pair[1][0][k] for k in ('group', 'kind', 'language', 'split', 'relation')):
        raise ValueError('需要同一组的两端，不能跨分区、类别或语言')
    pooled, parts = [], []
    for _, meta, x, y in sorted(pair, key=lambda item: item[0]['side']):
        if tuple(y.shape) != (len(meta.ids), OUT) or not meta.focus.any() or not (meta.body & ~meta.focus).any():
            raise ValueError('教师网格、编辑区或保留区不完整')
        pred = model(x, meta)
        body, edit = (torch.as_tensor(v, device=x.device) for v in (meta.body, meta.focus))
        keep = body & ~edit
        cosine, mse = ctx.errors(pred, y.detach().float())
        err = 1-cosine+mse
        parts.append(torch.stack([err[body].mean(), err[edit].mean(), err[keep].mean()]))
        if model.response:
            with torch.no_grad():
                target = refine(y.detach())
            student = refine(pred)
            if not student.requires_grad or target.shape != student.shape or len(student) != len(x):
                raise ValueError('Refiner 响应层网格不匹配或已断开输入梯度')
            def pool(h):
                return torch.stack([h[edit].mean(0), h[keep].mean(0)])
            pooled.append((pool(student), pool(target)))
    base, local, preserve = torch.stack(parts).mean(0).unbind()
    response = base.new_zeros(())
    if model.response:
        (s0, t0), (s1, t1) = pooled
        scale = ((t0.square()+t1.square())*.5).mean(-1).clamp_min(1e-6)
        response = (((s1-s0)-(t1-t0)).square().mean(-1)/scale).mean()
    loss = base + local_weight*local + preserve_weight*preserve + response_weight*response
    return loss, dict(base=base.detach(), local=local.detach(), preserve=preserve.detach(), response=response.detach())


def self_check(run_h1, pairs):
    """用一对真实分词、合成特征与固定投影检查前反向。既不读取测试集，也不更新权重。"""
    import moss_h2_pairs as hp
    torch, device = run_h1.ctx.torch, run_h1.ctx.DEVICE
    rows = hp.load(pairs)
    key = next(r['group'] for r in rows if r['split']=='train' and r['kind']=='bbox')
    rng = torch.Generator(device='cpu').manual_seed(138)
    batch = []
    for row in rows:
        if row['group'] == key:
            meta = metadata(run_h1, row['prompt'], row['span'])
            x = torch.randn((len(meta.ids), 6144), generator=rng).to(device, dtype=torch.bfloat16)
            y = torch.randn((len(meta.ids), OUT), generator=rng).to(device, dtype=torch.bfloat16)
            batch.append((row, meta, x, y))
    counts = {}
    for arm in ARMS:
        model = prepare(run_h1, arm).train()
        counts[arm] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        with torch.no_grad():
            for _, meta, x, _ in batch:
                if not torch.equal(model(x, meta), model.base(x, None)[0].float()):
                    raise AssertionError(f'{arm} 初始化没有精确复现 H1-A')
        if arm != 'H2-0':
            loss, terms = pair_loss(model, run_h1.ctx, batch, refine=lambda v: v[:, :3072].float())
            if not torch.isfinite(loss) or (model.response and not terms['response'].item() > 0):
                raise AssertionError(f'{arm} 损失无效')
            loss.backward()
            if any(p.grad is not None for p in model.base.parameters()):
                raise AssertionError('冻结 E1 收到了梯度')
            heads = list(model.branches.values()) if model.split else [model.dense]
            for head in heads:
                grad = head[-1].weight.grad
                if grad is None or not torch.isfinite(grad).all() or not grad.abs().max().item() > 0:
                    raise AssertionError(f'{arm} 输出投影梯度无效')
            del loss, terms, heads, head, grad
        del model
    if (counts['H2-0'] or len({counts['H2-'+k] for k in 'ABCD'}) != 1 or
            counts['H2-E'] != counts['H2-F'] or counts['H2-E'] <= counts['H2-D']):
        raise AssertionError(f'可训练参数预算不匹配：{counts}')
    print('H2 零增量与模拟响应前反向通过，可训练参数：', counts)
    return counts
