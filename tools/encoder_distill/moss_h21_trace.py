"""H2.1 A–C：按编辑对跟踪两种分词网格、冻结头与 Refiner，不使用图像采样。"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

import moss_downstream as gd
import moss_h1_cache as hc
import moss_h2 as h2


ARMS = ('H2-0', 'H2-C', 'H2-E', 'H2-F')
OFF = ('L', 'N', 'S', 'cross')
REGIONS = ('word', 'ordered', 'rest')
CHUNK = 12


def _pools(offsets, prefix, size, span):
    """整词和其余正文按 Token 平均；另按目标字符左右两半池化，避免换序被均值掩盖。"""
    a, b = np.asarray(offsets, dtype=np.float64).T - prefix
    lo, hi = span
    mid = (lo+hi)/2
    word = np.maximum(lo, a) < np.minimum(hi, b)
    rest = (np.maximum(0, a) < np.minimum(size, b)) & ~word
    left = np.maximum(0., np.minimum(mid, b)-np.maximum(lo, a))
    right = np.maximum(0., np.minimum(hi, b)-np.maximum(mid, a))
    pool = np.stack([word, left, right, rest]).astype(np.float32)
    if (pool.sum(1) == 0).any():
        raise ValueError('编辑词、左右半词或保留正文没有对应 Token')
    return pool / pool.sum(1, keepdims=True)


class Inputs(hc.Features):
    """只复用 H1 分片读写格式。Liquid 先缓存原生网格，重采样在读出后进行。"""
    def __init__(self, run, rows, local):
        self.ctx, self.exp = ctx, exp = run.ctx, run.exp
        self.rows, self.grids = rows, []
        self.inputs = {name: [] for name in hc.WIDTHS}
        prefix = len(ctx.PREFIX)
        signatures = []
        for row in rows:
            prompt, span = row['prompt'], row['span']
            text = ctx.moss_text(prompt)
            ids, dst = ctx.tokenize(exp.grid, hc.TEACHER, text)
            src_ids, src = ctx.tokenize(run.cache.tokenizer, hc.STUDENT, text)
            links = ctx.token_links(text, dst, src)
            meta = h2._metadata(prompt, prefix, ids, dst, src, links)
            self.inputs[hc.TEACHER].append(ids)
            self.inputs[hc.STUDENT].append(src_ids)
            self.grids.append(SimpleNamespace(meta=meta, links=links,
                native=_pools(src, prefix, len(prompt), span), aligned=_pools(dst, prefix, len(prompt), span)))
            signatures.append(ctx.signature([ids, src_ids, dst, src, links, row]))
        self.spec = dict(format='h21-native-v1', source=run.cache.key, taps=list(exp.mf.TAPS),
                         grids=signatures, batch=1, block=32)
        self.key = ctx.signature(self.spec)
        self.folder = self.teacher_folder = Path(local)/self.key
        if self.folder.resolve().is_relative_to('/content/drive'):
            raise ValueError('H2.1 的新编码分片请放在 Colab 本地磁盘')
        self.shards = {name: [] for name in hc.WIDTHS}
        for name, inputs in self.inputs.items():
            for first in range(0, len(rows), self.spec['block']):
                ids = list(range(first, min(first+self.spec['block'], len(rows))))
                self.shards[name].append(SimpleNamespace(key=f'native-{first:04d}', ids=ids,
                    total=sum(len(inputs[i]) for i in ids), grid=ctx.signature([signatures[i] for i in ids])))

    def _encode(self, name, model, taps, i):
        ctx, mf = self.ctx, self.exp.mf
        ids = self.inputs[name][i]
        if name == hc.TEACHER:
            return ctx.encode_row(model, name, ids)
        torch = ctx.torch
        x = torch.tensor([ids], device=ctx.DEVICE, dtype=torch.long)
        taps.clear()
        out = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, return_dict=True)
        native = mf._stack(torch, taps, out.last_hidden_state, len(ids))
        taps.clear()
        return native.to('cpu', dtype=torch.bfloat16).contiguous()

    def _fill(self, name, missing):
        ctx, torch = self.ctx, self.ctx.torch
        model = ctx.load_encoder(name)
        capture = self.exp.mf._capture(model) if name == hc.STUDENT else nullcontext({})
        with capture as taps:
            for shard in ctx.tqdm(missing, desc=f'H2.1 · 新探针 {name}'):
                values = torch.cat([self._encode(name, model, taps, i) for i in shard.ids])
                gd._validate(torch, values, (shard.total, hc.WIDTHS[name]), shard.key)
                meta = dict(name=name, cache=self.key, grid=shard.grid, sha256=hc._checksum(torch, values))
                ctx.dump_tensors(self._path(name, shard), {'features': values}, meta)

    def load(self):
        """仅准备本轮新提示。两路骨干依次加载，返回 CPU 上的变长特征。"""
        self.folder.mkdir(parents=True, exist_ok=True)
        pending = {name: [s for s in shards if not self._path(name, s).is_file()]
                   for name, shards in self.shards.items()}
        need = sum(s.total*2*hc.WIDTHS[n] for n, shards in pending.items() for s in shards)
        print(f'H2.1 新分片待写约 {need/hc.GIB:.3f} GiB，路径：{self.folder}', flush=True)
        if need > shutil.disk_usage(self.folder).free:
            raise OSError('本地磁盘无法容纳新增分片，未加载模型')
        data = {}
        for name, shards in self.shards.items():
            if pending[name]:
                with gd._stage(self.ctx.torch):
                    self._fill(name, pending[name])
            data[name] = []
            for shard in shards:
                values = self._read(name, shard)
                data[name].extend(values.split([len(self.inputs[name][i]) for i in shard.ids]))
        return data


@contextmanager
def _mute(module, *, attention=False):
    # 只干预本次加载的评测副本。S 的原生 disable 同时关闭跨区路径，不能当作纯 S 消融。
    def zero(_module, _args, out):
        if attention:
            return out[0].new_zeros(out[0].shape), out[1]
        return out.new_zeros(out.shape)
    handle = module.register_forward_hook(zero)
    try:
        yield
    finally:
        handle.remove()


def _variants(model, arm, x, meta, check):
    full = model(x, meta)
    yield arm, full
    if arm not in h2.CROSS:
        return
    removed = []
    for lane in h2.LANES:
        with _mute(model.branches[lane]):
            value = model(x, meta)
        if check:
            removed.append(full-value)
        yield f'{arm}-no{lane}', value
    with _mute(model.attn, attention=True):
        no_cross = model(x, meta)
        if check:
            with _mute(model.branches['S']):
                both = model(x, meta)
    if check:
        # 一次验证纯分支贡献可加、联合消融等价于旧接口且 hook 未残留。
        original = model.base(x, None)[0].float()
        checks = [(sum(removed), full-original), (both, model(x, meta, disable=('S',))),
                  (full, model(x, meta))]
        for actual, expected in checks:
            if not actual.allclose(expected, rtol=1e-4, atol=1e-4):
                raise ValueError(f'{arm} 分支隔离自检失败，未记录本批结果')
    yield f'{arm}-nocross', no_cross


def _states(ctx, models, refine, taps, grid, native, target, check):
    aligned = ctx.resample(native, grid.links, len(grid.meta.ids)).to(ctx.DEVICE)
    native, target = native.to(ctx.DEVICE), target.to(ctx.DEVICE)
    pools = {key: ctx.torch.as_tensor(getattr(grid, key), device=ctx.DEVICE) for key in ('native','aligned')}
    states = {}

    def save(stage, arm, features, source='aligned'):
        values = (pools[source] @ features.float()).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f'{stage}/{arm} 出现非有限值')
        states[stage,arm] = (values[0], values[1:3].reshape(-1), values[3])

    for i, tap in enumerate(taps):
        sl = slice(i*h2.DIM, (i+1)*h2.DIM)
        save('native', f'layer{tap}', native[:, sl], 'native')
        save('aligned', f'layer{tap}', aligned[:, sl])
    save('mixed', 'E1', models['H2-0'].base.mix(aligned))
    save('raw', 'G0', target)
    save('refined', 'G0', refine(target))
    for arm, model in models.items():
        for name, value in _variants(model, arm, aligned, grid.meta, check):
            save('raw', name, value)
            save('refined', name, refine(value))
    return states


def _cos(a, b):
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a @ b / denom, -1., 1.)) if denom > 1e-12 else None


def _metrics(values, other, teacher):
    """两种语境的同向编辑；只有同一特征空间才比较教师方向和匹配率。"""
    a, b = values
    delta, transfer = b-a, other[1]-other[0]
    scale = max(float((a@a+b@b)/2), len(a)*1e-6)
    result = dict(shift=float(np.sqrt((delta@delta)/scale)), transfer_cos=_cos(delta, transfer),
                  identical_pool=bool(np.array_equal(a, b)))
    if teacher is not None:
        y, z = teacher
        ref = z-y
        diff = delta-ref
        energy = max(float((y@y+z@z)/2), len(y)*1e-6)
        # 正值表示对应比交换教师标签的平方距离更小。相等时单列平局，不算成功。
        margin = float(delta @ ref)/energy
        norm = float(np.linalg.norm(ref))
        result.update(response_mse=float(diff@diff)/energy, delta_cos=_cos(delta, ref),
                      strength_ratio=float(np.linalg.norm(delta))/norm if norm > 1e-6 else None,
                      match_margin=margin, matched=int(margin > 0), tied=int(margin == 0))
    return result


def compare(pair, states):
    (a, b), (c, d) = pair['contexts']
    for stage, arm in states[a]:
        for idx, region in enumerate(REGIONS):
            for context, (i, j, k, l) in enumerate(((a,b,c,d), (c,d,a,b))):
                def get(key, label=arm):
                    return states[key][stage,label][idx].astype(np.float64)
                teacher = (get(i, 'G0'), get(j, 'G0')) if stage in ('raw','refined') else None
                yield dict(pair=pair['pair'], context=context, stage=stage, arm=arm, region=region,
                           **_metrics((get(i),get(j)), (get(k),get(l)), teacher))


def trace(inputs, data, chunks, models, refine, store):
    """与真实开发集共用冻结 Refiner。只持有当前块的池化向量，断点不保存隐状态。"""
    ctx = inputs.ctx
    checked = False
    for key, pairs in ctx.tqdm(chunks, desc='H2.1 · 字符、物体、分支与跨区对照'):
        ids = sorted({i for pair in pairs for group in pair['contexts'] for i in group})
        states = {}
        for i in ids:
            states[i] = _states(ctx, models, refine, inputs.spec['taps'], inputs.grids[i],
                                data[hc.STUDENT][i], data[hc.TEACHER][i], not checked)
            checked = True
        store(key, [row for pair in pairs for row in compare(pair, states)])
