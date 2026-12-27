"""第五轮：在第四轮 Colab 会话里对照 Liquid 230M 的末层与六层特征。

上传本文件后：
    import moss_fusion as mf
    fusion = mf.prepare(globals())
    dev = fusion.train(epochs=20)
    new = fusion.evaluate(new=True)
    old = fusion.evaluate(new=False)

依赖现有 Notebook、moss_pair 和 moss_ood 的会话定义及三套教师特征。
只重跑 Liquid 的冻结前向。不重训 C3，不读取保留测试集的特征，不覆盖旧文件。
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from copy import copy
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


VERSION = 'fusion-v1'
NAME = 'liquid230'
TAPS = (0, 2, 5, 8, 11, 14)
DIM = 1024
# 第一投影不带偏置：D1 和 D2 的权重数完全相同，D0 与 D2 的瓶颈宽度相同。
HEADS = {'D0-last': (1, 1024), 'D1-last-wide': (1, 2048), 'D2-fusion': (6, 1024)}


@contextmanager
def _capture(model):
    """只截取必要的中间层。第 14 层沿用上轮的最终归一化输出。"""
    if len(model.layers) != TAPS[-1] or model.config.hidden_size != DIM:
        raise ValueError('需要 14 层、隐藏维度 1024 的 Liquid 230M 双向编码器')
    saved, handles = {}, []

    def tap(index):
        def capture(module, args, output):
            saved[index] = output[0] if isinstance(output, tuple) else output
        return capture

    try:
        for i in TAPS[:-1]:
            layer = model.embed_tokens if i == 0 else model.layers[i-1]
            handles.append(layer.register_forward_hook(tap(i)))
        yield saved
    finally:
        for handle in handles:
            handle.remove()
        saved.clear()


def _stack(torch, captured, final, length):
    captured[TAPS[-1]] = final
    if any(k not in captured or tuple(captured[k].shape) != (1, length, DIM) for k in TAPS):
        raise ValueError('没有完整捕获六组逐 Token 特征，请核对 Liquid 和 Transformers 版本')
    return torch.cat([captured[k][0] for k in TAPS], dim=-1)


def _encode(ctx, model, saved, tokenizer, grid, text):
    torch = ctx.torch
    target, offsets = ctx.tokenize(grid, 'teacher', text)
    ids, spans = ctx.tokenize(tokenizer, NAME, text)
    links = ctx.token_links(text, offsets, spans)
    x = torch.tensor([ids], device=ctx.DEVICE, dtype=torch.long)
    saved.clear()
    with torch.no_grad():
        out = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, return_dict=True)
        combined = _stack(torch, saved, out.last_hidden_state, len(ids))
        saved.clear()
        if not torch.isfinite(combined).all():
            raise FloatingPointError('Liquid 特征出现 NaN 或 Inf')
        return ctx.resample(combined.to('cpu', dtype=torch.bfloat16), links, len(target)).contiguous()


def _shards(positions, size):
    shards = defaultdict(list)
    for i in sorted(positions):
        shards[i//size*size].append(i)
    return dict(shards)


_LAST_RTOL = 0.02


def _relative_l2(last, reference, i, source):
    if last.shape != reference.shape:
        raise ValueError(f'第 {i} 条末层形状与{source}不一致')
    rel = ((last-reference).norm() / reference.norm().clamp_min(1e-6)).item()
    if not np.isfinite(rel):
        raise ValueError(f'第 {i} 条与{source}比较出现非有限值，暂停写入当前分片')
    return rel


def _single_last(ctx, model, tokenizer, grid, text):
    # 使用原 Notebook 的单层路径，不经过 _capture、_stack 或六层重采样。
    target, offsets = ctx.tokenize(grid, 'teacher', text)
    ids, spans = ctx.tokenize(tokenizer, NAME, text)
    links = ctx.token_links(text, offsets, spans)
    return ctx.resample(ctx.encode_row(model, NAME, ids), links, len(target))


def _verify_last(row, old_path, i, single_last):
    from safetensors import safe_open
    with safe_open(str(old_path), framework='pt', device='cpu') as data:
        old = data.get_tensor(f'h{i}').float()
    last = row[:, -DIM:].float()
    historical = _relative_l2(last, old, i, '旧缓存')
    if historical <= _LAST_RTOL:
        return historical, None
    # 旧缓存在另一运行时生成。三组对照仅使用本次前向，真正需要一致的是本机单层和六层路径。
    reference = single_last().float()
    local = _relative_l2(last, reference, i, '当前单层路径')
    if local > _LAST_RTOL:
        raise ValueError(f'第 {i} 条末层相对 L2：旧缓存 {historical:.6g}，当前单层路径 {local:.6g} '
                         f'超过 {_LAST_RTOL}，暂停写入当前分片')
    return historical, local


def _extract(ctx, grid, rows, positions, old_paths, folder):
    from safetensors import safe_open
    shards = _shards(positions, ctx.SHARD)
    todo = []
    tokens = 0
    for start, ids in shards.items():
        teacher = ctx.shard_path(old_paths['teacher'], start)
        if not teacher.is_file():
            raise FileNotFoundError(f'缺少上一轮教师特征 {teacher}；不会自动下载 9B 或补跑旧实验')
        path = ctx.shard_path(folder, start)
        if path.is_file():
            with safe_open(str(path), framework='pt', device='cpu') as file:
                if set(file.keys()) != {f'h{i}' for i in ids} or (file.metadata() or {}).get('source') != folder.name:
                    raise ValueError(f'六层缓存签名或样本集合不符：{path}')
        else:
            todo.append(start)
            tokens += sum(len(positions[i][0]) for i in ids)
    if not todo:
        print('六层缓存已完整，直接读取。')
        return
    print(f'待补 {len(todo)}/{len(shards)} 片，新增 BF16 约 {tokens*DIM*len(TAPS)*2/2**30:.2f} GiB。')
    tokenizer = ctx.load_tokenizer(NAME)
    model = ctx.load_encoder(NAME)
    rechecked = 0
    for start in ctx.tqdm(todo, desc='Liquid 一次前向提取六层'):
        part = {}
        first = shards[start][0]
        old = ctx.shard_path(old_paths[NAME], start)
        if not old.is_file():
            raise FileNotFoundError(f'缺少用于末层校验的旧 Liquid 缓存：{old}')
        with _capture(model) as saved:
            for i in shards[start]:
                row = _encode(ctx, model, saved, tokenizer, grid, ctx.moss_text(rows[i]['prompt']))
                if row.shape != (len(positions[i][0]), DIM*len(TAPS)):
                    raise ValueError(f'第 {i} 条特征与教师网格不符')
                part[f'h{i}'] = row
        # 退出上下文后钩子已卸载。只在需要复核时额外做一次单层前向。
        historical, local = _verify_last(
            part[f'h{first}'], old, first,
            lambda: _single_last(ctx, model, tokenizer, grid, ctx.moss_text(rows[first]['prompt'])))
        meta = {'source': folder.name, 'checked_row': str(first), 'old_rel_l2': str(historical)}
        if local is not None:
            rechecked += 1
            meta['single_rel_l2'] = str(local)
            if rechecked == 1:
                print(f'第 {first} 条末层相对 L2：旧缓存 {historical:.6g}，当前单层路径 {local:.6g}，复核通过')
        ctx.dump_tensors(ctx.shard_path(folder, start), part, meta)
    print(f'本次写入 {len(todo)} 片，其中 {rechecked} 片首条与旧缓存差异超过 {_LAST_RTOL:.0%}，已在当前设备复核通过。')
    del model
    gc.collect()
    if ctx.DEVICE == 'cuda':
        ctx.torch.cuda.empty_cache()


def _config(label):
    count, width = HEADS[label]
    return dict(version=VERSION, taps=list(TAPS[-count:]), in_dim=count*DIM, width=width, out_dim=4096)


def _parameter_count(config):
    return (config['in_dim']+config['out_dim'])*config['width'] + config['out_dim']


def _adapter(config):
    import torch
    from torch import nn

    class Projection(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(config['in_dim'], config['width'], bias=False),
                                     nn.SiLU(), nn.Linear(config['width'], config['out_dim']))

        def forward(self, x, grams=None):
            # 逐层无参数归一化，不让深层残差较大的幅值淹没浅层。
            x = x.float().reshape(len(x), len(config['taps']), DIM)
            x = torch.nn.functional.layer_norm(x, (DIM,)).flatten(1)
            return self.net(x), x.new_zeros(()), None

    return Projection()


def _view(bank, label):
    if HEADS[label][0] == len(TAPS):
        return bank
    # 两个末层对照都来自同一次前向，避免把模型精度差异当成融合收益。
    data = {'teacher': bank.data['teacher'], NAME: bank.data[NAME][:, -DIM:]}
    return SimpleNamespace(data=data, positions=bank.positions, slices=bank.slices)


def _configs(ctx, pc, source):
    cfg = dict(version=VERSION, source=source, mode='both', teacher=ctx.model_spec('teacher'),
               student=ctx.model_spec(NAME), cache=Path(ctx.CACHE).name, seed=ctx.SEED, lr=ctx.LR,
               batch=ctx.TOKEN_BATCH, alpha=0.1, beta=0.1, margin=0.1, max_tokens=ctx.MAX_TOKENS,
               feature_version=ctx.FEATURE_VERSION, shard=ctx.SHARD, paired_version=pc.VERSION)
    return {label: dict(cfg, adapter=_config(label)) for label in HEADS}


def _source(ctx, transformers_version):
    return dict(taps=list(TAPS), model=ctx.model_spec(NAME), teacher=ctx.model_spec('teacher'),
                grid=ctx.FEATURE_VERSION, shard=ctx.SHARD, max_tokens=ctx.MAX_TOKENS,
                transformers=transformers_version, dtype='bfloat16', version=VERSION)


def _require(ns):
    required = ('pc', 'ood', 'load_encoder', 'resample', 'objective', 'dump_tensors', 'encode_row')
    missing = [key for key in required if key not in ns]
    if missing:
        raise RuntimeError('没有修改会话，缺少之前的定义：' + ', '.join(missing))
    pc, ood = ns['pc'], ns['ood']
    ctx = ood._load_session(ns)
    for name in required[2:]:
        setattr(ctx, name, ns[name])
    if pc.VERSION != 'paired-v1':
        raise ValueError('请使用第四轮的 moss_pair.py')
    pc._check_source(ctx)
    ctx.Adapter = _adapter
    return ctx, pc, ood


def prepare(ns):
    """仅准备样本、配置和教师分词器。使用当前 Notebook 的 Liquid 授权与固定 revision。"""
    import transformers
    ctx, pc, ood = _require(ns)
    return FusionStudy(ctx, pc, ood, transformers.__version__)


class FusionStudy:
    def __init__(self, ctx, pc, ood, transformers_version):
        self.ctx, self.pc, self.ood = ctx, pc, ood
        self.base = Path(ctx.CACHE)
        self.root = self.base/VERSION
        self.source = _source(ctx, transformers_version)
        self.configs = _configs(ctx, pc, self.source)
        self.experiment = self.root/'runs'/ctx.signature(self.configs)
        self.train_groups = pc._groups(ctx.ROWS, 'train')
        self.dev_groups = pc._groups(ctx.ROWS, 'dev')
        self.reference = ood.build_rows(ctx.ROWS)
        self.challenge = pc.build_challenge(ood, ctx.ROWS, self.reference)
        self.grid = ctx.load_tokenizer('teacher')
        print('模型：Liquid 230M；同一次前向，层号', TAPS)
        for label, cfg in self.configs.items():
            print(f"{label:15s} {_parameter_count(cfg['adapter']):,} 个可训练参数")
        print('新实验目录：', self.experiment)

    def _dataset(self, split):
        if split == 'train':
            return self.ctx.ROWS, self.train_groups + self.dev_groups, self.base
        if split == 'new384':
            rows = self.challenge
            folder = self.base/self.pc.VERSION/'features'/self.ctx.signature(rows)
        elif split == 'ood850':
            rows = self.reference
            folder = self.base/'ood-v1'/self.ctx.signature(rows)
        else:
            raise ValueError('未知数据集 ' + split)
        return rows, self.pc._groups(rows), folder

    def _bank(self, split):
        ctx, pc = self.ctx, self.pc
        rows, groups, previous = self._dataset(split)
        positions = pc._positions(ctx, self.grid, rows, groups, self.ood)
        source = dict(self.source, corpus=ctx.signature(rows), split=split)
        folder = self.root/'features'/ctx.signature(source)
        paths = pc._cache_paths(ctx, previous)
        _extract(ctx, self.grid, rows, positions, paths, folder)
        # 第四轮的读取器按 MODELS 验证特征宽度，只覆盖本次读入的副本。
        reader = copy(ctx)
        reader.MODELS = {**ctx.MODELS, NAME: (*ctx.MODELS[NAME][:2], DIM*len(TAPS))}
        return pc._bank(reader, {'teacher': paths['teacher'], NAME: folder}, positions)

    def train(self, epochs=20):
        """按总轮数续训。三个实验初始化种子、配对批次、目标函数和选模规则相同。"""
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError('epochs 必须是正整数')
        bank = self._bank('train')
        results = {}
        for label, cfg in self.configs.items():
            best, scores = self.pc._fit(self.ctx, self.experiment/label, cfg, _view(bank, label),
                                        self.train_groups, self.dev_groups, epochs)
            results[label] = dict(best_epoch=best, completed=epochs, scores=scores, baseline='D0-last')
        self.ctx.record(self.experiment/'completed.json', dict(epochs=epochs, configs=self.configs))
        return self._report('dev', epochs, results)

    def _restore(self, label):
        # 已由第四轮的检查器核实选中轮次、配置签名和权重元数据。
        model = _adapter(self.configs[label]['adapter'])
        weights = self.ctx.load_file(str(self.experiment/label/'best.safetensors'))
        model.load_state_dict(weights, strict=True)
        return model.to(self.ctx.DEVICE).eval()

    def evaluate(self, new=True):
        """只加载已有教师缓存，按需补当前数据集的 Liquid 层特征。"""
        completed, best = self.pc.Study._weights(self)
        split = 'new384' if new else 'ood850'
        rows, groups, _ = self._dataset(split)
        bank = self._bank(split)
        results = {}
        for label, cfg in self.configs.items():
            model = self._restore(label)
            scores = self.pc._measure(self.ctx, model, _view(bank, label), groups, rows, NAME, cfg['margin'])
            results[label] = dict(best_epoch=best[label], completed=completed, scores=scores, baseline='D0-last')
            del model
        return self._report(split, completed, results)

    def _report(self, split, epochs, results):
        path = self.experiment/f'{split}-e{epochs}'
        table = self.pc._table(self.ctx, path, results)
        table['params'] = [_parameter_count(self.configs[label]['adapter']) for label in table.index]
        table['rmse_vs_wide'] = table.macro_rmse - table.loc['D1-last-wide', 'macro_rmse']
        table['match_pp_vs_wide'] = 100*(table.pair_match - table.loc['D1-last-wide', 'pair_match'])
        table['delta_cos_vs_wide'] = table.delta_cos - table.loc['D1-last-wide', 'delta_cos']
        self.ctx.atomic(path/'fusion.csv', lambda p: table.to_csv(p))
        print('等参数对照 D2 对 D1：RMSE 差值为负更好，配对百分点和差分余弦变化为正更好。')
        print(table.loc[['D2-fusion'], ['rmse_vs_wide','match_pp_vs_wide','delta_cos_vs_wide']].round(6).to_string())
        return table

    def condition(self, prompt, label='D2-fusion'):
        """生成 [S,4096] BF16 文本条件，不调用教师网络或 DiT。"""
        if label not in HEADS:
            raise ValueError(label)
        self.pc.Study._weights(self)
        ctx = self.ctx
        model = ctx.load_encoder(NAME)
        with _capture(model) as saved:
            x = _encode(ctx, model, saved, ctx.load_tokenizer(NAME), self.grid, ctx.moss_text(prompt))
        with ctx.torch.no_grad():
            output = self._restore(label)(x[:, -self.configs[label]['adapter']['in_dim']:].to(ctx.DEVICE))[0]
            if not ctx.torch.isfinite(output).all():
                raise FloatingPointError('输出的文本特征包含非有限值')
            return output.to('cpu', dtype=ctx.torch.bfloat16).contiguous()


def self_test():
    """Colab CPU 合成测试：核对层号、钩子清理、末层对照、参数数目和反向传播。"""
    import torch
    from torch import nn

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=DIM)
            self.embed_tokens = nn.Identity()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(14)])

        def forward(self, x):
            h = self.embed_tokens(x)
            for block in self.layers:
                h = block(h + 1.)
            # 用不同的值区分第 14 个残差块和最后的归一化输出。
            return h + 100.

    stub = Stub()
    with _capture(stub) as saved:
        output = stub(torch.zeros(1, 2, DIM))
        x = _stack(torch, saved, output, 2)
        assert x[0, ::DIM].tolist() == [0., 2., 5., 8., 11., 114.]
    assert not saved and not any(m._forward_hooks for m in stub.modules())
    assert _parameter_count(_config('D1-last-wide')) == _parameter_count(_config('D2-fusion'))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        bank = SimpleNamespace(data={'teacher': torch.randn(4, 4096), NAME: torch.randn(4, 6*DIM)},
                               positions={}, slices={})
        for label in HEADS:
            cfg = _config(label)
            head = _adapter(cfg)
            assert sum(p.numel() for p in head.parameters()) == _parameter_count(cfg)
            features = _view(bank, label).data[NAME]
            assert torch.equal(features[:, -DIM:], bank.data[NAME][:, -DIM:])
            x = features.detach().requires_grad_()
            y = head(x, None)[0]
            assert tuple(y.shape) == (4, 4096)
            (y - bank.data['teacher']).square().mean().backward()
            assert x.grad.isfinite().all() and (x.grad.reshape(4, -1, DIM).abs().sum((0, 2)) > 0).all()
            assert all(p.grad.isfinite().all() for p in head.parameters())
            del head, y, x
    print('CPU 自检通过：抽层、末层切片、钩子释放、参数配平、梯度。')
