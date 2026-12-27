"""第六轮：只在当前 Colab 会话读取第五轮缓存，比较 E0–E4 五种 C3 输入。

    import moss_mix as mix
    study_e = mix.prepare(globals())
    dev_e = study_e.train(epochs=20)
    new_e = study_e.evaluate(new=True)
    old_e = study_e.evaluate(new=False)

不调用骨干网络，不从 Hugging Face 下载，不覆盖第四、五轮的文件。分区、配对、
损失和每轮断点沿用 moss_pair。按开发集正文 token_rmse 选轮次，不按泛化集挑权重。
"""
from __future__ import annotations

from collections import defaultdict
from copy import copy
from pathlib import Path

import numpy as np


VERSION = 'layer-mix-v1'
NAME = 'liquid230'
LAYERS = (0, 2, 5, 8, 11, 14)
DIM = 1024
VARIANTS = ('E0-last', 'E1-scalar', 'E2-token', 'E3-residual-scalar', 'E4-residual-token')
BASE = VARIANTS[0]


def _layout(label):
    if label not in VARIANTS:
        raise ValueError(f'未知融合方式：{label}')
    residual = 'residual' in label
    indices = (14,) if label == BASE else LAYERS[:-1] if residual else LAYERS
    return indices, residual, label.endswith('-token')


def _extra_params(label):
    indices, residual, token = _layout(label)
    return 0 if label == BASE else len(indices) * (DIM+1 if token else 1) + int(residual)


def _model(config, dense):
    import torch
    from torch import nn
    from torch.nn import functional as F

    label = config['label']
    indices, residual, token = _layout(label)
    if config['version'] != VERSION or tuple(config['layers']) != LAYERS:
        raise ValueError('适配器版本或六层顺序不匹配')

    class LayerMix(nn.Module):
        def __init__(self):
            super().__init__()
            # 在创建路由器之前初始化原版 C3，保证相同随机种子对应完全相同的头部权重。
            self.head = dense(config['head'])
            if token:
                self.router = nn.Linear(DIM, len(indices))
                nn.init.zeros_(self.router.weight)
                nn.init.zeros_(self.router.bias)
            elif label != BASE:
                self.logits = nn.Parameter(torch.zeros(len(indices)))
            if residual:
                self.alpha = nn.Parameter(torch.zeros(()))

        def routes(self, x):
            # 返回每个 Token 在参与混合的层上的概率；残差主路不参与 softmax。
            if token:
                final = F.layer_norm(x[:, -DIM:].float(), (DIM,))
                return self.router(final).softmax(-1)
            if label == BASE:
                return x.new_ones((len(x), 1), dtype=torch.float32)
            return self.logits.softmax(-1).expand(len(x), -1)

        def mix(self, x):
            if x.ndim != 2 or x.size(1) != len(LAYERS)*DIM:
                raise ValueError('需要按 0/2/5/8/11/14 排列的 [S,6144] 教师网格特征')
            x = x.float()
            last = x[:, -DIM:]
            if label == BASE:
                return last
            layers = x.reshape(len(x), len(LAYERS), DIM)[:, :len(indices)]
            normed = F.layer_norm(layers, (DIM,))
            mixed = (normed * self.routes(x).unsqueeze(-1)).sum(1)
            if residual:
                # 把增量调到末层的尺度，alpha=0 时精确退化为 E0；首步先学 alpha。
                scale = last.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
                return last + self.alpha * scale * mixed
            return mixed

        def forward(self, x, grams=None):
            return self.head(self.mix(x), None)

    return LayerMix()


def _configs(ctx, fusion, seed):
    # 继承 D 组的实际 C3 超参，不更改 Notebook 的全局变量。
    template = fusion.configs['D2-fusion']
    head = ctx.adapter_config(NAME, 'dense')
    if (template['mode'] != 'both' or head['in_dim'] != DIM or head['out_dim'] != 4096
            or head['width'] != 512 or head['k'] != 2 or template['batch'] != ctx.TOKEN_BATCH
            or template['source'] != fusion.source or template['cache'] != Path(ctx.CACHE).name):
        raise ValueError('当前 C3 头或分片配置与第五轮不一致，请恢复第四、五轮的配置')
    return {label: dict(template, version=VERSION, seed=seed,
                        adapter=dict(version=VERSION, label=label, layers=list(LAYERS), head=head))
            for label in VARIANTS}


def _validate_shard(file, folder, ids, positions):
    if (file.metadata() or {}).get('source') != folder.name or set(file.keys()) != {f'h{i}' for i in ids}:
        raise ValueError(f'第五轮分片签名或样本集合不一致：{folder.name}，起始行 {ids[0]}')
    for i in ids:
        if tuple(file.get_slice(f'h{i}').get_shape()) != (len(positions[i][0]), DIM*len(LAYERS)):
            raise ValueError(f'第 {i} 条六层特征的宽度或长度不正确')


def _paths(fusion, split, rows, previous):
    ctx = fusion.ctx
    source = dict(fusion.source, corpus=ctx.signature(rows), split=split)
    folder = fusion.root/'features'/ctx.signature(source)
    teacher = fusion.pc._cache_paths(ctx, previous)['teacher']
    return {'teacher': teacher, NAME: folder}


def _bank(fusion, split):
    # 不调用 fusion._bank：它会在缺片时自动补跑 Liquid。这里严格只读已有的分片。
    from safetensors import safe_open
    ctx, pc = fusion.ctx, fusion.pc
    rows, groups, previous = fusion._dataset(split)
    paths = _paths(fusion, split, rows, previous)
    positions = pc._positions(ctx, fusion.grid, rows, groups, fusion.ood)
    if split == 'train' and set(positions) != {i for i, r in enumerate(rows) if r['split'] in ('train', 'dev')}:
        raise ValueError('训练样本与开发分区不一致，拒绝读取测试行')
    shards = defaultdict(list)
    for i in sorted(positions):
        shards[i//ctx.SHARD*ctx.SHARD].append(i)
    missing = [ctx.shard_path(d, start) for d in paths.values() for start in shards
               if not ctx.shard_path(d, start).is_file()]
    if missing:
        raise FileNotFoundError(f'{split} 缺少 {len(missing)} 片，首个：{missing[0]}。未启动模型或补算缓存。')
    print(f'{split}: {len(positions)} 条，每个来源 {len(shards)} 片；校验第五轮缓存。')
    for start, ids in ctx.tqdm(shards.items(), desc='核对六层分片元数据'):
        with safe_open(str(ctx.shard_path(paths[NAME], start)), framework='pt', device='cpu') as file:
            _validate_shard(file, paths[NAME], ids, positions)
    reader = copy(ctx)
    reader.MODELS = {**ctx.MODELS, NAME: (*ctx.MODELS[NAME][:2], len(LAYERS)*DIM)}
    return pc._bank(reader, paths, positions)


def _route_stats(ctx, model, label, bank, rows, groups):
    """仅汇总正文。每层均值是分配概率，不是去掉该层后性能会下降的幅度。"""
    torch = ctx.torch
    indices, residual, _ = _layout(label)
    alpha = float(model.alpha.detach().cpu()) if residual else None
    # 训练和 dev 共用一份 bank；只取当前评测组，不能遍历 bank 的所有行。
    selected = sorted((i for g in groups for i in g), key=lambda i: bank.slices[i].start)
    kinds = sorted({rows[i]['kind'] for i in selected})
    kind_id = {k: j for j, k in enumerate(kinds)}
    ids, changed, body = [], [], []
    for i in selected:
        mask, diff = bank.positions[i]
        ids.append(np.full(len(mask), kind_id[rows[i]['kind']], dtype=np.int32))
        body.append(mask)
        changed.append(diff)
    values = bank.data[NAME]
    with torch.no_grad():
        # 每次只拼接少量选中行，避免长文本时再复制整个特征库。
        chunks = []
        for start in range(0, len(selected), 16):
            x = torch.cat([values[bank.slices[i]] for i in selected[start:start+16]])
            chunks.append(model.routes(x))
        probs = torch.cat(chunks).cpu().numpy()
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1., atol=1e-5):
        raise FloatingPointError(f'{label} 的路由概率异常')
    ids, body, changed = map(np.concatenate, (ids, body, changed))
    masks = {'all': body, 'changed': changed & body}
    masks.update({k: body & (ids == j) for k, j in kind_id.items()})
    result = []
    for group, mask in masks.items():
        if not mask.any():
            continue
        w = probs[mask].astype(np.float64)
        means, stds = w.mean(0), w.std(0)
        for j, layer in enumerate(indices):
            result.append(dict(model=label, group=group, tokens=len(w), layer=layer,
                               mean=float(means[j]), std=float(stds[j]), alpha=alpha,
                               branch='auxiliary' if residual else 'main'))
    return result


class MixStudy:
    def __init__(self, fusion, dense, seed):
        self.fusion = fusion
        self.pc = fusion.pc
        self.ctx = copy(fusion.ctx)
        # fusion.ctx.Adapter 是第五轮投影，不能原地覆盖，也不能拿它当 C3 残差头。
        self.ctx.Adapter = lambda cfg: _model(cfg, dense)
        self.configs = _configs(self.ctx, fusion, seed)
        self.experiment = Path(self.ctx.CACHE)/VERSION/self.ctx.signature(self.configs)
        self.train_groups, self.dev_groups = fusion.train_groups, fusion.dev_groups
        print('第六轮目录：', self.experiment)
        print('同一 C3 头；额外参数：', {k: _extra_params(k) for k in VARIANTS})

    def train(self, epochs=20):
        """目标总轮数；断点和最优权重只写入 layer-mix-v1。"""
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError('epochs 必须是正整数')
        bank = _bank(self.fusion, 'train')
        results = {}
        for label, cfg in self.configs.items():
            best, metrics = self.pc._fit(self.ctx, self.experiment/label, cfg, bank,
                                         self.train_groups, self.dev_groups, epochs)
            results[label] = dict(best_epoch=best, completed=epochs, scores=metrics, baseline=BASE)
        self.ctx.record(self.experiment/'completed.json', dict(epochs=epochs, configs=self.configs))
        return self._report('dev', epochs, bank, self.ctx.ROWS, self.dev_groups, results)

    def _restore(self, label):
        model = self.ctx.Adapter(self.configs[label]['adapter'])
        state = self.ctx.load_file(str(self.experiment/label/'best.safetensors'))
        model.load_state_dict(state, strict=True)
        return model.to(self.ctx.DEVICE).eval()

    def evaluate(self, new=True):
        """优先看 new384，再看 ood850；二者不参与检查点选择。"""
        epochs, best = self.pc.Study._weights(self)
        split = 'new384' if new else 'ood850'
        rows, groups, _ = self.fusion._dataset(split)
        bank = _bank(self.fusion, split)
        results = {label: dict(best_epoch=best[label], completed=epochs, baseline=BASE) for label in VARIANTS}
        return self._report(split, epochs, bank, rows, groups, results)

    def _report(self, split, epochs, bank, rows, groups, results):
        import pandas as pd
        folder = self.experiment / f'{split}-e{epochs}'
        routes, counts = [], {}
        for label, cfg in self.configs.items():
            model = self._restore(label)
            counts[label] = sum(p.numel() for p in model.parameters())
            if 'scores' not in results[label]:
                results[label]['scores'] = self.pc._measure(self.ctx, model, bank, groups, rows, NAME, cfg['margin'])
            routes.extend(_route_stats(self.ctx, model, label, bank, rows, groups))
            del model
        table = self.pc._table(self.ctx, folder, results)
        table['params'] = [counts[label] for label in table.index]
        table['delta_cos_change'] = table.delta_cos - table.loc[BASE, 'delta_cos']
        routing = pd.DataFrame(routes)
        self.ctx.atomic(folder/'routes.csv', lambda p: routing.to_csv(p, index=False))
        self.ctx.atomic(folder/'mix.csv', lambda p: table.to_csv(p))
        print('正文平均层权重；E3/E4 只列增量分支，末层主路始终保留，空白表示不参与混合。')
        main = routing[routing.group == 'all']
        print(main.pivot(index='model', columns='layer', values='mean').round(4).to_string(na_rep=''))
        print('残差强度：', main.dropna(subset=['alpha']).groupby('model').alpha.first().round(5).to_dict())
        return table


def _session(ns):
    fusion = ns.get('fusion')
    if fusion is None or 'Adapter' not in ns:
        raise RuntimeError('请在原 Notebook 已有 fusion 和 Adapter 的会话运行，不用重新训练。')
    ctx = fusion.ctx
    if (fusion.source['version'] != 'fusion-v1' or tuple(fusion.source['taps']) != LAYERS
            or fusion.source['model'] != ctx.model_spec(NAME) or fusion.pc.VERSION != 'paired-v1'
            or ctx.MODELS[NAME][2] != DIM or ctx.DEVICE != 'cuda'):
        raise ValueError('需要原第五轮 fusion-v1、第四轮 paired-v1 和 GPU 会话')
    fusion.pc._check_source(ctx)
    return fusion, ns['Adapter']


def prepare(ns, seed=None):
    """复用 fusion 对象和原始 Adapter；不重新初始化分词器，不下载或重新提取任何特征。"""
    fusion, dense = _session(ns)
    return MixStudy(fusion, dense, fusion.ctx.SEED if seed is None else int(seed))


def self_test(ns):
    """只在 CPU 用合成六层张量和真实 C3 头验证初始化、路由及梯度，不写训练目录。"""
    fusion, dense = _session(ns)
    ctx, torch = fusion.ctx, fusion.ctx.torch
    configs = _configs(ctx, fusion, ctx.SEED)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        x = torch.randn(6, len(LAYERS)*DIM)
        y = torch.randn(6, 4096)
        mask = torch.ones(6, dtype=torch.bool)
        for label, cfg in configs.items():
            torch.default_generator.manual_seed(ctx.SEED)
            model = _model(cfg['adapter'], dense)
            size = sum(p.numel() for p in model.parameters())
            if label == BASE:
                base_size = size
                base_state = {k: v.detach().clone() for k, v in model.head.state_dict().items()}
                base_y = model.head(x[:, -DIM:], None)[0].detach()
            assert size == base_size + _extra_params(label)
            for k, v in model.head.state_dict().items():
                torch.testing.assert_close(v, base_state[k], rtol=0, atol=0)
            weights = model.routes(x)
            torch.testing.assert_close(weights.sum(1), torch.ones(len(x)))
            pred, aux, _ = model(x)
            if label == BASE or _layout(label)[1]:
                torch.testing.assert_close(pred, base_y, rtol=0, atol=0)
            elif label == 'E1-scalar':
                uniform_y = pred.detach()
            else:
                torch.testing.assert_close(pred, uniform_y)
            # 检查真实 C3 的联合目标。残差模型在第一步只打开 alpha，第二步才能更新路由。
            opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                pred, aux, _ = model(x)
                delta, rank, _, _ = fusion.pc._pair_terms(torch, pred, y, cfg['margin'])
                loss = ctx.objective(pred, y, mask, aux) + cfg['alpha']*delta + cfg['beta']*rank
                loss.backward()
                assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
                if step and label != BASE:
                    param = model.router.weight if _layout(label)[2] else model.logits
                    assert param.grad.norm().item() > 0, label
                opt.step()
            if _layout(label)[2]:
                assert model.routes(x).std(dim=0).max().item() > 0
            del model, opt, pred, loss, delta, rank
    print('CPU 自检通过：相同 C3 初始化、参数差异、残差起点、分层权重和两步反向传播。')
