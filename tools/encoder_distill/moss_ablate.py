"""第六轮补充：复用 E1 和六层特征，先免训练消融，再按需重训指定的短路径。

在已有 study_e、mix 和 fusion 的 Colab 会话上传这个文件：
    import moss_ablate as ab
    study_f = ab.prepare(globals())
    frozen = study_f.evaluate()  # F0..F9，先 new384 再 ood850
    # 读完两套结果再按需调用，不包含在 evaluate() 中：
    recovered = study_f.refit(['F4', 'F5'], epochs=20)

训练和评测均在缓存张量上进行，exit_layer 只表示依赖的最后一个块，不是测速结果。
"""
from __future__ import annotations

from copy import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace


VERSION = 'tap-ablation-v1'
SOURCE = 'E1-scalar'
LAYERS = (0, 2, 5, 8, 11, 14)
KEEP = {
    'F0': LAYERS,
    'F1': (2, 5, 8, 11, 14),
    'F2': (0, 5, 8, 11, 14),
    'F3': (5, 8, 11, 14),
    'F4': (5, 8, 11),
    'F5': (0, 2, 5, 8, 11),
    'F6': (0, 2, 5, 8),
    'F7': (5, 8),
    'F8': (5,),
    'F9': (11,),
}
SPLITS = {'new384': 192, 'ood850': 425}
METRICS = ('macro_cos', 'macro_rmse', 'pair_match', 'delta_cos', 'gap', 'ties', 'token_rmse')


def _indices(label):
    return [LAYERS.index(i) for i in KEEP[label]]


def _choices(labels):
    if isinstance(labels, str):
        labels = [labels]
    labels = tuple(labels)
    if not 1 <= len(labels) <= 3 or len(set(labels)) != len(labels) or not set(labels) <= set(KEEP)-{'F0'}:
        raise ValueError('显式传入 1 至 3 个不同的 F1–F9 标签。F0 始终使用原 E1。')
    return tuple(sorted(labels))


def _projector(torch, head, label, initial=None):
    """只在保留的特征上做 LayerNorm 和 softmax，绝不修改 E1 的参数。"""
    indices = _indices(label)
    dim = 1024

    class Selected(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = head
            # 单层权重恒为 1，不训练没有梯度信号的单元素 softmax。
            if len(indices) == 1:
                self.register_buffer('logits', torch.zeros(1))
            else:
                logits = torch.zeros(len(indices)) if initial is None else initial.detach()[indices].clone()
                self.logits = torch.nn.Parameter(logits)

        def mix(self, x):
            if x.ndim != 2 or x.shape[1] != len(LAYERS)*dim:
                raise ValueError('需要第五轮 [S, 6144] 缓存，层顺序为 0/2/5/8/11/14')
            h = x.float().reshape(len(x), len(LAYERS), dim)
            if label != 'F0':
                h = h[:, indices, :]
            values = torch.nn.functional.layer_norm(h, (dim,))
            weights = self.logits.softmax(0).view(1, -1, 1)
            return (values * weights).sum(dim=1)

        def forward(self, x, grams=None):
            return self.head(self.mix(x), None)

    return Selected()


def _check_f0(reference, actual, split):
    """原 E1 是唯一外部基准；连分类结果也检查，避免命中其他实验的缓存。"""
    if actual['pairs'] != SPLITS[split] or reference['pairs'] != actual['pairs']:
        raise ValueError(f'{split}: F0 样本对数与 E1 报告不一致')
    if set(reference['by_kind']) != set(actual['by_kind']):
        raise ValueError(f'{split}: F0 与 E1 的类别不同')
    for kind in (None, *reference['by_kind']):
        left = reference if kind is None else reference['by_kind'][kind]
        right = actual if kind is None else actual['by_kind'][kind]
        for key in ('pairs', *METRICS):
            if key == 'token_rmse' and kind is not None:
                continue
            if not math.isclose(left[key], right[key], rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError(f'{split}/{kind or "all"}: F0 的 {key}={right[key]:.7g}，'
                                 f'原 E1 为 {left[key]:.7g}，停止比较。检查设备、权重和分词器。')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _distill_configs(source_cfg, labels):
    # 沿用 E1 的同一 C3 初始化和 paired-v1 的批次、种子、学习率及损失。
    return {label: dict(source_cfg, version=VERSION, adapter=dict(
        version=VERSION, label=label, layers=list(KEEP[label]), source_head=source_cfg['adapter']))
        for label in labels}


def _report(ctx, pc, folder, split, results, weights, original, frozen=None):
    import pandas as pd
    table = pc._table(ctx, folder, results)
    base = results['F0']['scores']
    detail, layer_rows = [], []
    for label in table.index:
        score = results[label]['scores']
        selected = KEEP[label]
        counts = score['by_kind'].values()
        table.loc[label, 'exit_layer'] = max(selected)
        table.loc[label, 'taps'] = len(selected)
        table.loc[label, 'original_mass'] = sum(original[i] for i in _indices(label))
        table.loc[label, 'delta_cos_change'] = score['delta_cos'] - base['delta_cos']
        table.loc[label, 'rmse_pct'] = 100 * (score['macro_rmse'] / base['macro_rmse'] - 1)
        table.loc[label, 'matched_equiv'] = sum(c['pairs']*c['pair_match'] for c in counts)
        if frozen is not None:
            before = frozen[label]['scores']
            table.loc[label, 'refit_rmse_change'] = score['macro_rmse'] - before['macro_rmse']
            table.loc[label, 'refit_match_pp'] = 100 * (score['pair_match'] - before['pair_match'])
        for kind, item in score['by_kind'].items():
            ref = base['by_kind'][kind]
            detail.append(dict(model=label, kind=kind, pairs=item['pairs'],
                               rmse_change=item['macro_rmse']-ref['macro_rmse'],
                               match_pp=100*(item['pair_match']-ref['pair_match']),
                               delta_cos_change=item['delta_cos']-ref['delta_cos']))
        layer_rows.append(dict(model=label, **{f'L{layer}': value for layer, value in zip(selected, weights[label], strict=True)}))
    table[['exit_layer','taps']] = table[['exit_layer','taps']].astype(int)
    for name, frame in [('ablation', table.reset_index()), ('weights', pd.DataFrame(layer_rows).fillna(0)),
                        ('by_kind_vs_F0', pd.DataFrame(detail))]:
        ctx.atomic(folder/f'{name}.csv', lambda p: frame.to_csv(p, index=False))
    cols = ['exit_layer', 'macro_rmse', 'rmse_pct', 'pair_match', 'match_pp', 'delta_cos_change']
    if frozen is not None:
        cols += ['refit_rmse_change', 'refit_match_pp']
    print(f'{split} 相对 F0：rmse_pct 越低越好，match_pp 与 delta_cos_change 越高越好。')
    print(table[cols].round(5).to_string())
    return table


class Ablation:
    def __init__(self, mix, study):
        self.mix, self.study = mix, study
        self.ctx, self.pc = study.ctx, study.pc
        self.torch = self.ctx.torch
        self.cfg = study.configs[SOURCE]
        self.epochs, best = self.pc.Study._weights(study)
        self.best = best[SOURCE]
        self.original = study._restore(SOURCE).requires_grad_(False)
        self.weights = self.original.logits.detach().softmax(0).cpu().tolist()
        if len(self.weights) != len(LAYERS) or not all(math.isfinite(w) for w in self.weights):
            raise ValueError('E1 的六层权重不完整或非有限')
        self.identity = dict(version=VERSION, source=study.experiment.name, best=self.best,
                             epochs=self.epochs, weights=self.weights, masks={k:list(v) for k,v in KEEP.items()})
        self.root = Path(self.ctx.CACHE)/VERSION/self.ctx.signature(self.identity)
        self.references = {}
        for split, pairs in SPLITS.items():
            path = study.experiment/f'{split}-e{self.epochs}'/'results.json'
            if not path.is_file():
                raise FileNotFoundError(f'找不到第六轮 {split} 的 results.json：{path}。不会自动重新评测。')
            row = _read(path)[SOURCE]
            if row['completed'] != self.epochs or row['best_epoch'] != self.best or row['scores']['pairs'] != pairs:
                raise ValueError(f'{split}: E1 报告和已选权重不是同一轮')
            self.references[split] = row['scores']
        print('只读 E1，最佳轮次', self.best, '层权重 (%)', dict(zip(LAYERS, [round(100*w, 3) for w in self.weights])))
        print('补充实验目录：', self.root)

    def _fixed(self, label):
        # 共享已冻结的头，只有本次局部包装器包含选中的标量；不原地屏蔽或还原 logits。
        return _projector(self.torch, self.original.head, label, self.original.logits).to(
            self.ctx.DEVICE).requires_grad_(False).eval()

    def _fresh(self, adapter):
        # 先构造相同 seed 下的原版 E1，取其尚未训练的头。绝不把原最优头作为新轮次的起点。
        head = self.ctx.Adapter(adapter['source_head']).head
        return _projector(self.torch, head, adapter['label'])

    def _measure(self, split, models, folder, frozen=None):
        rows, groups, _ = self.study.fusion._dataset(split)
        bank = self.mix._bank(self.study.fusion, split)
        results, weights = {}, {}
        for label, (model, epoch, completed) in models.items():
            score = self.pc._measure(self.ctx, model, bank, groups, rows,
                                     self.cfg['student']['name'], self.cfg['margin'])
            if label == 'F0':
                _check_f0(self.references[split], score, split)
                print(f'{split}: F0 与 E1 原报告一致。')
            weights[label] = model.logits.detach().softmax(0).cpu().tolist()
            results[label] = dict(best_epoch=epoch, completed=completed, scores=score,
                                  layers=list(KEEP[label]), weights=weights[label], baseline='F0')
        table = _report(self.ctx, self.pc, folder/split, split, results, weights, self.weights, frozen)
        return table

    def evaluate(self):
        """只对同一份 E1 屏蔽取层点；不调用训练器或编码器。"""
        folder = self.root/'frozen'
        self.ctx.record(folder/'source.json', self.identity)
        models = {label:(self._fixed(label), self.best, self.epochs) for label in KEEP}
        return {split: self._measure(split, models, folder) for split in SPLITS}

    def _frozen_results(self, split, labels):
        folder = self.root/'frozen'
        file = folder/split/'results.json'
        if not file.is_file() or _read(folder/'source.json') != self.identity:
            raise RuntimeError(f'请先执行 study_f.evaluate() 完成 {split} 的免训练消融')
        results = _read(file)
        _check_f0(self.references[split], results['F0']['scores'], split)
        for label in labels:
            if (results[label]['layers'] != list(KEEP[label]) or
                    results[label]['scores']['pairs'] != SPLITS[split]):
                raise ValueError(f'{split} / {label} 免训练结果与所选方案不一致')
        return results

    def refit(self, labels, *, epochs=20):
        """仅重训显式选择的候选。沿用 E1 训练规则，从相同初始头和均匀 logits 起步。

        每组单独存档；改变候选列表仍可复用已训练的组。epochs 是目标总轮数。
        返回两套结果，其中 refit_* 对比同一层集合在未重训时的表现。
        """
        labels = _choices(labels)
        if type(epochs) is not int or epochs < 1:
            raise ValueError('epochs 必须为正整数')
        frozen = {split:self._frozen_results(split, labels) for split in SPLITS}
        configs = _distill_configs(self.cfg, labels)
        ctx = copy(self.ctx)
        ctx.Adapter = self._fresh
        folder = self.root/'refit'
        bank = self.mix._bank(self.study.fusion, 'train')
        models = {'F0': (self._fixed('F0'), self.best, self.epochs)}
        for label, cfg in configs.items():
            # 以配置签名隔离每个候选，不把列表成员或评测集内容用作训练信号。
            run = folder/'runs'/ctx.signature(cfg)
            best, _ = self.pc._fit(ctx, run/label, cfg, bank, self.study.train_groups,
                                   self.study.dev_groups, epochs)
            ctx.record(run/'completed.json', dict(epochs=epochs, configs={label:cfg}))
            owner = SimpleNamespace(experiment=run, configs={label:cfg}, ctx=ctx)
            self.pc.Study._weights(owner)
            model = self._fresh(cfg['adapter'])
            model.load_state_dict(ctx.load_file(str(run/label/'best.safetensors')), strict=True)
            models[label] = (model.to(ctx.DEVICE).requires_grad_(False).eval(), best, epochs)
        del bank
        report = folder/('reports-'+'-'.join(labels)+f'-e{epochs}')
        ctx.record(report/'checkpoints.json', {label: str(folder/'runs'/ctx.signature(cfg)/label)
                                               for label, cfg in configs.items()})
        return {split:self._measure(split, models, report, frozen[split]) for split in SPLITS}


def prepare(ns):
    """用原 Colab 会话中的 mix 和 study_e，既不重启，也不重新初始化分词器。"""
    mix, study = ns.get('mix'), ns.get('study_e')
    if mix is None or study is None:
        raise RuntimeError('缺少 mix 或 study_e，请在已完成第六轮的原会话运行。')
    if (mix.VERSION != 'layer-mix-v1' or study.pc.VERSION != 'paired-v1' or
            tuple(mix.LAYERS) != LAYERS or mix.DIM != 1024 or SOURCE not in study.configs):
        raise ValueError('需要 layer-mix-v1 的 E1-scalar 和原始六层缓存')
    cfg = study.configs[SOURCE]
    if (cfg['mode'] != 'both' or cfg['adapter']['label'] != SOURCE or cfg['source'] != study.fusion.source
            or tuple(cfg['adapter']['layers']) != LAYERS or cfg['student']['name'] != mix.NAME):
        raise ValueError('E1 的学生或抽层配置不匹配')
    study.pc._check_source(study.ctx)
    return Ablation(mix, study)


def self_test():
    """用小型合成张量检查重归一化、被屏蔽层隔离、训练梯度和不修改原参数。"""
    import torch
    import torch.nn.functional as F

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(230)
        x = torch.randn(4, len(LAYERS)*1024)
        blocks = x.view(len(x), len(LAYERS), 1024)
        normed = F.layer_norm(blocks, (1024,))
        logits = torch.linspace(-1., 1., len(LAYERS))
        original = logits.clone()
        for label in KEEP:
            selected = _indices(label)
            model = _projector(torch, torch.nn.Identity(), label, logits)
            mask = torch.zeros(len(LAYERS), dtype=torch.bool)
            mask[selected] = True
            weights = logits.softmax(0) * mask
            expected = (normed*(weights/weights.sum())[None, :, None]).sum(1)
            torch.testing.assert_close(model.mix(x), expected, atol=1e-6, rtol=1e-5)
            other = blocks.clone()
            other[:, ~mask, :] = torch.randn_like(other[:, ~mask, :])
            torch.testing.assert_close(model.mix(x), model.mix(other.flatten(1)), rtol=0, atol=0)
            if len(selected) > 1:
                fresh = _projector(torch, torch.nn.Identity(), label)
                fresh.mix(x)[:, 0].sum().backward()
                assert torch.isfinite(fresh.logits.grad).all() and fresh.logits.grad.norm() > 0
            else:
                assert not model.logits.requires_grad
        torch.testing.assert_close(original, logits, atol=0, rtol=0)
    print('F0–F9 合成自检通过：权重归一化、屏蔽层隔离、训练梯度、原始 logits 保护。')
