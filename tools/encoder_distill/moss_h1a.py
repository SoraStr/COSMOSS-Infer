"""H1-A：保留原 Colab 会话，使用新语料从头训练 E1，不修改旧 ROWS、CACHE 和权重。

    import moss_h1a as ha
    run_h1 = ha.prepare(experiment, h1)
    run_h1.extract()
    dev_h1 = run_h1.train(epochs=20)
    images_h1 = run_h1.compare(h0)
    display(images_h1.gallery)

特征按 train/dev/test 隔离。test() 只在实验方案最终确定后手动调用。
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import random
import time

import numpy as np

import moss_downstream as gd
from moss_h1_cache import Features, GIB, STUDENT, TEACHER


VERSION = 'h1a-v1'
LABEL = 'H1-A'


def _plan(groups, sizes, budget, seed=None):
    """每条文本每轮只进入一次基础目标，原句和改句在同一批。"""
    pairs = [g for g in groups if len(g) == 2]
    singles = [g[0] for g in groups if len(g) == 1]
    if len(singles)+len(pairs) != len(groups) or budget < 1:
        raise ValueError('只允许单例和二元组，且 Token 预算必须为正')
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(pairs)
        rng.shuffle(singles)
    # 优先让每个配对批包含一个差分组，其余空间由独立文本填满。超预算的组独占一批。
    result, cursor = [], 0
    for pair in pairs:
        cost = sum(sizes[i] for i in pair)
        start = cursor
        while cursor < len(singles) and cost + sizes[singles[cursor]] <= budget:
            cost += sizes[singles[cursor]]
            cursor += 1
        result.append(([pair], singles[start:cursor]))
    while cursor < len(singles):
        start, cost = cursor, 0
        while cursor < len(singles) and (cursor == start or cost + sizes[singles[cursor]] <= budget):
            cost += sizes[singles[cursor]]
            cursor += 1
        result.append(([], singles[start:cursor]))
    if seed is not None:
        rng.shuffle(result)
    return result


def _batch(ctx, pc, bank, pairs, singles):
    torch = ctx.torch
    # _arrays 把配对两端排在前面，池化矩阵对全部独立文本列均为零。
    index, body, pool = pc._arrays(bank, pairs, singles)
    index = torch.as_tensor(index, device=ctx.DEVICE)
    x = bank.data[STUDENT].index_select(0, index)
    y = bank.data[TEACHER].index_select(0, index).float()
    return x, y, torch.as_tensor(body, device=ctx.DEVICE), torch.as_tensor(pool, device=ctx.DEVICE)


def _step(ctx, pc, cfg, model, optimizer, batch, pair_weight):
    torch = ctx.torch
    x, y, body, pool = batch
    optimizer.zero_grad(set_to_none=True)
    pred, balance, _ = model(x, None)
    base = ctx.objective(pred, y, body, balance)
    if len(pool):
        delta, rank, _, _ = pc._pair_terms(torch, pool @ pred, pool @ y, cfg['margin'])
    else:
        delta = rank = base.new_zeros(())
    loss = base + pair_weight * (cfg['alpha']*delta + cfg['beta']*rank)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return torch.stack((loss, base, delta, rank)).detach()


def _epoch(run, model, optimizer, bank, epoch):
    ctx, pc, cfg = run.ctx, run.pc, run.cfg
    model.train()
    plan = _plan(run.cache.groups['train'], run.cache.sizes, cfg['batch'], cfg['seed']+epoch)
    count = sum(len(p) for p, _ in plan)
    # C3 原先每批都含配对。按批次均值计算时，补偿纯单例批，不重复抽取原句。
    weight = len(plan)/count
    totals = ctx.torch.zeros(4, dtype=ctx.torch.float64, device=ctx.DEVICE)
    for step, (pairs, singles) in enumerate(plan):
        batch = _batch(ctx, pc, bank, pairs, singles)
        totals += _step(ctx, pc, cfg, model, optimizer, batch, weight)
        if not step and not epoch and ctx.DEVICE == 'cuda':
            print(f'首个训练批次完成，PyTorch 峰值分配 {ctx.torch.cuda.max_memory_allocated()/GIB:.2f} GiB', flush=True)
    total, base, delta, rank = totals.tolist()
    return dict(steps=len(plan), pairs=count, total=total/len(plan), base=base/len(plan),
                delta=delta/count, rank=rank/count, pair_weight=weight)


def _summary(values):
    # 每行是正文 Token 数、Cosine 之和、相对平方误差之和。两种 RMSE 均在平均后开方。
    n, cos, mse = np.asarray(values, dtype=np.float64).T
    if not np.isfinite([n, cos, mse]).all() or np.any(n <= 0):
        raise ValueError('评估中出现空正文或非有限值')
    return dict(samples=len(n), tokens=int(n.sum()), token_cosine=float(cos.sum()/n.sum()),
                token_rmse=math.sqrt(mse.sum()/n.sum()), sample_cosine=float((cos/n).mean()),
                sample_rmse=math.sqrt((mse/n).mean()))


def _measure(run, model, bank, split):
    ctx, cache = run.ctx, run.cache
    if split not in ('dev', 'test') or any(len(g) != 1 for g in cache.groups[split]):
        raise ValueError('评测分区必须只含未增强的独立文本')
    values, langs, sources = [], [], []
    model.eval()
    with ctx.torch.no_grad():
        for _, ids in _plan(cache.groups[split], cache.sizes, 4096):
            x, y, body, _ = _batch(ctx, run.pc, bank, [], ids)
            cos, rel2 = ctx.errors(model(x, None)[0], y)
            metrics = ctx.torch.stack((body.float(), cos*body, rel2*body), 1).cpu().numpy()
            starts = np.cumsum([0]+[cache.sizes[i] for i in ids[:-1]])
            values.extend(np.add.reduceat(metrics, starts, axis=0, dtype=np.float64))
            langs.extend(cache.rows[i]['language'] for i in ids)
            sources.extend(cache.rows[i]['source'] for i in ids)
    def grouped(keys):
        return {key: _summary([v for v, k in zip(values, keys, strict=True) if k == key]) for key in sorted(set(keys))}
    return dict(**_summary(values), by_language=grouped(langs), by_source=grouped(sources))


def _show(report):
    import pandas as pd
    rows = []
    for label, metrics in (('G1', report['baseline']), (LABEL, report['scores'])):
        for section, data in [('all', metrics), *metrics['by_language'].items(), *metrics['by_source'].items()]:
            fields = ('samples', 'tokens', 'token_cosine', 'token_rmse', 'sample_cosine', 'sample_rmse')
            rows.append(dict(model=label, subset=section, **{k: data[k] for k in fields}))
    table = pd.DataFrame(rows).set_index(['subset', 'model']).sort_index()
    print(report['split'], '正文指标；按开发集 Token RMSE 选出的轮次：', report['best_epoch'])
    print(table.round(5).to_string())
    return table


def _setup(exp, cache):
    ctx, old = exp.ctx, exp.configs['G1']
    if (old['mode'] != 'both' or old['adapter']['label'] != 'E1-scalar' or
            tuple(old['adapter']['layers']) != tuple(exp.mf.TAPS) or old['paired_version'] != exp.study.pc.VERSION or
            ctx.signature(old) != exp.manifest['weights']['G1']['config']):
        raise ValueError('G1 不是第七轮使用的完整 E1 / C3 配置')
    keys = ('adapter', 'mode', 'seed', 'lr', 'batch', 'alpha', 'beta', 'margin', 'paired_version')
    return dict(version=VERSION, features=cache.key, source=cache.spec['corpus'],
                g1=exp.manifest['weights']['G1']['sha256'], selection='dev.token_rmse',
                **{k: deepcopy(old[k]) for k in keys})


class Study:
    def __init__(self, exp, cache):
        self.exp, self.ctx, self.pc, self.cache = exp, exp.ctx, exp.study.pc, cache
        self.cfg = _setup(exp, cache)
        self.root = Path(self.ctx.CACHE).parent/VERSION/self.ctx.signature(self.cfg)
        self.checkpoint = self.root/'resume.pt'
        self.weights = self.root/'best.safetensors'
        config = self.root/'run.json'
        doc = dict(config=self.cfg, features=cache.spec)
        if config.exists():
            if gd._read(config) != doc:
                raise ValueError('已有 H1-A 训练配置不符，未覆盖')
        else:
            self.ctx.record(config, doc)
        n = sum(len(g) == 2 for g in cache.groups['train'])
        print('训练单例', len(cache.groups['train'])-n, '差分对', n, '开发', len(cache.groups['dev']),
              '保留测试', len(cache.groups['test']))
        print('独立检查点及报告目录：', self.root)

    def extract(self, *, include_test=True):
        self.cache.extract(include_test=include_test)

    def _fresh(self):
        torch = self.ctx.torch
        with torch.random.fork_rng():
            torch.manual_seed(self.cfg['seed'])
            model = self.ctx.Adapter(self.cfg['adapter'])
        return model.to(self.ctx.DEVICE)

    def _baseline(self, bank, split):
        exp = self.exp
        model = gd._load_head(exp.study, 'G1', exp.paths['G1'], exp.configs['G1'], exp.manifest['weights']['G1'])
        return _measure(self, model, bank, split)

    def _publish(self, state):
        ctx = self.ctx
        step = state['best_epoch']
        meta = {'config': self.root.name, 'best_epoch': str(step)}
        ctx.dump_tensors(self.weights, state['best_weights'], meta)
        history = state['history']
        ctx.record(self.root/'history.json', history)
        report = dict(config=self.root.name, split='dev', completed=len(history), best_epoch=step,
                      scores=history[step-1]['dev'], baseline=state['baseline'], weights=gd._digest(self.weights))
        ctx.record(self.root/'dev.json', report)
        return report

    def _best(self):
        report = gd._read(self.root/'dev.json')
        if report['config'] != self.root.name or report['weights'] != gd._digest(self.weights):
            raise ValueError('最佳权重与开发集记录不符，请按原目标轮数重新执行 train 恢复导出')
        model = self._fresh()
        model.load_state_dict(self.ctx.load_file(str(self.weights)), strict=True)
        return model.requires_grad_(False).eval(), report

    def _fit(self, epochs):
        ctx, torch, cfg = self.ctx, self.ctx.torch, self.cfg
        state = None
        if self.checkpoint.is_file():
            state = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
            done = self.pc._resume(self.root, cfg, state)
            if done > epochs:
                raise ValueError(f'已训练 {done} 轮，不能把目标总轮数调低')
            if done == epochs:
                print('已完成目标轮数，仅恢复导出，不再更新参数。')
                return self._publish(state)
            print(f'从第 {done} 轮末的模型和优化器继续。')
        if ctx.DEVICE == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        bank = self.cache.bank('train')
        model = self._fresh()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
        if state is None:
            baseline = self._baseline(bank, 'dev')
            print(f"原 G1 在同一开发集上的正文 RMSE：{baseline['token_rmse']:.5f}")
            state = dict(config=cfg, history=[], baseline=baseline, best_epoch=0)
        else:
            model.load_state_dict(state['model'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
        history = state['history']
        for epoch in range(len(history), epochs):
            start = time.monotonic()
            losses = _epoch(self, model, optimizer, bank, epoch)
            scores = _measure(self, model, bank, 'dev')
            record = dict(epoch=epoch+1, train=losses, dev=scores, seconds=round(time.monotonic()-start, 3),
                          layer_weights=model.logits.detach().softmax(0).cpu().tolist())
            json.dumps(record, allow_nan=False)
            if not history or scores['token_rmse'] < history[state['best_epoch']-1]['dev']['token_rmse']:
                state['best_epoch'] = epoch+1
                state['best_weights'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append(record)
            state.update(model=model.state_dict(), optimizer=optimizer.state_dict())
            ctx.atomic(self.checkpoint, lambda p: torch.save(state, p))
            language = ' '.join(f"{k}={v['token_rmse']:.4f}" for k, v in scores['by_language'].items())
            print(f"H1-A {epoch+1}/{epochs} steps={losses['steps']} loss={losses['total']:.5f} "
                  f"dev_rmse={scores['token_rmse']:.5f} {language} best={state['best_epoch']} "
                  f"{record['seconds']:.1f}s", flush=True)
        return self._publish(state)

    def train(self, epochs=20):
        """epochs 是目标总轮数。最佳权重仅按开发集正文 Token RMSE 选择。"""
        if type(epochs) is not int or epochs < 1:
            raise ValueError('epochs 必须为正整数')
        try:
            report = self._fit(epochs)
        finally:
            gd._release(self.ctx.torch)
        table = _show(report)
        self.ctx.atomic(self.root/'dev.csv', lambda p: table.to_csv(p))
        return table

    def test(self):
        """只在定稿后用最佳权重评估独立测试集；不更新权重。"""
        with gd._stage(self.ctx.torch):
            model, dev = self._best()
            bank = self.cache.bank('test')
            report = dict(dev, split='test', baseline=self._baseline(bank, 'test'),
                          scores=_measure(self, model, bank, 'test'))
            self.ctx.record(self.root/f"test-e{dev['completed']}.json", report)
            del bank, model
        return _show(report)

    def compare(self, h0, cases=None):
        """复用第七轮和 H0 的生成结果，不在训练阶段调用 DiT 或 VAE。"""
        from moss_h1_eval import compare
        return compare(self, h0, cases)


def prepare(experiment, h1, *, local='/content/moss-h1-features', encode_batch=16, liquid_batch=None):
    """默认两路共用 encode_batch。Liquid 批量校验超差时，仅加 liquid_batch=1 以复用教师缓存。"""
    experiment._check()
    ctx = experiment.ctx
    if not ctx.ALLOW_LIQUID_CODE or ctx.DEVICE != 'cuda' or not ctx.torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('需要原会话已授权的 Liquid 和支持 BF16 的 CUDA 环境')
    m = experiment.manifest
    if (not (experiment.root/'manifest.json').is_file() or m['teacher'] != ctx.model_spec(TEACHER)
            or m['student'] != ctx.model_spec(STUDENT) or m['feature_version'] != ctx.FEATURE_VERSION
            or m['limits'] != ctx.MAX_TOKENS or m['revision'] != gd.REVISION or m['pipeline_sha256'] != gd.PIPELINE_SHA256):
        raise ValueError('原实验清单或编码器配置不匹配，请先恢复第七轮会话')
    cache = Features(experiment, h1, local, encode_batch, liquid_batch=liquid_batch)
    return Study(experiment, cache)
