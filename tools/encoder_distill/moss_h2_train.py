"""H2 六组连续实验：复用 run_h1 和 h2_pairs。只训练新增残差模块。

    import moss_h2_train as ht
    trial = ht.prepare(run_h1, h2_pairs)
    reports = trial.train(epochs=20)
    photos = trial.evaluate(swap_study, joint_results)

目标轮数可增加，不能回退。每轮结束保存最新状态，最佳检查点按同一个开发集标准选择。
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np

import moss_downstream as gd
from moss_h1_audit import _identity
import moss_h2 as h2
import moss_h2_cache as cache
import moss_h2_quads as quads
import moss_h2_response as response


VERSION = 'h2-train-v1'
ARMS = ('H2-A', 'H2-B', 'H2-C', 'H2-D', 'H2-E', 'H2-F')
BASE = 'H2-0'
WEIGHTS = dict(local=.5, preserve=.25, first=.25, second=.25)


def _checked_arms(arms):
    arms = (arms,) if isinstance(arms, str) else tuple(arms)
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError(f'请选择不重复的训练组：{ARMS}')
    return arms


def _batches(groups, seed, size):
    # 保留 00/10/01/11 的顺序。所有组按完全相同的顺序、相同的累积步长更新。
    indices = list(groups)
    random.Random(seed).shuffle(indices)
    for i in range(0, len(indices), size):
        yield indices[i:i+size]


def _parameters(model):
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def _snapshot(model):
    return {k: v.detach().cpu().contiguous().clone() for k,v in _parameters(model).items()}


def _restore(model, state):
    if set(state) != set(_parameters(model)):
        raise ValueError('修正头参数缺失或包含冻结基线参数')
    # 只替换当前结构中的可训练参数，冻结的 base 来自已核对摘要的 H1-A。
    model.load_state_dict({**model.state_dict(), **state}, strict=True)


def _reduce(items):
    # 一条记录对应一个独立配对/四元组，保留区域误差、正文 Token 误差和两种响应误差。
    values = np.asarray(items, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('开发集没有有效记录或指标非有限')
    size, n, cos, se, local, first, second, quad = values.sum(axis=0)
    return dict(groups=len(values), rows=int(size), tokens=int(n), token_rmse=math.sqrt(se/n),
                token_cosine=float(cos/n), local_rmse=math.sqrt(local/size),
                first=float(first/len(values)), second=float(second/quad) if quad else None,
                quads=int(quad))


def _score(study, model, bank, refine):
    torch = study.ctx.torch
    model.eval()
    values, labels = [], []
    with torch.no_grad():
        for ids in study.cache.groups['dev']:
            out = response.group_loss(model, study.ctx, bank, ids, refine, evaluate=True)
            r = study.rows[ids[0]]
            labels.append((r['language'],r['kind']))
            values.append(torch.cat((out.metrics.flatten(), torch.stack((out.first,out.second)))))
    # 每种组大小只同步一次，避免按句等待 CUDA。
    stats = defaultdict(list)
    for size in (2,4):
        loc = [i for i,g in enumerate(study.cache.groups['dev']) if len(g)==size]
        if not loc:
            continue
        data = torch.stack([values[i] for i in loc]).cpu().numpy()
        for i,row in zip(loc,data,strict=True):
            ids = study.cache.groups['dev'][i]
            counts = np.array([study.cache.metadata[k].body.sum() for k in ids],dtype=np.float64)
            cos, mse, local = row[:-2].reshape(size,3).T
            sample = [size,counts.sum(),cos@counts,mse@counts,local.sum(),row[-2],row[-1],int(size==4)]
            language, kind = labels[i]
            for label in ('all', 'lang:'+language, 'task:'+kind):
                stats[label].append(sample)
    return {name:_reduce(group) for name,group in stats.items()}


def _epoch(study, model, optimizer, bank, refine, epoch):
    torch = study.ctx.torch
    model.train()
    cfg = study.cfg
    parameters = list(_parameters(model).values())
    batches = _batches(study.cache.groups['train'], cfg['seed']+epoch, cfg['accumulate'])
    total = torch.zeros(len(response.TERMS)+1, device=study.ctx.DEVICE, dtype=torch.float64)
    steps = groups = quads_seen = 0
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        for ids in batch:
            result = response.group_loss(model, study.ctx, bank, ids, refine)
            (result.loss/len(batch)).backward()
            total[0] += result.loss.detach()
            total[1:] += result.terms
            groups += 1
            quads_seen += int(len(ids)==4)
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        steps += 1
    values = total.tolist()
    parts = {k:v/(quads_seen if k=='second' else groups) for k,v in zip(response.TERMS,values[1:],strict=True)}
    return dict(loss=values[0]/groups, steps=steps, groups=groups, quads=quads_seen, **parts)


def _new_model(study, arm):
    model = h2.prepare(study.run_h1, arm, seed=study.cfg['seed'])
    if model.source_digest != study.cfg['base_digest']:
        raise ValueError('H1-A 最佳权重在实验中途发生变化')
    n = sum(p.numel() for p in _parameters(model).values())
    expected = 0 if arm==BASE else (5022603 if arm in h2.CROSS else 4661515)
    if n != expected:
        raise ValueError(f'{arm} 可训练参数量 {n} 与预算 {expected} 不符，请核对上传的 moss_h2.py')
    return model, n


def _validation(study, bank, refine):
    # 权重尚未更新，在真实教师目标上验证 F 组的两条监督各自能到达三个头。
    ids = next(g for g in study.cache.groups['train'] if study.rows[g[0]]['kind']=='bbox_context')
    model, _ = _new_model(study,'H2-F')
    i = ids[0]
    sl = bank.slices[i]
    torch = study.ctx.torch
    with torch.no_grad():
        before = model(bank.liquid[sl], bank.meta[i])
        if not torch.equal(before, model.base(bank.liquid[sl],None)[0].float()):
            raise ValueError('新交互分支未从零修正量开始')
        pooled = bank.masks[i][1] @ refine(bank.teacher[sl]).to(torch.bfloat16).float()
        if not torch.allclose(pooled,bank.targets[i],rtol=1e-4,atol=1e-5):
            raise ValueError('教师 Refiner 复算结果与分片不一致，未开始训练')
    norms = response.check_grad(model,study.ctx,bank,ids,refine)
    study.ctx.record(study.root/'gradient.json',dict(config=study.root.name, group=study.rows[i]['group'], norms=norms))


class Study:
    def __init__(self, run_h1, pairs, *, local, seed, lr, accumulate, encode_batch, quad_train, quad_dev):
        if not math.isfinite(lr) or lr<=0 or type(accumulate) is not int or accumulate<1 or type(seed) is not int:
            raise ValueError('学习率应为正，累积组数和种子应为整数')
        if h2.VERSION != 'h2-heads-v2' or set(h2.ARMS) != {BASE,*ARMS}:
            raise ValueError('请先重新加载本轮的 moss_h2.py')
        dev = _identity(run_h1)
        self.run_h1, self.ctx = run_h1,run_h1.ctx
        self.rows, source = quads.prepare(run_h1,pairs,train=quad_train,dev=quad_dev,seed=seed)
        self.cache = cache.Features(run_h1,self.rows,source,local,encode_batch)
        self.cfg = dict(version=VERSION, model=h2.VERSION, features=self.cache.key, source=source,
                        base=run_h1.root.name,base_digest=dev['weights'],seed=seed,lr=float(lr),
                        accumulate=accumulate,loss=WEIGHTS,selection='min dev.token_rmse (content)',
                        order='00,10,01,11',arms=list(ARMS),cross=list(h2.CROSS),second=['H2-F'],
                        code={Path(f).name:gd._digest(Path(f)) for f in
                              (__file__,h2.__file__,cache.__file__,response.__file__)})
        self.root = run_h1.root/VERSION/self.ctx.signature(self.cfg)
        doc = dict(config=self.cfg,features=self.cache.spec)
        path = self.root/'config.json'
        if path.exists():
            if gd._read(path)!=doc:
                raise ValueError('已有 H2 配置不一致，拒绝覆盖')
        else:
            self.ctx.record(path,doc)
        print('H2 独立检查点与报告：', self.root,flush=True)

    def _check(self):
        if (self.ctx.signature(self.cfg) != self.root.name or _identity(self.run_h1)['weights'] != self.cfg['base_digest']
                or gd._read(self.root/'config.json') != dict(config=self.cfg, features=self.cache.spec)):
            raise ValueError('训练配置或原 H1-A 权重已改变，请重新初始化')

    def _read(self, arm):
        path = self.root/arm/'dev.json'
        doc = gd._read(path)
        if (doc['config'] != self.root.name or doc['arm'] != arm or
                (arm!=BASE and doc['weights']!=gd._digest(path.parent/'best.safetensors'))):
            raise ValueError(f'{arm} 结果或权重摘要不匹配')
        return doc

    def best(self, arm):
        doc = self._read(arm)
        model, _ = _new_model(self,arm)
        if arm!=BASE:
            _restore(model,self.ctx.load_file(str(self.root/arm/'best.safetensors')))
        return model.eval().requires_grad_(False), doc

    def _publish(self, arm, state):
        folder = self.root/arm
        weight = folder/'best.safetensors'
        best = state['best_epoch']
        self.ctx.dump_tensors(weight,state['best_weights'],dict(arm=arm,run=self.root.name,epoch=str(best)))
        report = dict(arm=arm,config=self.root.name,params=state['params'],weights=gd._digest(weight),
                      completed=len(state['history']),best_epoch=best,scores=state['history'][best-1]['dev'])
        self.ctx.record(folder/'history.json', state['history'])
        self.ctx.record(folder/'dev.json', report)
        return report

    def _resume(self, arm, epochs):
        path = self.root/arm/'resume.pt'
        if not path.is_file():
            if (path.parent/'dev.json').exists():
                report = self._read(arm)
                if report['completed'] != epochs:
                    raise FileNotFoundError(f'{arm} 缺少优化器状态，不能改变总轮数')
                return report
            return None
        state = self.ctx.torch.load(path,map_location='cpu',weights_only=True)
        history = state['history']
        if (state['config'] != self.root.name or state['arm'] != arm or not history or
                [r['epoch'] for r in history] != list(range(1,len(history)+1)) or
                state['best_epoch'] != min(history,key=lambda r:r['dev']['all']['token_rmse'])['epoch']):
            raise ValueError(f'{arm} 断点不属于当前配置或轮次不连续')
        if len(history)>epochs:
            raise ValueError(f'{arm} 已有 {len(history)} 轮，不能回退到 {epochs}')
        if len(history)==epochs:
            if (path.parent/'dev.json').is_file() and (path.parent/'best.safetensors').is_file():
                doc = gd._read(path.parent/'dev.json')
                if doc['completed']==epochs and doc['weights']==gd._digest(path.parent/'best.safetensors'):
                    return self._read(arm)
            return self._publish(arm,state)
        return state

    def _fit(self, arm, bank, refine, epochs, state):
        torch = self.ctx.torch
        model, params = _new_model(self,arm)
        optimizer = torch.optim.AdamW(_parameters(model).values(),lr=self.cfg['lr'])
        if state is None:
            state = dict(arm=arm,config=self.root.name,params=params,history=[],best_epoch=0)
        else:
            _restore(model,state.pop('model'))
            optimizer.load_state_dict(state.pop('optimizer'))
        history = state['history']
        print(f'{arm}：{params:,} 可训练参数，从 {len(history)} 轮继续到 {epochs} 轮。',flush=True)
        for index in range(len(history),epochs):
            start = time.monotonic()
            losses = _epoch(self,model,optimizer,bank,refine,index)
            scores = _score(self,model,bank,refine)
            metric = scores['all']['token_rmse']
            rec = dict(epoch=index+1,train=losses,dev=scores,seconds=round(time.monotonic()-start,2))
            json.dumps(rec,allow_nan=False)
            if not history or metric<history[state['best_epoch']-1]['dev']['all']['token_rmse']:
                state.update(best_epoch=index+1,best_weights=_snapshot(model))
            history.append(rec)
            payload = dict(state,model=_snapshot(model),optimizer=optimizer.state_dict())
            self.ctx.atomic(self.root/arm/'resume.pt',lambda path:torch.save(payload,path))
            print(f"{arm} {index+1}/{epochs} loss={losses['loss']:.5f} dev={metric:.5f} "
                  f"edit={scores['all']['local_rmse']:.5f} best={state['best_epoch']} {rec['seconds']:.1f}s",flush=True)
        return self._publish(arm,state)

    def _execute(self, pending, epochs, reports):
        self.cache.extract()
        refine = response.load_refiner(self.run_h1.exp)
        gd._release(self.ctx.torch)
        bank = self.cache.bank(refine)
        _validation(self,bank,refine)
        if BASE not in reports:
            model, _ = _new_model(self, BASE)
            reports[BASE] = dict(arm=BASE,config=self.root.name,params=0,weights=self.cfg['base_digest'],
                                 completed=0,best_epoch=0,scores=_score(self,model,bank,refine))
            self.ctx.record(self.root/BASE/'dev.json',reports[BASE])
            del model
        for arm in pending:
            state = self._resume(arm,epochs)
            reports[arm] = self._fit(arm,bank,refine,epochs,state)

    def train(self, epochs=20, arms=ARMS):
        """按目标总轮数续训。全部完成时不加载任何骨干，也不要求本地分片仍然存在。"""
        import pandas as pd
        self._check()
        if type(epochs) is not int or epochs<1:
            raise ValueError('epochs 必须为正整数')
        arms = _checked_arms(arms)
        reports, pending = {}, []
        if (self.root/BASE/'dev.json').is_file():
            reports[BASE] = self._read(BASE)
        for arm in arms:
            saved = self._resume(arm,epochs)
            if saved is not None and 'completed' in saved:
                reports[arm] = saved
            else:
                pending.append(arm)
        if pending or BASE not in reports:
            try:
                self._execute(pending,epochs,reports)
            finally:
                gd._release(self.ctx.torch)
        rows = [dict(arm=k,subset=label,params=reports[k]['params'],best_epoch=reports[k]['best_epoch'],**metrics)
                for k in (BASE,*arms) for label,metrics in reports[k]['scores'].items()]
        df = pd.DataFrame(rows)
        self.ctx.atomic(self.root/('dev-all.csv' if arms==ARMS else 'dev-'+self.ctx.signature(arms)+'.csv'),
                        lambda path:df.to_csv(path,index=False))
        print(df[df.subset=='all'].round(6).to_string(index=False))
        return df

    def evaluate(self, swap_study, joint_results=None, *, seeds=(42,137,2026), cases=None, arms=ARMS):
        from moss_h2_eval import evaluate
        return evaluate(self,swap_study,joint_results,seeds=seeds,cases=cases,arms=_checked_arms(arms))


def prepare(run_h1, h2_pairs, *, local='/content/moss-h2-features', seed=42, lr=.0003,
            accumulate=4, encode_batch=16, quad_train=64, quad_dev=12):
    """复用现有 h2_pairs，按需新增四角对照；不重跑旧自检及 H1-A 训练。"""
    return Study(run_h1,h2_pairs,local=local,seed=seed,lr=lr,accumulate=accumulate,
                 encode_batch=encode_batch,quad_train=quad_train,quad_dev=quad_dev)
