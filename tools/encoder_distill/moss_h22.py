"""在已有 H2 与 H2.1 Colab 会话中运行 H2.2，无优化器、无权重更新。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import moss_downstream as gd
import moss_h21 as prior
import moss_h22_gates as gates
import moss_h22_images as pictures
import moss_h22_scores as scores


VERSION = 'h2.2-residual-v1'
NOTES = {
    'endpoints':'H2-0 是冻结 H1-A，H2-E 是完整修正。只使用已选出的权重，独立 test 不读取。',
    'region':'letters：字母和汉字；quoted：引号区或 JSON text；numbers：数字及数量词；position：方位；bbox：坐标；json-frame：排除 text、caption 值的 JSON。',
    'local':'普通文本仅对非引号区的数值和方位启用；JSON 仅对框架启用。soft-local 在其他正文保留 0.125。按 Token 生效，不读答案或编辑 span。',
    'branch':'L/N/S 系数依次对应三个已门控的投影输出。注意力在所有单独或联合关闭对照中保持开启。',
    'screen':'使用 context 1 与行号哈希分配的真实 dev 筛选半区。check 仅复核，不重选。两种语境共享编辑词，并非独立测试。',
    'structure_gain':'数量、位置、bbox 三项 Refiner 有序词区响应 MSE 等权平均，相对 H2-0 的降幅。正数为改善。',
    'worst_regression':'文字和物体 Refiner 有序区域误差，以及真实 dev 整体和中英分组 raw/refined Token RMSE 的最大相对增幅。',
    'selection':'结构改善且最坏退化不超过保护线时按结构收益选取。否则优先结构有改善且越界最少者，仅作诊断。每族一组。',
    'dev':'gate_tokens 是局部门控全开位置数（soft-local 其余正文有弱残差），全局和分支组记作用正文数。真实提示不导出。',
    'visual':'G0、H2-0、H2-E 三列来自原 H2 包。其余列相同条件共享轨迹。像素误差、配对方向命中率均不是文字识别正确率。',
}


def _previous(study, swap, reference):
    if reference is not None:
        return Path(reference)
    # 按原 H2 全组默认导出规则定位既有包，不调用会在旧目录写入 manifest 的 prepare。
    arms = list(prior.ht.ARMS)
    docs = {a:study._read(a) for a in [gates.BASE,*arms]}
    spec = dict(version=pictures.he.VERSION,training=study.root.name,source=swap.manifest['source'],
                swap=swap.root.name,negative='G0',groups=['G0',gates.BASE,*arms],
                checkpoints={a:{k:d[k] for k in ('weights','completed','best_epoch')} for a,d in docs.items()})
    key = study.ctx.signature(spec)
    jobs = []
    for seed in pictures.joint.SEEDS:
        noise = pictures.joint._seed_exp(swap.exp,seed).manifest['noise_digest']
        jobs.extend(dict(case=case,seed=seed,experiment=key,noise=noise) for case in gd.CASES)
    return study.root/spec['version']/key/'reports'/study.ctx.signature(jobs)/'H2-results.zip'


def _plan(study, local, reference):
    # H2.1 定义的原生分片、双语境编辑和 dev 分区不变，仅替换诊断输出目录。
    plan = prior._plan(study,local)
    path = Path(reference) if reference is not None else plan.root/'H2.1-results.zip'
    if not path.is_file():
        raise FileNotFoundError(f'未找到 {path}，请用 h21_archive= 指向原 H2.1-results.zip，不需要重训')
    with ZipFile(path) as z:
        old = json.loads(z.read('manifest.json'))
        for k in ('version','training','train_code','h1','dev_grids','probe_cache','design','split'):
            if old[k]!=plan.spec[k]:
                raise ValueError(f'H2.1 原报告的 {k} 与当前配置不同')
        if sorted(old['diagnostic_code'].values())!=sorted(plan.spec['diagnostic_code'].values()):
            raise ValueError('H2.1 评分代码发生变化，拒绝混用')
        for a in (gates.BASE,gates.FULL):
            if old['checkpoints'][a]!=plan.spec['checkpoints'][a]:
                raise ValueError(f'{a} 与 H2.1 评测检查点不同')
    plan.reference = path
    plan.blocks = scores.dev_blocks(plan.dev)
    modules = [Path(__file__),*(Path(m.__file__) for m in (gates,scores,pictures,pictures.he,pictures.joint,pictures.sw))]
    plan.spec = dict(plan.spec,version=VERSION,prior=gd._digest(path),
                     checkpoints={a:old['checkpoints'][a] for a in (gates.BASE,gates.FULL)},
                     code={p.name:gd._digest(p) for p in modules},families=gates.FAMILIES,
                     scales=gates.SCALES,branches=gates.BRANCHES,disabled=None,limit=scores.LIMIT,
                     dev_block=scores.DEV_BLOCK,notes=NOTES,metric_notes=old['notes'])
    plan.root = study.root/VERSION/study.ctx.signature(plan.spec)
    pictures.he._record(plan.ctx,plan.root/'manifest.json',plan.spec)
    return plan


def _export(plan, results, photos=None):
    tables = dict(results.tables)
    files = {'manifest.json':plan.root/'manifest.json','selected.json':plan.root/'selected.json'}
    folder = plan.root
    if photos is not None:
        tables.update(photos.tables)
        files.update(photos.files)
        folder = photos.root
    def bundle(path):
        with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
            for name,file in files.items():
                z.write(file,name)
            prompts = dict(prompts=plan.inputs.rows,pairs=plan.pairs)
            z.writestr('probes.json',json.dumps(prompts,ensure_ascii=False,indent=2))
            for label,data in tables.items():
                z.writestr(label+'.csv',data.to_csv(index=False))
    archive = folder/('H2.2-results.zip' if photos else 'H2.2-scores.zip')
    plan.ctx.atomic(archive,bundle)
    print('H2.2 输出：',archive,flush=True)
    return SimpleNamespace(root=folder,archive=archive,picked=results.picked,
                           galleries=photos.galleries if photos else {},**tables)


def run(trial_h2, swap_study=None, *, images=True, local='/content/moss-h21-features',
        h21_archive=None, h2_archive=None):
    """默认连续完成 A–D。images=False 仅跑 A–C，随后可原参数开启出图。"""
    plan = _plan(trial_h2,local,h21_archive)
    if images:
        if swap_study is None:
            raise ValueError('完整出图需要原 swap_study；仅计算评分请设 images=False')
        path = _previous(trial_h2,swap_study,h2_archive)
        if not path.is_file():
            raise FileNotFoundError(f'未找到 {path}，可用 h2_archive= 指向原 H2-results.zip')
        old = pictures.source(trial_h2,swap_study,path)
        if any(old.manifest['checkpoints'][k]!=v for k,v in plan.spec['checkpoints'].items()):
            raise ValueError('H2 原图与本次残差两个端点的权重不一致')
    print(f'H2.2 · {len(gates.FAMILIES)} 种条件，{len(plan.pairs)} 对双语境编辑。\n目录：{plan.root}',flush=True)
    scores.evaluate(plan)
    result = scores.results(plan)
    pictures.he._record(plan.ctx,plan.root/'selected.json',result.picked)
    numeric = _export(plan,result)
    if not images:
        return numeric
    photos = pictures.compare(plan,old,result.picked)
    return _export(plan,result,photos)
