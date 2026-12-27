"""H1-A.3：在原 Colab 的 swap_study 上做同噪声全因子干预。

    import moss_h1_joint as joint
    study = joint.prepare(swap_study)
    results = study.run()
    display(results.gallery)

S 是旧 bbox 等量对照，混合了场景和排版，不是纯结构。T 是完整教师，A 是完整学生。
每个组合都从学生出发，仅换入所列区域；全选也不是完整教师。仅 T 用作误差基准。
"""
from __future__ import annotations

import hashlib
from itertools import combinations
import math
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

import moss_downstream as gd
import moss_h1_swap as sw
from moss_h1a import LABEL


VERSION = 'h1-joint-v1'
SEEDS = (42, 137, 2026)
FACTORS = {
    'layout': {'L': 'text', 'O': 'object', 'N': 'bbox', 'S': 'context'},
    'binding': {'O': 'object', 'C': 'count', 'P': 'position'},
    'spatial': {'O': 'object', 'P': 'position'},
}


def _subsets(keys):
    keys = tuple(keys)
    for n in range(len(keys)+1):
        yield from combinations(keys, n)


def _label(keys):
    return ''.join(keys) or 'A'


def _design(swap, case):
    grid = swap.grids[case]
    factors, occupied = {}, set()
    _, _, body = swap.ctx.grid_info(swap.exp.grid, swap.ctx.moss_text(swap.exp.prompts[case]))
    for key, name in FACTORS[case].items():
        region = 'bbox' if name == 'context' else name
        plan = grid['regions'][region]
        part, group = ('control', 'E') if name == 'context' else ('target', plan['repair'])
        ids = plan[part]['ids']
        if (not ids or len(ids) != len(set(ids)) or occupied.intersection(ids) or
                any(not 0 <= i < grid['length'] or not bool(body[i]) for i in ids)):
            raise ValueError(f'{case}/{key} 掩码为空、重叠或越过正文，不能做独立因子对照')
        occupied.update(ids)
        factors[key] = dict(name=name, ids=list(ids), previous=sw._slug(region, group), pieces=plan[part]['pieces'])
    return factors


def _mix(teacher, student, factors):
    if tuple(teacher.shape) != tuple(student.shape) or teacher.shape[0] != 1:
        raise ValueError('教师与学生条件必须使用同一张单句网格')
    values = {'T': teacher, 'A': student}
    for keys in _subsets(factors):
        if keys:
            ids = [i for f in keys for i in factors[f]['ids']]
            out = student.clone()
            out[:, ids, :] = teacher[:, ids, :]
            values[_label(keys)] = out
    return values


def _contrasts(scores, factors):
    """误差降低为正。按所有其他因子的开关状态等权平均离散差分，不含完整教师 T。"""
    for term in _subsets(factors):
        if not term:
            continue
        values = []
        for context in _subsets(f for f in factors if f not in term):
            contrast = 0.
            for sub in _subsets(term):
                key = _label(f for f in factors if f in sub or f in context)
                contrast -= (-1)**(len(term)-len(sub)) * scores[key]
            values.append(contrast)
        yield dict(term=_label(term), order=len(term), contexts=len(values),
                   gain=float(np.mean(values)), min_gain=min(values), max_gain=max(values))


def _record(ctx, path, data):
    if path.is_file():
        if gd._read(path) != data:
            raise ValueError(f'缓存来源已变更，未覆盖：{path}')
    else:
        ctx.record(path, data)


def _seed_exp(exp, seed):
    torch = exp.ctx.torch
    if seed == gd.SETTINGS['seed']:
        noise = exp.noise.clone()
    else:
        generator = torch.Generator(device='cpu').manual_seed(seed)
        noise = torch.randn(gd._shape(), generator=generator, dtype=torch.float32, device='cpu')
    digest = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
    if seed == gd.SETTINGS['seed'] and digest != exp.manifest['noise_digest']:
        raise ValueError('原始噪声与 H1-A 清单不符')
    manifest = dict(exp.manifest, noise_digest=digest, settings=dict(gd.SETTINGS, seed=seed))
    return SimpleNamespace(ctx=exp.ctx, api=exp.api, noise=noise, manifest=manifest)


def _teacher_path(exp, dit, conds, negative, case, seed):
    # 教师只推进一次；所有干预共享每个探针的 x_t 和空负向。独立采样时不可这样共享。
    schedule = gd._schedule(exp)
    x = exp.noise.clone().to(exp.ctx.DEVICE)
    rows = []
    for step, t in enumerate(schedule.timesteps, 1):
        pred = gd._predict(dit, x, t, conds['T'], negative)
        if step in gd.SETTINGS['probes']:
            neg = pred['negative']
            for label, condition in conds.items():
                if label == 'T':
                    score = dict(relative_l2=0., cosine=1.)
                else:
                    pos = dit(x, t, condition).sample.float()
                    value = neg + gd.SETTINGS['cfg']*(pos-neg)
                    score = gd._velocity_error(exp.ctx.torch, value, pred['cfg'])
                rows.append(dict(seed=seed, case=case, cell=label, step=step, timestep=float(t),
                                 sigma=float(schedule.sigmas[step-1]), **score))
        x = schedule.step(pred['cfg'], t, x, return_dict=False)[0]
    latent = gd._validate(exp.ctx.torch, x, gd._shape(), 'G0/latent').float().cpu().contiguous()
    return rows, latent


def _verify_rows(job, rows):
    expected = {(step, label) for step in gd.SETTINGS['probes'] for label in job.images}
    if len(rows) != len(expected) or {(r['step'], r['cell']) for r in rows} != expected:
        raise ValueError(f'{job.case}/{job.seed} 的探针记录不完整')
    for r in rows:
        i = r['step']-1
        if (r['case'] != job.case or r['seed'] != job.seed or r['sigma'] != job.exp.manifest['sigmas'][i]
                or r['timestep'] != job.exp.manifest['timesteps'][i] or
                not all(math.isfinite(r[k]) for k in ('relative_l2', 'cosine'))):
            raise ValueError('探针场景、种子、日程或数值不符')
        old = job.anchors.get((r['step'], r['cell']))
        if old is not None and any(not math.isclose(old[k], r[k], rel_tol=1e-4, abs_tol=1e-5)
                                   for k in ('relative_l2', 'cosine')):
            raise ValueError(f"{job.case}/{r['cell']} 第 {r['step']} 步未复现 H1-A.2，停止混用")


def _anchors(swap, case, factors):
    doc = gd._read(gd._comparison_file(swap, case))
    if doc['run'] != swap.root.name or doc['case'] != case:
        raise ValueError(f'{case} 的 H1-A.2 探针来源不符')
    rows = {(r['step'], sw._slug(r['region'], r['group'])): r for r in doc['rows']}
    return {(t, key): rows[t, item['previous']] for t in gd.SETTINGS['probes'] for key, item in factors.items()}


def _job(study, exp, seed, case):
    swap, ctx = study.swap, study.ctx
    factors = study.factors[case]
    spec = dict(case=case, seed=seed, experiment=study.root.name, noise=exp.manifest['noise_digest'])
    job = SimpleNamespace(case=case, seed=seed, exp=exp, ctx=ctx, spec=spec, factors=factors,
                          root=study.root/'runs'/ctx.signature(spec), reused={}, images={}, anchors={})
    job.probes = gd._comparison_file(job, case)
    if seed == gd.SETTINGS['seed']:
        job.reused = {'T': gd._png(swap.exp, case, 'G0'), 'A': gd._png(swap.images, case, LABEL)}
        job.reused.update({f: gd._png(swap, case, d['previous']) for f, d in factors.items()})
        for file in job.reused.values():
            if not file.is_file():
                raise FileNotFoundError(f'缺少已完成的原图 {file}，请恢复 H1-A.2 结果')
        job.anchors = _anchors(swap, case, factors)
        job.anchors.update({(t, 'A'): row for t, row in sw._reference(swap, case).items()})
    for label in ['T', *map(_label, _subsets(factors))]:
        job.images[label] = job.reused.get(label, gd._png(job, case, label))
    _record(ctx, job.root/'run.json', dict(spec, originals={k: gd._digest(p) for k, p in job.reused.items()}))
    if job.probes.is_file():
        _verify_rows(job, gd._read(job.probes))
    job.decode = [g for g, p in job.images.items() if not p.is_file()]
    job.sample = [g for g in job.decode if not gd._latent_path(job, case, g).is_file()]
    return job


def _infer(study, tasks):
    swap = study.swap
    dit = gd._component(swap.exp, 'transformer')
    neg = sw._condition(swap.exp, gd.NEGATIVE, 'G0', swap.grids[gd.NEGATIVE])
    for job in tasks:
        key, exp = job.case, job.exp
        teacher = sw._condition(swap.exp, key, 'G0', swap.grids[key])
        student = sw._condition(swap, key, LABEL, swap.grids[key])
        conds = _mix(teacher, student, job.factors)
        if not job.probes.is_file():
            rows, latent = _teacher_path(exp, dit, conds, neg, key, job.seed)
            _verify_rows(job, rows)
            if 'T' in job.sample:
                gd._save_latent(job, key, 'T', latent)
                job.sample.remove('T')
            job.ctx.record(job.probes, rows)
        for label in job.ctx.tqdm(job.sample, desc=f'H1-A.3 · {key} · {job.seed}'):
            latent, _ = gd._sample(exp, dit, conds, {label: neg}, label)
            gd._save_latent(job, key, label, latent)


def _decode(study, jobs):
    vae = gd._component(study.swap.exp, 'vae')
    tasks = [(j, g) for j in jobs for g in j.decode]
    for job, g in study.ctx.tqdm(tasks, desc='H1-A.3 · 解码缺图'):
        im = gd._decode(study.swap.exp, vae, gd._load_latent(job, job.case, g))
        study.ctx.atomic(job.images[g], lambda path: im.save(path, format='PNG'))


def _gallery(job):
    from PIL import Image, ImageDraw, ImageFont
    gap, side, bar = 6, 256, 28
    cols = min(5, len(job.images))
    canvas = Image.new('RGB', (gap+cols*(gap+side), 42+math.ceil(len(job.images)/cols)*(bar+gap+side)), '#181c22')
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=16)
    legend = '   '.join(f"{k}: {v['name']}" for k, v in job.factors.items())
    draw.text((10, 9), f'{job.case}  seed {job.seed}     T: full teacher    A: student     {legend}', font=font, fill='white')
    rows = []
    for i, (g, path) in enumerate(job.images.items()):
        with Image.open(path) as im:
            if im.size != (gd.SETTINGS['width'], gd.SETTINGS['height']):
                raise ValueError(f'{path.name} 图像尺寸不符')
            rgb = im.convert('RGB')
        x, y = gap+i%cols*(gap+side), 42+i//cols*(gap+bar+side)
        draw.text((x, y), g, font=font, fill='#d5e5ff')
        canvas.paste(rgb.resize((side, side), Image.Resampling.LANCZOS), (x, y+bar))
        pixels = np.asarray(rgb, dtype=np.float32)
        if g == 'T':
            teacher = pixels
        diff = pixels-teacher
        rows.append(dict(case=job.case, seed=job.seed, cell=g, reused=g in job.reused,
                         mae_rgb8=float(np.abs(diff).mean()), rmse_rgb8=float(np.sqrt(np.mean(diff**2)))))
    return canvas, rows


def _report(study, jobs):
    import pandas as pd
    folder = study.root/'reports'/study.ctx.signature([j.spec for j in jobs])
    files = {'manifest.json': study.root/'manifest.json'}
    velocity, pixels, effects = [], [], []
    galleries = {}
    for job in jobs:
        rows = gd._read(job.probes)
        _verify_rows(job, rows)
        velocity.extend(rows)
        canvas, pixel = _gallery(job)
        pixels.extend(pixel)
        stem = f'{job.case}-{job.seed}'
        gallery = folder/f'{stem}.png'
        study.ctx.atomic(gallery, lambda p: canvas.save(p, format='PNG'))
        galleries[stem] = gallery
        files['galleries/'+gallery.name] = gallery
        files['runs/'+stem+'.json'] = job.root/'run.json'
        for label, image in job.images.items():
            files[f'images/{stem}-{label}.png'] = image
        for step in [*gd.SETTINGS['probes'], 0]:
            metric = 'relative_l2' if step else 'mae_rgb8'
            data = [r for r in rows if r['step'] == step] if step else pixel
            scores = {r['cell']: r[metric] for r in data}
            for item in _contrasts(scores, job.factors):
                effects.append(dict(case=job.case, seed=job.seed, step=step, metric=metric, **item))
    tables = dict(velocity=pd.DataFrame(velocity), pixels=pd.DataFrame(pixels), contrasts=pd.DataFrame(effects))
    grouping = ['case', 'metric', 'step', 'order', 'term']
    tables['summary'] = tables['contrasts'].groupby(grouping).gain.agg(
        seeds='size', mean_gain='mean', min_gain='min', max_gain='max', positive=lambda x: int((x > 0).sum())).reset_index()
    for key, table in tables.items():
        path = folder/f'{key}.csv'
        study.ctx.atomic(path, lambda p: table.to_csv(p, index=False))
        files[path.name] = path
    def pack(path):
        with ZipFile(path, 'w', compression=ZIP_DEFLATED) as z:
            for name, file in files.items():
                z.write(file, name)
    archive = folder/'H1-A3-joint.zip'
    study.ctx.atomic(archive, pack)
    print('正值表示误差降低，二阶为两因素联合额外降幅；step=0 是像素漂移，不代表语义正确率。')
    print(tables['summary'].query('step == 1 and order <= 2').round(5).to_string(index=False))
    print('全部源图、对照图和配对统计：', archive)
    return SimpleNamespace(root=folder, archive=archive, galleries=galleries, gallery=next(iter(galleries.values())), **tables)


class Joint:
    def __init__(self, swap):
        self.ctx, self.swap = swap.ctx, swap
        if (swap.manifest['version'] != sw.VERSION or swap.manifest['negative'] != 'G0' or
                swap.manifest['stage'] != 'raw4096' or swap.manifest['masks'] != swap.grids or
                swap.exp.manifest['settings'] != gd.SETTINGS or gd.SETTINGS['seed'] != 42):
            raise ValueError('只接受原 H1-A.2 的种子 42、G0 空负向和 raw4096 条件')
        keys = list(FACTORS)
        if not all((swap.root/'inputs'/f'{k}.json').is_file() for k in keys):
            raise FileNotFoundError('请先恢复 H1-A.2 的完整输入签名')
        swap._check(keys)
        self.factors = {k: _design(swap, k) for k in keys}
        sources = [(swap.exp, gd.NEGATIVE, 'G0')]
        sources.extend((owner, k, g) for k in keys for owner, g in [(swap.exp, 'G0'), (swap, LABEL)])
        self.paths = [sw._condition_path(*spec) for spec in sources]
        for path in self.paths:
            if not path.is_file():
                raise FileNotFoundError(f'缺少 H1-A.2 已保存的条件 {path}，不会自动加载编码器')
        self.manifest = dict(version=VERSION, swap_run=swap.root.name, source=swap.manifest['source'],
                             factors=self.factors, condition_sha256={p.name: gd._digest(p) for p in self.paths},
                             interpretation='A=student; T=full teacher excluded from contrasts; S=bbox control context; '
                             'gain=negative mixed finite difference of error averaged over remaining factors; '
                             'step 0=RGB MAE, other steps=CFG relative L2 at shared teacher latent')
        self.root = swap.run.root/VERSION/self.ctx.signature(self.manifest)
        _record(self.ctx, self.root/'manifest.json', self.manifest)

    def run(self, seeds=SEEDS, cases=None):
        seeds = list(seeds)
        if not seeds or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError('请指定非空、互异的非负整数种子')
        keys = list(FACTORS) if cases is None else gd._cases(cases)
        if not set(keys) <= FACTORS.keys():
            raise ValueError(f'可选场景：{list(FACTORS)}')
        self.swap._check(keys)
        if (self.ctx.signature(self.manifest) != self.root.name or
                any(gd._digest(p) != self.manifest['condition_sha256'][p.name] for p in self.paths)):
            raise ValueError('输入条件或因子已变更，请重新 prepare')
        jobs = []
        for seed in seeds:
            exp = _seed_exp(self.swap.exp, seed)
            jobs.extend(_job(self, exp, seed, key) for key in keys)
        tasks = [job for job in jobs if job.sample or not job.probes.is_file()]
        print('图数', sum(len(j.images) for j in jobs), '引用旧图', sum(len(j.reused) for j in jobs),
              '待采样', sum(len(j.sample) for j in jobs), '待测教师轨迹', sum(not j.probes.is_file() for j in jobs),
              '待解码', sum(len(j.decode) for j in jobs), flush=True)
        if tasks:
            with gd._stage(self.ctx.torch):
                _infer(self, tasks)
        if any(j.decode for j in jobs):
            with gd._stage(self.ctx.torch):
                _decode(self, jobs)
        return _report(self, jobs)


def prepare(swap_study):
    """只读引用 H1-A.2 的输入、权重和旧图，所有新文件按签名单独存放。"""
    return Joint(swap_study)
