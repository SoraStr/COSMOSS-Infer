"""H0：在第七轮 Colab 会话中交换 G0 与 G1 的空负向条件，不训练。

    import moss_h0 as mh
    h0 = mh.prepare(experiment)
    result = h0.run()                     # 六场景，首步探针，补 C、D
    display(result.gallery)
    detailed = h0.run(full_probes=True)   # 可选：重放教师轨迹，不重复出图

A、B 直接引用 G0、G1 的图片。H0 结果单独保存，未完成时重跑同一单元。
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

import moss_downstream as gd


VERSION = 'h0-v1'
# 顺序固定为 (正向, 空负向)。G1 只指完整 14 层的 E1。
PAIRS = {'H0-A': ('G0', 'G0'), 'H0-B': ('G1', 'G1'),
         'H0-C': ('G1', 'G0'), 'H0-D': ('G0', 'G1')}
MIXED = ('H0-C', 'H0-D')


def _files(exp, key):
    return {g: exp.root/'conditions'/f'{key}-{g}.safetensors' for g in ('G0', 'G1')}


def _conditions(exp, key):
    # 沿用第七轮分词及元数据约束，但不依赖 G2、G3 的缓存。
    from safetensors import safe_open
    ctx = exp.ctx
    ids, offsets = ctx.tokenize(exp.grid, 'teacher', ctx.moss_text(exp.prompts[key]))
    grid = ctx.signature([ids, offsets])
    values = {}
    for group, path in _files(exp, key).items():
        with safe_open(str(path), framework='pt', device='cpu') as sf:
            meta = sf.metadata() or {}
            if tuple(meta.get(k) for k in ('run', 'grid', 'group', 'case')) != (exp.root.name, grid, group, key):
                raise ValueError(f'{path.name} 的第七轮实验或分词签名不符')
            value = sf.get_tensor('text')
            if value.dtype != ctx.torch.bfloat16:
                raise ValueError(f'{path.name} 不是 BF16 文本条件')
            gd._validate(ctx.torch, value, (len(ids), 4096), path.name)
            values[group] = value.unsqueeze(0).to(ctx.DEVICE)
    return values


def _baseline(exp, case, steps):
    path = gd._comparison_file(exp, case)
    doc = gd._read(path)
    rows = [r for r in doc['velocity'] if r['group'] == 'G1' and r['branch'] == 'cfg' and r['step'] in steps]
    index = {r['step']: r for r in rows}
    if doc['case'] != case or len(rows) != len(steps) or set(index) != set(steps):
        raise ValueError(f'{path} 缺少唯一的 G1 CFG 基线')
    for step, row in index.items():
        if (row['timestep'] != exp.manifest['timesteps'][step-1] or
                row['sigma'] != exp.manifest['sigmas'][step-1]):
            raise ValueError(f'{case} 第 {step} 步日程与第七轮清单不符')
    return index


def _cross(teacher, student):
    # 仅在同一个 x_t 上重组 FP32 分支。不得将两条自由轨迹的预测拼在一起。
    base = {'G0': teacher, 'G1': student}
    cfg = {'H0-A': teacher['cfg'], 'H0-B': student['cfg']}
    for group in MIXED:
        p, n = PAIRS[group]
        pos, neg = base[p]['positive'], base[n]['negative']
        cfg[group] = neg + gd.SETTINGS['cfg'] * (pos-neg)
    return cfg


def _check_baseline(case, step, measured, old):
    for field in ('relative_l2', 'cosine'):
        if not math.isclose(measured[field], old[field], rel_tol=1e-4, abs_tol=1e-5):
            raise ValueError(f'{case} 第 {step} 步复算 G1 CFG 的 {field} 与旧探针不同，'
                             '请核对第七轮条件、噪声和运行环境，未将两次结果混用')


def _probe(exp, dit, case, positive, negative, baseline):
    # 第七轮只保存了最终 latent 和标量误差。首步就是初始噪声，后续探针需要重放 G0。
    schedule = gd._schedule(exp)
    x = exp.noise.clone().to(exp.ctx.DEVICE)
    rows = []
    for step, t in enumerate(schedule.timesteps, 1):
        teacher = gd._predict(dit, x, t, positive['G0'], negative['G0'])
        if step in baseline:
            student = gd._predict(dit, x, t, positive['G1'], negative['G1'])
            cfg = _cross(teacher, student)
            scores = {g: gd._velocity_error(exp.ctx.torch, cfg[g], cfg['H0-A']) for g in PAIRS}
            _check_baseline(case, step, scores['H0-B'], baseline[step])
            for group, (p, n) in PAIRS.items():
                rows.append(dict(case=case, group=group, positive=p, negative=n, step=step,
                                 timestep=float(t), sigma=float(schedule.sigmas[step-1]), **scores[group]))
        if step == max(baseline):
            break
        x = schedule.step(teacher['cfg'], t, x, return_dict=False)[0]
    return rows


def _probe_path(run, key, steps):
    return run.root/'probes'/f"{key}-{'_'.join(map(str, steps))}.json"


def _inputs(run, key):
    exp = run.exp
    files = [*_files(exp, gd.NEGATIVE).values(), *_files(exp, key).values(), gd._comparison_file(exp, key),
             gd._png(exp, key, 'G0'), gd._png(exp, key, 'G1')]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f'缺少第七轮文件 {path}，请恢复原实验缓存。H0 不会重跑编码器或基线。')
    # 每个场景单独绑定来源文件，允许先跑一个场景再扩展到全部。
    stamp = run.root/'inputs'/f'{key}.json'
    digests = {str(p.relative_to(exp.root)): gd._digest(p) for p in files}
    if stamp.exists():
        if gd._read(stamp) != digests:
            raise ValueError(f'{key} 的第七轮输入已变化，停止复用旧 H0 结果')
    else:
        run.ctx.record(stamp, digests)


def _infer(run, selected, steps, baselines):
    exp = run.exp
    pending = {}
    for key in selected:
        missing = [g for g in MIXED if not gd._latent_path(run, key, g).is_file()]
        probes = not _probe_path(run, key, steps).is_file()
        if missing or probes:
            pending[key] = (missing, probes)
    if not pending:
        return
    negative = _conditions(exp, gd.NEGATIVE)
    dit = gd._component(exp, 'transformer')
    for key in run.ctx.tqdm(pending, desc='H0 · 同位置探针与交叉条件采样'):
        missing, probes = pending[key]
        positive = _conditions(exp, key)
        if probes:
            rows = _probe(exp, dit, key, positive, negative, baselines[key])
            run.ctx.record(_probe_path(run, key, steps), rows)
        for group in missing:
            p, n = PAIRS[group]
            # _sample 每次新建调度器，复制同一份 FP32 噪声；两路在每一步均使用本组 latent。
            latent, _ = gd._sample(exp, dit, {group: positive[p]}, {group: negative[n]}, group)
            gd._save_latent(run, key, group, latent)


def _decode(run, selected):
    pending = [(k, g) for k in selected for g in MIXED if not gd._png(run, k, g).is_file()]
    if not pending:
        return
    vae = gd._component(run.exp, 'vae')
    for key, group in run.ctx.tqdm(pending, desc='H0 · 仅解码缺失的 C、D 图片'):
        image = gd._decode(run.exp, vae, gd._load_latent(run, key, group))
        run.ctx.atomic(gd._png(run, key, group), lambda path: image.save(path, format='PNG'))


def _gallery(run, selected):
    from PIL import Image, ImageDraw, ImageFont
    w, h = gd.SETTINGS['width'], gd.SETTINGS['height']
    gap, bar = 8, 38
    size = (len(PAIRS)*(w+gap)+gap, len(selected)*(h+bar+gap)+gap)
    canvas = Image.new('RGB', size, '#171b23')
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=19)
    rows = []
    for i, case in enumerate(selected):
        images = {}
        for j, (group, (p, n)) in enumerate(PAIRS.items()):
            file = gd._png(run, case, group) if group in MIXED else gd._png(run.exp, case, p)
            with Image.open(file) as image:
                if image.size != (w, h):
                    raise ValueError(f'{file.name} 的尺寸与第七轮不符')
                rgb = image.convert('RGB')
            x, y = gap+j*(w+gap), gap+i*(h+bar+gap)
            draw.text((x+5, y+6), f'{case}    {group}    pos: {p}   neg: {n}', font=font, fill='white')
            canvas.paste(rgb, (x, y+bar))
            images[group] = np.asarray(rgb, dtype=np.float32)
        for group, (p, n) in PAIRS.items():
            # 像素差只度量同种子漂移，不作为语义或文字正确率。
            diff = images[group]-images['H0-A']
            rows.append(dict(case=case, group=group, positive=p, negative=n,
                             mae_rgb8=float(np.abs(diff).mean()), rmse_rgb8=float(np.sqrt(np.mean(diff**2))),
                             mae_vs_b_rgb8=float(np.abs(images[group]-images['H0-B']).mean())))
    return canvas, rows


def _report(run, selected, steps, baselines):
    import pandas as pd
    rows = []
    for key in selected:
        data = gd._read(_probe_path(run, key, steps))
        expected = {(step, g) for step in steps for g in PAIRS}
        if len(data) != len(expected) or {(r['step'], r['group']) for r in data} != expected:
            raise ValueError(f'{key} 的 H0 探针记录不完整')
        for r in data:
            old = baselines[key][r['step']]
            if (r['case'] != key or (r['positive'], r['negative']) != PAIRS[r['group']] or
                    any(r[k] != old[k] for k in ('sigma', 'timestep')) or
                    not all(math.isfinite(r[k]) for k in ('relative_l2', 'cosine'))):
                raise ValueError(f'{key} 的 H0 探针数据不符')
            if r['group'] == 'H0-B':
                _check_baseline(key, r['step'], r, old)
        rows.extend(data)
    velocity = pd.DataFrame(rows)
    gallery, pixels = _gallery(run, selected)
    pixels = pd.DataFrame(pixels)
    tag = run.exp.tag(selected)
    mode = 'first' if len(steps) == 1 else 'full'
    image = run.root/f'comparison-{tag}.png'
    run.ctx.atomic(image, lambda path: gallery.save(path, format='PNG'))
    for name, table in ((f'velocity-{mode}', velocity), ('pixels', pixels)):
        run.ctx.atomic(run.root/f'{name}-{tag}.csv', lambda path: table.to_csv(path, index=False))
    print('同一教师位置上的 CFG 相对 L2，按场景等权，越小越接近 A：')
    print(velocity.pivot_table(index='group', columns='step', values='relative_l2').round(5))
    print('同种子像素漂移，前两列相对 A，最后一列相对 B：')
    print(pixels.groupby('group')[['mae_rgb8', 'rmse_rgb8', 'mae_vs_b_rgb8']].mean().round(3))
    print('H0 输出目录：', run.root)
    return SimpleNamespace(gallery=gallery, velocity=velocity, pixels=pixels, root=run.root, image=image)


class Calibration:
    def __init__(self, exp):
        exp._check()
        m = exp.manifest
        if (m['version'] != 'downstream-v1' or m['revision'] != gd.REVISION or
                m['pipeline_sha256'] != gd.PIPELINE_SHA256 or m['weights']['G1']['label'] != 'E1-scalar' or
                m['weights']['G1']['layers'] != [0, 2, 5, 8, 11, 14] or exp.prompts[gd.NEGATIVE] != '' or
                not (exp.root/'manifest.json').is_file()):
            raise ValueError('H0 需要已完成的第七轮 MOSS Base、G0 和完整 E1 实验')
        self.exp, self.ctx = exp, exp.ctx
        self.manifest = dict(version=VERSION, source_run=exp.root.name, source=m,
                             pairs={k: list(v) for k, v in PAIRS.items()})
        self.root = exp.root.parent.parent/VERSION/self.ctx.signature(self.manifest)
        path = self.root/'manifest.json'
        if path.exists():
            if gd._read(path) != self.manifest:
                raise ValueError('已有 H0 清单不匹配，未覆盖')
        else:
            self.ctx.record(path, self.manifest)
        print('H0-A = G0，H0-B = G1；只新增 H0-C、H0-D。目录：', self.root)

    def run(self, cases=None, *, full_probes=False):
        """默认只比较相同初始噪声。完整模式只重放教师到最后一个探针，不重做已存的图。"""
        self.exp._check()
        selected = gd._cases(cases)
        steps = tuple(gd.SETTINGS['probes']) if full_probes else (1,)
        baselines = {}
        for case in selected:
            _inputs(self, case)
            baselines[case] = _baseline(self.exp, case, steps)
        # A100 上分阶段释放模型，VAE 和 5B DiT 不同时驻留。
        with gd._stage(self.ctx.torch):
            _infer(self, selected, steps, baselines)
        with gd._stage(self.ctx.torch):
            _decode(self, selected)
        return _report(self, selected, steps, baselines)


def prepare(experiment):
    """传入第七轮的 experiment 对象；不重新初始化教师、学生或训练器。"""
    return Calibration(experiment)
