"""H1-A 下游评测：固定 G0 空负向，只对新权重生成独立图片。"""
from __future__ import annotations

import math
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import moss_downstream as gd
import moss_h0 as mh
from moss_h1a import LABEL


GROUPS = ('G0', 'H0-C', LABEL)


def _source(run, h0, selected):
    exp, ctx = run.exp, run.ctx
    exp._check()
    if (h0.exp.root != exp.root or h0.manifest['source'] != exp.manifest
            or h0.manifest['pairs']['H0-C'] != ['G1', 'G0']
            or ctx.signature(h0.manifest) != h0.root.name
            or gd._read(h0.root/'manifest.json') != h0.manifest):
        raise ValueError('需要同一个第七轮实验的 H0-C（G1 正向、G0 空负向）')
    steps = tuple(gd.SETTINGS['probes'])
    reference = {}
    for key in selected:
        stamp = h0.root/'inputs'/f'{key}.json'
        probes = mh._probe_path(h0, key, steps)
        if not all(p.is_file() for p in (stamp, probes, gd._png(h0, key, 'H0-C'))):
            raise FileNotFoundError(f'{key} 缺少完整 H0 对照，请先运行 h0.run(full_probes=True)')
        # 只有已存在输入签名才调用 H0 校验，不在旧目录创建新文件。
        mh._inputs(h0, key)
        rows = [r for r in gd._read(probes) if r['group'] == 'H0-C']
        index = {r['step']: r for r in rows}
        if (len(rows) != len(steps) or set(index) != set(steps) or
                any((r['case'], r['positive'], r['negative']) != (key, 'G1', 'G0') for r in rows)):
            raise ValueError(f'{key} 的 H0-C 记录不完整或分支不符')
        reference[key] = index
    return reference


def _encode(run, pending, weights):
    exp, ctx = run.exp, run.ctx
    mf = exp.mf
    model, report = run._best()
    if report['weights'] != weights:
        raise ValueError('评测期间最佳权重发生变化')
    liquid = ctx.load_encoder(mf.NAME)
    values = {}
    with mf._capture(liquid) as taps:
        for key in pending:
            text = ctx.moss_text(exp.prompts[key])
            x = mf._encode(ctx, liquid, taps, run.cache.tokenizer, exp.grid, text)
            y = model(x.to(ctx.DEVICE), None)[0].to('cpu', dtype=ctx.torch.bfloat16)
            values[key] = gd._validate(ctx.torch, y, (len(x), 4096), key).unsqueeze(0)
    return values


def _text(exp, dit, key, positive):
    ctx = exp.ctx
    _, _, body = ctx.grid_info(exp.grid, ctx.moss_text(exp.prompts[key]))
    mask = body.to(ctx.DEVICE)
    refined = {g: gd._validate(ctx.torch, gd._refine(dit, x), (1, x.shape[1], 3072), key)
               for g, x in positive.items()}
    rows = []
    for stage, features in [('raw4096', positive), ('refined3072', refined)]:
        for g in GROUPS:
            for region, select in [('full', slice(None)), ('content', mask)]:
                value = features[g][:, select]
                rows.append(dict(case=key, group=g, stage=stage, region=region, tokens=value.shape[1],
                                 **gd._text_error(ctx.torch, value, features['G0'][:, select])))
    return rows


def _probe(exp, dit, key, positive, negative, reference):
    # H0 只保存标量误差；在 G0 更新之前探测相同 x_t。负向分支和它的跳层只计算一次。
    schedule = gd._schedule(exp)
    x = exp.noise.clone().to(exp.ctx.DEVICE)
    rows = []
    for step, t in enumerate(schedule.timesteps, 1):
        teacher = gd._predict(dit, x, t, positive['G0'], negative)
        if step in reference:
            old = reference[step]
            sigma = float(schedule.sigmas[step-1])
            if old['timestep'] != float(t) or old['sigma'] != sigma:
                raise ValueError(f'{key}/{step} 时间步与 H0 不符')
            neg = teacher['negative']
            for group in GROUPS:
                pos = teacher['positive'] if group == 'G0' else dit(x, t, positive[group]).sample.float()
                cfg = neg + gd.SETTINGS['cfg']*(pos-neg)
                error = gd._velocity_error(exp.ctx.torch, cfg, teacher['cfg'])
                if group == 'H0-C':
                    mh._check_baseline(key, step, error, old)
                rows.append(dict(case=key, step=step, timestep=float(t), sigma=sigma, group=group,
                                 negative='G0', branch='cfg', **error))
        if step == max(reference):
            break
        x = schedule.step(teacher['cfg'], t, x, return_dict=False)[0]
    return rows


def _infer(out, exp, new, reference):
    negative = mh._conditions(exp, gd.NEGATIVE)['G0']
    dit = gd._component(exp, 'transformer')
    for key in exp.ctx.tqdm(new, desc='G0 轨迹探针和 H1-A 独立采样'):
        old = mh._conditions(exp, key)
        positive = {'G0': old['G0'], 'H0-C': old['G1'], LABEL: new[key].to(exp.ctx.DEVICE)}
        probe = gd._comparison_file(out, key)
        if not probe.is_file():
            text = _text(exp, dit, key, positive)
            velocity = _probe(exp, dit, key, positive, negative, reference[key])
            out.ctx.record(probe, dict(case=key, text=text, velocity=velocity))
        if not gd._latent_path(out, key, LABEL).is_file():
            latent, _ = gd._sample(exp, dit, positive, {LABEL: negative}, LABEL)
            gd._save_latent(out, key, LABEL, latent)


def _decode(out, exp, selected):
    pending = [k for k in selected if not gd._png(out, k, LABEL).is_file()]
    if pending:
        vae = gd._component(exp, 'vae')
        for key in pending:
            image = gd._decode(exp, vae, gd._load_latent(out, key, LABEL))
            out.ctx.atomic(gd._png(out, key, LABEL), lambda p: image.save(p, format='PNG'))


def _gallery(out, h0, selected):
    from PIL import Image, ImageDraw, ImageFont
    w, h = gd.SETTINGS['width'], gd.SETTINGS['height']
    gap, bar = 8, 38
    canvas = Image.new('RGB', (len(GROUPS)*(w+gap)+gap, len(selected)*(h+bar+gap)+gap), '#171b23')
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=19)
    rows = []
    for i, key in enumerate(selected):
        for j, (owner, group) in enumerate(zip((h0.exp, h0, out), GROUPS, strict=True)):
            with Image.open(gd._png(owner, key, group)) as img:
                if img.size != (w, h):
                    raise ValueError(f'{key}/{group} 图片尺寸错误')
                rgb = img.convert('RGB')
            x, y = gap+j*(w+gap), gap+i*(h+bar+gap)
            draw.text((x+4, y+5), f'{key}    {group}    neg: G0', fill='white', font=font)
            canvas.paste(rgb, (x, y+bar))
            values = np.asarray(rgb, dtype=np.float32)
            if group == 'G0':
                teacher = values
            diff = values - teacher
            rows.append(dict(case=key, group=group, mae_rgb8=float(np.abs(diff).mean()),
                             rmse_rgb8=float(np.sqrt(np.mean(diff**2)))))
    return canvas, rows


def _report(run, out, h0, selected, reference):
    import pandas as pd
    text, velocity = [], []
    for key in selected:
        doc = gd._read(gd._comparison_file(out, key))
        expected = {(g, step) for g in GROUPS for step in reference[key]}
        if (doc['case'] != key or len(doc['velocity']) != len(expected) or
                {(r['group'], r['step']) for r in doc['velocity']} != expected or len(doc['text']) != 4*len(GROUPS)):
            raise ValueError(f'{key} 探针记录不完整')
        for row in doc['velocity']:
            if (row['case'] != key or row['negative'] != 'G0' or
                    not all(math.isfinite(row[f]) for f in ('cosine', 'relative_l2'))):
                raise ValueError(f'{key} 探针分支或数值无效')
            if row['group'] == 'H0-C':
                mh._check_baseline(key, row['step'], row, reference[key][row['step']])
        text.extend(doc['text'])
        velocity.extend(doc['velocity'])
    gallery, pixels = _gallery(out, h0, selected)
    tag = run.exp.tag(selected)
    image = out.root/f'comparison-{tag}.png'
    out.ctx.atomic(image, lambda p: gallery.save(p, format='PNG'))
    files = [out.root/'manifest.json', run.root/'dev.json', run.root/'history.json', run.root/'run.json', image]
    tables = dict(velocity=pd.DataFrame(velocity), refiner=pd.DataFrame(text), pixels=pd.DataFrame(pixels))
    for name, table in tables.items():
        path = out.root/f'{name}-{tag}.csv'
        out.ctx.atomic(path, lambda p: table.to_csv(p, index=False))
        files.append(path)
    files.extend(gd._png(out, k, LABEL) for k in selected)
    def bundle(path):
        with ZipFile(path, 'w', compression=ZIP_DEFLATED) as z:
            for file in files:
                z.write(file, file.name)
    archive = out.root/f'H1-A-{tag}.zip'
    out.ctx.atomic(archive, bundle)
    print('G0 同一轨迹上的 CFG 相对 L2（越低越好）：')
    print(tables['velocity'].pivot_table(index='group', columns='step', values='relative_l2').round(5))
    print('报告和对照图：', archive)
    return SimpleNamespace(root=out.root, gallery=gallery, archive=archive, **tables)


def compare(run, h0, cases=None):
    """同一组权重按场景续跑；评测结果不能参与选择开发集最佳轮次。"""
    selected = gd._cases(cases)
    reference = _source(run, h0, selected)
    ctx, exp = run.ctx, run.exp
    dev = gd._read(run.root/'dev.json')
    if dev['config'] != run.root.name or gd._digest(run.weights) != dev['weights']:
        raise ValueError('开发集权重签名与当前训练不符')
    manifest = dict(version='h1a-eval-v1', training=run.root.name, completed=dev['completed'],
                    best_epoch=dev['best_epoch'], weights=dev['weights'], h0=h0.root.name,
                    source=exp.manifest, groups=list(GROUPS), negative='G0')
    out = SimpleNamespace(ctx=ctx, root=run.root/'downstream'/ctx.signature(manifest))
    path = out.root/'manifest.json'
    if path.is_file():
        if gd._read(path) != manifest:
            raise ValueError('已有 H1-A 下游配置不匹配')
    else:
        ctx.record(path, manifest)
    pending = [k for k in selected if not (gd._comparison_file(out, k).is_file() and
                                           gd._latent_path(out, k, LABEL).is_file())]
    if pending:
        with gd._stage(ctx.torch):
            new = _encode(run, pending, dev['weights'])
        with gd._stage(ctx.torch):
            _infer(out, exp, new, reference)
    with gd._stage(ctx.torch):
        _decode(out, exp, selected)
    return _report(run, out, h0, selected, reference)
