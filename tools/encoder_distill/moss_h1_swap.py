"""H1-A.2：在原始 4096 维条件中替换局部位置，然后运行未修改的 Refiner 和 DiT。

    import moss_h1_swap as swap
    study = swap.prepare(run_h1, images_h1)
    probes = study.probe()                 # 六个场景，三步教师轨迹，不解码
    pics = study.render(['sign', 'english', 'layout'], regions='text')
    display(pics.gallery)

默认只在显式调用 render 时生成图片。A = H1-A，T = G0。B/C/D 是修复，E 是等量
非目标位置对照，F 是逆向破坏，R 是逆向的同一对照。对照不保证语义上绝对无关。
"""
from __future__ import annotations

from collections import defaultdict
import math
import re
from types import SimpleNamespace

import numpy as np

import moss_downstream as gd
from moss_h1_audit import _bundle, _duplicates, _identity, _links, _mask
import moss_h1_eval as he
from moss_h1a import LABEL
from moss_h1_cache import STUDENT, TEACHER


VERSION = 'h1-swap-v1'
# 预先固定干预集合，按原提示的 Unicode 偏移定位；同一目标的所有出现位置都要覆盖。
TARGETS = {
    'landscape': {'object': ('高山湖泊', '木船')},
    'sign': {'text': ('松风书店',)},
    'english': {'text': ('NIGHT FERRY',)},
    'spatial': {'object': ('白猫', '黑狗', '仙人掌'), 'position': ('左边', '右边', '中间')},
    'binding': {'object': ('apples', 'pears'), 'count': ('two', 'three'), 'position': ('top', 'bottom')},
    'layout': {'text': ('夏至',), 'object': ('太阳',), 'bbox': ()},
}
FORWARD = {'text': 'B', 'object': 'C', 'count': 'D', 'position': 'D', 'bbox': 'D'}
ROLES = {'A': 'H1-A', 'T': 'G0', 'B': 'repair text', 'C': 'repair object', 'D': 'repair geometry/count',
         'E': 'repair control', 'F': 'reverse target', 'R': 'reverse control'}


def _ranges(prompt, region, needles):
    if region == 'bbox':
        boxes = list(re.finditer(r'"bbox"\s*:\s*\[([^\]]+)\]', prompt))
        spans = [(m.start(1)+v.start(), m.start(1)+v.end()) for m in boxes
                 for v in re.finditer(r'-?\d+', m.group(1))]
        if len(boxes) != 2 or len(spans) != 8:
            raise ValueError('需要两组各四个布局坐标')
        return spans
    spans = []
    for text in needles:
        hits = [m.span() for m in re.finditer(re.escape(text), prompt)]
        if not hits:
            raise ValueError(f'提示中没有目标：{text}')
        spans.extend(hits)
    return sorted(spans)


def _plan(key, prompt, offsets, body, links, prefix):
    # 只允许完全位于正文的 token；byte fallback 的重复偏移也一起选中。
    spans = [(a-prefix, b-prefix) for a, b in offsets]
    content = [i for i, (lo, hi) in enumerate(spans) if body[i] and 0 <= lo < hi <= len(prompt)]
    maps = _links(links, content)
    duplicates = _mask(len(content), _duplicates(maps))
    same = {i for i, flag in zip(content, duplicates) if flag}
    focus, windows = {}, {}
    for kind, needles in TARGETS[key].items():
        windows[kind] = _ranges(prompt, kind, needles)
        chosen = [i for i in content if any(max(spans[i][0], a) < min(spans[i][1], b) for a, b in windows[kind])]
        if not chosen or any(not any(spans[i][0] <= j < spans[i][1] for i in chosen)
                             for a, b in windows[kind] for j in range(a, b) if not prompt[j].isspace()):
            raise ValueError(f'{key}/{kind} 目标未完整覆盖正文')
        focus[kind] = chosen
    reserved = {i for indices in focus.values() for i in indices}
    pool = [i for i in content if i not in reserved and prompt[slice(*spans[i])].strip()]
    def piece(i):
        return prompt[slice(*spans[i])]
    def describe(ids):
        return dict(ids=ids, pieces=[piece(i) for i in ids], spans=[list(spans[i]) for i in ids],
                    repeated_map_ids=[i for i in ids if i in same])
    result = {}
    for kind, ids in focus.items():
        if len(pool) < len(ids):
            raise ValueError(f'{key}/{kind} 正文中找不到等量非目标对照，未缩小目标或改用模板')
        # 不根据模型误差挑选对照。优先匹配文字符号类型、字符数和原始位置。
        available, control = set(pool), []
        for i in ids:
            def priority(j):
                return (any(c.isalnum() for c in piece(i)) != any(c.isalnum() for c in piece(j)),
                        abs(len(piece(i).strip())-len(piece(j).strip())), abs(i-j), j)
            pick = min(available, key=priority)
            available.remove(pick)
            control.append(pick)
        result[kind] = dict(target=describe(ids), control=describe(sorted(control)),
                            requested_spans=[list(w) for w in windows[kind]], repair=FORWARD[kind])
    return result


def _masks(run, key):
    exp, ctx = run.exp, run.ctx
    prompt = exp.prompts[key]
    text = ctx.moss_text(prompt)
    ids, offsets, body = ctx.grid_info(exp.grid, text)
    _, source = ctx.tokenize(run.cache.tokenizer, STUDENT, text)
    links = ctx.token_links(text, offsets, source)
    return dict(grid=ctx.signature([ids, offsets]), length=len(ids),
                regions=_plan(key, prompt, offsets, body.numpy(), links, len(ctx.PREFIX)))


def _edits(student, teacher, plan):
    if tuple(student.shape) != tuple(teacher.shape) or student.ndim != 3 or student.shape[0] != 1:
        raise ValueError('替换前的教师和学生条件必须在同一网格')
    target, control = plan['target']['ids'], plan['control']['ids']
    if (not target or len(target) != len(control) or len(set(target+control)) != 2*len(target)
            or min(target+control) < 0 or max(target+control) >= student.shape[1]):
        raise ValueError('目标和对照必须不重叠、等量且在正文网格内')
    def swap(base, donor, indices):
        result = base.clone()
        result[:, indices, :] = donor[:, indices, :]
        return result
    return {plan['repair']: swap(student, teacher, target), 'E': swap(student, teacher, control),
            'F': swap(teacher, student, target), 'R': swap(teacher, student, control)}


def _source(run, images):
    exp = run.exp
    dev = _identity(run)
    manifest = gd._read(images.root/'manifest.json')
    if (manifest['source'] != exp.manifest or manifest['training'] != run.root.name or
            manifest['weights'] != dev['weights'] or manifest['best_epoch'] != dev['best_epoch'] or
            run.ctx.signature(manifest) != images.root.name or manifest['negative'] != 'G0' or
            manifest['groups'] != list(he.GROUPS)):
        raise ValueError('需要同一组最佳权重、同一 G0 教师和空负向的 H1-A 下游结果')
    return manifest


def _condition_path(owner, key, group):
    return owner.root/'conditions'/f'{key}-{group}.safetensors'


def _condition(owner, key, group, grid):
    from safetensors import safe_open
    ctx = owner.ctx
    path = _condition_path(owner, key, group)
    with safe_open(str(path), framework='pt', device='cpu') as sf:
        meta = dict(run=owner.root.name, case=key, group=group, grid=grid['grid'])
        if sf.metadata() != meta:
            raise ValueError(f'{key}/{group} 的缓存来源或分词网格不符')
        x = sf.get_tensor('text')
        if x.dtype != ctx.torch.bfloat16:
            raise ValueError(f'{key}/{group} 必须为 BF16')
        gd._validate(ctx.torch, x, (grid['length'], 4096), path.name)
        return x.unsqueeze(0).to(ctx.DEVICE)


def _save_students(study, pending):
    # H1-A 的旧版下游脚本没有落盘正向条件，按原来的单条 Liquid 路径补算，不运行教师。
    values = he._encode(study.run, pending, study.manifest['weights'])
    for key in pending:
        gd._save_condition(study, LABEL, key, values[key][0])


def _reference(study, key):
    data = gd._read(gd._comparison_file(study.images, key))
    rows = [r for r in data['velocity'] if r['group'] == LABEL]
    steps = {r['step']: r for r in rows}
    if (data['case'] != key or set(steps) != set(gd.SETTINGS['probes']) or len(steps) != len(rows)
            or any(r['case'] != key or r['branch'] != 'cfg' or r['negative'] != 'G0' for r in rows)):
        raise ValueError(f'{key} 的 H1-A 基线探针不完整')
    return steps


def _probes(exp, dit, key, teacher, student, negative, masks, reference):
    # 在 G0 的同一 x_t 比较全部干预；只有此时才可共用负向预测。自由出图仍逐组计算两路。
    schedule = gd._schedule(exp)
    x = exp.noise.clone().to(exp.ctx.DEVICE)
    variants = {(kind, g): value for kind, plan in masks.items()
                for g, value in _edits(student, teacher, plan).items()}
    rows = []
    for step, t in enumerate(schedule.timesteps, 1):
        base = gd._predict(dit, x, t, teacher, negative)
        if step in reference:
            old, sigma = reference[step], float(schedule.sigmas[step-1])
            if old['timestep'] != float(t) or old['sigma'] != sigma:
                raise ValueError(f'{key}/{step} 的教师日程与 H1-A 不一致')
            def score(cond):
                pos = dit(x, t, cond).sample.float()
                cfg = base['negative'] + gd.SETTINGS['cfg']*(pos-base['negative'])
                return gd._velocity_error(exp.ctx.torch, cfg, base['cfg'])
            a = score(student)
            if any(not math.isclose(a[f], old[f], rel_tol=1e-4, abs_tol=1e-5) for f in a):
                raise ValueError(f'{key}/{step} 的 H1-A 原始预测未复现，请核对条件与权重，未继续出图')
            for kind, plan in masks.items():
                groups = [plan['repair'], 'E', 'F', 'R']
                measured = {g: score(variants[kind, g]) for g in groups}
                for g, values in [('T', dict(relative_l2=0., cosine=1.)), ('A', a), *measured.items()]:
                    rows.append(dict(case=key, region=kind, group=g, tokens=len(plan['target']['ids']),
                                     step=step, sigma=sigma, timestep=float(t), **values))
        if step == max(reference):
            break
        x = schedule.step(base['cfg'], t, x, return_dict=False)[0]
    return rows


def _slug(region, group):
    return region+'-'+group


def _infer(study, probes, renders):
    exp = study.exp
    negative = _condition(exp, gd.NEGATIVE, 'G0', study.grids[gd.NEGATIVE])
    dit = gd._component(exp, 'transformer')
    for key in study.ctx.tqdm(list(dict.fromkeys([*probes, *renders])), desc='H1-A.2 · 条件替换'):
        grid = study.grids[key]
        teacher = _condition(exp, key, 'G0', grid)
        student = _condition(study, key, LABEL, grid)
        if key in probes:
            rows = _probes(exp, dit, key, teacher, student, negative, grid['regions'], _reference(study, key))
            study.ctx.record(gd._comparison_file(study, key), dict(case=key, run=study.root.name, rows=rows))
        for kind, pending in renders.get(key, {}).items():
            edits = _edits(student, teacher, grid['regions'][kind])
            for g in study.ctx.tqdm(pending, desc=f'{key}/{kind} · 独立轨迹', leave=False):
                label = _slug(kind, g)
                latent, _ = gd._sample(exp, dit, {label: edits[g]}, {label: negative}, label)
                gd._save_latent(study, key, label, latent)


def _decode(study, tasks):
    vae = gd._component(study.exp, 'vae')
    for key, label in study.ctx.tqdm(tasks, desc='H1-A.2 · 补解码'):
        image = gd._decode(study.exp, vae, gd._load_latent(study, key, label))
        study.ctx.atomic(gd._png(study, key, label), lambda path: image.save(path, format='PNG'))


def _gallery(study, jobs):
    from PIL import Image, ImageFont, ImageDraw
    gap, bar, side = 6, 40, 320
    canvas = Image.new('RGB', (gap+6*(gap+side), gap+len(jobs)*(bar+gap+side)), '#161a21')
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=15)
    rows = []
    for j, (key, kind) in enumerate(jobs):
        plan = study.grids[key]['regions'][kind]
        paths = {'T': gd._png(study.exp, key, 'G0'), 'A': gd._png(study.images, key, LABEL)}
        paths.update({g: gd._png(study, key, _slug(kind, g)) for g in (plan['repair'], 'E', 'F', 'R')})
        images = {}
        for i, (g, file) in enumerate(paths.items()):
            with Image.open(file) as im:
                if im.size != (gd.SETTINGS['width'], gd.SETTINGS['height']):
                    raise ValueError(f'{file.name} 的图片尺寸不符')
                rgb = im.convert('RGB')
            x, y = gap+i*(side+gap), gap+j*(side+gap+bar)
            draw.text((x+3, y), f'{key} / {kind} · {len(plan["target"]["ids"])} tokens', fill='#b3c9e5', font=font)
            draw.text((x+3, y+18), f'{g}  {ROLES[g]}', fill='white', font=font)
            canvas.paste(rgb.resize((side, side), Image.Resampling.LANCZOS), (x, y+bar))
            images[g] = np.asarray(rgb, dtype=np.float32)
        for group, x in images.items():
            rows.append(dict(case=key, region=kind, group=group, mae_to_teacher=float(np.abs(x-images['T']).mean()),
                             mae_to_student=float(np.abs(x-images['A']).mean())))
    return canvas, rows


def _effects(study, selected):
    import pandas as pd
    rows, effects = [], []
    for key in selected:
        doc = gd._read(gd._comparison_file(study, key))
        if doc['run'] != study.root.name or doc['case'] != key:
            raise ValueError(f'{key} 诊断签名不符')
        scores = {(r['region'], r['step'], r['group']): r for r in doc['rows']}
        reference = _reference(study, key)
        expected = {(kind, step, g) for kind, plan in study.grids[key]['regions'].items()
                    for step in reference for g in ('T', 'A', plan['repair'], 'E', 'F', 'R')}
        if len(scores) != len(doc['rows']) or set(scores) != expected:
            raise ValueError(f'{key} 局部替换记录不完整')
        for kind, plan in study.grids[key]['regions'].items():
            for step in reference:
                a, repair, e, f, r = [scores[kind, step, g]['relative_l2'] for g in ('A', plan['repair'], 'E', 'F', 'R')]
                if not math.isclose(a, reference[step]['relative_l2'], rel_tol=1e-4, abs_tol=1e-5):
                    raise ValueError(f'{key} 的原始 H1-A 误差发生变化')
                effects.append(dict(case=key, region=kind, step=step, tokens=len(plan['target']['ids']),
                                    original=a, repair=repair, control=e, reverse=f, reverse_control=r,
                                    gain=a-repair, net_gain=e-repair, net_damage=f-r))
        rows.extend(doc['rows'])
    return pd.DataFrame(rows), pd.DataFrame(effects)


class Interchange:
    def __init__(self, run, images):
        self.run, self.images, self.exp, self.ctx = run, images, run.exp, run.ctx
        self.grid, self.prompts = self.exp.grid, self.exp.prompts
        source = _source(run, images)
        self.grids = {key: _masks(run, key) for key in gd.CASES}
        ids, offsets = self.ctx.tokenize(self.grid, TEACHER, self.ctx.moss_text(''))
        self.grids[gd.NEGATIVE] = dict(grid=self.ctx.signature([ids, offsets]), length=len(ids))
        self.manifest = dict(version=VERSION, source=source, weights=source['weights'], masks=self.grids,
                             labels=ROLES, negative='G0', stage='raw4096', control='non-target content, equal count',
                             effects='gain=A-repair, net_gain=E-repair, net_damage=F-R; CFG relative L2')
        self.root = run.root/VERSION/self.ctx.signature(self.manifest)
        path = self.root/'swap-manifest.json'
        if path.is_file() and gd._read(path) != self.manifest:
            raise ValueError('已有干预清单与当前实验不符')
        self.ctx.record(path, self.manifest)
        print('H1-A.2 独立目录：', self.root)
        for key, regions in TARGETS.items():
            for kind in regions:
                plan = self.grids[key]['regions'][kind]
                print(f"{key}/{kind}: {plan['target']['pieces']}  对照 {plan['control']['pieces']}")

    def _check(self, selected):
        if _source(self.run, self.images) != self.manifest['source'] or self.ctx.signature(self.manifest) != self.root.name:
            raise ValueError('条件、掩码或权重已变更，请重新 prepare')
        for key in selected:
            files = [_condition_path(self.exp, gd.NEGATIVE, 'G0'), _condition_path(self.exp, key, 'G0'),
                     gd._comparison_file(self.images, key), gd._png(self.exp, key, 'G0'), gd._png(self.images, key, LABEL)]
            for path in files:
                if not path.is_file():
                    raise FileNotFoundError(f'缺少已完成的第七轮或 H1-A 基线：{path}，不会自动重跑')
            stamp = self.root/'inputs'/f'{key}.json'
            values = {file.name: gd._digest(file) for file in files}
            if stamp.is_file():
                if gd._read(stamp) != values:
                    raise ValueError(f'{key} 的原始条件、图片或探针已变化，拒绝混用')
            else:
                self.ctx.record(stamp, values)

    def _run(self, selected, jobs):
        self._check(selected)
        probes = [key for key in selected if not gd._comparison_file(self, key).is_file()]
        renders, decode = defaultdict(dict), []
        for key, kind in jobs:
            missing = []
            for g in (FORWARD[kind], 'E', 'F', 'R'):
                label = _slug(kind, g)
                if not gd._png(self, key, label).is_file():
                    decode.append((key, label))
                    if not gd._latent_path(self, key, label).is_file():
                        missing.append(g)
            if missing:
                renders[key][kind] = missing
        keys = list(dict.fromkeys([*probes, *renders]))
        pending = [k for k in keys if not _condition_path(self, k, LABEL).is_file()]
        print('待补 Liquid 条件', len(pending), '教师轨迹', len(probes), '独立新图轨迹',
              sum(len(gs) for kinds in renders.values() for gs in kinds.values()), '待解码', len(decode), flush=True)
        torch = self.ctx.torch
        if pending:
            with gd._stage(torch):
                _save_students(self, pending)
        if keys:
            with gd._stage(torch):
                _infer(self, probes, renders)
        if decode:
            with gd._stage(torch):
                _decode(self, decode)
        velocity, effects = _effects(self, selected)
        tag = self.exp.tag(selected)
        files = [self.root/'swap-manifest.json']
        for name, table in [('velocity', velocity), ('effects', effects)]:
            path = self.root/f'{name}-{tag}.csv'
            self.ctx.atomic(path, lambda p: table.to_csv(p, index=False))
            files.append(path)
        gallery = None
        if jobs:
            tag += '-'+self.ctx.signature(jobs)[:8]
            gallery, pixel_rows = _gallery(self, jobs)
            from pandas import DataFrame
            image, pixels = self.root/f'gallery-{tag}.png', self.root/f'pixels-{tag}.csv'
            self.ctx.atomic(image, lambda p: gallery.save(p, format='PNG'))
            self.ctx.atomic(pixels, lambda p: DataFrame(pixel_rows).to_csv(p, index=False))
            files.extend([image, pixels])
            for key in selected:
                files.extend([gd._png(self.exp, key, 'G0'), gd._png(self.images, key, LABEL)])
            files.extend(gd._png(self, k, _slug(kind, g)) for k, kind in jobs for g in (FORWARD[kind], 'E', 'F', 'R'))
        archive = self.root/f'H1-A2-{tag}.zip'
        self.ctx.atomic(archive, lambda p: _bundle(p, files))
        print('第 1 步：gain 为修复降幅，net_gain 和 net_damage 为扣除等量对照后的差值。')
        print(effects[effects.step == 1].round(5).to_string(index=False))
        print('干预报告：', archive)
        return SimpleNamespace(root=self.root, gallery=gallery, effects=effects, velocity=velocity, archive=archive)

    def probe(self, cases=None):
        """每场景仅重放一次教师轨迹，全部适用区域共享 1、10、20 步探针。"""
        return self._run(gd._cases(cases), [])

    def render(self, cases=None, *, regions=None):
        """每个场景和区域额外生成四图。未指定时覆盖所有适用组合，已有探针与图片不重跑。"""
        selected = gd._cases(cases)
        requested = set(FORWARD) if regions is None else {regions} if isinstance(regions, str) else set(regions)
        if not requested or not requested <= FORWARD.keys():
            raise ValueError(f'可用区域：{list(FORWARD)}')
        jobs = [(k, kind) for k in selected for kind in TARGETS[k] if kind in requested]
        active = list(dict.fromkeys(k for k, _ in jobs))
        if not active:
            raise ValueError('所选场景没有对应区域，请检查 prepare 打印的清单')
        return self._run(active, jobs)


def prepare(run_h1, images_h1):
    """检查原会话并列出实际 Token，暂不加载 Liquid、DiT 和 VAE。"""
    return Interchange(run_h1, images_h1)
