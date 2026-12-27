"""G0–G3: frozen MOSS-Image-Base downstream comparison, in the existing Colab runtime.

    import moss_downstream as gd
    experiment = gd.prepare(globals(), trust_pipeline=True)
    experiment.conditions()
    experiment.compare(cases=['sign'])
    experiment.render(cases=['sign'])
    experiment.compare()
    experiment.render()

Each stage uses the previous stage's files. No training, no old checkpoint writes.
Student outputs use one full Liquid forward with static layer selection. This measures
conditioning quality, not physically truncated encoder latency.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import gc
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


VERSION = 'downstream-v1'
REPO = 'OpenMOSS-Team/MOSS-Image-Base'
REVISION = '85975793d8b3d432f1b6e27f352abaa4c2a4c0d3'
PIPELINE_SHA256 = '1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31'
GROUPS = {'G0': 'Qwen3.5-9B', 'G1': 'E1 / 14', 'G2': 'F5 / 11', 'G3': 'F6 / 8'}
REFITS = {'G2': 'F5', 'G3': 'F6'}
NEGATIVE = 'empty'
CASES = {
    'landscape': '清晨的高山湖泊，远处有积雪的山峰，湖面倒映松林，薄雾中停着一艘木船。自然光写实摄影。',
    'sign': '正面拍摄一家小书店，深绿色木质招牌，招牌上用米白色大字横排写着「松风书店」，四个字清晰可读，画面中没有其他文字。',
    'english': 'A straight-on photograph of a rectangular navy blue enamel sign. The only lettering is "NIGHT FERRY" in large white uppercase letters, centered on one line.',
    'spatial': '白色桌面，画面左边是一只白猫，右边是一只黑狗，二者中间放着一盆绿色仙人掌。平视、明亮、简洁。',
    'binding': 'A flat lay on a white background: exactly two red apples at the top and three yellow pears at the bottom. Separate every fruit. No other objects or writing.',
    'layout': json.dumps({'summary': {'meta': ['poster'], 'canvas': 'single',
                                    'caption': '极简海报，米白底，上方标题「夏至」，下方是一轮橙色太阳。'},
                          'items': [{'label': 'text', 'text': '夏至', 'caption': '深蓝色大字，横排',
                                     'bbox': [-226, -166, -96, 166]},
                                    {'label': 'object', 'caption': '一轮橙色太阳', 'bbox': [-32, -108, 184, 108]}],
                          'bbox_coord_space': 'abs_centralized', 'bbox_format': 'yxyx'},
                         ensure_ascii=False, separators=(',', ':')),
}
SETTINGS = dict(width=512, height=512, steps=20, seed=42, cfg=3.0, shift=5.0,
                skip_negative=[22], probes=[1, 10, 20], noise='torch-cpu-fp32')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _cases(cases):
    if cases is None:
        return list(CASES)
    selected = [cases] if isinstance(cases, str) else list(cases)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= CASES.keys():
        raise ValueError(f'请指定不重复的场景名：{list(CASES)}')
    return selected


def _sources(study, ab):
    # F5/F6 必须是 refit 目录中的最佳权重。不能用第六轮免训练屏蔽的适配器代替。
    ctx, pc = study.ctx, study.pc
    completed, winners = pc.Study._weights(study.study)
    if completed != study.epochs or winners[ab.SOURCE] != study.best:
        raise ValueError('E1 已发生变化，请先在原会话重新确认 study_f')
    paths = {'G1': study.study.experiment / ab.SOURCE}
    configs = {'G1': study.cfg}
    info = {'G1': dict(label=ab.SOURCE, epoch=study.best, completed=completed, layers=list(ab.LAYERS))}
    for group, label in REFITS.items():
        cfg = ab._distill_configs(study.cfg, [label])[label]
        run = study.root/'refit'/'runs'/ctx.signature(cfg)
        if not (run/'completed.json').is_file():
            raise FileNotFoundError(f'找不到 {label} 的重训记录：{run}；未改用冻结版')
        owner = SimpleNamespace(ctx=ctx, configs={label: cfg}, experiment=run)
        epochs, best = pc.Study._weights(owner)
        paths[group] = run/label
        configs[group] = cfg
        info[group] = dict(label=label, epoch=best[label], completed=epochs, layers=list(ab.KEEP[label]))
    for key, folder in paths.items():
        info[key].update(config=ctx.signature(configs[key]), sha256=_digest(folder/'best.safetensors'))
    return paths, configs, info


def _load_head(study, group, path, cfg, info):
    file = path/'best.safetensors'
    if _digest(file) != info['sha256']:
        raise ValueError(f'{group}: 权重在实验期间发生变化，请重新初始化实验')
    model = study.ctx.Adapter(cfg['adapter']) if group == 'G1' else study._fresh(cfg['adapter'])
    model.load_state_dict(study.ctx.load_file(str(file)), strict=True)
    return model.to(study.ctx.DEVICE).requires_grad_(False).eval()


def _release(torch):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def _stage(torch):
    try:
        with torch.no_grad():
            yield
    finally:
        _release(torch)


def _validate(torch, value, shape, where):
    if tuple(value.shape) != shape or not torch.isfinite(value).all().item():
        raise ValueError(f'{where}: 期望 {shape} 的有限张量，实际 {tuple(value.shape)}')
    return value


def _save_condition(exp, group, kind, value):
    ctx = exp.ctx
    ids, offsets = ctx.tokenize(exp.grid, 'teacher', ctx.moss_text(exp.prompts[kind]))
    h = value.to('cpu', dtype=ctx.torch.bfloat16).contiguous().clone()
    _validate(ctx.torch, h, (len(ids), 4096), f'{group}/{kind}')
    ctx.dump_tensors(exp.root/'conditions'/f'{kind}-{group}.safetensors', {'text': h},
                     {'grid': ctx.signature([ids, offsets]), 'run': exp.root.name, 'group': group, 'case': kind})


def _conditions(exp, kind):
    from safetensors import safe_open
    ctx = exp.ctx
    ids, offsets = ctx.tokenize(exp.grid, 'teacher', ctx.moss_text(exp.prompts[kind]))
    output = {}
    for group in GROUPS:
        file = exp.root/'conditions'/f'{kind}-{group}.safetensors'
        if not file.is_file():
            raise FileNotFoundError(f'缺少 {file.name}，先运行 experiment.conditions()')
        with safe_open(str(file), framework='pt', device='cpu') as sf:
            meta = sf.metadata() or {}
            if (meta.get('run'), meta.get('grid'), meta.get('group'), meta.get('case')) != (
                    exp.root.name, ctx.signature([ids, offsets]), group, kind):
                raise ValueError(f'{file.name}: 运行或分词签名不符')
            h = sf.get_tensor('text')
            if h.dtype != ctx.torch.bfloat16:
                raise ValueError(f'{file.name}: 条件张量不是 BF16')
            output[group] = _validate(ctx.torch, h, (len(ids), 4096), file.name).unsqueeze(0).to(ctx.DEVICE)
    return output


def _encode_teacher(exp, pending):
    ctx = exp.ctx
    model = ctx.load_encoder('teacher')
    for key in ctx.tqdm(pending, desc='G0 · Qwen3.5-9B'):
        ids, _ = ctx.tokenize(exp.grid, 'teacher', ctx.moss_text(exp.prompts[key]))
        _save_condition(exp, 'G0', key, ctx.encode_row(model, 'teacher', ids))


def _encode_students(exp, pending):
    ctx, mf = exp.ctx, exp.mf
    tokenizer = ctx.load_tokenizer(mf.NAME)
    model = ctx.load_encoder(mf.NAME)
    heads = {g: _load_head(exp.study, g, exp.paths[g], exp.configs[g], exp.weights[g])
             for g in exp.paths if any(g in groups for groups in pending.values())}
    with mf._capture(model) as taps:
        for key, groups in ctx.tqdm(pending.items(), desc='G1–G3 · Liquid 230M'):
            # 使用训练时完全相同的对齐、末层归一化和拼接顺序。F5/F6 只读取其保留层。
            features = mf._encode(ctx, model, taps, tokenizer, exp.grid,
                                  ctx.moss_text(exp.prompts[key])).to(ctx.DEVICE)
            for group in groups:
                _save_condition(exp, group, key, heads[group](features, None)[0])


def _text_error(torch, actual, reference):
    pred, target = actual.float(), reference.float()
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError('教师和学生的文本位置没有对齐')
    cos = torch.nn.functional.cosine_similarity(pred, target, dim=-1)
    rel = (pred-target).square().mean(-1)/target.square().mean(-1).clamp_min(1e-6)
    return dict(cosine=cos.mean().item(), relative_rmse=rel.mean().sqrt().item())


def _velocity_error(torch, actual, reference):
    pred, target = actual.float().flatten(), reference.float().flatten()
    cosine = torch.nn.functional.cosine_similarity(pred, target, dim=0).item()
    return dict(cosine=cosine, relative_l2=((pred-target).norm()/target.norm().clamp_min(1e-6)).item())


def _pipeline():
    # 固定到已核对的官方实现，加载前检查整个文件；不运行浮动 main 分支的自定义代码。
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(REPO, 'pipeline_moss_image.py', revision=REVISION))
    code = path.read_bytes()
    if hashlib.sha256(code).hexdigest() != PIPELINE_SHA256:
        raise RuntimeError('官方 pipeline_moss_image.py 内容与已核对版本不一致，未加载')
    name = '_moss_base_' + REVISION[:12]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            exec(compile(code, str(path), 'exec'), module.__dict__)
        except Exception:
            del sys.modules[name]
            raise
    return sys.modules[name]


def _component(exp, kind):
    # 直接指定组件目录，避免加载第二份教师、其他 pipeline 或自动替换模型。
    from huggingface_hub import snapshot_download
    torch = exp.ctx.torch
    api = exp.api
    if kind == 'transformer':
        cls, dtype = api.MOSSImageTransformer, torch.bfloat16
    elif kind == 'vae':
        cls, dtype = api.AutoencoderKLFlux2, torch.float32
    else:
        raise ValueError(kind)
    root = snapshot_download(REPO, revision=REVISION,
                             allow_patterns=[f'{kind}/config.json', f'{kind}/*.safetensors',
                                             f'{kind}/*.safetensors.index.json'])
    model, info = cls.from_pretrained(str(Path(root)/kind), local_files_only=True, torch_dtype=dtype,
                                      use_safetensors=True, output_loading_info=True)
    # BatchNorm 的计数器只用于训练；RoPE 频率由固定版官方 _RoPE._apply 重新构造。
    optional = {'bn.num_batches_tracked'} if kind == 'vae' else {'rope.bands'}
    missing = set(info.get('missing_keys', [])) - optional
    if missing or info.get('mismatched_keys') or info.get('error_msgs'):
        raise RuntimeError(f'{kind} 权重不完整：{str(info)[:500]}')
    if kind == 'transformer' and (len(model.layers), model.config.latent_channels, model.config.text_dim,
                                  model.config.dim) != (42, 128, 4096, 3072):
        raise ValueError('DiT 结构与 MOSS-Image-Base 不符')
    return model.eval().requires_grad_(False).to(exp.ctx.DEVICE)


def _schedule(exp):
    s = exp.api.MOSSImageScheduler(shift=SETTINGS['shift'])
    s.set_timesteps(SETTINGS['steps'], device=exp.ctx.DEVICE)
    actual = [float(x) for x in s.timesteps]
    if (len(actual) != SETTINGS['steps'] or not all(a > b for a, b in zip(actual, actual[1:]))
            or len(s.sigmas) != len(actual)+1 or float(s.sigmas[-1]) != 0.0):
        raise ValueError('官方时间步或 sigma 序列与实验设置不符')
    if actual != exp.manifest['timesteps'] or [float(x) for x in s.sigmas] != exp.manifest['sigmas']:
        raise ValueError('同一实验的时间步发生变化，已停止')
    return s


def _shape():
    return 1, 128, SETTINGS['height']//16, SETTINGS['width']//16


def _refine(dit, h):
    # 与官方 forward 的未补齐分支一致，图像位置在前，文本在后。
    _, _, height, width = _shape()
    rope = dit.rope(height, width, h.shape[1], h.device).to(dit.video_embedder.weight.dtype)
    return dit.text_embedder(h, rope[:, height*width:])


def _text_scores(exp, dit, kind, embeddings):
    ctx, torch = exp.ctx, exp.ctx.torch
    _, _, mask = ctx.grid_info(exp.grid, ctx.moss_text(exp.prompts[kind]))
    if kind != NEGATIVE and not mask.any():
        raise ValueError(f'{kind}: 正文掩码为空')
    mask = mask.to(ctx.DEVICE)
    refined = {g: _validate(torch, _refine(dit, x), (1, x.shape[1], 3072), f'{kind}/{g}/refiner')
               for g, x in embeddings.items()}
    scores = []
    for stage, features in [('raw4096', embeddings), ('refined3072', refined)]:
        for g in GROUPS:
            for region, select in [('full', slice(None)), ('content', mask)]:
                if kind == NEGATIVE and region == 'content':
                    continue
                actual = features[g][:, select]
                scores.append(dict(case=kind, group=g, stage=stage, region=region, tokens=actual.shape[1],
                                   **_text_error(torch, actual, features['G0'][:, select])))
    return scores


def _predict(dit, x, timestep, cond, uncond):
    # 官方实现要求两路原始速度预测先转 FP32，再做 CFG。仅负向跳过零基 22 号块。
    pos = dit(x, timestep, cond).sample.float()
    neg = dit(x, timestep, uncond, skip_layers=SETTINGS['skip_negative']).sample.float()
    return {'positive': pos, 'negative': neg, 'cfg': neg + SETTINGS['cfg']*(pos-neg)}


def _sample(exp, dit, positive, negative, group, *, probe=False):
    """每个独立轨迹使用新调度器和同一 FP32 噪声副本。探针不推进学生调度器。"""
    if probe and group != 'G0':
        raise ValueError('只有教师轨迹能作为单步对照')
    torch = exp.ctx.torch
    schedule = _schedule(exp)
    x = exp.noise.clone().to(exp.ctx.DEVICE)
    metrics = []
    for step, t in enumerate(schedule.timesteps, 1):
        v = _predict(dit, x, t, positive[group], negative[group])
        if probe and step in SETTINGS['probes']:
            # 在更新前将同一个 x_t 和 t 交给所有分支；各学生独立采样的结果不参与这里的误差。
            for g in REF_GROUPS:
                student = _predict(dit, x, t, positive[g], negative[g])
                for branch, value in student.items():
                    metrics.append(dict(group=g, step=step, timestep=float(t), sigma=float(schedule.sigmas[step-1]),
                                        branch=branch, **_velocity_error(torch, value, v[branch])))
        x = schedule.step(v['cfg'], t, x, return_dict=False)[0]
    return _validate(torch, x, _shape(), group+'/latent').float().cpu().contiguous(), metrics


REF_GROUPS = tuple(k for k in GROUPS if k != 'G0')


def _latent_path(exp, key, group):
    return exp.root/'latents'/f'{key}-{group}.safetensors'


def _save_latent(exp, key, group, latent):
    exp.ctx.dump_tensors(_latent_path(exp, key, group), {'latent': latent},
                         {'run': exp.root.name, 'case': key, 'group': group})


def _load_latent(exp, key, group):
    from safetensors import safe_open
    path = _latent_path(exp, key, group)
    with safe_open(str(path), framework='pt', device='cpu') as sf:
        if sf.metadata() != {'run': exp.root.name, 'case': key, 'group': group}:
            raise ValueError(f'{path.name}: 轨迹签名不匹配')
        x = sf.get_tensor('latent')
    if x.dtype != exp.ctx.torch.float32:
        raise ValueError(f'{path.name}: 期望 FP32 latent')
    return _validate(exp.ctx.torch, x, _shape(), str(path))


def _comparison_file(exp, key):
    return exp.root/'probes'/f'{key}.json'


def _run_comparison(exp, selected):
    # 进度以场景为边界。G0 的最终 latent 留给 VAE，避免为对照图重复运行教师轨迹。
    pending = [k for k in selected if not (_comparison_file(exp, k).is_file() and _latent_path(exp, k, 'G0').is_file())]
    if not pending:
        print('所选场景的教师轨迹和特征报告已经存在。')
        return
    negative = _conditions(exp, NEGATIVE)
    dit = _component(exp, 'transformer')
    empty = _text_scores(exp, dit, NEGATIVE, negative)
    exp.ctx.record(exp.root/'probes'/'empty.json', empty)
    for key in exp.ctx.tqdm(pending, desc='G0 轨迹 + G1–G3 同步探针'):
        positive = _conditions(exp, key)
        text = _text_scores(exp, dit, key, positive)
        latent, velocity = _sample(exp, dit, positive, negative, 'G0', probe=True)
        result = dict(case=key, text=text, velocity=velocity)
        json.dumps(result, allow_nan=False)
        _save_latent(exp, key, 'G0', latent)
        exp.ctx.record(_comparison_file(exp, key), result)


def _summarize(exp, selected):
    import pandas as pd
    docs = [_read(_comparison_file(exp, key)) for key in selected]
    text = pd.DataFrame(_read(exp.root/'probes'/'empty.json') + [r for d in docs for r in d['text']])
    velocity = pd.DataFrame([dict(case=d['case'], **r) for d in docs for r in d['velocity']])
    if len(velocity) != len(selected)*len(SETTINGS['probes'])*len(REF_GROUPS)*3:
        raise ValueError('探针记录不完整')
    for name, table in [('refiner', text), ('velocity', velocity)]:
        exp.ctx.atomic(exp.root/f'{name}-{exp.tag(selected)}.csv', lambda p: table.to_csv(p, index=False))
    print('正文：每个场景等权，比较 4096 和 3072 各自空间中的相对误差')
    print(text[text.region == 'content'].groupby(['group', 'stage'])[['cosine','relative_rmse']].mean().round(5))
    print('空负向条件（含完整聊天模板）')
    print(text[text.case == NEGATIVE].set_index(['group','stage'])[['cosine','relative_rmse']].round(5))
    print('G0 同一轨迹上各组 CFG 预测的相对 L2 误差')
    print(velocity[velocity.branch == 'cfg'].pivot_table(index='group', columns='step', values='relative_l2').round(5))
    print('报告目录：', exp.root)
    return text, velocity


def _run_students(exp, selected):
    pending = [(key, g) for key in selected for g in REF_GROUPS if not _latent_path(exp, key, g).is_file()]
    if not pending:
        return
    negative = _conditions(exp, NEGATIVE)
    dit = _component(exp, 'transformer')
    for key, g in exp.ctx.tqdm(pending, desc='G1–G3 各自独立的 20 步轨迹'):
        latent, _ = _sample(exp, dit, _conditions(exp, key), negative, g)
        _save_latent(exp, key, g, latent)


def _decode(exp, vae, latent):
    # OpenMOSS pipeline_moss_image.py 的 FLUX.2 small decoder：BN 反归一化后做 2x2 解包。
    z = latent.to(device=exp.ctx.DEVICE, dtype=vae.dtype)
    bn = vae.bn
    scale = (bn.running_var + vae.config.batch_norm_eps).sqrt().to(z)
    z = z*scale.view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
    b, c, h, w = z.shape
    z = z.reshape(b, c//4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c//4, 2*h, 2*w)
    decoded = vae.decode(z, return_dict=False)[0]
    _validate(exp.ctx.torch, decoded, (1, 3, SETTINGS['height'], SETTINGS['width']), 'VAE')
    return exp.api.VaeImageProcessor(vae_scale_factor=16).postprocess(decoded.clamp(-1, 1), output_type='pil')[0]


def _png(exp, key, group):
    return exp.root/'images'/f'{key}-{group}.png'


def _run_vae(exp, selected):
    pending = [(k, g) for k in selected for g in GROUPS if not _png(exp, k, g).is_file()]
    if not pending:
        return
    vae = _component(exp, 'vae')
    for key, group in exp.ctx.tqdm(pending, desc='FLUX.2 · FP32 解码'):
        image = _decode(exp, vae, _load_latent(exp, key, group))
        exp.ctx.atomic(_png(exp, key, group), lambda p: image.save(p, format='PNG'))


def _gallery(exp, selected):
    from PIL import Image, ImageDraw, ImageFont
    import pandas as pd
    width, height = SETTINGS['width'], SETTINGS['height']
    bar, border = 38, 8
    canvas = Image.new('RGB', (len(GROUPS)*(width+border)+border, len(selected)*(height+bar+border)+border), '#171b23')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=20)
    report = []
    for row, case in enumerate(selected):
        for col, (group, title) in enumerate(GROUPS.items()):
            file = _png(exp, case, group)
            with Image.open(file) as img:
                if img.size != (width, height):
                    raise ValueError(f'{file.name} 图像尺寸不匹配')
                rgb = img.convert('RGB')
            x, y = border+col*(width+border), border+row*(height+bar+border)
            draw.text((x+6, y+6), f'{case}    |    {group}   {title}', fill='#fafafa', font=font)
            canvas.paste(rgb, (x, y+bar))
            arr = np.asarray(rgb, dtype=np.float32)
            if group == 'G0':
                teacher = arr
            diff = arr-teacher
            # 仅测同种子下的像素漂移；不能当作 OCR / 构图正确率。
            report.append(dict(case=case, group=group, file=file.name,
                               mae_rgb8=float(np.abs(diff).mean()), rmse_rgb8=float(np.sqrt(np.mean(diff**2)))))
    tag = exp.tag(selected)
    path = exp.root/f'comparison-{tag}.png'
    exp.ctx.atomic(path, lambda p: canvas.save(p, format='PNG'))
    frame = pd.DataFrame(report)
    exp.ctx.atomic(exp.root/f'pixels-{tag}.csv', lambda p: frame.to_csv(p, index=False))
    print('全分辨率对照图：', path)
    return canvas


class Experiment:
    def __init__(self, ns, api):
        import diffusers, transformers
        self.study, self.mf, self.api = ns['study_f'], ns['mf'], api
        self.ctx = self.study.ctx
        ctx, torch = self.ctx, self.ctx.torch
        self.grid = self.study.study.fusion.grid
        self.prompts = {NEGATIVE: '', **CASES}
        self.paths, self.configs, self.weights = _sources(self.study, ns['ab'])
        # 各场景都用相同 CPU generator 产生的一个 FP32 噪声张量，不依赖进程全局随机状态。
        rng = torch.Generator(device='cpu').manual_seed(SETTINGS['seed'])
        self.noise = torch.randn(_shape(), generator=rng, dtype=torch.float32, device='cpu')
        schedule = api.MOSSImageScheduler(shift=SETTINGS['shift'])
        schedule.set_timesteps(SETTINGS['steps'], device=ctx.DEVICE)
        self.manifest = dict(version=VERSION, repo=REPO, revision=REVISION, pipeline_sha256=PIPELINE_SHA256,
                             cases=self.prompts, groups=GROUPS, weights=self.weights, settings=deepcopy(SETTINGS),
                             teacher=ctx.model_spec('teacher'), student=ctx.model_spec(self.mf.NAME),
                             feature_version=ctx.FEATURE_VERSION, limits=ctx.MAX_TOKENS,
                             torch=str(torch.__version__), transformers=transformers.__version__,
                             diffusers=diffusers.__version__, gpu=torch.cuda.get_device_name(),
                             timesteps=[float(t) for t in schedule.timesteps], sigmas=[float(s) for s in schedule.sigmas],
                             noise_digest=hashlib.sha256(self.noise.numpy().tobytes()).hexdigest())
        self.root = Path(ctx.CACHE)/VERSION/ctx.signature(self.manifest)
        self._check()
        _schedule(self)
        ctx.record(self.root/'manifest.json', self.manifest)
        print('已核对检查点：', {k:(v['label'], v['epoch'], v['layers']) for k, v in self.weights.items()})
        print('实验目录：', self.root)

    def _check(self):
        if (self.manifest['settings'] != SETTINGS or self.manifest['cases'] != {NEGATIVE: '', **CASES}
                or self.ctx.signature(self.manifest) != self.root.name
                or self.manifest['noise_digest'] != hashlib.sha256(self.noise.numpy().tobytes()).hexdigest()):
            raise RuntimeError('参数、提示词或噪声在初始化后发生改变，请重新 prepare')
        path = self.root/'manifest.json'
        if path.is_file() and _read(path) != self.manifest:
            raise ValueError('已有运行记录与本次配置不同，未覆盖')

    @staticmethod
    def tag(selected):
        return 'all' if selected == list(CASES) else '_'.join(selected)

    def conditions(self):
        """一次准备所有场景及空负向，最多 28 个条件文件；有记录的组不再提取。"""
        self._check()
        ctx = self.ctx
        missing = {key:[g for g in GROUPS if not (self.root/'conditions'/f'{key}-{g}.safetensors').is_file()]
                   for key in self.prompts}
        teacher = [k for k, groups in missing.items() if 'G0' in groups]
        students = {k:[g for g in groups if g != 'G0'] for k, groups in missing.items() if set(groups)-{'G0'}}
        if teacher:
            with _stage(ctx.torch):
                _encode_teacher(self, teacher)
        if students:
            with _stage(ctx.torch):
                _encode_students(self, students)
        for key in self.prompts:
            _conditions(self, key)
        print('已验证全部正负条件：7 × 4 份，未加载 DiT。')

    def compare(self, cases=None):
        """比较真实 Text Refiner 和每个探针上的正向、负向、CFG 预测；保存 G0 latent。"""
        self._check()
        selected = _cases(cases)
        for key in [NEGATIVE, *selected]:
            _conditions(self, key)
        with _stage(self.ctx.torch):
            _run_comparison(self, selected)
        return _summarize(self, selected)

    def render(self, cases=None):
        """只处理已完成 compare 的场景。先卸载 DiT 再加载 VAE，逐个结果断点恢复。"""
        self._check()
        selected = _cases(cases)
        for key in selected:
            if not _comparison_file(self, key).is_file() or not _latent_path(self, key, 'G0').is_file():
                raise RuntimeError(f'{key} 需要先执行 compare')
        with _stage(self.ctx.torch):
            _run_students(self, selected)
        with _stage(self.ctx.torch):
            _run_vae(self, selected)
        return _gallery(self, selected)


def prepare(ns, *, trust_pipeline=False):
    """准备 G 组，显式授权后才载入固定版本的官方 Python 模型定义。"""
    missing = [name for name in ('study_f', 'ab', 'mf') if name not in ns]
    if missing:
        raise RuntimeError('缺少原会话变量：' + ', '.join(missing) + '。请先恢复原实验定义，不要重新训练。')
    study, ab, mf = ns['study_f'], ns['ab'], ns['mf']
    ctx = study.ctx
    if (ab.VERSION != 'tap-ablation-v1' or mf.VERSION != 'fusion-v1' or ab.SOURCE != 'E1-scalar'
            or tuple(mf.TAPS) != tuple(ab.LAYERS) or tuple(ab.KEEP['F5']) != (0, 2, 5, 8, 11)
            or tuple(ab.KEEP['F6']) != (0, 2, 5, 8) or tuple(ctx.MODELS['teacher']) != (REPO, REVISION, 4096)):
        raise ValueError('请使用原始 MOSS Base、E1、F5 和 F6 配置')
    if not ctx.ALLOW_LIQUID_CODE or ctx.DEVICE != 'cuda' or not ctx.torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('需要原来的 Liquid 执行许可和 BF16 GPU')
    if not trust_pipeline:
        raise PermissionError('请先审阅固定版本 pipeline_moss_image.py 并显式设置 trust_pipeline=True')
    study.pc._check_source(ctx)
    api = _pipeline()
    _parity(ctx.torch, api)
    return Experiment(ns, api)


def _parity(torch, api):
    """用官方 __call__ 作数值参照；替换大网络，不下载模型权重。"""
    device = 'cuda'
    rng = torch.Generator(device='cpu').manual_seed(17)
    start = torch.randn(_shape(), generator=rng).to(device)
    positive = {g: torch.tensor([[[j+2.]]], device=device) for j, g in enumerate(GROUPS)}
    negative = {g: torch.tensor([[[-j-1.]]], device=device) for j, g in enumerate(GROUPS)}
    schedule = api.MOSSImageScheduler(shift=SETTINGS['shift'])
    schedule.set_timesteps(SETTINGS['steps'], device=device)
    exp = SimpleNamespace(api=api, ctx=SimpleNamespace(DEVICE=device, torch=torch), noise=start.clone(),
                          manifest={'timesteps': [float(t) for t in schedule.timesteps],
                                    'sigmas': [float(s) for s in schedule.sigmas]})

    class TinyDiT:
        config = SimpleNamespace(latent_channels=128)
        layers = range(42)

        def __call__(self, x, t, h, mask=None, skip_layers=None):
            assert skip_layers is None or tuple(skip_layers) == (22,)
            v = x*0.25 + h.reshape(1, 1, 1, 1)*0.03125 + t.float()*0.0001
            if skip_layers:
                v = v-0.0125
            return SimpleNamespace(sample=v.bfloat16())

    dit = TinyDiT()
    pipe = SimpleNamespace(_execution_device=device, transformer=dit, scheduler=schedule,
                           progress_bar=lambda it: it, maybe_free_model_hooks=lambda: None)
    with torch.no_grad():
        expected = api.MOSSImagePipeline.__call__(
            pipe, height=SETTINGS['height'], width=SETTINGS['width'], latents=start.clone(),
            prompt_embeds=positive['G0'], negative_prompt_embeds=negative['G0'],
            num_inference_steps=SETTINGS['steps'], guidance_scale=SETTINGS['cfg'],
            uncond_skip_layers=SETTINGS['skip_negative'], output_type='latent', return_dict=False)[0]
        actual, points = _sample(exp, dit, positive, negative, 'G0', probe=True)
        torch.testing.assert_close(actual, expected.cpu(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(exp.noise, start, atol=0, rtol=0)
        assert len(points) == 27 and {p['step'] for p in points} == {1, 10, 20}
        # 用身份解码器对照官方的 BN 反归一化和通道/空间解包。
        bn = SimpleNamespace(running_var=torch.linspace(.25, 1.5, 128, device=device),
                             running_mean=torch.linspace(-.1, .1, 128, device=device))
        def decode(z, return_dict=False):
            return (z[:, :3].repeat_interleave(8, 2).repeat_interleave(8, 3),)
        vae = SimpleNamespace(dtype=torch.float32, bn=bn, config=SimpleNamespace(batch_norm_eps=1e-4), decode=decode)
        pipe.vae, pipe.image_processor = vae, api.VaeImageProcessor(vae_scale_factor=16)
        image = api.MOSSImagePipeline.__call__(
            pipe, height=SETTINGS['height'], width=SETTINGS['width'], latents=start.clone(),
            prompt_embeds=positive['G0'], negative_prompt_embeds=negative['G0'],
            num_inference_steps=SETTINGS['steps'], guidance_scale=SETTINGS['cfg'],
            uncond_skip_layers=SETTINGS['skip_negative'], output_type='pil', return_dict=False)[0][0]
        np.testing.assert_array_equal(np.asarray(_decode(exp, vae, actual)), np.asarray(image))
    print('合成自检通过：官方日程、CFG、负向跳层、教师轨迹与 VAE 解包一致。')
