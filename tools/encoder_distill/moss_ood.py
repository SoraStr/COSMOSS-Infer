"""MOSS-Image 泛化评测，接在训练 Notebook 下方，复用已分配的 GPU。

在同一 Colab 会话中上传 moss_ood.py，按顺序执行：
    import moss_ood as ood
    trial = ood.prepare(globals(), quick=True)
    trial.extract()
    trial.evaluate()
    trial.report()

完整评测用 quick=False。自有提示词以 real_prompts=[...] 传入 prepare。
不运行训练、不读取原 test 特征、不更新原始数据、模型权重或优化器。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product, zip_longest
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
import unicodedata

import numpy as np


RUNS = {
    'liquid230': ('dense', 'moe', 'ngram', 'moe-ngram'),
    'gemma2': ('dense', 'moe', 'ngram', 'moe-ngram'),
    'liquid350': ('dense',),
}


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _load_session(ns):
    keys = ('CACHE ROWS RUN MODELS SEED SHARD TOKEN_BATCH LR WIDTH EXPERTS TOP_K BUCKETS '
            'MAX_TOKENS EPOCHS DEVICE FEATURE_VERSION ALLOW_LIQUID_CODE torch signature '
            'model_spec adapter_config load_tokenizer grid_info tokenize token_links '
            'char_grams moss_text PREFIX SUFFIX extract shard_path restore_adapter '
            'load_file record atomic errors tqdm').split()
    missing = [k for k in keys if k not in ns]
    if missing:
        raise RuntimeError('当前会话缺少第 1 至 7 节变量：' + ', '.join(missing))
    ctx = SimpleNamespace(**{k: ns[k] for k in keys})
    if not (ctx.RUN and ctx.ALLOW_LIQUID_CODE and ctx.DEVICE == 'cuda'):
        raise RuntimeError('需要原实验已授权的 Liquid 代码和同一个 GPU 会话')
    return ctx


def _runs(ctx):
    # 第 7 节每次只汇总一个消融组，dev.json 和 SCORES 都不足以找齐两组权重。
    cache = Path(ctx.CACHE)
    info = _read(cache/'data.json')
    expected = dict(version=ctx.FEATURE_VERSION, transformers='5.24.0', teacher=ctx.model_spec('teacher'),
                    limit=ctx.MAX_TOKENS, buckets=ctx.BUCKETS, shard=ctx.SHARD, corpus=ctx.signature(ctx.ROWS))
    if (info['config'] != expected or ctx.signature(expected) != cache.name or info['rows'] != ctx.ROWS):
        raise ValueError('CACHE 与当前数据或模型版本不一致；请使用第 6、7 节对应的会话')
    found, missing = {}, []
    for name, variants in RUNS.items():
        for variant in variants:
            label = name + '-' + variant
            cfg = dict(teacher=ctx.model_spec('teacher'), student=ctx.model_spec(name), cache=cache.name,
                       seed=ctx.SEED, batch=ctx.TOKEN_BATCH, lr=ctx.LR, adapter=ctx.adapter_config(name, variant),
                       feature_version=ctx.FEATURE_VERSION, max_tokens=ctx.MAX_TOKENS, shard=ctx.SHARD)
            key = ctx.signature(cfg)
            folder = cache/'runs'/(label+'-'+key)
            if not all((folder/f).is_file() for f in ('run.json', 'history.json', 'best.safetensors')):
                missing.append(str(folder.name))
                continue
            history = _read(folder/'history.json')
            if (_read(folder/'run.json') != cfg or not history or
                    [h['epoch'] for h in history] != list(range(1, ctx.EPOCHS+1))):
                raise ValueError(f'{label}: 训练配置或轮数不一致，等原实验完成后再评测')
            best = min(history, key=lambda h: h['dev']['content']['relative_rmse'])
            found[label] = dict(name=name, variant=variant, folder=str(folder), key=key,
                                epoch=best['epoch'], dev=best['dev']['content']['relative_rmse'])
    if missing:
        raise FileNotFoundError('未找到完整的实验，未开始提取。检查 CACHE 和训练参数：' + ', '.join(missing))
    return found


def prepare(ns, *, quick=True, real_prompts=()):
    """第 9 节。只校验旧数据和权重，构造新样本，不加载网络。"""
    from safetensors import safe_open
    ctx = _load_session(ns)
    runs = _runs(ctx)
    for label, run in runs.items():
        with safe_open(str(Path(run['folder'])/'best.safetensors'), framework='pt', device='cpu') as sf:
            if (sf.metadata() or {}).get('config') != run['key']:
                raise ValueError(label + ' 权重与配置签名不一致')
        print(f"{label:24s} best epoch {run['epoch']:2d}  dev {run['dev']:.5f}")
    rows = build_rows(ctx.ROWS, real_prompts, quick)
    print(len(rows), '条新提示词，分布：', dict(Counter(r['kind'] for r in rows)))
    return Evaluation(ctx, rows, runs)


class Evaluation:
    def __init__(self, ctx, rows, runs):
        self.ctx, self.rows, self.runs = ctx, rows, runs
        # 权重与特征分别标识；更新适配器时仍可用同一份教师 / 学生特征。
        self.root = Path(ctx.CACHE)/'ood-v1'/ctx.signature(rows)
        self.paths = {name: self.root/(name+'-'+ctx.signature(ctx.model_spec(name)))
                      for name in ('teacher', *RUNS)}
        self.report_dir = self.root/('scores-'+ctx.signature(runs))
        self._ready = False
        self.summary = None
        print('新缓存：', self.root)

    def extract(self):
        """第 10 节。先检查各分词器长度和对齐，再按原实验的接口逐个抽取特征。"""
        ctx, rows = self.ctx, self.rows
        self._ready = False
        self.summary = None
        grid = ctx.load_tokenizer('teacher')
        known, buckets = _inventory(ctx, grid)
        tokens = {name: ctx.load_tokenizer(name) for name in RUNS}
        profiles, sizes = [], Counter()
        count, lengths = 0, defaultdict(list)
        for i, row in enumerate(ctx.tqdm(rows, desc='分词与对齐预检')):
            text = ctx.moss_text(row['prompt'])
            try:
                ids, offsets = ctx.tokenize(grid, 'teacher', text)
                count += len(ids)
                lengths['teacher'].append(len(ids))
                for name, tok in tokens.items():
                    source, spans = ctx.tokenize(tok, name, text)
                    ctx.token_links(text, offsets, spans)
                    lengths[name].append(len(source))
                profile = _profile(ctx, row, offsets, known, buckets)
            except ValueError as exc:
                raise ValueError(f'第 {i+1} 条 ({row["group"]})：{exc}') from exc
            profiles.append(profile)
            sizes.update(profile['counts'])
        for name, values in lengths.items():
            print(f'{name:12s} max tokens {max(values)}')
        width = sum(ctx.MODELS[k][2] for k in self.paths)
        print(f'全部新增 BF16 特征约 {2*count*width/2**30:.2f} GiB；断点续跑只补缺失分片。')
        print('按实际教师 Token 末尾统计二元和三元字串：', dict(sizes))
        # 不将真实提示词明文另存到 Drive。原有特征缓存和检查点只读。
        ctx.record(self.root/'coverage.json', dict(corpus=ctx.signature(rows), counts=dict(sizes),
                   categories=dict(Counter(r['kind'] for r in rows)), training_buckets=len(buckets),
                   training_strings=len(known), teacher_lengths=lengths['teacher']))
        for name, folder in self.paths.items():
            ctx.extract(folder, rows, grid, name)
        self.profiles, self.buckets = profiles, buckets
        self._ready = True
        print('第 10 节完成，可以运行第 11 节。')

    def evaluate(self):
        """第 11 节。不写入任何训练目录；不改动已训练的 Embedding 参数。"""
        if not self._ready:
            raise RuntimeError('请在同一会话先运行 trial.extract()')
        self.summary = None
        self.summary = _evaluate(self)
        print('已评测', len(self.summary), '个模型及开关组合。')

    def report(self):
        """第 12 节。保存对比表和误差图，分组分数不用于改写检查点。"""
        if not self.summary:
            raise RuntimeError('请先运行 trial.evaluate()')
        return _report(self)


PAIR_COUNTS = {
    'zh_scene': 75, 'en_scene': 75, 'proper_name': 50, 'poster': 50,
    'number': 50, 'layout': 50, 'spatial': 50, 'long': 25,
}


def _examples():
    places = ['盐田尽头的观测塔', '废弃的缆车站', '潮湿的旧暗房', '刚刚退潮的礁滩', '远洋船的驾驶舱',
              '山坳里的气象站', '通往钟楼的螺旋梯', '清晨的修表铺', '古运河的石拱桥', '下雪后的温室']
    objects = ['黄铜六分仪', '卷边的航海图', '搪瓷水壶', '裂开的陶埙', '褪色的藤箱',
               '沾着泥土的罗盘', '老式收音机', '珐琅胸针', '磨损的木屐', '丝绒礼帽']
    lights = ['斜射的夕照', '初升的月光', '探照灯光束', '跳动的烛光', '阴天漫射光']
    yield 'zh_scene', (
        tuple(pattern.format(place=p, obj=o, condition=c) for c in conditions)
        for p, o, (pattern, conditions) in product(places, objects, [
            ('{place}只露出一角，焦点落在{obj}上。画面里{condition}，保留镜头眩光。', ('空无一人', '有一名行人')),
            ('低机位拍摄{place}。近处的{obj}被{condition}，远处烟雾虚化。', ('雨水打湿', '积雪覆盖')),
            ('用炭笔画出{place}，在前景勾勒{obj}。所有阴影朝{condition}延伸。', ('左下角', '右上角')),
        ]))
    yield 'en_scene', (
        tuple(f'{view} of {subject} {action} {place}. {finish}' for action in actions)
        for view, subject, actions, place, finish in product(
            ['A long exposure', 'An isometric cutaway', 'A grainy still', 'A linocut', 'A pastel study'],
            ['a hare', 'a violinist', 'a courier', 'an astronaut', 'a heron'],
            [('approaching', 'leaving'), ('facing', 'turning away from')],
            ['a flooded observatory', 'a sandstone arch', 'an ivy-covered greenhouse', 'a ruined aqueduct'],
            ['No captions.', 'Keep the horizon perfectly level.', 'Use only charcoal and ochre.']))
    names = [('阆中', '朗中'), ('酉阳', '西阳'), ('黟县', '歙县'), ('岫岩', '袖岩'), ('邛崃', '邛峡'),
             ('瓯江', '欧江'), ('辋川', '渭川'), ('龚自珍', '龚子珍'), ('鄱阳湖', '潘阳湖'), ('稻城亚丁', '稻城亚町')]
    yield 'proper_name', (
        tuple(f'{p}中放着一{obj}，上面刻有「{word}」，逐字照刻，不要自动纠错。' for word in pair)
        for p, obj, pair in product(places, ['块仿古铜牌', '枚篆刻印章', '块旧路牌'], names))
    titles = ['博物志夜读', '琥珀标本展', '山谷回声', '潮汐实验室', '失物招领处', '冬季天文营', '河流的记忆', '植物拓印课']
    yield 'poster', (
        tuple(f'竖版展讯。主标题《{title}》，副标题「{p}的故事」。\n入场须知分三行：\n'
              f'请提前十分钟到场\n{rule}\n离场时归还耳机\n底部以小号字排印「{time}」。画面只用靛青与米白。'
              for rule in ('馆内允许摄影', '馆内禁止摄影'))
        for title, p, time in product(titles, places, ['周三至周五', '仅限周末', '除夕闭馆']))
    yield 'number', (
        tuple(f'俯拍一张{obj}，抬头为「{title}」。请按原样印出 {field}，保留所有小数点、连字符和前导零。'
              for field in pair)
        for title, obj, pair in product(titles, ['对折的预约卡', '有水印的收据', '打孔车票', '电子秤标签'], [
            ('￥38.50', '￥83.50'), ('2027-02-08', '2027-08-02'), ('06:45', '06:54'),
            ('B-0079', 'B-0097'), ('18.03 kg', '18.30 kg'), ('+86 010 3741', '+86 010 3714')]))

    def layout(title, obj, i, x):
        # 三个元素、不同的坐标、顺序和背景，避免复用原两框训练模板。
        items = [{'label': 'object', 'caption': obj, 'bbox': [-205, -180, 168, 180]},
                 {'label': 'text', 'text': title, 'bbox': [-470, x, -255, x+315]},
                 {'label': 'text', 'text': f'场次 C{i:02}', 'bbox': [260, -370, 375, 400]}]
        return json.dumps(dict(items=items, bbox_format='yxyx', bbox_coord_space='abs_centralized',
                               summary={'canvas': 'single', 'meta': ['exhibition'], 'caption': '深棕底，银色活字'}),
                          ensure_ascii=False, separators=(',', ':'))

    yield 'layout', (tuple(layout(t, o, i, x) for x in (-460+i, 35+i))
                     for i, (t, o) in enumerate(product(titles, objects)))
    yield 'spatial', (
        tuple(f'搭一个微缩场景：{o}紧靠{ref}的{side}，{other}悬在两者正上方。用{light}照亮场景。'
              for side in pair)
        for o, ref, other, light, pair in product(objects, ['玻璃罩', '折叠屏风', '木制矮柜'],
                                                 ['一串风铃', '两只纸鹤', '一架模型飞机'], lights,
                                                 [('内侧', '外侧'), ('前方', '后方'), ('东面', '西面')]))
    # 多段落测试长距离改字，不把尾部标签重复到每段。实际 Token 数由三种以上分词器逐条检查。
    def catalogue(i):
        rng = random.Random(71000+i)
        fragments = []
        for j in range(24 + 4*(i % 5)):
            p, o, light = rng.choice(places), rng.choice(objects), rng.choice(lights)
            action = rng.choice(['保留磨损的纹理', '画出投射在墙上的反光', '使用极细的指示线', '让轮廓与背景分离'])
            fragments.append(f'第{j+1}幅：{p}，以{light}勾勒{o}，{action}，页边标注样本 {i+1:02}-{j+1:02}。')
        body = '\n'.join(fragments)
        return tuple(f'设计折页式陈列图录，按次序排列以下插画：\n{body}\n最后一页仅印「{word}」。'
                     for word in ('借阅本', '典藏本'))
    yield 'long', (catalogue(i) for i in range(25))


def canonical(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def changed_spans(left, right):
    """排除公共前后缀；只有增删时，不让任一端变成空区域。"""
    start = 0
    while start < min(len(left), len(right)) and left[start] == right[start]:
        start += 1
    a, b = len(left), len(right)
    while min(a, b) > start and left[a-1] == right[b-1]:
        a -= 1
        b -= 1
    if start >= min(a, b):
        raise ValueError('成对样本必须替换非空片段')
    return [(start, a), (start, b)]


def build_rows(previous, real_prompts=(), quick=False):
    """返回相邻且同组的对照样本；额外真实提示不编造搭档，不使用训练集分词。"""
    blocked = {canonical(row['prompt']) for row in previous}
    rows, groups = [], []
    rng = random.Random(2917)
    for kind, candidates in _examples():
        count = 1 if quick else PAIR_COUNTS[kind]
        groups.append([(kind, i, pair) for i, pair in enumerate(rng.sample(list(candidates), count))])
    # 交错长短样本，避免把所有长提示堆在同一特征分片。
    for block in zip_longest(*groups):
        for entry in block:
            if entry is None:
                continue
            kind, i, pair = entry
            for text, span in zip(pair, changed_spans(*pair)):
                rows.append(dict(kind=kind, prompt=text, group=f'{kind}-{i}', span=span))
    if isinstance(real_prompts, str):
        raise TypeError('real_prompts 需要字符串列表，不能是单个字符串')
    for i, text in enumerate(real_prompts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f'第 {i+1} 条真实提示词为空或类型不正确')
        rows.append(dict(kind='real', prompt=text.strip(), group=f'real-{i}', span=None))
    for i, row in enumerate(rows):
        key = canonical(row['prompt'])
        if key in blocked:
            raise ValueError(f'评测第 {i+1} 行与旧数据或本次其他样本重叠')
        blocked.add(key)
    return rows


# 在实际训练 Token 边界上比较字串和桶。二元、三元共用同一张 Embedding 表。
def _entries(ctx, row, offsets):
    text = ctx.moss_text(row['prompt'])
    grams = ctx.char_grams(text, offsets, ctx.BUCKETS)
    for (_, end), pair in zip(offsets, grams):
        yield [(text[end-n:end], bucket) for n, bucket in zip((2, 3), pair) if bucket]


def _inventory(ctx, grid):
    known, buckets = set(), set()
    for row in ctx.tqdm(ctx.ROWS, desc='仅统计原 train 字串'):
        if row['split'] != 'train':
            continue
        _, offsets = ctx.tokenize(grid, 'teacher', ctx.moss_text(row['prompt']))
        for entries in _entries(ctx, row, offsets):
            for string, bucket in entries:
                known.add(string)
                buckets.add(bucket)
    return known, buckets


def _profile(ctx, row, offsets, known, buckets):
    start = len(ctx.PREFIX)
    stop = start + len(row['prompt'])
    content = np.array([max(start, a) < min(stop, b) for a, b in offsets], dtype=bool)
    changed = np.zeros(len(offsets), dtype=bool)
    if row['span'] is not None:
        lo, hi = row['span']
        changed[:] = [max(start+lo, a) < min(start+hi, b) for a, b in offsets]
        if not changed.any():
            raise ValueError('分词映射未覆盖对照文本的差异区域')
    if not content.any():
        raise ValueError('提示词没有可用正文 Token')
    counts = Counter()
    regions = {k: np.zeros(len(content), dtype=bool) for k in ('seen', 'novel', 'cold', 'collision')}
    for i, entries in enumerate(_entries(ctx, row, offsets)):
        if not entries or not content[i]:
            continue
        for string, bucket in entries:
            state = 'seen' if string in known else ('collision' if bucket in buckets else 'cold')
            counts[f'{len(string)}:{state}'] += 1
            if state != 'seen':
                regions[state][i] = regions['novel'][i] = True
        regions['seen'][i] = not regions['novel'][i]
    return dict(content=content, changed=changed, counts=counts, **regions)


def _distance(x, y):
    return float(np.linalg.norm(x-y))


def _pair_score(a, b):
    # 比较 A、B 的改动区域均值，学生是否更接近正确配对的教师；平局计半分。
    pa, ta = a
    pb, tb = b
    correct = _distance(pa, ta) + _distance(pb, tb)
    swapped = _distance(pa, tb) + _distance(pb, ta)
    if math.isclose(correct, swapped, rel_tol=1e-6, abs_tol=1e-8):
        return 0.5
    return float(correct < swapped)


class _Metrics:
    def __init__(self):
        self.rows = []
        self.regions = defaultdict(lambda: np.zeros(3, dtype=np.float64))
        self.pending = None
        self.pairs = defaultdict(list)

    def add(self, row, profile, values, span_vec):
        # values 列为 cos 和相对平方误差；正文、变化区以及四个覆盖分组单独统计。
        if not np.isfinite(values).all():
            raise FloatingPointError('出现非有限特征误差：' + row['group'])
        for key in ('content', 'changed', 'seen', 'novel', 'cold', 'collision'):
            item = values[profile[key]]
            if len(item):
                self.regions[key] += (len(item), *item.sum(axis=0, dtype=np.float64))
        cos, mse = values[profile['content']].mean(axis=0, dtype=np.float64)
        self.rows.append((row['kind'], float(cos), float(mse)))
        if span_vec is not None:
            if self.pending is None:
                self.pending = (row['group'], span_vec)
            else:
                group, first = self.pending
                if group != row['group']:
                    raise ValueError('成对数据顺序不一致')
                self.pairs[row['kind']].append(_pair_score(first, span_vec))
                self.pending = None

    def summary(self):
        if self.pending is not None:
            raise ValueError('对照组只有一个成员')
        categories = defaultdict(list)
        for kind, cos, mse in self.rows:
            categories[kind].append((cos, mse))
        by_kind = {}
        for kind, rows in categories.items():
            cos, mse = np.mean(rows, axis=0)
            by_kind[kind] = dict(prompts=len(rows), cos=float(cos), rmse=math.sqrt(mse),
                                 match=float(np.mean(self.pairs[kind])) if self.pairs[kind] else None)
        # 先在每条提示内平均，再按类别等权；长篇和大量相似字串不支配主指标。
        cos = float(np.mean([s['cos'] for s in by_kind.values()]))
        rmse = math.sqrt(np.mean([s['rmse']**2 for s in by_kind.values()]))
        matches = [s['match'] for s in by_kind.values() if s['match'] is not None]
        regions = {k: dict(tokens=int(n), cosine=float(c/n), rmse=math.sqrt(e/n))
                   for k, (n, c, e) in self.regions.items() if n > 0}
        return dict(macro_cos=cos, macro_rmse=rmse, pair_match=float(np.mean(matches)) if matches else None,
                    pairs=sum(len(p) for p in self.pairs.values()), by_kind=by_kind, regions=regions)


def _chunk(ctx, model, x, y, grams, profiles):
    # 按长短混合的分片评估；每条提示只回传两个误差标量序列和一对局部向量。
    torch = ctx.torch
    with torch.no_grad():
        pred = model(x, grams)[0]
        cos, rel2 = ctx.errors(pred, y)
        values = torch.stack((cos, rel2), dim=1).cpu().numpy()
        # 仅聚合真正改动的区域，避免长提示的相同前缀淹没配对信号。
        chunks, idx = [], 0
        for p in profiles:
            chunks.append(idx + np.flatnonzero(p['changed']))
            idx += len(p['content'])
        indices = torch.as_tensor(np.concatenate(chunks), device=x.device, dtype=torch.long)
        pvec = pred.index_select(0, indices).float().cpu().numpy()
        tvec = y.index_select(0, indices).float().cpu().numpy()
    lo, pos = 0, 0
    for profile, chunk in zip(profiles, chunks):
        hi, end = lo+len(profile['content']), pos+len(chunk)
        pair = (pvec[pos:end].mean(0), tvec[pos:end].mean(0)) if end > pos else None
        yield values[lo:hi], pair
        lo, pos = hi, end


def _evaluate(trial):
    ctx, rows = trial.ctx, trial.rows
    torch = ctx.torch
    models = {label: ctx.restore_adapter(Path(run['folder']), ctx.DEVICE) for label, run in trial.runs.items()}
    active = torch.zeros(ctx.BUCKETS+1, dtype=torch.bool, device=ctx.DEVICE)
    # 从原始训练 Token 的实测统计恢复，不能通过 Embedding 参数是否为零猜测是否见过。
    active[list(trial.buckets)] = True
    stats = defaultdict(_Metrics)
    def join(data, prefix, ids):
        return torch.cat([data[f'{prefix}{i}'] for i in ids]).to(ctx.DEVICE)
    for start in ctx.tqdm(range(0, len(rows), ctx.SHARD), desc='同批评测全部适配器'):
        ids = range(start, min(start+ctx.SHARD, len(rows)))
        profiles = trial.profiles[start:start+len(ids)]
        target = ctx.load_file(str(ctx.shard_path(trial.paths['teacher'], start)))
        y = join(target, 'h', ids)
        grams = join(target, 'grams', ids)
        for i, p in zip(ids, profiles):
            if not np.array_equal(target[f'content{i}'].numpy(), p['content']):
                raise ValueError(f'第 {i+1} 条提示的缓存与教师位置不匹配')
        modes = {'normal': grams, 'zero_cold': grams.masked_fill(~active[grams], 0),
                 'off': torch.zeros_like(grams)}
        for name in RUNS:
            data = ctx.load_file(str(ctx.shard_path(trial.paths[name], start)))
            if any(len(data[f'h{i}']) != len(target[f'h{i}']) for i in ids):
                raise ValueError(f'{name} 分片 {start} 的长度与教师不一致')
            x = join(data, 'h', ids)
            for label, run in trial.runs.items():
                if run['name'] != name:
                    continue
                model = models[label]
                for mode, g in modes.items():
                    if model.grams is None and mode != 'normal':
                        continue
                    metric = stats[label+'/'+mode]
                    for i, (values, pair) in zip(ids, _chunk(ctx, model, x, y, g, profiles), strict=True):
                        metric.add(rows[i], trial.profiles[i], values, pair)
    result = {key: score.summary() for key, score in stats.items()}
    ctx.record(trial.report_dir/'results.json', dict(runs=trial.runs, scores=result))
    return result


def _table(summary):
    output = []
    for key, s in summary.items():
        model, mode = key.split('/')
        normal = summary[model+'/normal']['macro_rmse']
        row = dict(model=model, mode=mode, macro_cos=s['macro_cos'], macro_rmse=s['macro_rmse'],
                   delta_vs_normal=s['macro_rmse']-normal, pair_match=s['pair_match'])
        for region in ('content', 'changed', 'seen', 'novel', 'cold', 'collision'):
            row[region] = s['regions'].get(region, {}).get('rmse')
        output.append(row)
    return sorted(output, key=lambda r: r['macro_rmse'])


def _report(trial):
    import pandas as pd
    from matplotlib import pyplot as plt
    from IPython.display import display
    root = trial.report_dir
    table = pd.DataFrame(_table(trial.summary))
    by_kind = pd.DataFrame({key: {k: row['rmse'] for k, row in s['by_kind'].items()}
                            for key, s in trial.summary.items()}).T
    base = table[table['mode']=='normal'].set_index('model')
    print('原始权重（按类别等权 RMSE 升序，越小越好；pair_match 越大越好）')
    display(base.drop(columns=['mode','delta_vs_normal']).round(5))
    print('改变同一权重的 N-gram 输入：delta_vs_normal < 0 表示该开关降低了误差')
    display(table[table['mode']!='normal'].round(5))
    print('正文 Token 分组数（cold 和 collision 可以在同一个 Token 上同时出现）')
    print({key: region['tokens'] for key, region in next(iter(trial.summary.values()))['regions'].items()})
    matrix = by_kind.loc[[name+'/normal' for name in base.index]].copy()
    matrix.index = base.index
    display(matrix.round(5))
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(matrix.values, cmap='viridis_r', aspect='auto')
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=32, ha='right')
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.set_title('OOD relative RMSE by prompt type (lower is better)')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    trial.ctx.atomic(root/'categories.png', lambda p: fig.savefig(p, format='png', dpi=140))
    plt.show()
    plt.close(fig)
    trial.ctx.atomic(root/'summary.csv', lambda p: table.to_csv(p, index=False))
    trial.ctx.atomic(root/'categories.csv', lambda p: by_kind.to_csv(p, index_label='run'))
    print('结果路径：', root)
    return table


def self_test():
    """离线检查分组、碰撞与配对计分；不访问磁盘、网络或模型。"""
    rows = build_rows([])
    assert len(rows) == 850 and len(build_rows([], quick=True)) == 16
    assert len(build_rows([], ['自带提示词'], quick=True)) == 17
    for left, right in zip(rows[::2], rows[1::2]):
        i, j = left['span']
        a, b = right['span']
        assert left['group'] == right['group']
        assert left['prompt'][i:j] != right['prompt'][a:b]
        assert left['prompt'][:i] == right['prompt'][:a] and left['prompt'][j:] == right['prompt'][b:]
    try:
        build_rows(rows, quick=True)
    except ValueError:
        pass
    else:
        raise AssertionError('重复样本未被拦截')
    ctx = SimpleNamespace(PREFIX='', BUCKETS=3, moss_text=lambda p: p,
                          char_grams=lambda *_: [[0, 0], [1, 0], [2, 1]])
    mock = dict(prompt='明信片', span=(2, 3), group='0', kind='toy')
    profile = _profile(ctx, mock, [(0, 1), (1, 2), (2, 3)], {'明信'}, {1})
    assert profile['seen'].tolist() == [False, True, False]
    assert profile['novel'][2] and profile['cold'][2] and profile['collision'][2]
    p, q = np.array([1., 0.]), np.array([0., 1.])
    assert _pair_score((p, p), (q, q)) == 1 and _pair_score((p, q), (q, p)) == 0
    assert _pair_score((p, p), (p, q)) == 0.5
    m = _Metrics()
    for vec in (p, q):
        m.add(mock, profile, np.tile([1., 0.], (3, 1)), (vec, vec))
    m.add(dict(kind='other'), profile, np.tile([0., 1.], (3, 1)), None)
    score = m.summary()
    assert math.isclose(score['macro_rmse'], math.sqrt(0.5)) and score['macro_cos'] == 0.5
    assert math.isclose(score['regions']['content']['rmse'], math.sqrt(1/3))
    assert score['pairs'] == 1 and score['pair_match'] == 1.
    print('离线自检通过：数据、去重、字串覆盖、碰撞、成对评分、等权汇总。')


if __name__ == '__main__':
    self_test()
