"""H2 的中英文最小编辑对。只生成合成文本与跨度，不调用模型，不新建测试集。

    import moss_h2_pairs as hp
    pairs = hp.prepare(run_h1)
    rows = hp.load(pairs)

一组两条，span 是原始 prompt 上的半开字符区间，未包含 MOSS 模板。
开发集按场景上下文与标题词根留出。响应的真值仍由教师给出，不假定改写响应为零。
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from types import SimpleNamespace

import moss_corpus as mc
import moss_downstream as gd


VERSION = 'h2-pairs-v1'
KINDS = ('text', 'object', 'count', 'position', 'bbox', 'paraphrase')
LANGUAGES = ('zh', 'en')
# 不复用六道回归题的标题、对象搭配和 JSON 实例。dev 单独保留场景和名字，不按行切分。
SCENES = {
    'train': [('陶艺馆', 'a ceramics studio'), ('旧港口', 'an old port'), ('面包坊', 'a bakery'),
              ('钟楼广场', 'a clock tower plaza'), ('美术教室', 'an art classroom'), ('河畔集市', 'a riverside market'),
              ('植物温室', 'a greenhouse'), ('玻璃工坊', 'a glass workshop')],
    'dev': [('天文台', 'an observatory'), ('音乐厅', 'a concert hall'), ('地质博物馆', 'a geology museum')],
}
ROOTS = {'train': [('岚', 'MIST'), ('月', 'MOON'), ('竹', 'REED'), ('晴', 'SKY'), ('雨', 'RAIN'), ('雾', 'HAZE')],
         'dev': [('霜', 'FROST'), ('霞', 'DAWN'), ('雪', 'SNOW')]}
ENDINGS = [(('岸', 'BANK'), ('湾', 'BAND')), (('桥', 'GATE'), ('塔', 'GALE')),
           (('谷', 'VALE'), ('岭', 'VASE')), (('亭', 'HALL'), ('廊', 'HILL'))]
OBJECTS = [('茶壶', 'teapot', 'teapots'), ('花瓶', 'vase', 'vases'), ('木箱', 'crate', 'crates'),
           ('灯笼', 'lantern', 'lanterns'), ('背包', 'backpack', 'backpacks'), ('水杯', 'cup', 'cups'),
           ('闹钟', 'clock', 'clocks'), ('鼓', 'drum', 'drums'), ('篮子', 'basket', 'baskets')]
COLORS = [('朱红', 'vermilion'), ('湖蓝', 'turquoise'), ('深紫', 'purple'), ('翡翠绿', 'jade green'),
          ('银灰', 'silver gray'), ('靛蓝', 'indigo'), ('青铜', 'bronze'), ('珊瑚粉', 'coral pink')]
STYLES = [('水彩画', 'watercolor'), ('平面插画', 'flat illustration'), ('丝网印刷', 'screen print'),
          ('彩铅画', 'colored pencil drawing'), ('剪纸', 'paper cutout'), ('油画', 'oil painting')]
BLOCKED = ('松风书店', 'nightferry', '夏至', '仙人掌', '高山湖泊', '白猫', '黑狗', 'apples', 'pears')


def _box(template, caption, word, obj, color, x):
    # 只移动图形，标题框与画布不变，两个框都在 512 画布内且互不相交。
    data = dict(summary=dict(meta=['poster'], canvas='single', caption=template),
                items=[dict(label='text', text=word, caption=caption, bbox=[-210, -190, -103, 190]),
                       dict(label='object', caption=color+obj, bbox=[12, x, 132, x+104])],
                bbox_coord_space='abs_centralized', bbox_format='yxyx')
    text = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    item = json.dumps(data['items'][1]['bbox'], separators=(',', ':'))
    start = text.rindex(item)
    return text, [start, start+len(item)]


def _example(rng, split, lang, kind):
    i = LANGUAGES.index(lang)
    zh = i == 0
    scene = rng.choice(SCENES[split])[i]
    style = rng.choice(STYLES)[i]
    color = rng.choice(COLORS)[i] + ('色' if zh else ' ')
    ob, alt, other = rng.sample(OBJECTS, 3)
    obj = ob[i]
    root = rng.choice(ROOTS[split])[i]
    names = [root+('' if zh else ' ')+tail[i] for tail in rng.choice(ENDINGS)]
    prefix = f'{scene}，{style}。' if zh else f'Setting: {scene}. Style: {style}. '
    if kind == 'text':
        left = prefix + (f'{color}铭牌上仅写「' if zh else f'The {color}plaque reads only "')
        right = '」，清晰横排。' if zh else '", centered in one line.'
        terms = names
    elif kind == 'object':
        left = prefix + (f'展台中央摆放着{color}的' if zh else f'The single {color}object on display is the ')
        terms, right = [obj, alt[i]], '。' if zh else '.'
    elif kind == 'count':
        left = prefix + ('展台上恰好有' if zh else 'On the shelf there are exactly ')
        terms = rng.sample(list('二三四五六七八九') if zh else 'two three four five six seven eight nine'.split(), 2)
        right = f'个{color}的{obj}，彼此分开。' if zh else f' separate {color}{ob[2]}.'
    elif kind == 'position':
        left = prefix + (f'{color}的{obj}在{other[i]}的' if zh else f'The {color}{obj} is ')
        terms = rng.choice([('左侧', '右侧'), ('上方', '下方')] if zh else [('to the left of', 'to the right of'), ('above', 'below')])
        right = '。' if zh else f' the {other[i]}.'
    elif kind == 'bbox':
        x = rng.randrange(-220, -107)
        objects = [_box(prefix, '居中的标题' if zh else 'Centered heading', names[0], obj, color, offset)
                   for offset in (x, x+236)]
        return objects
    else:
        left = prefix
        terms = ('画面正中只有', '画面中央仅有') if zh else ('At the center is the only', 'In the middle is the sole')
        right = f'一个{color}的{obj}。' if zh else f' {color}{obj}.'
    return [(left+term+right, [len(left), len(left)+len(term)]) for term in terms]


def _forbidden(text):
    key = ''.join(text.casefold().split())
    return any(word in key for word in BLOCKED)


def _validate(rows, config, excluded=()):
    groups, seen, counts = defaultdict(list), set(excluded), Counter()
    for row in rows:
        text = row['prompt']
        key = mc._fingerprint(text)
        if key in seen or _forbidden(text) or not row['synthetic']:
            raise ValueError('H2 含重复文本、旧评测内容或未标明来源的文本')
        seen.add(key)
        a, b = row['span']
        if not 0 <= a < b <= len(text):
            raise ValueError('H2 文本跨度无效')
        groups[row['group']].append(row)
    for name, members in groups.items():
        if len(members) != 2 or {r['side'] for r in members} != {0, 1}:
            raise ValueError(f'{name} 不是完整配对')
        a, b = members
        if any(a[k] != b[k] for k in ('split', 'language', 'kind', 'source', 'relation')):
            raise ValueError(f'{name} 两端的分组信息不一致')
        def context(row):
            i, j = row['span']
            return row['prompt'][:i], row['prompt'][j:]
        if context(a) != context(b):
            raise ValueError(f'{name} 修改了区域以外的文字')
        if a['kind'] == 'bbox':
            boxes = [json.loads(r['prompt'])['items'][1]['bbox'] for r in members]
            if any(not (-256 <= t < btm <= 256 and -256 <= l < right <= 256) for t, l, btm, right in boxes):
                raise ValueError(f'{name} 坐标越界')
        counts[a['split'], a['language'], a['kind']] += 1
    expected = {(split, lang, kind): n for split, n in config['per_cell'].items() for lang in LANGUAGES for kind in KINDS}
    if counts != expected:
        raise ValueError('H2 分区或分层配额不完整')
    return {s: sum(n for (k, _, _), n in counts.items() if k == s) for s in config['per_cell']}


def _generate(config, excluded):
    rows, seen = [], set(excluded)
    for split, quota in config['per_cell'].items():
        for language in LANGUAGES:
            for kind in KINDS:
                rng = random.Random(f"{config['seed']}:{split}:{language}:{kind}")
                done = 0
                for _ in range(quota*100):
                    pair = _example(rng, split, language, kind)
                    keys = {mc._fingerprint(text) for text, _ in pair}
                    if len(keys) != 2 or keys & seen or any(_forbidden(t) for t, _ in pair):
                        continue
                    seen.update(keys)
                    if rng.getrandbits(1):
                        pair.reverse()
                    group = f'{split}:{language}:{kind}:{done:05d}'
                    for side, (text, span) in enumerate(pair):
                        rows.append(dict(prompt=text, span=span, group=group, kind=kind, language=language,
                                         split=split, source='h2_synthetic', synthetic=True, side=side,
                                         relation='preserve' if kind == 'paraphrase' else 'edit'))
                    done += 1
                    if done == quota:
                        break
                if done != quota:
                    raise ValueError(f'{split}/{language}/{kind} 只能生成 {done}/{quota} 对，请降低配额')
    return rows


def load(result):
    """只读经签名核准的训练和开发对，调用者按 group、side 关联，不按相邻行猜测。"""
    manifest = gd._read(result.manifest)
    cfg = manifest['config']
    if (cfg['version'] != VERSION or result.path.parent != result.manifest.parent or
            result.path.parent.name != mc._sha(mc._json(cfg).encode())[:20] or
            gd._digest(result.path) != manifest['sha256']):
        raise ValueError('H2 文件来源或内容签名不符')
    with result.path.open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    if _validate(rows, cfg) != manifest['pair_counts']:
        raise ValueError('H2 配对计数不符')
    return rows


def prepare(run_h1, *, train=256, dev=48, seed=42):
    """train/dev 是每种语言每类的对数。默认生成 3072 训练对、576 开发对。"""
    if any(type(n) is not int or n < 1 for n in (train, dev)):
        raise ValueError('训练与开发配额应为正整数')
    exp = run_h1.exp
    exp._check()
    fusion = exp.study.study.fusion
    excluded = set(mc.G_HOLDOUT)
    for group in (exp.ctx.ROWS, fusion.reference, fusion.challenge, run_h1.cache.rows):
        excluded.update(mc._fingerprint(r['prompt']) for r in group)
    excluded.update(mc._fingerprint(t) for t in gd.CASES.values())
    config = dict(version=VERSION, seed=seed, per_cell=dict(train=train, dev=dev),
                  generator=gd._digest(Path(__file__)), h1_corpus=run_h1.cache.spec['corpus'],
                  exclusions=mc._sha(mc._json(sorted(excluded)).encode()))
    root = run_h1.root/VERSION/mc._sha(mc._json(config).encode())[:20]
    result = SimpleNamespace(root=root, path=root/'pairs.jsonl', manifest=root/'pairs.json')
    if result.manifest.is_file():
        rows = load(result)
        counts = _validate(rows, config, excluded)
    else:
        rows = _generate(config, excluded)
        counts = _validate(rows, config, excluded)
        root.mkdir(parents=True, exist_ok=True)
        mc._write(result.path, ''.join(mc._json(row)+'\n' for row in rows))
        exp.ctx.record(result.manifest, dict(config=config, pair_counts=counts, rows=len(rows),
                                            sha256=gd._digest(result.path), categories=list(KINDS)))
    result.counts = counts
    print('H2 合成文本对：', counts, '总行数：', len(rows), '文件：', result.path)
    return result
