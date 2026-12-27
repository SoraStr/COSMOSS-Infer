"""H2 联合编辑语料。00/10/01/11 只改变两个指定槽位，保留两组原始字符区间。"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import json
import random

import moss_corpus as mc
import moss_downstream as gd
import moss_h2_pairs as hp


VERSION = 'h2-quad-v1'
KINDS = ('title_position', 'bbox_context', 'object_position', 'attribute_count')
CORNERS = ((0, 0), (1, 0), (0, 1), (1, 1))


def _poster(summary, title, obj, title_box, obj_box, heading):
    # 占位符在 JSON 序列化后再替换，以便位置精确对应最终文本而非 Python 对象。
    doc = dict(summary=dict(meta=['poster'], canvas='single', caption=summary),
               items=[dict(label='text', text=title, caption=heading, bbox=title_box),
                      dict(label='object', caption=obj, bbox=obj_box)],
               bbox_coord_space='abs_centralized', bbox_format='yxyx')
    return json.dumps(doc, ensure_ascii=False, separators=(',', ':')).replace('"@BOX@"', '@BOX@')


def _recipe(rng, split, language, kind):
    zh = language == 'zh'
    i = 0 if zh else 1
    scene = rng.choice(hp.SCENES[split])[i]
    style = rng.choice(hp.STYLES)[i]
    color = rng.choice(hp.COLORS)[i]+('色' if zh else ' ')
    first, second, anchor = rng.sample(hp.OBJECTS, 3)
    prefix = f'{scene}主题，{style}。' if zh else f'Theme: {scene}. A {style}. '
    if kind in ('title_position', 'bbox_context'):
        root = rng.choice(hp.ROOTS[split])[i]
        words = [root+('' if zh else ' ')+ending[i] for ending in rng.choice(hp.ENDINGS)]
        heading = '单行标题' if zh else 'Single line title'
        obj = color+first[i]
        # 标题右移 232 后仍需容纳宽度 158，右边界不能超过 256。
        x = rng.randint(-219, 256-232-158)
        if kind == 'title_position':
            doc = _poster(prefix, '@X@', obj, '@BOX@', [24, -57, 149, 57], heading)
            boxes = [[-197, a, -97, a+158] for a in (x, x+232)]
            return doc.replace('@BOX@', '@Y@'), words, [mc._json(b) for b in boxes]
        contexts = (['奶油色纸面，平面色块', '暗色展板，浮雕质感'] if zh else
                    ['Ivory paper and flat colors', 'Dark board with raised relief'])
        doc = _poster(prefix+'@Y@', words[0], obj, [-211,-192,-118,192], '@BOX@', heading)
        boxes = [[12, a, 132, a+104] for a in (x, x+240)]
        return doc.replace('@BOX@', '@X@'), [mc._json(b) for b in boxes], contexts
    if kind == 'object_position':
        template = (f'{color}的@X@在{anchor[0]}的@Y@，两者分开。' if zh else
                    f'The {color}@X@ is @Y@ the {anchor[1]}. Separate the objects.')
        directions = rng.choice([['左边','右边'], ['上方','下方']] if zh else
                                [['to the left of','to the right of'], ['above','below']])
        return prefix+template, [first[i], second[i]], directions
    colors = rng.sample(hp.COLORS, 2)
    template = (f'恰好@Y@个@X@色的{first[0]}在前景，后方只有一个银白色的{anchor[0]}。' if zh else
                f'Exactly @Y@ @X@ {first[2]} in front of a single silver {anchor[1]}.')
    counts = rng.sample(list('二三四五六七八九') if zh else 'two three four five six seven eight nine'.split(), 2)
    return prefix+template, [c[i] for c in colors], counts


def _render(template, x, y):
    for marker in ('@X@','@Y@'):
        if template.count(marker) != 1:
            raise ValueError('每个因子必须恰好出现一次')
    spans = []
    for marker, term, other, replacement in (('@X@', x, '@Y@', y), ('@Y@', y, '@X@', x)):
        start = len(template.split(marker)[0].replace(other, replacement))
        spans.append([start, start+len(term)])
    return template.replace('@X@', x).replace('@Y@', y), spans


def _validate(rows, counts, blocked):
    groups, used = defaultdict(list), set(blocked)
    for row in rows:
        text = row['prompt']
        key = mc._fingerprint(text)
        if key in used or hp._forbidden(text) or row['source'] != 'h2_quad':
            raise ValueError('四元组重复或与保留题重合')
        used.add(key)
        groups[row['group']].append(row)
    found = Counter()
    for group, members in groups.items():
        if len(members) != 4 or {r['side'] for r in members} != set(range(4)):
            raise ValueError(f'{group} 的四角不完整')
        first = members[0]
        partition = (first['split'], first['language'], first['kind'])
        found[partition] += 1
        templates, levels = set(), defaultdict(set)
        for r in members:
            if partition != (r['split'], r['language'], r['kind']):
                raise ValueError('四元组跨分区、语言或任务')
            text, spans = r['prompt'], r['spans']
            if len(spans) != 2 or sorted(spans)[0][1] > sorted(spans)[1][0]:
                raise ValueError('变化区间重叠')
            if r['kind'] in KINDS[:2]:
                title, obj = json.loads(text)['items']
                for item in (title, obj):
                    t, l, b, right = item['bbox']
                    if not (-256 <= t < b <= 256 and -256 <= l < right <= 256):
                        raise ValueError('坐标越界')
                if title['bbox'][2] >= obj['bbox'][0]:
                    raise ValueError('对象和标题框重叠')
            for axis, (a,b) in sorted(enumerate(spans), key=lambda p:p[1][0], reverse=True):
                if not 0 <= a < b <= len(r['prompt']):
                    raise ValueError('编辑边界无效')
                levels[axis, CORNERS[r['side']][axis]].add(text[a:b])
                text = text[:a]+('@X@' if axis == 0 else '@Y@')+text[b:]
            templates.add(text)
        if (len(templates) != 1 or any(len(v) != 1 for v in levels.values()) or
                any(levels[i,0] == levels[i,1] for i in (0,1))):
            raise ValueError(f'{group} 的因子或非目标内容不一致')
    if found != {(s,l,k):n for s,n in counts.items() for l in hp.LANGUAGES for k in KINDS}:
        raise ValueError('四元组分层配额不一致')


def _generate(counts, seed, excluded):
    used, rows = set(excluded), []
    for split, n in counts.items():
        for lang in hp.LANGUAGES:
            for kind in KINDS:
                rng = random.Random(f'{seed}:{split}:{lang}:{kind}')
                idx = 0
                for _ in range(n*100):
                    template, left, right = _recipe(rng, split, lang, kind)
                    rng.shuffle(left)
                    rng.shuffle(right)
                    corners = [_render(template, left[i], right[j]) for i,j in CORNERS]
                    keys = {mc._fingerprint(t) for t, _ in corners}
                    if len(keys) < 4 or keys & used or any(hp._forbidden(t) for t,_ in corners):
                        continue
                    used.update(keys)
                    for side, (text, spans) in enumerate(corners):
                        rows.append(dict(prompt=text, spans=spans, group=f'quad:{split}:{lang}:{kind}:{idx}',
                                         side=side, split=split, language=lang, kind=kind, source='h2_quad', synthetic=True))
                    idx += 1
                    if idx == n:
                        break
                if idx != n:
                    raise ValueError(f'{split}/{lang}/{kind} 只有 {idx}/{n} 个四元组')
    return rows


def prepare(run, pairs, *, train=64, dev=12, seed=42):
    """读取原配对文件，只为新增的四元组建立独立签名和清单。"""
    if any(type(v) is not int or v < 1 for v in (train,dev)):
        raise ValueError('四元组配额必须为正整数')
    old = hp.load(pairs)
    source = gd._read(pairs.manifest)
    if source['config']['h1_corpus'] != run.cache.spec['corpus']:
        raise ValueError('H2 配对数据不属于当前 H1-A 语料')
    fusion = run.exp.study.study.fusion
    blocked = set(mc.G_HOLDOUT)
    for group in (run.cache.rows, run.ctx.ROWS, fusion.reference, fusion.challenge):
        blocked.update(mc._fingerprint(r['prompt']) for r in group)
    blocked.update(mc._fingerprint(s) for s in gd.CASES.values())
    hp._validate(old, source['config'], blocked)
    blocked.update(mc._fingerprint(r['prompt']) for r in old)
    counts = dict(train=train, dev=dev)
    config = dict(version=VERSION, seed=seed, per_cell=counts, pairs=source['sha256'],
                  generator=gd._digest(Path(__file__)), vocabulary=gd._digest(Path(hp.__file__)),
                  exclusion=mc._sha(mc._json(sorted(blocked)).encode()))
    folder = run.root/VERSION/run.ctx.signature(config)
    path, manifest = folder/'quads.jsonl', folder/'quads.json'
    if manifest.exists():
        saved = gd._read(manifest)
        if saved['config'] != config or gd._digest(path) != saved['sha256']:
            raise ValueError('四元组来源或文件校验不符')
        extra = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    else:
        extra = _generate(counts,seed,blocked)
    _validate(extra,counts,blocked)
    if not manifest.exists():
        folder.mkdir(parents=True,exist_ok=True)
        mc._write(path,''.join(mc._json(row)+'\n' for row in extra))
        run.ctx.record(manifest,dict(config=config, sha256=gd._digest(path), corners=['00','10','01','11']))
    print(f'复用 {len(old)//2} 对，加入 {len(extra)//4} 个四元组。原 H1-A 特征和独立测试集不参与训练。')
    return old+extra, dict(pairs=source['sha256'], quads=gd._digest(path), configuration=config)
