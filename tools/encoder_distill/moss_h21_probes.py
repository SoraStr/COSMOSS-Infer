"""H2.1 的最小对照。每次只改一个字段，同一对词放入两个不同语境。"""
from __future__ import annotations

import json

import moss_downstream as gd


# 编辑位置相对于词内字符。增删时两端都保留完整词区，避免空掩码。
def _edits(word, alphabet, insert):
    seen = {word}
    for pos, ch in enumerate(word):
        left, right = word[:pos], word[pos+1:]
        variants = [('replace', left+alphabet[pos]+right),
                    ('delete', left+right), ('repeat', left+ch+ch+right)]
        if right:
            variants.append(('swap', left+right[0]+ch+right[1:]))
        if pos == len(word)//2:
            variants.append(('insert', left+insert+ch+right))
        for op, after in variants:
            if after not in seen:
                seen.add(after)
                yield op, pos, after


def _titles():
    # 含原回归题中的 FERRY、松风书店，以及未出现在回归题中的词。
    for lang, word, replacements, extra in [
        ('en', 'FERRY', 'BAXTZ', 'L'), ('en', 'LETTER', 'BASICX', 'N'),
        ('en', 'BRIDGE', 'QATNHS', 'U'), ('zh', '松风书店', '木雨画馆', '云'),
        ('zh', '夏至', '冬末', '日'), ('zh', '星河码头', '银湖渡口', '湾'),
    ]:
        if lang == 'en':
            lead = 'NIGHT ' if word == 'FERRY' else ''
            frames = (gd.CASES['english'].replace('NIGHT FERRY', lead+'@'),
                      f'A linen ticket with the inscription "{lead}@" in black type. No other text.')
        else:
            # 不让长度变化与“四个字”发生冲突。
            frames = (gd.CASES['sign'].replace('松风书店', '@').replace('四个字', '文字'),
                      '米白色纸质票根，正中黑色印刷体「@」，没有其他文字。')
        for op, pos, after in _edits(word, replacements, extra):
            yield 'text', lang, op, pos, word, after, frames
        if word == 'FERRY':
            # 对照曾出现过的多字符拼写错误，不混入单步换序统计。
            yield 'text', lang, 'observed', None, word, 'FRERR', frames


def _objects():
    for lang, op, word, foils, frames in [
        ('en', 'fruit', 'pears', ['bananas', 'apples', 'lemons', 'mangoes'],
         (gd.CASES['binding'].replace('pears', '@'),
          'A photograph of three yellow @ on a blue tray. Nothing else.')),
        ('zh', 'fruit', '梨', ['香蕉', '苹果', '柠檬', '芒果'],
         ('白色背景的俯拍照片，上方恰好两个红色苹果，下方三个黄色的@，所有水果分开。',
          '蓝色托盘上有三个黄色的@，没有其他东西。写实摄影。')),
        ('zh', 'plant', '仙人掌', ['芦荟', '蕨类植物', '绿萝', '竹子'],
         (gd.CASES['spatial'].replace('仙人掌', '@'), '窗边只有一盆绿色@，白色陶盆，近景。')),
        ('en', 'plant', 'cactus', ['fern', 'bamboo plant', 'succulent', 'palm'],
         ('A white cat on the left, a black dog on the right and a green potted @ in the middle.',
          'Close-up of a single green @ in a white pot by a window.')),
    ]:
        for foil in foils:
            yield 'object', lang, op, None, word, foil, frames


def _controls():
    # N 和 S 的阳性对照不能只用文字、物体题。框只平移，宽度和纵坐标不变。
    for lang in ('zh', 'en'):
        zh = lang == 'zh'
        count = (('白色桌面上恰好@个红苹果，彼此分开。', '蓝色托盘里有@个红苹果，俯拍。') if zh else
                 ('Exactly @ red apples on a white table, separated.', 'Top view of @ red apples on a blue tray.'))
        position = (('白猫在黑狗的@，白色背景。', '窗边，白猫坐在黑狗的@。') if zh else
                    ('A white cat to the @ of a black dog on white.', 'By the window, a white cat sits to the @ of a black dog.'))
        for a, b in ([('二', '三'), ('三', '五')] if zh else [('two', 'three'), ('three', 'five')]):
            yield 'control', lang, 'count', None, a, b, count
        yield 'control', lang, 'position', None, '左边' if zh else 'left', '右边' if zh else 'right', position
        frames = []
        for caption in (['极简海报，米白底。', '蓝色展板，平面插画。'] if zh else
                        ['Minimal ivory poster.', 'Flat illustration on a blue panel.']):
            doc = dict(summary=dict(meta=['poster'], canvas='single', caption=caption),
                       items=[dict(label='object', caption='红苹果' if zh else 'red apple', bbox='@')],
                       bbox_coord_space='abs_centralized', bbox_format='yxyx')
            frames.append(json.dumps(doc, ensure_ascii=False, separators=(',', ':')).replace('"@"', '@'))
        yield 'control', lang, 'bbox', None, '[-60,-180,60,-60]', '[-60,60,60,180]', frames


def design():
    """返回去重后的提示清单和按参照语境、迁移语境配对的行号。区间不输入模型。"""
    rows, pairs, index = [], [], {}
    for kind, lang, op, pos, before, after, frames in (*_titles(), *_objects(), *_controls()):
        if not before or not after or before == after or len(set(frames)) != 2:
            raise ValueError(f'无效对照：{op} {before}/{after}')
        contexts = []
        for frame in frames:
            left, right = frame.split('@')
            ids = []
            for word in (before, after):
                prompt = left+word+right
                span = [len(left), len(left)+len(word)]
                if prompt not in index:
                    index[prompt] = len(rows)
                    rows.append(dict(prompt=prompt, span=span))
                i = index[prompt]
                if rows[i]['span'] != span:
                    raise ValueError('同一提示的目标区间不唯一')
                ids.append(i)
            contexts.append(ids)
        pairs.append(dict(pair=len(pairs), kind=kind, language=lang, operation=op,
                          position=pos, before=before, after=after, contexts=contexts))
    return rows, pairs
