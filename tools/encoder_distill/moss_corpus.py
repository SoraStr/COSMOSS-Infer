"""第八轮 H1-A，在当前 Colab 末尾运行，不加载模型、不改动原来的 ROWS/CACHE。

    import moss_corpus as mc
    h1 = mc.prepare(globals())
    print(h1.path, h1.manifest)

只需要标准库和 pyarrow。重新执行可续传，不要并发执行两份。输出含单例，
可用原笔记本的 read_corpus 读入，不能交给第四轮仅接受成对数据的训练器。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import re
import sys
import tarfile
from types import SimpleNamespace
import unicodedata
from urllib.request import Request, urlopen
import zlib


VERSION = 'h1a-text-v1'
QUOTAS = {'coco_cn': 10000, 'coco': 10000, 'diffusiondb': 8000, 'wit': 5000}
CN_ARCHIVE = 'coco-cn-version1805v1.1'
MIB = 1024 ** 2
WIT_CHUNK = 32 * MIB
# COCO ZIP 还包含检测和分割数据。这里只读取 captions_train2017.json 的 DEFLATE 数据。
SOURCES = {
    'coco_cn': dict(
        url='https://huggingface.co/datasets/AIMClab-RUC/COCO-CN/resolve/'
            'd40a7aac6fdfa88f5e30c0cd89516feaa8014739/coco-cn-version1805v1.1.tar.gz',
        size=15443026, sha256='6c126cd8455363a404806e452ec75066a8fc96d73922d9357d993fcdd1d40b8a',
        credit='AIMClab-RUC, COCO-CN v1.1; human-written, train',
        license='数据许可待确认，不能由代码的 MIT 许可推断', terms='https://github.com/li-xirong/coco-cn'),
    'coco': dict(
        url='https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip',
        size=252907541, etag='f4bbac642086de4f52a3fdda2de5fa2c', offset=159287139, length=18816055,
        unpacked=91865115, crc32=0xcc4b2617, credit='MS COCO Captions, captions_train2017.json',
        license='CC BY 4.0 (annotations)', terms='https://cocodataset.org/dataset/termsofuse.htm'),
    'diffusiondb': dict(
        url='https://huggingface.co/datasets/poloclub/diffusiondb/resolve/'
            'fb620fbe49fa4420e0734bd9c0df11f51176b61f/metadata.parquet',
        size=194548652, sha256='eecd341187bc91c07f5994ad0660d40228ea025616fd57a509bef8323677c68f',
        credit='Polo Club, DiffusionDB 2M; user prompts', license='CC0 1.0',
        terms='https://huggingface.co/datasets/poloclub/diffusiondb'),
    'wit': dict(
        url='https://storage.googleapis.com/gresearch/wit/wit_v1.train.all-00000-of-00010.tsv.gz',
        size=2672819495, etag='565e7c5f48c14501691055bd19a4e255',
        credit='Google WIT v1, Chinese Wikipedia contributors; train 00000, page_url per record',
        license='CC BY-SA 3.0', terms='https://github.com/google-research-datasets/wit'),
}
# moss_downstream.CASES 的规范化指纹。单独上传时也保留第七轮六条回归提示。
G_HOLDOUT = {'3d5e5abc86499851947eebfa', 'fd9ad4a2ffee5e2fb903867b', '1b1b7403bbb0f676af97dc40',
             '675c59a0ad2e8c437cec8b8b', '48ac215bef2582f323f98db2', 'c761b763dd0768ed57b99fcf'}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(MIB), b''):
            h.update(block)
    return h.hexdigest()


def _write(path, text):
    temp = path.with_name(path.name + '.part')
    temp.write_text(text, encoding='utf-8')
    temp.replace(path)


def _inflate(data, spec):
    value = zlib.decompress(data, -15)
    if len(value) != spec['unpacked'] or zlib.crc32(value) != spec['crc32']:
        raise ValueError('COCO 图注长度或 ZIP CRC32 不符')
    return value


def _fetch(folder, source, start=0, length=None):
    """只有响应的字节区间与请求一致才追加，防止服务器忽略 Range 时重复拼接。"""
    spec = SOURCES[source]
    start += spec.get('offset', 0)
    length = length if length is not None else spec.get('length', spec['size'])
    end = start + length - 1
    key = _sha(_json(spec).encode())[:12]
    path = folder / f'{source}-{key}-{start}-{length}.bin'
    part, checksum = path.with_suffix('.part'), path.with_suffix('.sha256')
    expected = spec.get('sha256')
    if path.exists():
        if not expected and checksum.is_file():
            expected = checksum.read_text().strip()
        if path.stat().st_size != length or not expected or _digest(path) != expected:
            raise ValueError(f'缓存校验失败，请移走损坏的文件后重跑：{path}')
        return path
    done = part.stat().st_size if part.exists() else 0
    if done > length:
        raise ValueError(f'未完成文件超过指定大小：{part}')
    if done < length:
        headers = {'Accept-Encoding': 'identity', 'Range': f'bytes={start+done}-{end}'}
        if 'etag' in spec:
            headers['If-Match'] = '"' + spec['etag'] + '"'
        print(f'{source}: 读取字节 {start+done:,} 至 {end:,}', flush=True)
        with urlopen(Request(spec['url'], headers=headers), timeout=45) as response:
            full = response.status == 200 and not start and not done and length == spec['size']
            interval = f"bytes {start+done}-{end}/{spec['size']}"
            if not full and (response.status != 206 or response.headers.get('Content-Range') != interval):
                raise IOError(f'{source} 未返回请求的区间 {interval}，未拼接')
            if 'etag' in spec and response.headers.get('ETag', '').strip('"') != spec['etag']:
                raise IOError(f'{source} 远端版本已变更，未拼接')
            with part.open('ab') as f:
                while done < length:
                    block = response.read(min(MIB, length-done))
                    if not block:
                        raise EOFError(f'{source} 在 {done:,}/{length:,} 中断，重新运行可续传')
                    f.write(block)
                    done += len(block)
    digest = _digest(part)
    if expected and digest != expected:
        raise ValueError(f'{source} SHA256 不符，请移走 {part} 后重跑')
    if source == 'coco':
        _inflate(part.read_bytes(), spec)
    _write(checksum, digest)
    part.replace(path)
    return path


class _WitStream(io.RawIOBase):
    """让 gzip 和 CSV 解析器跨分段连续工作，不能用物理换行符切 WIT 记录。"""
    def __init__(self, folder):
        super().__init__()
        self.folder, self.offset, self.block = folder, 0, io.BytesIO()

    def readable(self):
        return True

    def readinto(self, buf):
        size = SOURCES['wit']['size']
        n = self.block.readinto(buf)
        if not n and self.offset < size:
            length = min(WIT_CHUNK, size-self.offset)
            path = _fetch(self.folder, 'wit', self.offset, length)
            self.block = io.BytesIO(path.read_bytes())
            self.offset += length
            n = self.block.readinto(buf)
        return n


def _cn_id(name):
    return 'coco:' + str(int(name.rsplit('_', 1)[-1]))


def _chinese(path):
    with tarfile.open(path, 'r:gz') as archive:
        def lines(name):
            # 只读指定成员，既不解包路径，也不执行压缩包中的校验脚本。
            member = archive.getmember(CN_ARCHIVE + '/' + name)
            if not member.isfile():
                raise ValueError(f'COCO-CN 非普通文件：{name}')
            return archive.extractfile(member).read().decode('utf-8-sig').splitlines()
        train = set(lines('coco-cn_train.txt'))
        held = set(lines('coco-cn_val.txt') + lines('coco-cn_test.txt'))
        if train & held:
            raise ValueError('COCO-CN 官方训练和保留分区重叠')
        rows = []
        for line in lines('imageid.human-written-caption.txt'):
            if line.strip():
                ref, text = line.split(maxsplit=1)
                image = ref.split('#')[0]
                if image in train:
                    rows.append((text, _cn_id(image), ref, {}))
        return rows, sorted(_cn_id(name) for name in held)


def _english(path, held):
    data = json.loads(_inflate(path.read_bytes(), SOURCES['coco']))
    for item in data['annotations']:
        asset = f"coco:{item['image_id']}"
        if asset not in held:
            yield item['caption'], asset, str(item['id']), {}


def _prompts(path, stats):
    import pyarrow.parquet as pq
    table = pq.ParquetFile(path)
    columns = ['prompt', 'prompt_nsfw']
    if not set(columns) <= set(table.schema_arrow.names):
        raise ValueError('DiffusionDB metadata.parquet 缺少 prompt 或 prompt_nsfw')
    index = 0
    for batch in table.iter_batches(batch_size=16384, columns=columns):
        values = batch.to_pydict()
        for text, score in zip(values['prompt'], values['prompt_nsfw']):
            index += 1
            if score is None or not 0 <= score < .1:
                stats['nsfw_or_unknown'] += 1
                continue
            yield text, None, str(index-1), {}


def _wiki(folder, stats):
    fields = ('caption_reference_description', 'caption_alt_text_description')
    with io.BufferedReader(_WitStream(folder)) as stream, gzip.GzipFile(fileobj=stream) as gz, \
            io.TextIOWrapper(gz, encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f, delimiter='\t')
        header = next(reader)
        lang, page, image, *cols = [header.index(k) for k in ('language', 'page_url', 'image_url', *fields)]
        for idx, row in enumerate(reader):
            if len(row) != len(header) or row[lang] != 'zh':
                continue
            if not row[image] or not row[page].startswith(('https://zh.wikipedia.org/', 'http://zh.wikipedia.org/')):
                stats['missing_attribution'] += 1
                continue
            asset = 'wit:' + _sha(row[image].encode())[:24]
            for field, col in zip(fields, cols):
                if row[col]:
                    yield row[col], asset, str(idx), dict(page_url=row[page], field=field)


HAN = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]')
WORDS = re.compile(r"[a-z]+(?:'[a-z]+)?")
PRIVATE = re.compile(r'(?i)https?://|www\.|@|(?:\+?\d[ .()\-]*){9}|\b(?:discord|wechat|telegram)\b|'
                     r'\b[\w-]+\.(?:com|net|org|cn|io|ru|xyz)\b|<\||\|>|</?tool_response>|<[^>]+>')
UNSAFE = re.compile(r'(?i)\b(?:nsfw|nude|naked|porn\w*|hentai|fetish|gore|sex|sexual\w*|explicit)\b|裸体|色情|血腥')
EN_HINTS = set('a an the of in on with at by for from to and is as into under beside behind near wearing '
               'photo photograph painting illustration portrait drawing render image art digital detailed realistic '
               'beautiful lighting cinematic landscape style view background standing sitting holding closeup showing'.split())


def _fingerprint(text):
    value = ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())
    return _sha(value.encode())[:24]


def _clean(value, lang, stats):
    if not isinstance(value, str):
        stats['null'] += 1
        return None
    text = ' '.join(unicodedata.normalize('NFC', value).split())
    if not 6 <= len(text) <= 768 or any(unicodedata.category(c) in ('Cc', 'Cf', 'Cs') for c in text):
        stats['length_or_control'] += 1
    elif PRIVATE.search(text) or UNSAFE.search(text) or '\ufffd' in text:
        stats['safety_or_contact'] += 1
    elif re.search(r'(.)\1{5,}|\b(\w+)(?:[ ,]+\1\b){3,}', text, re.I):
        stats['repetition'] += 1
    elif lang == 'zh':
        han = len(HAN.findall(text))
        if han >= 6 and han >= .4 * len(text) and not re.search(r'(?i)\.(?:jpg|jpeg|svg|png|gif)$', text):
            return text
        stats['language'] += 1
    else:
        words = WORDS.findall(text.lower())
        if (len(set(words)) >= 4 and EN_HINTS.intersection(words) and
                sum(map(len, words)) >= .6 * sum(c.isalnum() for c in text) and not HAN.search(text)):
            return text
        stats['language'] += 1
    return None


def _pool(source, records, quota, seed, blocked, stats):
    lang = 'zh' if source in ('coco_cn', 'wit') else 'en'
    rows, seen, images, pages = [], set(), set(), set()
    for raw, image, ref, extra in records:
        stats['candidates'] += 1
        text = _clean(raw, lang, stats)
        if not text:
            continue
        key = _fingerprint(text)
        asset = image or 'prompt:' + key
        page = extra.get('page_url')
        if key in blocked:
            stats['held_out'] += 1
        elif key in seen or asset in images or (page and page in pages):
            stats['duplicate'] += 1
        else:
            seen.add(key)
            images.add(asset)
            if page:
                pages.add(page)
            rows.append(dict(prompt=text, source=source, source_id=ref, asset=asset, language=lang, **extra))
            # WIT 是大型 gzip。只在满足配额后停止，不把 1% 样本再并入正式分片。
            if source == 'wit' and len(rows) >= quota + max(10, quota//20):
                break
            if source == 'diffusiondb' and len(rows) >= 10*quota:
                break
    random.Random(f'{seed}:{source}').shuffle(rows)
    stats['unique_candidates'] = len(rows)
    if len(rows) < quota:
        raise ValueError(f'{source} 清洗后仅 {len(rows)} 条，需要 {quota} 条；未重复填充或换源')
    return rows[:quota + max(10, quota//20)]


def _collect(source, raw, out, cfg, blocked, held=()):
    cache = out / (source + '.json')
    if cache.is_file():
        result = json.loads(cache.read_text(encoding='utf-8'))
        if result['sha256'] != _sha(_json(result['data']).encode()):
            raise ValueError(f'清洗缓存校验失败：{cache}')
        print(source, '复用已清洗数据', flush=True)
        return result['data']
    stats, excluded = Counter(), []
    if source == 'coco_cn':
        records, excluded = _chinese(_fetch(raw, source))
    elif source == 'coco':
        records = _english(_fetch(raw, source), set(held))
    elif source == 'diffusiondb':
        records = _prompts(_fetch(raw, source), stats)
    else:
        records = _wiki(raw, stats)
    rows = _pool(source, records, cfg['quotas'][source], cfg['seed'], blocked, stats)
    data = dict(rows=rows, held=excluded, counts=dict(stats))
    _write(cache, _json(dict(data=data, sha256=_sha(_json(data).encode()))))
    print(f"{source}: {stats['unique_candidates']:,} 个合格候选，已保存", flush=True)
    return data


# 只改有明确边界的局部，不把两条不相关的图注当成对照。
EDITS = {
    'color': {'红色': '蓝色', '蓝色': '红色', '黄色': '绿色', '绿色': '黄色', '白色': '黑色', '黑色': '白色',
              'red': 'blue', 'blue': 'red', 'green': 'yellow', 'yellow': 'green', 'black': 'white', 'white': 'black'},
    'count': {'两': '三', '三': '两', '四': '五', '五': '四', 'two': 'three', 'three': 'two', 'four': 'five', 'five': 'four'},
    'spatial': {'左边': '右边', '右边': '左边', '左侧': '右侧', '右侧': '左侧', '上方': '下方', '下方': '上方',
                '前面': '后面', '后面': '前面', 'above': 'below', 'below': 'above', 'behind': 'in front of',
                'in front of': 'behind', 'left of': 'right of', 'right of': 'left of'},
}
PATTERNS = {
    'color': re.compile(r'[红蓝黄绿白黑]色|\b(?:red|blue|green|yellow|black|white)\b', re.I),
    'count': re.compile(r'(?<![〇零一二两三四五六七八九十百千万第])[两三四五](?=[个只辆匹张艘条把棵头位座架名])|'
                        r'\b(?:two|three|four|five)\b(?= [a-z])', re.I),
    'spatial': re.compile(r'[左右][边侧]|[上下]方|[前后]面|\b(?:above|below|behind|in front of|left of|right of)\b', re.I),
}


def _edit(text, kind):
    matches = list(PATTERNS[kind].finditer(text))
    if len(matches) != 1:
        return None
    match = matches[0]
    word = match.group()
    replacement = EDITS[kind][word.lower()]
    if word.isupper():
        replacement = replacement.upper()
    elif word.istitle():
        replacement = replacement.title()
    lo, hi = match.span()
    other = text[:lo]+replacement+text[hi:]
    # 与 moss_ood.changed_spans 一致：只池化实际改变的字符，排除「左边/右边」中的「边」。
    end = lo + len(replacement)
    while lo < min(hi, end) and text[lo] == other[lo]:
        lo += 1
    while lo < min(hi, end) and text[hi-1] == other[end-1]:
        hi -= 1
        end -= 1
    if lo == min(hi, end):
        return None
    return other, [lo, hi], [lo, end]


def _partition(asset, seed):
    # 两种语言共享 COCO 数字 ID，分区不依赖采样顺序或配对顺序。
    bucket = int(_sha(f'{seed}:{asset}'.encode())[:8], 16) % 100
    return 'test' if bucket < 5 else 'dev' if bucket < 10 else 'train'


def _assemble(pools, cfg, blocked):
    used, originals = set(blocked), []
    for source, count in cfg['quotas'].items():
        taken = 0
        for record in pools[source]['rows']:
            key = _fingerprint(record['prompt'])
            if key in used:
                continue
            used.add(key)
            originals.append(dict(record, split=_partition(record['asset'], cfg['seed']), group=f'{source}:{key}',
                                  kind='user_prompt' if source == 'diffusiondb' else 'caption', span=None, synthetic=False))
            taken += 1
            if taken == count:
                break
        if taken < count:
            raise ValueError(f'{source} 跨源去重后仅 {taken}/{count} 条，未提交语料')
    rng = random.Random(cfg['seed'])
    rng.shuffle(originals)
    # 训练集专用增强；每个原句最多一个搭档。验证和测试保持真实分布。
    variants, paired = [], set()
    for kind in ('spatial', 'count', 'color'):
        target = (cfg['pairs'] + (2 if kind == 'spatial' else 1 if kind == 'count' else 0)) // 3
        made = 0
        for row in originals:
            if made >= target:
                break
            if row['split'] != 'train' or row['group'] in paired or row['source'] not in ('coco', 'coco_cn'):
                continue
            result = _edit(row['prompt'], kind)
            if result is None:
                continue
            other, left, right = result
            key = _fingerprint(other)
            if key in used:
                continue
            used.add(key)
            row.update(kind=kind, span=left)
            variants.append(dict(row, prompt=other, span=right, synthetic=True))
            paired.add(row['group'])
            made += 1
        if made < target:
            print(f'{kind}: 只有 {made}/{target} 个合格对照，保留实际数量，不编造搭档')
    rows = originals + variants
    rng.shuffle(rows)
    return rows


def _validate(rows, cfg, blocked):
    groups, partitions, seen = defaultdict(list), {}, set(blocked)
    counts = Counter()
    for row in rows:
        key = _fingerprint(row['prompt'])
        if key in seen or not row['prompt'].strip():
            raise ValueError('存在重复、保留集重叠或空提示')
        seen.add(key)
        split, asset = row['split'], row['asset']
        if partitions.setdefault(asset, split) != split or split != _partition(asset, cfg['seed']):
            raise ValueError('同一图片跨区或分区签名不符')
        groups[row['group']].append(row)
        if not row['synthetic']:
            counts[row['source']] += 1
    if counts != Counter(cfg['quotas']) or set(partitions.values()) != {'train', 'dev', 'test'}:
        raise ValueError('真实语料配额或三个分区不完整，请检查来源或增大采样数')
    for group, members in groups.items():
        if len(members) == 1 and members[0]['span'] is None and not members[0]['synthetic']:
            continue
        if len(members) != 2:
            raise ValueError(f'对照组大小错误：{group}')
        a, b = sorted(members, key=lambda r: r['synthetic'])
        if (a['synthetic'] or not b['synthetic'] or a['split'] != 'train' or
                any(a[k] != b[k] for k in ('kind', 'source', 'source_id', 'asset', 'split')) or
                _edit(a['prompt'], a['kind']) != (b['prompt'], a['span'], b['span'])):
            raise ValueError(f'非法差分或分区不符：{group}')


def _units(text):
    yield from WORDS.findall(text.lower())
    for run in re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff]+', text):
        yield from run
        yield from (run[i:i+2] for i in range(len(run)-1))


def _report(rows, pools, previous):
    vocab = {split: Counter() for split in ('train', 'dev', 'test')}
    for row in rows:
        vocab[row['split']].update(_units(row['prompt']))
    def coverage(counter, known):
        return round(sum(n for w, n in counter.items() if w in known) / max(1, sum(counter.values())), 6)
    train = vocab['train']
    report = dict(total=len(rows), by_split=dict(Counter(r['split'] for r in rows)),
                  by_language=dict(Counter(r['language'] for r in rows)),
                  real_by_source=dict(Counter(r['source'] for r in rows if not r['synthetic'])),
                  pairs=dict(Counter(r['kind'] for r in rows if r['synthetic'])),
                  singleton_rows=len(rows)-2*sum(r['synthetic'] for r in rows),
                  filters={s: p['counts'] for s, p in pools.items()},
                  units='英文词、汉字及连续汉字二元组，按出现次数统计覆盖率，不是模型 Token',
                  train_unique=len(train), train_hapax=sum(n == 1 for n in train.values()),
                  covered_by_train={s: coverage(vocab[s], train) for s in ('dev', 'test')})
    if previous:
        old = {w for r in previous if r.get('split') == 'train' for w in _units(r['prompt'])}
        report.update(old_train_unique=len(old), new_train_unique=len(train.keys()-old),
                      covered_by_old_train={s: coverage(vocab[s], old) for s in ('dev', 'test')})
    return report


def _holdout(ns, previous, exclude):
    blocked, labels = set(G_HOLDOUT), {'G': len(G_HOLDOUT)}
    def add(name, rows):
        labels[name] = len(rows)
        blocked.update(_fingerprint(r if isinstance(r, str) else r['prompt']) for r in rows)
    add('previous', previous)
    add('extra', exclude)
    ood = ns.get('ood') or sys.modules.get('moss_ood')
    pc = ns.get('pc') or sys.modules.get('moss_pair')
    if ood is not None:
        reference = ood.build_rows(previous)
        add('ood', reference)
        if pc is not None:
            add('challenge', pc.build_challenge(ood, previous, reference))
    if 'challenge' not in labels:
        print('未加载完整旧评测模块，仅排除以下可用集合：', labels, flush=True)
    return blocked, labels


def prepare(ns=None, *, root=None, seed=42, quotas=None, pairs=1500, exclude=()):
    """在原会话生成独立 JSONL。root 指实验总目录；exclude 可传额外保留提示列表。"""
    ns = {} if ns is None else ns
    if root is None:
        root = ns.get('ROOT')
        if root is None:
            drive = Path('/content/drive/MyDrive')
            if not drive.is_dir():
                raise RuntimeError('请先挂载 Google Drive 或显式指定 root')
            root = drive / 'moss-distill'
    root = Path(root)
    if str(root).startswith('/content/drive/') and not Path('/content/drive/MyDrive').is_dir():
        raise RuntimeError('Drive 尚未挂载，请先挂载，避免写入临时目录')
    quotas = dict(QUOTAS if quotas is None else quotas)
    if (set(quotas) != set(QUOTAS) or any(type(n) is not int or n < 1 for n in quotas.values())
            or type(pairs) is not int or pairs < 0 or isinstance(exclude, str)):
        raise ValueError('需要四个正整数来源配额、非负整数 pairs 和提示列表 exclude')
    previous = list(ns.get('ROWS', ()))
    if not previous and 'make_corpus' in ns:
        previous = ns['make_corpus'](2500, 42)
    blocked, labels = _holdout(ns, previous, exclude)
    cfg = dict(version=VERSION, script_sha256=_digest(Path(__file__)), seed=seed, pairs=pairs,
               quotas={s: quotas[s] for s in QUOTAS}, sources=SOURCES, held_out=labels,
               exclusion_sha256=_sha(_json(sorted(blocked)).encode()), previous_sha256=_sha(_json(previous).encode()),
               split='asset hash 90/5/5', prompt_nsfw_lt=.1, language_filter='heuristic')
    base = root / 'h1a-corpus'
    out = base / _sha(_json(cfg).encode())[:20]
    out.mkdir(parents=True, exist_ok=True)
    path, manifest = out / 'corpus.jsonl', out / 'manifest.json'
    print('H1-A 输出目录：', out, flush=True)
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        if saved['config'] != cfg or _digest(path) != saved['corpus_sha256']:
            raise ValueError(f'成品签名或校验值不符，请检查 {out}')
        stats = saved['stats']
        print('已校验并复用成品，不再下载。')
    else:
        if not (out / 'diffusiondb.json').is_file():
            try:
                import pyarrow.parquet  # noqa: F401
            except ImportError as exc:
                raise RuntimeError('当前内核缺少 pyarrow，请先在 Colab 单独执行 %pip install -q pyarrow') from exc
        # 只把清洗后的候选与成品留在 Drive，原始用户元数据留在运行时磁盘。
        raw = Path('/content/h1a-raw') if str(root).startswith('/content/') else base / 'raw'
        raw.mkdir(parents=True, exist_ok=True)
        old_limit = csv.field_size_limit(16*MIB)
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                tasks = {s: pool.submit(_collect, s, raw, out, cfg, blocked) for s in ('coco_cn', 'diffusiondb', 'wit')}
                cn = tasks['coco_cn'].result()
                tasks['coco'] = pool.submit(_collect, 'coco', raw, out, cfg, blocked, cn['held'])
                pools = {s: tasks[s].result() for s in QUOTAS}
        finally:
            csv.field_size_limit(old_limit)
        rows = _assemble(pools, cfg, blocked)
        _validate(rows, cfg, blocked)
        stats = _report(rows, pools, previous)
        _write(path, ''.join(_json(r)+'\n' for r in rows))
        if 'read_corpus' in ns:
            if ns['read_corpus'](path, 0, seed) != rows:
                raise ValueError('原笔记本回读结果不一致，未写入完成清单')
        _write(manifest, json.dumps(dict(config=cfg, stats=stats, corpus_sha256=_digest(path)),
                                    ensure_ascii=False, indent=2, sort_keys=True))
    print('原文：', stats['real_by_source'], '对照组：', stats['pairs'])
    print('总行数：', stats['total'], '分区：', stats['by_split'], '训练词表覆盖率：', stats['covered_by_train'])
    return SimpleNamespace(path=path, manifest=manifest, stats=stats)
