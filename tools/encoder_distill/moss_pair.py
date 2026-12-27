"""第四轮：在原 G4 会话比较两套冻结骨干上的配对蒸馏目标。

保留前面各节和 moss_ood.py；把本文件上传后，在新单元运行：
    import moss_pair as pc
    study = pc.prepare(globals())
    study.train(epochs=20)
    old_report = study.evaluate()
    new_report = study.evaluate(new=True)

只在 new=True 时提取新语料的特征。固定 850 条 OOD 数据是已看过的开发对照，
不是最终盲测；新数据同样为合成压力测试，不用任何 OOD 指标选择检查点。
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np


BACKBONES = ('liquid230', 'gemma2')
LOSSES = ('dense', 'delta', 'rank', 'both')
VERSION = 'paired-v1'


def _groups(rows, split=None):
    # 原第 6 节先打乱再分片。同组成员未必相邻，不能把当前 batch 的偶数行与奇数行直接配对。
    index, partitions = defaultdict(list), {}
    for i, row in enumerate(rows):
        key = row['group']
        if split is not None and partitions.setdefault(key, row['split']) != row['split']:
            raise ValueError(f'组 {key} 跨越数据分区')
        if split is None or row['split'] == split:
            index[key].append(i)
    for key, ids in index.items():
        if len(ids) == 1 and not rows[ids[0]]['prompt'].strip() and split == 'train':
            continue
        if len(ids) != 2 or rows[ids[0]]['kind'] != rows[ids[1]]['kind']:
            raise ValueError(f'{key} 必须是同类的一对；只允许训练集有单条空负向提示')
    if not any(len(ids) == 2 for ids in index.values()):
        raise ValueError(f'{split} 没有成对样本')
    return list(index.values())


def _texts(rows, ids):
    return tuple(rows[i]['prompt'].strip() for i in ids)


def _change(ood, pair):
    spans = ood.changed_spans(*pair)
    # 忽略配对顺序；只变换上下文但重复同一对局部字串也视为重复。
    key = tuple(sorted(ood.canonical(s[a:b]).casefold() for s, (a, b) in zip(pair, spans)))
    return spans, key


def _candidates():
    # 每类至少 24 种实质性变化。模板中的竖线仅标出候选文本，不传给模型。
    def alternatives(spec):
        return [tuple(p.split('|')) for p in spec.split()]

    def fill(templates, options):
        for i, (a, b) in enumerate(options):
            yield tuple(templates[i % len(templates)].replace('@', s) for s in (a, b))

    yield 'zh_scene', fill(['画幅中央是@，周围留出大块暗部。', '拍摄@的倒影，水面只有微弱波纹。',
                            '画一张有关@的旅行明信片，远景用低饱和度。', '透过磨砂玻璃，隐约能看到@。'],
        alternatives('一条渔船|一艘邮轮 白桦林|松树林 沙丘|冰川 悬崖|海湾 高架桥|吊桥 闪电|彩虹 '
                     '蜻蜓|蝴蝶 风车|水车 竹筏|木舟 月食|日食 辘轳|石磨 晴空|乌云 '
                     '落叶|花瓣 遥远的村庄|废弃的工厂 斑马|长颈鹿 软木塞|玻璃瓶盖 蘑菇|珊瑚 飞机|热气球 '
                     '小提琴|大提琴 白鹭|鸬鹚 青铜器|漆器 绣球花|鸢尾花 翻开的杂志|合上的相册 烟火|星轨 '
                     '一辆巴士|两辆摩托车 瀑布|喷泉 胶卷|卡带'))
    yield 'en_scene', fill(['Illustrate a @ beneath a skylight. No lettering.',
                            'Crop tightly around a @. Use muted earth tones.',
                            'Photograph a @ against a frosted window.', 'A cyanotype of a @ on linen.'],
        alternatives('cello|harp turtle|tortoise planet|comet crane|sparrow bicycle|tricycle helmet|bonnet '
                     'teaspoon|fork kettle|teapot cuttlefish|seahorse compass|sundial dolphin|whale pianist|baker '
                     'peony|daisy sunset|sunrise candle|lantern silhouette|reflection robot|puppet vineyard|orchard '
                     'pencil|quill mountain|valley lighthouse|windmill hammock|ladder newspaper|notebook '
                     'shipwreck|reef fountain|well cactus|fern cormorant|pelican'))
    yield 'proper_name', fill(['落款印章只刻「@」，不加拼音。', '石碑的题名是「@」，保留原字。',
                               '一张旧车票，目的地用黑体写成「@」。', '铜活字排出「@」，一个字也不要省。'],
        alternatives('景德镇|景德真 祁连|祈连 武夷山|武易山 泸州|沪州 黄鹤楼|黄鹤台 金陵|金铃 '
                     '琅琊|狼琊 漓江|璃江 苍洱|沧洱 临沂|临祈 鲁迅|鲁讯 绍兴|邵兴 '
                     '嘉峪关|嘉裕关 鹿鸣|麓鸣 九寨沟|九砦沟 秦淮|琴淮 昆仑|崑崙 阴山|荫山 '
                     '泉城|全城 甬江|涌江 嘉兴|佳兴 普洱|普耳 太湖|泰湖 雁门关|燕门关 '
                     '瓷都|磁都 莫高窟|墨高窟 抚顺|府顺 恩施|恩师 余姚|俞姚'))
    rules = alternatives('免费|收费 凭票|免票 暂停|恢复 上午|下午 预约|现场 退票|换票 '
                         '成人|儿童 入口|出口 开放|关闭 可携带|勿携带 入场|离场 晴天|雨天 '
                         '推迟|提前 散场|开场 首班|末班 加开|取消 线上|线下 步行|骑行 '
                         '预约制|排队制 借出|归还 室内|室外 只读|可写 单程|往返 加收|减免 '
                         '平日|假期 北门|南门 直达|换乘')
    yield 'poster', fill(['排印剧场演出预告：\n「月下弦歌」\n副标题：@\n底部小字：以当日通知为准。',
                          '大型导视海报，上方写「航站楼」，中央黄框里只有「@」，下方是服务台电话。',
                          '用两栏设计社区公告。首栏标题「@」，末行小字「请互相转告」。'], rules)
    yield 'number', fill(['黑底数字钟特写，屏幕显示 @。', '车间仪表盘的读数是 @，数字采用七段式字体。',
                          '右下角的序列号为 @，所有前导零必须保留。'],
                         [(f'{i:02}:{59-i:02}', f'{(i+9)%24:02}:{(i*3+7)%60:02}') for i in range(24)] +
                         [(f'AX-{i:04}', f'AX-{i+121:04}') for i in range(7, 13)])
    yield 'spatial', fill(['拼贴画：留声机位于@。周围没有别的物体。', '铅笔速写中，把钥匙放在@。',
                           '静物构图，画面主体是一只猫，位置在@。'],
        alternatives('窗边|门口 屋檐之上|台阶之下 角落|中央 吊床的左端|书柜的右端 远景|前景 墙根|房顶 '
                     '圆环中央|方框边缘 第一排|第三排 抽屉上层|橱柜底层 西北角|东南角 门廊之外|大堂深处 支架上|屏风后 '
                     '天桥下方|塔尖旁边 画面顶端|靠近下边缘 门框左侧|窗帘正中 两棵树之间|一堵墙之前 藤架之下|草坪中央 '
                     '水面以上|水面以下 灯光右侧|阴影深处 右上方|左下方 靠近观众处|尽头 镜子左边|相框背面 '
                     '棋盘第二格|棋盘第九格 竹篮里|矮凳下 入口附近|走廊深处 琴凳上方|钢琴底下 玻璃背后|地毯前沿'))

    def layout(i, x):
        return json.dumps({'summary': {'caption': '艺术节入场证', 'canvas': 'single', 'meta': ['ticket']},
                           'items': [{'label': 'text', 'text': f'区域 {i:02}', 'bbox': [20, x, 120, x+160]},
                                     {'label': 'object', 'caption': '弧形刀线', 'bbox': [-300, -375, -75, 375]}],
                           'bbox_format': 'yxyx', 'bbox_coord_space': 'abs_centralized'}, ensure_ascii=False)
    yield 'layout', ((layout(i, -417+3*i), layout(i, 294-5*i)) for i in range(30))
    endings = alternatives('归途|启航 霜降|惊蛰 鸟鸣|潮声 破晓|薄暮 松香|檀香 正本|副本 彩排|首映 '
                           '拾光|时光 鱼群|雁阵 手记|札记 银盐|湿版 寄出|签收 远方|故里 钟声|笛声 红岩|白石 '
                           '新月|满月 雾凇|冰凌 序曲|终章 朝露|暮霭 旧址|新馆 晚风|晨雾 苔痕|水纹 '
                           '墨迹|拓片 雷雨|晴雪 信札|电报 沙砾|卵石 纪实|虚构 竹影|梅香')
    motifs = '盐沼 滩涂 珊瑚礁 河谷 贝壳 礁岩 航标 云杉 砂岩 星云 风帆 桦木 浮冰 砾滩 湖心岛'.split()
    def long_pairs():
        for i, pair in enumerate(endings):
            rng = random.Random(1800+i)
            parts = [f'图版 {n+1:02}：用{rng.choice(["银灰", "褐红", "淡紫", "黛青"])}描绘{rng.choice(motifs)}。'
                     f'保留{rng.choice(["层叠的轮廓", "凹陷的纹路", "纸张的折痕", "细密的阴影"])}，'
                     f'对照{rng.choice(motifs)}的质感，标注采样编号 {i+100}-{n+1:02}。' for n in range(24)]
            pos = (0, 12, 24)[i % 3]
            yield tuple('为地理图志绘制整版插画。\n' + '\n'.join(parts[:pos]+[f'本辑题名：《{w}》。']+parts[pos:]) for w in pair)
    yield 'long', long_pairs()


def build_challenge(ood, original, reference, per_kind=24):
    """各类替换对在本轮全局唯一，不复用旧配对的变化片段组合。"""
    blocked = {ood.canonical(r['prompt']) for r in original + reference}
    changes = set()
    for source in (original, reference):
        for ids in _groups_for_exclusion(source):
            if len(ids) == 2:
                changes.add(_change(ood, _texts(source, ids))[1])
    by_kind = {}
    for kind, candidates in _candidates():
        pairs = []
        for pair in candidates:
            try:
                spans, key = _change(ood, pair)
            except ValueError:  # 纯插入或删除无法对两侧同时做均值池化
                continue
            prompts = [ood.canonical(t) for t in pair]
            if not all(key) or key in changes or blocked.intersection(prompts):
                continue
            changes.add(key)
            blocked.update(prompts)
            group = f'contrast-{kind}-{len(pairs)}'
            pairs.append([dict(prompt=p, span=s, group=group, kind=kind) for p, s in zip(pair, spans)])
            if len(pairs) == per_kind:
                break
        if len(pairs) != per_kind:
            raise ValueError(f'{kind}: 仅找到 {len(pairs)} 个不重复的替换组合，应有 {per_kind} 个')
        by_kind[kind] = pairs
    return [row for i in range(per_kind) for pairs in by_kind.values() for row in pairs[i]]


def _groups_for_exclusion(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['group']].append(i)
    return groups.values()


def _cache_paths(ctx, root):
    return {key: root / (key + '-' + ctx.signature(ctx.model_spec(key))) for key in ('teacher', *BACKBONES)}


def _check_source(ctx):
    root = Path(ctx.CACHE)
    cfg = dict(version=ctx.FEATURE_VERSION, transformers='5.24.0', teacher=ctx.model_spec('teacher'),
               limit=ctx.MAX_TOKENS, buckets=ctx.BUCKETS, shard=ctx.SHARD, corpus=ctx.signature(ctx.ROWS))
    manifest = json.loads((root/'data.json').read_text(encoding='utf-8'))
    if (root.name != ctx.signature(cfg) or manifest['config'] != cfg or manifest['rows'] != ctx.ROWS):
        raise ValueError('当前 ROWS、模型版本或分片参数与训练缓存不一致，未开始训练')
    if len(ctx.ROWS) != 5001 or set(r['split'] for r in ctx.ROWS) != {'train', 'dev', 'test'}:
        raise ValueError('请使用原 5001 条数据对应的 CACHE，不能使用 37 条冒烟数据')


def _teacher_grid(ctx):
    from transformers import AutoTokenizer
    spec = ctx.model_spec('teacher')
    grid = AutoTokenizer.from_pretrained(spec['repo'], revision=spec['revision'], subfolder='tokenizer',
                                         use_fast=True, local_files_only=True)
    if not grid.is_fast:
        raise RuntimeError('需要原实验的快速分词器来定位变化片段')
    return grid


def _positions(ctx, grid, rows, groups, ood):
    # 复用上一轮的最小连续差异区间（去掉相同前后缀），多处修改时保留中间部分。
    changed = {}
    for ids in groups:
        if len(ids) == 1:
            continue
        pair = _texts(rows, ids)
        for i, (a, b) in zip(ids, ood.changed_spans(*pair)):
            changed[i] = (len(ctx.PREFIX)+a, len(ctx.PREFIX)+b)
    positions = {}
    for i in sorted(i for ids in groups for i in ids):
        text = ctx.moss_text(rows[i]['prompt'])
        _, spans = ctx.tokenize(grid, 'teacher', text)
        body = np.array([max(a, len(ctx.PREFIX)) < min(b, len(text)-len(ctx.SUFFIX)) for a, b in spans])
        select = np.zeros(len(spans), dtype=bool)
        if i in changed:
            lo, hi = changed[i]
            select[:] = [max(lo, a) < min(hi, b) for a, b in spans]
            if not select.any() or not np.all(body[select]):
                raise ValueError(f'变化片段未落在正文上：第 {i} 条')
        positions[i] = (body, select)
    return positions


def _bank(ctx, paths, positions):
    """在配对前按物理分片读取一次。只取需要的行，训练和开发阶段均不取 test 张量。"""
    from safetensors import safe_open
    torch = ctx.torch
    slices = {}
    total = 0
    shards = defaultdict(list)
    for i in sorted(positions):
        end = total + len(positions[i][0])
        slices[i] = slice(total, end)
        total = end
        shards[i//ctx.SHARD*ctx.SHARD].append(i)
    missing = [ctx.shard_path(folder, start) for folder in paths.values() for start in shards
               if not ctx.shard_path(folder, start).is_file()]
    if missing:
        raise FileNotFoundError(f'缺少 {len(missing)} 个缓存分片，首个为 {missing[0]}。不会自动覆盖或重训。')
    bank = {}
    for name, folder in paths.items():
        width = ctx.MODELS[name][2]
        data = torch.empty((total, width), dtype=torch.bfloat16, device=ctx.DEVICE)
        for start, ids in ctx.tqdm(shards.items(), desc=f'读取 {name} 缓存'):
            path = ctx.shard_path(folder, start)
            with safe_open(str(path), framework='pt', device='cpu') as sf:
                for i in ids:
                    tensor = sf.get_tensor(f'h{i}')
                    if tuple(tensor.shape) != (len(positions[i][0]), width) or tensor.dtype != torch.bfloat16:
                        raise ValueError(f'缓存特征规格不匹配：{path.name} / h{i}')
                    if name == 'teacher' and not np.array_equal(sf.get_tensor(f'content{i}').numpy(), positions[i][0]):
                        raise ValueError(f'教师正文掩码与当前分词结果不符：第 {i} 条')
                    data[slices[i]].copy_(tensor)
        bank[name] = data
    return SimpleNamespace(data=bank, slices=slices, positions=positions)


def _plan(groups, sizes, budget, seed=None):
    """同一对不可拆分。单对超过预算时独占一批。空 CFG 行只计算基础特征损失。"""
    pairs = [ids for ids in groups if len(ids) == 2]
    extra = [ids[0] for ids in groups if len(ids) == 1]
    if seed is not None:
        random.Random(seed).shuffle(pairs)
    batch, count = [], sum(sizes[i] for i in extra)
    for pair in pairs:
        cost = sum(sizes[i] for i in pair)
        if batch and cost + count > budget:
            yield batch, extra
            batch, extra, count = [], [], 0
        batch.append(pair)
        count += cost
    if batch:
        yield batch, extra


def _arrays(bank, pairs, extra):
    ids = [i for pair in pairs for i in pair] + extra
    ranges = [bank.slices[i] for i in ids]
    index = np.concatenate([np.arange(s.start, s.stop, dtype=np.int64) for s in ranges])
    mask = np.concatenate([bank.positions[i][0] for i in ids])
    pool = np.zeros((2*len(pairs), len(index)), dtype=np.float32)
    begin = 0
    for j, i in enumerate(ids[:2*len(pairs)]):
        select = bank.positions[i][1]
        pool[j, begin:begin+len(select)] = select.astype(np.float32) / select.sum()
        begin += len(select)
    return index, mask, pool


def _batches(ctx, bank, groups, name, seed=None, budget=None):
    torch = ctx.torch
    sizes = {i: len(pos[0]) for i, pos in bank.positions.items()}
    for pairs, extra in _plan(groups, sizes, budget or ctx.TOKEN_BATCH, seed):
        index, mask, pool = (torch.as_tensor(a, device=ctx.DEVICE) for a in _arrays(bank, pairs, extra))
        x = bank.data[name].index_select(0, index)
        y = bank.data['teacher'].index_select(0, index).float()
        yield pairs, x, y, mask, pool


def _pair_terms(torch, p, t, margin):
    """两两相邻的变化区均值。gap 为交换距离减正确距离，按教师两端间距归一化。"""
    pa, pb = p[0::2], p[1::2]
    ta, tb = t[0::2], t[1::2]
    dp, dt = pa-pb, ta-tb
    norm = lambda v: torch.linalg.vector_norm(v, dim=-1)
    scale = norm(dt)
    valid = (scale > 1e-6).float()
    cosine = torch.nn.functional.cosine_similarity(dp, dt, dim=-1, eps=1e-6)
    correct = norm(pa-ta) + norm(pb-tb)
    swapped = norm(pa-tb) + norm(pb-ta)
    gap = (swapped-correct) / (2*scale.clamp_min(1e-6))
    count = valid.sum().clamp_min(1)
    delta = ((1-cosine)*valid).sum()/count
    rank = ((margin-gap).clamp_min(0)*valid).sum()/count
    return delta, rank, cosine, gap


def _weights(mode, cfg):
    if mode not in LOSSES:
        raise ValueError(mode)
    return (cfg['alpha'] if mode in ('delta', 'both') else 0.,
            cfg['beta'] if mode in ('rank', 'both') else 0.)


def _train_epoch(ctx, model, optimizer, bank, groups, cfg, epoch):
    torch = ctx.torch
    model.train()
    alpha, beta = _weights(cfg['mode'], cfg)
    sums = torch.zeros(4, dtype=torch.float64, device=ctx.DEVICE)
    steps = 0
    for _, x, y, mask, pool in _batches(ctx, bank, groups, cfg['student']['name'], cfg['seed']+epoch):
        optimizer.zero_grad(set_to_none=True)
        # 使用原 Notebook 的 Dense 适配器，第二个参数只在 N-gram 变体中使用。
        pred, balance, _ = model(x.float(), None)
        base = ctx.objective(pred, y, mask, balance)
        delta, rank, _, _ = _pair_terms(torch, pool @ pred, pool @ y, cfg['margin'])
        loss = base + alpha*delta + beta*rank
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        sums += torch.stack([loss, base, delta, rank]).detach()
        steps += 1
    return dict(steps=steps, **dict(zip(('total', 'base', 'delta', 'rank'), (sums/steps).tolist())))


def _resume(folder, cfg, state):
    if state['config'] != cfg:
        raise ValueError(f'{folder.name} 配置不匹配，不会覆盖原文件')
    history = state['history']
    if (not history or [r['epoch'] for r in history] != list(range(1, len(history)+1)) or
            state['best_epoch'] != min(history, key=lambda r: r['dev']['token_rmse'])['epoch']):
        raise ValueError(f'{folder.name} 的检查点轮次不完整')
    return len(history)


def _fit(ctx, folder, cfg, bank, train, dev, epochs):
    torch = ctx.torch
    name = cfg['student']['name']
    # 仅在隔离的 RNG 状态里初始化，八组训练不会影响用户其他单元的随机流。
    with torch.random.fork_rng():
        torch.manual_seed(cfg['seed'])
        model = ctx.Adapter(cfg['adapter']).to(ctx.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    checkpoint = folder/'resume.pt'
    history, best_weights, best_epoch = [], None, 0
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        done = _resume(folder, cfg, state)
        if done > epochs:
            raise ValueError(f'{folder.name} 已跑 {done} 轮；请勿降低 epochs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history, best_weights, best_epoch = state['history'], state['best_weights'], state['best_epoch']
        print(folder.name, f'已完成 {done}/{epochs} 轮')
        del state
    ctx.record(folder/'run.json', cfg)
    for epoch in range(len(history), epochs):
        start = time.monotonic()
        losses = _train_epoch(ctx, model, optimizer, bank, train, cfg, epoch)
        scores = _measure(ctx, model, bank, dev, ctx.ROWS, name, cfg['margin'])
        record = dict(epoch=epoch+1, train=losses, dev=scores, seconds=round(time.monotonic()-start, 3))
        json.dumps(record, allow_nan=False)
        if not best_epoch or scores['token_rmse'] < history[best_epoch-1]['dev']['token_rmse']:
            best_epoch = epoch+1
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(record)
        # 最近状态和最佳权重写在同一个原子检查点；中断后无需猜测两份文件是否属于同一轮。
        state = dict(config=cfg, history=history, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     best_epoch=best_epoch, best_weights=best_weights)
        ctx.atomic(checkpoint, lambda p: torch.save(state, p))
        print(f"{folder.name} {epoch+1}/{epochs} dev_rmse={scores['token_rmse']:.4f} "
              f"pair={scores['pair_match']:.1%} Δcos={scores['delta_cos']:.4f} {record['seconds']:.1f}s")
    ctx.dump_tensors(folder/'best.safetensors', best_weights,
                     {'config': ctx.signature(cfg), 'best_epoch': str(best_epoch)})
    ctx.record(folder/'history.json', history)
    return best_epoch, history[best_epoch-1]['dev']


def _summary(observations):
    # 按每对、再按类型等权，另保留第 7 节原来按正文 Token 数量加权的 RMSE。
    by_kind = defaultdict(list)
    for kind, data in observations:
        by_kind[kind].append(data)
    sections = {}
    for kind, data in by_kind.items():
        cos, mse, match, delta, gap, tie, _, _ = np.mean(data, axis=0)
        sections[kind] = dict(pairs=len(data), macro_cos=float(cos), macro_rmse=math.sqrt(mse),
                              pair_match=float(match), delta_cos=float(delta), gap=float(gap), ties=float(tie))
    totals = {k: float(np.mean([row[k] for row in sections.values()]))
              for k in ('macro_cos', 'pair_match', 'delta_cos', 'gap', 'ties')}
    totals['macro_rmse'] = math.sqrt(np.mean([row['macro_rmse']**2 for row in sections.values()]))
    totals['token_rmse'] = math.sqrt(sum(v[-2] for _, v in observations)/sum(v[-1] for _, v in observations))
    return dict(**totals, pairs=len(observations), by_kind=sections)


def _measure(ctx, model, bank, groups, rows, name, margin):
    torch = ctx.torch
    observations = []
    model.eval()
    with torch.no_grad():
        for pairs, x, y, mask, pool in _batches(ctx, bank, groups, name, budget=4096):
            pred = model(x.float(), None)[0]
            cos, rel2 = ctx.errors(pred, y)
            predicted, actual = pool @ pred, pool @ y
            _, _, delta, gap = _pair_terms(torch, predicted, actual, margin)
            # 使用与 OOD v1 相同的欧氏距离和相对平局容差，不将相等分数全部算错。
            pa, pb = predicted[::2], predicted[1::2]
            ta, tb = actual[::2], actual[1::2]
            correct = (pa-ta).norm(dim=1) + (pb-tb).norm(dim=1)
            swapped = (pa-tb).norm(dim=1) + (pb-ta).norm(dim=1)
            tol = torch.maximum(correct, swapped).mul(1e-6).clamp_min(1e-8)
            ties = (correct-swapped).abs() <= tol
            match = torch.where(ties, 0.5, (correct < swapped).float())
            pair_values = torch.stack([match, delta, gap, ties.float()], dim=1).cpu().numpy()
            errors = torch.stack([cos, rel2], dim=1).cpu().numpy()
            if not np.isfinite(errors).all() or not np.isfinite(pair_values).all():
                raise FloatingPointError(f'{name}: 出现非有限评测值')
            offset = 0
            for pair, stats in zip(pairs, pair_values, strict=True):
                means, n, squared = [], 0, 0.
                for i in pair:
                    body = bank.positions[i][0]
                    values = errors[offset:offset+len(body)][body]
                    means.append(values.mean(axis=0, dtype=np.float64))
                    n += len(values)
                    squared += float(values[:, 1].sum(dtype=np.float64))
                    offset += len(body)
                observations.append((rows[pair[0]]['kind'], (*np.mean(means, axis=0), *stats, squared, n)))
    return _summary(observations)


def _table(ctx, folder, results):
    import pandas as pd
    columns = ['macro_cos', 'macro_rmse', 'pair_match', 'delta_cos', 'gap', 'ties', 'token_rmse']
    totals, categories = [], []
    for label, row in results.items():
        scores = row['scores']
        base = results[row['baseline']]['scores']
        totals.append(dict(model=label, best_epoch=row['best_epoch'], **{k: scores[k] for k in columns},
                           rmse_change=scores['macro_rmse']-base['macro_rmse'],
                           match_pp=100*(scores['pair_match']-base['pair_match'])))
        for kind, data in scores['by_kind'].items():
            categories.append(dict(model=label, kind=kind, **data))
    table = pd.DataFrame(totals).set_index('model')
    details = pd.DataFrame(categories)
    ctx.record(folder/'results.json', results)
    ctx.atomic(folder/'summary.csv', lambda p: table.to_csv(p))
    ctx.atomic(folder/'categories.csv', lambda p: details.to_csv(p, index=False))
    print('相对同骨干 Dense：rmse_change 越低越好；match_pp 为配对得分变化（百分点）')
    print(table.round(5).to_string())
    print('各类变化区域配对得分（%）')
    print((100*details.pivot(index='model', columns='kind', values='pair_match')).round(1).to_string())
    print('报告：', folder)
    return table


def _configs(ctx, alpha, beta, margin):
    for i, name in enumerate(BACKBONES):
        for j, mode in enumerate(LOSSES):
            label = f'C{4*i+j}-{name}-{mode}'
            yield label, dict(version=VERSION, mode=mode, teacher=ctx.model_spec('teacher'),
                              student=ctx.model_spec(name), cache=Path(ctx.CACHE).name,
                              seed=ctx.SEED, lr=ctx.LR, batch=ctx.TOKEN_BATCH, alpha=alpha, beta=beta,
                              margin=margin, adapter=ctx.adapter_config(name, 'dense'),
                              max_tokens=ctx.MAX_TOKENS, feature_version=ctx.FEATURE_VERSION, shard=ctx.SHARD)


class Study:
    """训练只读取原 train 和 dev 缓存；两个评测集都不用于选择最佳轮次。"""
    def __init__(self, ctx, ood, alpha, beta, margin):
        self.ctx, self.ood = ctx, ood
        self.base = Path(ctx.CACHE)
        self.root = self.base / VERSION
        self.reference = ood.build_rows(ctx.ROWS)
        self.challenge = build_challenge(ood, ctx.ROWS, self.reference)
        self.grid = _teacher_grid(ctx)
        self.configs = dict(_configs(ctx, alpha, beta, margin))
        self.experiment = self.root / ctx.signature(self.configs)
        self.train_groups = _groups(ctx.ROWS, 'train')
        self.dev_groups = _groups(ctx.ROWS, 'dev')
        print('训练对', sum(len(g)==2 for g in self.train_groups), '开发对', len(self.dev_groups),
              '旧评测对', len(self.reference)//2, '新评测对', len(self.challenge)//2)
        print('第四轮独立输出：', self.experiment)

    def train(self, epochs=20):
        """C0 至 C7 统一配对批次、初始化、优化器、轮数和选模标准，支持逐轮恢复。"""
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError('epochs 必须是正整数')
        ctx = self.ctx
        positions = _positions(ctx, self.grid, ctx.ROWS, self.train_groups+self.dev_groups, self.ood)
        bank = _bank(ctx, _cache_paths(ctx, self.base), positions)
        results = {}
        for label, cfg in self.configs.items():
            epoch, scores = _fit(ctx, self.experiment/label, cfg, bank, self.train_groups, self.dev_groups, epochs)
            results[label] = dict(best_epoch=epoch, completed=epochs, scores=scores,
                                  baseline=self._baseline(cfg))
        ctx.record(self.experiment/'completed.json', dict(epochs=epochs, configs=self.configs))
        return _table(ctx, self.experiment/'dev', results)

    @staticmethod
    def _baseline(cfg):
        name = cfg['student']['name']
        return f'C{4*BACKBONES.index(name)}-{name}-dense'

    def _weights(self):
        from safetensors import safe_open
        if not (self.experiment/'completed.json').is_file():
            raise RuntimeError('没有找到这组参数的完整训练记录，先执行 study.train()')
        done = json.loads((self.experiment/'completed.json').read_text(encoding='utf-8'))
        if done['configs'] != self.configs:
            raise ValueError('当前配置与已完成的训练不一致')
        epochs = {}
        for label, cfg in self.configs.items():
            folder = self.experiment/label
            history = json.loads((folder/'history.json').read_text(encoding='utf-8'))
            if (len(history) != done['epochs'] or
                    json.loads((folder/'run.json').read_text(encoding='utf-8')) != cfg):
                raise ValueError(f'{label}: 检查点配置或轮次不一致，请先完成所有组的续训')
            best = min(history, key=lambda h: h['dev']['token_rmse'])['epoch']
            with safe_open(str(folder/'best.safetensors'), framework='pt', device='cpu') as sf:
                meta = sf.metadata() or {}
                if meta.get('config') != self.ctx.signature(cfg) or meta.get('best_epoch') != str(best):
                    raise ValueError(f'{label}: 最佳权重与训练记录不一致')
            epochs[label] = best
        return done['epochs'], epochs

    def evaluate(self, new=False):
        """默认复用原 850 条。显式 new=True 才会对新 384 条做冻结前向与独立缓存。"""
        ctx = self.ctx
        completed, best = self._weights()
        rows = self.challenge if new else self.reference
        source = self.root/'features' if new else self.base/'ood-v1'
        folder = source/ctx.signature(rows)
        paths = _cache_paths(ctx, folder)
        groups = _groups(rows)
        positions = _positions(ctx, self.grid, rows, groups, self.ood)
        if new:
            ctx.record(folder/'prompts.json', rows)
            for name, path in paths.items():
                ctx.extract(path, rows, self.grid, name)
        elif not folder.is_dir():
            raise FileNotFoundError('未找到 850 条原始 OOD 缓存；请确认当前 CACHE 与第三轮相同。不会自动重跑。')
        bank = _bank(ctx, paths, positions)
        results = {}
        for label, cfg in self.configs.items():
            model = ctx.restore_adapter(self.experiment/label, ctx.DEVICE)
            scores = _measure(ctx, model, bank, groups, rows, cfg['student']['name'], cfg['margin'])
            results[label] = dict(best_epoch=best[label], completed=completed, scores=scores,
                                  baseline=self._baseline(cfg))
            del model
        tag = 'new384' if new else 'ood850'
        return _table(ctx, self.experiment/f'{tag}-{folder.name}-e{completed}', results)


def prepare(ns, *, alpha=0.1, beta=0.1, margin=0.1):
    """连接原 Notebook，会话变量必须来自同一轮 5001 条特征提取。"""
    required = ('ood', 'Adapter', 'objective', 'dump_tensors')
    if any(k not in ns for k in required):
        raise RuntimeError('请在当前 Notebook 中保留原第 1 至 7 节定义，并按第 9 节加载 moss_ood.py 为 ood')
    if not (all(math.isfinite(n) and n > 0 for n in (alpha, beta, margin)) and margin <= 1):
        raise ValueError('损失权重必须为正，间隔 margin 必须在 (0, 1]')
    ood = ns['ood']
    ctx = ood._load_session(ns)
    ctx.Adapter, ctx.objective, ctx.dump_tensors = (ns[k] for k in required[1:])
    _check_source(ctx)
    _torch_check(ctx)
    return Study(ctx, ood, alpha, beta, margin)


def _torch_check(ctx):
    """在 Colab 只用微型 CPU 张量检查损失方向、平局和梯度，不开始训练。"""
    torch = ctx.torch
    target = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., 1.]])
    pred = target.clone().requires_grad_()
    d, r, _, gaps = _pair_terms(torch, pred, target, .1)
    assert abs(d.item()) < 1e-5 and r.item() == 0 and gaps[0] > .99
    rev = target[[1, 0, 3, 2]]
    d, r, _, gaps = _pair_terms(torch, pred, rev, .1)
    assert d.item() > 1.99 and r.item() > 1 and gaps[0] < -.99
    shifted = torch.tensor([[.05, .8], [.7, .2]], requires_grad=True)
    d, r, _, _ = _pair_terms(torch, shifted, target[:2], .1)
    g1, = torch.autograd.grad(d, shifted, retain_graph=True)
    g2, = torch.autograd.grad(r, shifted)
    assert all(g.isfinite().all() and g.norm() > 0 for g in (g1, g2))
    print('CPU 差分、排序、退化对和梯度检查通过。')


def self_test(ns):
    """可选：运行原适配器的小型 CPU 训练／恢复测试，无下载、不写入 Drive。"""
    from tempfile import TemporaryDirectory
    ood = ns['ood']
    ctx = ood._load_session(ns)
    ctx.Adapter, ctx.objective, ctx.dump_tensors = (ns[k] for k in ('Adapter', 'objective', 'dump_tensors'))
    ctx.DEVICE = 'cpu'
    ctx.TOKEN_BATCH = 30
    ctx.SHARD = 3
    ctx.MODELS = {'teacher': ('toy', '1', 8), 'liquid230': ('toy', '2', 6)}
    torch = ctx.torch
    _torch_check(ctx)
    seed = torch.Generator().manual_seed(372)
    ctx.ROWS = [dict(kind='toy', prompt=p, split=s, group=g) for p, s, g in [
        ('甲乙', 'train', '1'), ('', 'train', '0'), ('猫', 'dev', '2'),
        ('甲乙丙丁', 'test', 'x'), ('甲丙丁', 'train', '1'), ('狗', 'dev', '2')]]
    train, dev = _groups(ctx.ROWS, 'train'), _groups(ctx.ROWS, 'dev')
    pos = {0: ([1, 1], [0, 1]), 1: ([0], [0]), 2: ([1], [1]), 4: ([1, 1, 1], [0, 1, 1]), 5: ([1], [1])}
    pos = {i: tuple(np.asarray(m, dtype=bool) for m in masks) for i, masks in pos.items()}
    with TemporaryDirectory(dir='/content' if Path('/content').is_dir() else None) as temp:
        root = Path(temp)
        paths = {k: root/k for k in ctx.MODELS}
        for name, folder in paths.items():
            for start in (0, 3):
                data = {}
                for i in range(start, start+3):
                    if i == 3:  # 测试分区的特征没有写进分片，错误读取会直接失败。
                        continue
                    body = torch.tensor(pos[i][0])
                    data[f'h{i}'] = torch.randn(len(body), ctx.MODELS[name][2], generator=seed).bfloat16()
                    if name == 'teacher':
                        data[f'content{i}'] = body
                ctx.dump_tensors(ctx.shard_path(folder, start), data)
        bank = _bank(ctx, paths, pos)
        cfg = dict(next(_configs(ctx, .1, .1, .1))[1], mode='both', student={'name':'liquid230'})
        cfg['adapter'] = dict(cfg['adapter'], in_dim=6, out_dim=8, width=12)
        for name, epochs in [('resume', 1), ('resume', 2), ('straight', 2)]:
            _fit(ctx, root/name, cfg, bank, train, dev, epochs)
        resumed = ctx.restore_adapter(root/'resume', 'cpu')
        straight = ctx.restore_adapter(root/'straight', 'cpu')
        for k, v in resumed.state_dict().items():
            torch.testing.assert_close(v, straight.state_dict()[k])
        history = lambda n: json.loads((root/n/'history.json').read_text(encoding='utf-8'))
        assert len(history('resume')) == 2 and history('resume')[-1]['train'] == history('straight')[-1]['train']
    print('跨分片、空负向、反向传播、保存、断点续训与重新加载通过。')
