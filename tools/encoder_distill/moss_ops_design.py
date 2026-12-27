"""OPS-1：把一组已知编辑压成可执行的操作字典，在未参与校准的语境中直接移植。"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


VERSION = 'ops-1-v1'
ARMS = ('H2-0', 'H2-A', 'H2-B', 'H2-C', 'H2-D', 'H2-E', 'H2-F')
PRIMARY = 'H2-E'
SEEDS = (42, 137, 2026)
LANGS = ('zh', 'en')
# 角点编号中最低位是第一个因素。只在校准集估计字典，不用留出集决定符号或增益。
SIGNS = np.array([[1 if (s & k).bit_count() % 2 == 0 else -1 for k in range(8)]
                  for s in range(8)], dtype=np.float32)
ORDERS = np.array([k.bit_count() for k in range(8)])
SINGLES = tuple((s, s | bit) for bit in (1, 2, 4) for s in range(8) if not s & bit)
JOINT = ((0, 3), (0, 5), (0, 6))
METHODS = ('zero', 'shared', 'pair', 'triple', 'wrong_context', 'rotated', 'reverse', 'reencode')

# 每个场景族内，三项操作在校准与留出语境中完全一致。双语是同一场景的配对观察。
FACTORS = {
    'inventory': (('count', 'color', 'object'),
                  (('三', '五'), ('蓝', '红'), ('杯子', '瓶子')),
                  (('three', 'five'), ('blue', 'red'), ('cups', 'bottles'))),
    'relation': (('subject', 'side', 'anchor'),
                 (('白兔', '灰猫'), ('左', '右'), ('木箱', '纸袋')),
                 (('white rabbit', 'gray cat'), ('left', 'right'), ('wooden crate', 'paper bag'))),
    'lettering': (('title', 'ink', 'placement'),
                  (('云帆', '云舟'), ('绿', '紫'), ('上', '下')),
                  (('LAMP', 'LAMB'), ('green', 'purple'), ('top', 'bottom'))),
}
CALIBRATION = (
    ('阳光下的摄影棚', 'a sunlit photo studio'), ('安静的学校教室', 'a quiet classroom'),
    ('复古杂志内页', 'a vintage magazine page'), ('木质橱窗', 'a wooden window display'),
)
HOLDOUT = (
    ('雨天的车站', 'a rainy train station'), ('雪地里的集市', 'a market in the snow'),
    ('河边的凉亭', 'a pavilion by the river'), ('夜晚的咖啡厅', 'a cafe at night'),
    ('博物馆大厅', 'a museum lobby'), ('午后的阁楼', 'an attic in the afternoon'),
    ('海边的露台', 'a terrace by the sea'), ('烛光下的书房', 'a candlelit study'),
)
# 帧模板和场景名一起留出。占位符的文本顺序不代表因素编号。
CAL_FRAMES = {
    'inventory': ('{c}。恰好{0}个{1}色的{2}，彼此分开。', 'In {c}, exactly {0} {1} {2}, separated.'),
    'relation': ('{c}。一只{0}位于一个{2}的{1}边。', 'In {c}, a {0} to the {1} of a {2}.'),
    'lettering': ('{c}。海报的{2}方用{1}色写着「{0}」。', 'In {c}, a poster reads "{0}" in {1} at the {2}.'),
}
TEST_FRAMES = {
    'inventory': (
        ('场景是{c}。画面中的{2}都是{1}色，总共{0}个。', 'Scene: {c}. There are {0} {2}, all {1}.'),
        ('{0}个{2}整齐摆放，颜色为{1}色。背景是{c}。', 'Show {0} neatly arranged {1} {2} against the backdrop of {c}.'),
    ),
    'relation': (
        ('以{c}为背景，{2}的{1}侧有一只{0}。', 'Against the backdrop of {c}, to the {1} of a {2} sits a {0}.'),
        ('画一只{0}，让它坐在{2}的{1}边。地点是{c}。', 'Show a {0} sitting to the {1} of a {2}. Setting: {c}.'),
    ),
    'lettering': (
        ('在{c}中竖着一块招牌，{2}方印着「{0}」，字为{1}色。', 'A sign in {c} has "{0}" printed at the {2} in {1} ink.'),
        ('明信片的{2}方只有一行{1}色文字「{0}」，背景是{c}。', 'A postcard showing {c}. Its only text is "{0}" in {1} at the {2}.'),
    ),
}

PROTOCOL = {
    'version': VERSION, 'primary_arm': PRIMARY, 'arms': list(ARMS), 'noise_seeds': list(SEEDS),
    'unit': '8 个留出场景块。配对汇总同一场景的两种语言、三族因素、各方向和噪声。不是独立训练重复。',
    'population': '已知词值在未用于校准的场景和句式中迁移。输入含原句槽位掩码、三个源水平和编辑命令，不测试自动定位或未见词值。',
    'fit': '每语言每族固定 4 个校准场景；只用本臂投影后、Refiner 前的四区均值计算 Walsh 系数。FP16 保存非零阶，固定增益 1。',
    'intervention': '源句每个槽及其余正文分别广播字典增量，模板前后缀不变。目标句只作重编码参考和评分，不参与拟合、路由、缩放或改写。',
    'controls': 'zero 不动；shared 只含一阶；pair 加二阶；triple 再加三阶；wrong_context 翻转未改因素后查同一二阶字典；rotated 循环移位通道保范数；reverse 反向；reencode 读取目标句，仅作参照。',
    'primary': 'H2-E 的 12 条单编辑正向边，冻结 Refiner 后四区等权。skill=1-合计响应残差平方/合计教师响应平方，0 是不动，1 是精确。主对比 pair 减 shared。',
    'self': 'self_skill 用学生重新编码的增量作分母和目标，单独测内部移植与重新编码的一致性；教师 skill 和学生 self_skill 不得互换。',
    'guard': '受保护区残差平方除以全部区域教师响应平方。允许真实的上下文联动；pair 相对 shared 增量不得超过 0.01。',
    'rule': '固定种子 1729，场景块配对 bootstrap 10000 次。探索性过关要求 pair 的 skill、相对 shared、wrong_context、rotated、reverse 的优势的 95% 区间下端均大于 0，且保护区额外代价区间上端不超过 0.01。',
    'external': 'H2-E 第一步同噪声 DiT 正向速度差，固定每个场景一条边，三个噪声种子；不用目标轨迹。固定负向的 CFG 差只乘同一常数。仅验证方向，不当成出图或 OCR。',
    'secondary': '双编辑、其他模型及三阶均为探索。完整重编码的 Refiner Walsh 谱按留出场景分解为均值和中心化残差；不回写操作字典。',
    'budget': '按字典 FP16 数组实际字节计，不包括共用模型、分词器、已知槽位、命令和代码。不是整个编码器的压缩比。',
}


def _render(template, scene, values):
    import string
    text, spans = '', [None]*3
    for literal, key, _, _ in string.Formatter().parse(template):
        text += literal
        if key == 'c':
            text += scene
        elif key is not None:
            i = int(key)
            if spans[i] is not None:
                raise ValueError('同一个操作槽不能在模板中出现两次')
            spans[i] = [len(text), len(text)+len(values[i])]
            text += values[i]
    if not all(spans):
        raise ValueError('缺失操作槽')
    return text, spans


def design():
    rows, cubes = [], []
    for lang, family in product(LANGS, FACTORS):
        j = LANGS.index(lang)
        names, levels = FACTORS[family][0], FACTORS[family][1+j]
        for split, scenes in [('cal', CALIBRATION), ('held', HOLDOUT)]:
            for block, scene in enumerate(scenes):
                template = CAL_FRAMES[family][j] if split == 'cal' else TEST_FRAMES[family][block % 2][j]
                ids = []
                for s in range(8):
                    values = [pair[(s >> i) & 1] for i, pair in enumerate(levels)]
                    text, spans = _render(template, scene[j], values)
                    ids.append(len(rows))
                    # span 仅为复用原 H2.1 输入缓存，实际读出和写入均使用完整 spans。
                    rows.append(dict(prompt=text, spans=spans, span=spans[0], corner=s, split=split,
                                     family=family, language=lang, block=block))
                cubes.append(dict(family=family, language=lang, split=split, block=block,
                                  factors=list(names), ids=ids))
    if len({r['prompt'] for r in rows}) != len(rows):
        raise ValueError('校准或留出样本重复')
    return rows, cubes


def dit_edge(family, block):
    # 24 个场景族 × 场景块组合，每条边出现两次；双语使用完全相同的操作。
    n = (list(FACTORS).index(family)*len(HOLDOUT)+block) % len(SINGLES)
    # 按因素交错，避免同一族的八个场景只覆盖两个因素。
    return SINGLES[(n % 3)*4+n//3]


def regions(offsets, prefix, body, spans):
    a, b = np.asarray(offsets).T - prefix
    slots = np.array([(a < hi) & (b > lo) for lo,hi in spans])
    if (slots.sum(0)>1).any() or (slots & ~body).any():
        raise ValueError('编辑槽跨越了另一个槽或模板')
    masks = np.vstack((slots, body & ~slots.any(axis=0)))
    if not masks.any(axis=1).all():
        raise ValueError('操作槽或其余正文为空')
    return masks.astype(np.float32)


def pool(masks, values):
    return (masks @ values) / masks.sum(axis=1, keepdims=True)


def walsh(cube):
    x = np.asarray(cube, dtype=np.float32)
    if x.ndim != 3 or x.shape[:2] != (8, 4) or not np.isfinite(x).all():
        raise ValueError('必须有八个有限角点，每个角点含三个槽和其余正文')
    return (SIGNS.T @ x.reshape(8, -1)).reshape(x.shape) / 8


@dataclass(frozen=True)
class Dictionary:
    coefficients: np.ndarray

    @classmethod
    def fit(cls, calibration):
        if len(calibration) != len(CALIBRATION):
            raise ValueError('必须使用固定数量的独立校准场景')
        coef = np.mean([walsh(c)[1:] for c in calibration], axis=0).astype(np.float16)
        if not np.isfinite(coef).all():
            raise ValueError('字典 FP16 溢出')
        return cls(coef)

    def budget(self, order):
        return self.coefficients[ORDERS[1:] <= order].nbytes

    def delta(self, source, command, order):
        if source not in range(8) or command not in range(1, 8) or order not in (1,2,3):
            raise ValueError('无效的源水平、翻转命令或交互阶数')
        terms = ORDERS[1:] <= order
        w = (SIGNS[source ^ command, 1:] - SIGNS[source, 1:])[terms]
        return np.tensordot(w, self.coefficients[terms].astype(np.float32), axes=1)

    def interventions(self, state, masks, source, command):
        """盲写入只接收源状态、源槽位和三位翻转命令。目标句分词和特征不得进入此接口。"""
        pair = self.delta(source, command, 2)
        wrong = source ^ (7 ^ command)
        for name, change in (('shared', self.delta(source, command, 1)), ('pair', pair),
                             ('triple', self.delta(source, command, 3)),
                             ('wrong_context', self.delta(wrong, command, 2)),
                             ('rotated', np.roll(pair, pair.shape[-1]//2, axis=-1)), ('reverse', -pair)):
            yield name, state + masks.T @ change
