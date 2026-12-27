"""OPS-2.2：在观察新题成绩前固定语境、噪声、精度和可分辨阈值。"""
from __future__ import annotations

from collections import Counter
from itertools import product

import moss_corpus as corpus
import moss_ops21_math as old
from moss_ops2_design import d


VERSION = 'ops-2.2-v1'
LEVELS = (1/32,1/16,1/8,1/4,1/2,1.,2.)
STEPS = tuple(range(1,21))
PROBES = (1,10,20)
PROMOTE = {'early':(0,14), 'middle':(14,28), 'late':(28,42)}
LIFT = ('refiner',*PROMOTE,'head')
MODES = ('bf16','fp32_same','fp32_raw','fp16',*LIFT)
# 阈值是诊断约定，不代表生成质量；检查整条更高幅度尾部，不能挑一个偶然命中的点。
COS_MIN, REL_MAX = .90,.50
SIGNALS = ('teacher','student','mean','context','joint','mixed')
PROFILE = ('pilot','legacy','all')
PROTOCOL = {
    'scope':'固定 H2-E，旧 18 例为探索；新 18 例使用未参与校准的场景、句式和噪声，独立报告。词值和操作类型不变，不声称未见概念泛化。',
    'time':'旧题逐步测完 20 步 BF16 和同输入 FP32；所有题在 1/10/20 步额外测 FP16、分区提升和七档干预。只由 BF16 原生教师源推进；同一步固定 x_t。',
    'precision':'权重来自相同 BF16 检查点。fp32_same、fp16、局部提升共用 BF16 舍入后的文本条件。fp32_raw 用未额外舍入的写入条件。fp16 是在现有权重值上改用 FP16 运算，不恢复权重。',
    'regions':'单独将文本 Refiner、DiT 0:14、14:28、28:42 或最终归一化与输出头提升到 FP32。分区出口转回基线类型，head 直接读 FP32。固定原位置、时间调制和上游输入；测试局部升精度的总效果，不解释成独立误差来源。',
    'levels':'SS 为基点，同时缩放替换共同项和语境项的方向。teacher、student 为完整编辑，只有单位幅度；mean=TS−SS，context=ST−SS，joint=TT−SS，mixed=TT−TS−ST+SS。',
    'score':'直接比较编辑差分向量。误差相对 RMS=||低精度响应−参照||/||参照||；SNR=20 log10(1/相对 RMS)。零参照不可判，完全相同单列。',
    'threshold':'离散最小可靠幅度：该档及全部更高档余弦≥0.90 且相对 RMS≤0.50；未达或参照为零不填幅度。另报孤立命中、溢出和无信号。不是连续或普适阈值。',
    'primary':'先验主对比：在新题上，教师原生编辑相对于同输入 FP32 的 BF16 相对 RMS 在第 20 步大于第 1 步。对照层、幅度、学生语义余弦均为次要结果。按配对场景块重采样 10000 次，种子 1729；区间下端>0 才支持。',
    'numeric':'FP16 非有限值不填零，记录具体步、幅度和条件。BF16、FP32 或局部提升不合格则中止该段。旧锚点沿用相对 0.002、绝对 1e-7。',
    'cost':'每种模式记录实际耗时和调用数；串行单样本，不混合执行旧 Fast 路径。时间不等同于独立推理部署基准。',
}


SCENES = (
    ('海岛灯塔的值班室','a watch room inside an island lighthouse'),
    ('废弃剧院的后台','backstage at a deserted theater'),
    ('香料商店的柜台','the counter of a spice shop'),
    ('岩壁上的玻璃栈道','a glass walkway along a cliff'),
    ('地下温泉的更衣室','a changing room at an underground spa'),
    ('高山天文台的圆顶下','under the dome of a mountain observatory'),
    ('竹林深处的茶室','a tea room in a bamboo grove'),
    ('修琴师的工作间','a violin repair workshop'),
    ('航船的餐厅','a ship dining room'),
)
FRAMES = {
    'inventory':(
        ('横幅摄影，{c}。清点可见的物件：{0}个{2}，全部为{1}色，不相互遮挡。',
         'Wide photo of {c}, with {0} separate {2} in view, each one {1}.'),
        ('镜头平视，{1}色的{2}一共{0}个，地点是{c}。',
         'Eye-level still life in {c}: the {2} are {1} and there are exactly {0} of them.'),
    ),
    'relation':(
        ('画面位于{c}。从观者角度看，{0}紧挨着{2}，位于它的{1}侧。',
         'A scene in {c}. From the viewer’s perspective a {0} is immediately to the {1} of a {2}.'),
        ('一个{2}，旁边是{0}；从画面看，动物在物件的{1}边。环境：{c}。',
         'A {2} beside a {0} in {c}. The animal is on the {1} of the object.'),
    ),
    'lettering':(
        ('{c}里悬挂一块黑板，板面{2}方以{1}色粉笔写有「{0}」。',
         'A chalkboard in {c} displays “{0}” in {1} chalk at the {2}.'),
        ('一幅展示{c}的版画，{1}色题字「{0}」单独位于画面{2}方。',
         'A print showing {c}, captioned in {1} with the word “{0}” at the {2}.'),
    ),
}


def legacy_cases():
    return [dict(c,cohort='legacy') for c in old.cases() if c['precision']]


def fresh_design():
    """中英文共享同一场景和边，各任务族的每个因素只占一个场景，不用结果挑题。"""
    prompts,cases = [],[]
    for family,axis in product(d.FACTORS,range(3)):
        j = list(d.FACTORS).index(family)
        block = 3*j+axis
        edge = [e for e in d.SINGLES if e[0]^e[1]==1<<axis][(j+2*axis+1)%4]
        for li,lang in enumerate(d.LANGS):
            case_id = f'new-{lang}-{family}-{axis}'
            case = dict(id=case_id,cohort='fresh',block=block,language=lang,family=family,
                        operation=d.FACTORS[family][0][axis],source=edge[0],target=edge[1],seed=8101+block)
            levels = d.FACTORS[family][1+li]
            template = FRAMES[family][(axis+li+j)%2][li]
            for side in edge:
                words = [terms[(side>>i)&1] for i,terms in enumerate(levels)]
                text,spans = d._render(template,SCENES[block][li],words)
                if [text[a:b] for a,b in spans]!=words:
                    raise ValueError('独立题目的槽位错位')
                prompts.append(dict(prompt=text,spans=spans,span=spans[0],case=case_id,corner=side))
            cases.append(case)
    keys = [corpus._fingerprint(r['prompt']) for r in prompts]
    if len(set(keys))!=36 or any(n!=2 for n in Counter(c['block'] for c in cases).values()):
        raise ValueError('新题存在重复或跨语种配对不完整')
    return prompts,cases


def exclude(prompts,prior):
    keys = {corpus._fingerprint(r['prompt']) for r in prompts}
    if any(corpus._fingerprint(row['prompt']) in keys for rows in prior for row in rows):
        raise ValueError('新题与原始语料或旧探针有相同文本，不允许自动改题')


def select(profile):
    if profile not in PROFILE:
        raise ValueError(f'阶段必须是 {PROFILE} 之一')
    old_cases = legacy_cases()
    # 每种任务选一条，每个主种子恰好出现一次。先导不做总体检验。
    pilot = [next(c for c in old_cases if c['family']==family and c['seed']==seed and c['language']==lang)
             for family,seed,lang in zip(d.FACTORS,(2026,42,137),('zh','en','zh'),strict=True)]
    if profile=='pilot':
        return pilot
    cases = pilot+[c for c in old_cases if c not in pilot]
    if profile=='all':
        cases += fresh_design()[1]
    return cases


def steps(case):
    return STEPS if case['cohort']=='legacy' else PROBES


def expected(case):
    for step in steps(case):
        if step in PROBES:
            for mode in MODES:
                for level in ((1.,) if mode in LIFT else LEVELS):
                    yield step,mode,level
        else:
            for mode in ('bf16','fp32_same'):
                yield step,mode,1.
