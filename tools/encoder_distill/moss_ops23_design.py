"""OPS-2.3：固定操作立方体、独立场景和预测规则。仅定义任务，不加载任何模型。"""
from __future__ import annotations

import string

import moss_corpus as corpus


VERSION = 'ops-2.3-blackwell-v1'
PREVIOUS = '87c6f46171b6148c93e2'
STEPS = (1,10,20)
BITS = (5,6,7,8,9,10,11,12,14,16)
INTERNAL = (6,7,8,9,10,11,12)
LEVELS = (1/32,1/16,1/8,1/4,1/2,1.,2.)
TARGET = .001
TOLERANCE = .10
SEEDS = {'cal':(23101,23102),'held':(23201,23202)}
LANGS = ('zh','en')
SCENES = {
    'cal': [('晨光中的陶窑','a kiln in the morning light'),('冬日候船厅','a winter ferry terminal'),
            ('大雨后的天桥','a footbridge after a downpour'),('植物标本室','a botanical specimen room'),
            ('沙丘旁的帐篷','a tent next to the dunes'),('剧院的售票处','a theater box office')],
    'held':[('山谷中的绳索站','a cable car station in a valley'),('建在树上的图书馆','a treehouse library'),
            ('钟表修理铺的柜台','a watchmaker’s counter'),('落叶覆盖的码头','a pier strewn with fallen leaves'),
            ('古城门下的花市','a flower market beneath a city gate'),('废弃天井里的温室','a greenhouse in a disused courtyard'),
            ('月光下的盐田','a salt pan under moonlight'),('玻璃吹制工坊','a glassblowing workshop'),
            ('港口的仓库阁楼','the loft of a harbor warehouse'),('岩洞中的画廊','an art gallery inside a cave'),
            ('森林边缘的邮局','a post office at the forest edge'),('旧车厢改成的餐馆','a restaurant in a retired railcar')],
}
FAMILIES = {
    'inventory': (('count','color','object','surface'),
        ('场景：{c}。在{3}上摆放{0}个{1}色的{2}，彼此分开。',
         (('三','五'),('蓝','红'),('杯子','瓶子'),('木桌','石台'))),
        ('Setting: {c}. Show {0} {1} {2} spaced apart on a {3}.',
         (('three','five'),('blue','red'),('cups','bottles'),('wooden table','stone counter')))),
    'relation': (('subject','side','anchor','light'),
        ('{c}，{3}照明。一只{0}坐在{2}的{1}边，物体均清晰可见。',
         (('白兔','灰猫'),('左','右'),('木箱','纸袋'),('暖光','冷光'))),
        ('Setting: {c}. A {0} sits to the {1} of a {2}, both clearly visible in {3} light.',
         (('white rabbit','gray cat'),('left','right'),('wooden crate','paper bag'),('warm','cool')))),
    'lettering': (('title','ink','placement','material'),
        ('场景：{c}。一块{3}的{2}方只有一行{1}色文字「{0}」。',
         (('云帆','云舟'),('绿','紫'),('上','下'),('木质标牌','金属标牌'))),
        ('Setting: {c}. The only line on a {3} sign reads “{0}” in {1} at the {2}.',
         (('LAMP','LAMB'),('green','purple'),('top','bottom'),('wooden','metal')))),
}
PROTOCOL = {
    'scope':'H2-E 第 18 轮和原生教师在同一教师源 BF16 轨迹上读出。每个语境全 16 角、2 个固定配对噪声；不生成图像。新题固定词值，换场景、句式和噪声。',
    'primary':'未参与校准的 12 个场景，教师、BF16、20 步。穷举每个阶次所有面，先按面平均误差能量，再在场景内合并语种和种子。二至四阶相对一阶的 RMS 比值是否同时在 2^((k-1)/2) 的 ±1 dB 内。配对块 bootstrap 10000 次，种子 1729，三重 Bonferroni 区间必须全部落在界内。',
    'prediction':'另以校准集的平均角点误差 Gram 矩阵预测未见场景的绝对各阶 RMS；报告同比例一阶外推和不使用几何校正的对角估计。由同一组 G 恢复 wᵀGw 只是自检，非独立预测。',
    'gram':'每个 16×16 G=EEᵀ/D，E 为同一个模型的低精度输出减同输入 FP32。保留坐标均值、中心化总体协方差、信号和交叉 Gram；不是独立设备噪声样本。另记录两噪声下端点偏差之差的 1/2 外积。',
    'faces':'位 0 优先，未归一化前向混合差分。固定其他因素，依次计算 32/24/8/1 个一至四阶面。不假设四阶交互必然存在。',
    'precision':'相同 BF16 权重值和条件；FP32 关闭 TF32。原生 BF16/FP16 与仅 FP32 读出舍入分开。内部模拟仅舍入 42 个图像块的残差出口，保留 FP32 指数范围，ties-to-even。不是完整低位硬件仿真。',
    'deep':'每场景预选一个语言和第一个噪声，教师全角点做 6–12 位内部扫描及逐层误差跟踪。逐层采样同一批 8192 个图像坐标；不含可变长文本。',
    'controlled':'固定教师第 0 因素由低向高，复用源句槽位，目标槽均值减源槽均值，归一到固定整序列输入 RMS=0.05。七档扫描后只按 FP32 输出响应选择接近 0.001 的幅度，至多 8 次二分；误差超过 10% 标未匹配，不纳入等信号分析。',
    'seft':'SEFT-12 方程，GPU FP64、128 初态×4 设备×256 指令。初态为 CUDA 新样本，非历史数值复现。线性无墙作解析反例，有墙作非线性对照。',
    'report':'不把面、语言、噪声、采样坐标当独立场景。FP16 非有限值缺测，零分母不填零。只有完整运行给主结论，未通过等效性不等于已证明不同。',
}


def _render(template,scene,terms):
    text,spans = '',[None]*4
    for literal,key,_,_ in string.Formatter().parse(template):
        text += literal
        if key=='c':
            text += scene
        elif key is not None:
            i = int(key)
            if spans[i] is not None:
                raise ValueError('因素重复')
            spans[i] = [len(text),len(text)+len(terms[i])]
            text += terms[i]
    if not all(spans) or any(text[a:b]!=t for (a,b),t in zip(spans,terms,strict=True)):
        raise ValueError('四因素字符区间错误')
    return text,spans


def design():
    rows,cubes = [],[]
    for split,scenes in SCENES.items():
        for block,scene in enumerate(scenes):
            family = list(FAMILIES)[block%3]
            group = FAMILIES[family]
            for j,language in enumerate(LANGS):
                template,levels = group[j+1]
                key = f'{split}-{block:02d}-{language}'
                ids = []
                for corner in range(16):
                    terms = [pair[(corner>>i)&1] for i,pair in enumerate(levels)]
                    text,spans = _render(template,scene[j],terms)
                    ids.append(len(rows))
                    rows.append(dict(prompt=text,span=spans[0],spans=spans,corner=corner,case=key,
                                     block=block,language=language,family=family,split=split))
                cubes.append(dict(id=key,split=split,block=block,language=language,family=family,
                                  factors=list(group[0]),ids=ids,deep=(j==block%2),axis=0))
    if len({corpus._fingerprint(r['prompt']) for r in rows})!=len(rows):
        raise ValueError('新四因素文本重复')
    return rows,cubes


def faces(n=4):
    """按阶、自由位掩码、其余固定位枚举所有面，返回面标签与有符号行。"""
    rows,labels = [],[]
    for order in range(1,n+1):
        for active in range(1,1<<n):
            if active.bit_count()!=order:
                continue
            for anchor in range(1<<n):
                if anchor & active:
                    continue
                rows.append([(-1)**(order-(i&active).bit_count()) if i&~active==anchor else 0
                             for i in range(1<<n)])
                labels.append((order,active,anchor))
    return labels,rows


def select(cubes,profile):
    if profile=='all':
        return cubes
    if profile=='calibration':
        return [c for c in cubes if c['split']=='cal']
    if profile=='smoke':
        return [cubes[0]]
    raise ValueError('profile 只接受 all、calibration、smoke')


def levels():
    return tuple(2.**i for i in range(-5,2))


def methods(deep):
    keys = ['bf16','fp16',*(f'out{b}' for b in BITS)]
    if deep:
        keys.extend(f'block{b}' for b in INTERNAL)
    return keys


def jobs(cubes):
    for c in cubes:
        for i,seed in enumerate(SEEDS[c['split']]):
            yield dict(**c,seed=seed,trace=c['deep'] and i==0,key=f"{c['id']}-{seed}")
