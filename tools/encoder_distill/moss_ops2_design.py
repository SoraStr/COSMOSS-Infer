"""OPS-2：在相同学生源状态上做区域均值的 2×2 交换。所有带教师信息的干预仅作诊断。"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import random

import numpy as np

import moss_ops_design as d


VERSION = 'ops-2-v1'
STEPS = (1, 10, 20)
CAL_SEED = 1729
BLOCKS = len(d.HOLDOUT)
WRITES = ('SS', 'ST', 'TS', 'TT', 'mean_S', 'mean_T', 'wrong', 'random', 'norm_SS', 'half_SS', 'fit_SS')
FORWARD = ('zero', 'reencode', 'shared', *WRITES)
METHODS = (*FORWARD, 'half_output', 'fit_output')
PROTOCOL = {
    'version': VERSION, 'arm': d.PRIMARY,
    'scope': '沿用 OPS-1 已看过的场景，属于机制探索。不是独立测试或可部署的盲操作。只读原始检查点。',
    'decomposition': '固定语言、任务族和 12 条单因素有向边之一。Refiner 前在三个槽与其余正文各自求均值，目标减源。μ 仅用 4 个校准场景估计，ε=该场景增量−μ。',
    'write': '四格第一位是 μ 来源，第二位是 ε 来源。均广播至 H2-E 同一源状态正文。SS/TT 是投影后的写入，不等于原生重编码。目标句参与诊断，不宣称无需目标句。',
    'controls': 'mean_S/T 只写共同项；wrong 为异句式相邻场景教师残差；random 为同句式随机错排场景教师残差；两者保留学生共同项。norm_SS 以源 Token 网格上的 ST 范数匹配 SS，只读目标幅度。',
    'scales': 'half_SS 与 fit_SS 在写入前缩放 SS，拟合按语言与任务族使用校准集原始四区向量。half_output 与 fit_output 仅缩放完整学生重编码后的读出差，拟合在每个读出阶段独立进行。固定 0.5；最小二乘无截距，限 [0,2]。',
    'comparison': '目标为原生教师目标减原生教师源。所有候选减同一原生学生源。不动得 0。reencode 是完整学生重编码；shared 复用 OPS-1 FP16 字典。教师目标不参与模型更新。',
    'trajectory': '原生教师源条件固定推进，同一 x_t、t 和空负向对照。各响应以正向速度做差，CFG 常数在评分比值中抵消。不采样图片。',
    'schedule': 'Refiner 每场景 12 条边；DiT 每场景 3 条，覆盖三个因素。每族每种句式完整覆盖 12 条边一次。校准用独立噪声 1729；留出用 42、137、2026。保留 OPS-1 匹配子集。',
    'criterion': '主判据为 Refiner 与 DiT 第 1 步各自的 ST 优于 SS、mean_S、wrong、random、norm_SS、fit_SS、zero；反向 TT 优于 TS。所有配对增益区间下端须 > 0，Refiner 额外保护区代价上端 ≤0.01。第 10、20 步及交互项只描述。',
    'interval': '按场景块配对重采样 10000 次，种子 1729。每次先加总误差与教师能量再求 Skill。共八块，区间只作探索，不按编辑或种子虚增样本。',
    'interaction': '(ST−SS)−(TT−TS)，均为 Skill。teacher_mean_gain=TS−SS。guard 为 ST 相比 SS 的保护区误差增量除以全区教师能量。',
    'anchor': '对 OPS-1 相同边逐条核对 zero、reencode、shared 的教师误差、教师能量和学生能量。相对容差 0.002，绝对容差 1e-7，不满足停止写入该块。',
}


def edges(family, split, block):
    """每个因素取一条边。每种句式分别补全，避免操作与模板混淆。"""
    chosen = []
    for bit in (1, 2, 4):
        options = [edge for edge in d.SINGLES if edge[0]^edge[1] == bit]
        if split == 'cal':
            chosen.append(options[block])
            continue
        blocks = range(block%2, BLOCKS, 2)
        fixed = {i:d.dit_edge(family,i) for i in blocks if d.dit_edge(family,i) in options}
        unused = iter(e for e in options if e not in fixed.values())
        schedule = {i:fixed[i] if i in fixed else next(unused) for i in blocks}
        if set(schedule.values()) != set(options):
            raise ValueError('原始子集与平衡的操作安排冲突')
        chosen.append(schedule[block])
    return tuple(chosen)


def donors(family):
    # 同一场景在双语、不同边和所有种子中使用相同供体。先定供体，不读分数。
    rng = random.Random(f'{VERSION}:{family}:donor')
    same = {}
    for parity in (0,1):
        blocks = list(range(parity,BLOCKS,2))
        choices = [p for p in permutations(blocks) if all(i!=j for i,j in zip(blocks,p))]
        same.update(zip(blocks,rng.choice(choices),strict=True))
    return [(i^1,same[i]) for i in range(BLOCKS)]


def split_index(cubes, rows, split):
    count = len(d.CALIBRATION) if split=='cal' else BLOCKS
    if len(cubes)!=count or len({(c['family'],c['language']) for c in cubes})!=1:
        raise ValueError('同一操作必须使用固定语言、任务族与全部场景')
    for k,cube in enumerate(cubes):
        if cube['block']!=k or cube['split']!=split or len(cube['ids'])!=8:
            raise ValueError('校准和留出场景不能混用或缺角')
        for corner,i in enumerate(cube['ids']):
            if rows[i]['corner']!=corner or any(rows[i][n]!=cube[n] for n in ('language','family','block','split')):
                raise ValueError('语境或角点错位')
    return [c['ids'] for c in cubes]


def gain(dot, energy):
    if not np.isfinite([dot,energy]).all() or energy<=0:
        raise ValueError('校准响应非有限或全零，不能拟合缩放系数')
    return float(np.clip(dot/energy,0.,2.))


def inner(x, y):
    return float(np.mean(np.multiply(x,y,dtype=np.float64)))


def _deltas(index, pools):
    return np.stack([[pools[j[b]]-pools[j[a]] for a,b in d.SINGLES] for j in index])


@dataclass(frozen=True)
class Reference:
    student: np.ndarray
    teacher: np.ndarray
    scale: float

    @classmethod
    def fit(cls,cubes,rows,student,teacher):
        ids = split_index(cubes,rows,'cal')
        s,t = (_deltas(ids,x) for x in (student,teacher))
        return cls(s.mean(0),t.mean(0),gain(inner(s,t),inner(s,s)))


def _norm_ratio(x, y, masks):
    # 正文区域长度不同，比较实际写回 Token 的 L2，而非四行的无权范数。
    mass = masks.sum(1,dtype=np.float64)[:,None]
    ss = np.sum(mass*x*x)
    if not np.isfinite(ss) or ss<=0:
        raise ValueError('SS 操作为零，无法做等范数对照')
    return float(np.sqrt(np.sum(mass*y*y)/ss))


def exchange(ref, held, rows, student, teacher, block, edge, masks):
    """给出 [四区, 通道] 增量。读出与写回使用不同函数，不能直接拼接最终评分向量。"""
    index = split_index(held,rows,'held')
    a,b = edge
    k = d.SINGLES.index(edge)
    sm,tm = ref.student[k],ref.teacher[k]
    def delta(pools,c):
        return pools[index[c][b]]-pools[index[c][a]]
    s,t = delta(student,block),delta(teacher,block)
    sr,tr = s-sm,t-tm
    wrong,rnd = donors(held[0]['family'])[block]
    st,ts = sm+tr,tm+sr
    ratio = _norm_ratio(s,st,masks)
    writes = dict(SS=s,ST=st,TS=ts,TT=t,mean_S=sm,mean_T=tm,
                  wrong=sm+(delta(teacher,wrong)-tm), random=sm+(delta(teacher,rnd)-tm),
                  norm_SS=s*ratio,half_SS=s*.5,fit_SS=s*ref.scale)
    if not np.allclose(s+t,st+ts,rtol=2e-5,atol=2e-5):
        raise ValueError('四格的共同项和语境残差不守恒')
    err_mu,err_res = sm-tm,sr-tr
    diagnostics = dict(source=a,target=b,wrong_block=wrong,random_block=rnd,norm_ratio=ratio,
                       fitted_scale=ref.scale,shared_energy=inner(tm,tm),context_energy=inner(tr,tr),
                       shared_error=inner(err_mu,err_mu),context_error=inner(err_res,err_res),
                       cross_error=2*inner(err_mu,err_res),full_error=inner(s-t,s-t),
                       full_energy=inner(t,t),cross_energy=2*inner(tm,tr))
    # 独立校准均值下交叉项通常不为零，不能套用同样本去均值的正交分解。
    for suffix in ('energy','error'):
        terms = sum(diagnostics[n+'_'+suffix] for n in ('shared','context','cross'))
        if not np.isclose(terms,diagnostics['full_'+suffix],rtol=1e-5,atol=1e-9):
            raise ValueError('跨语境能量分解不守恒')
    return writes,diagnostics


def transplant(source, masks, writes):
    if (set(writes)!=set(WRITES) or masks.shape!=(4,len(source)) or not np.isin(masks,(0,1)).all()
            or (masks.sum(0)>1).any() or not (masks.sum(1)>0).all()):
        raise ValueError('操作或源槽位无效')
    # 用行索引广播，额外的第 5 行只对应不改写的前后缀。
    indices = np.where(masks.any(0),masks.argmax(0),4)
    for name in WRITES:
        value = np.asarray(writes[name],dtype=np.float32)
        if value.shape!=(4,source.shape[1]) or not np.isfinite(value).all():
            raise ValueError(f'{name} 操作非有限或维度错误')
        yield name, source + np.vstack((value,np.zeros_like(value[:1])))[indices]
