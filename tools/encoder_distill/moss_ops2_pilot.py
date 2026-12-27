"""OPS-2 的已知机制对照。无需模型，不读取真实留出成绩。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import moss_ops2_design as p
import moss_ops2_scores as scores


def _case(name):
    rows, cubes = p.d.design()
    group = [c for c in cubes if c['language']=='zh' and c['family']=='inventory']
    cal,held = [c for c in group if c['split']=='cal'],[c for c in group if c['split']=='held']
    rng = np.random.default_rng(3)
    # 各操作占独立坐标。纯幅度变化使用二进制可精确表示的比例，避免浮点噪声被当成方向改善。
    common = np.eye(3,12,dtype=np.float32)
    changes = rng.normal(size=(8,3,12)).astype(np.float32)
    s,t = {},{}
    for c in group:
        for corner,i in enumerate(c['ids']):
            x = np.zeros((4,12),dtype=np.float32)
            y = x.copy()
            block = c['block']
            for k in range(3):
                if corner & (1<<k):
                    x[k] = y[k] = common[k]
                    if c['split']=='held':
                        if name=='gain_only':
                            y[k] *= 1+(block+1)/8
                        elif name=='student_noise':
                            x[k] += changes[block,k]
                        elif name=='teacher_context':
                            y[k] += changes[block,k]
            s[i],t[i] = x,y
    ref = p.Reference.fit(cal,rows,s,t)
    mask = np.eye(4,dtype=np.float32)
    records = []
    for c in held:
        for edge in p.d.SINGLES:
            i,j = [c['ids'][a] for a in edge]
            edits,_ = p.exchange(ref,held,rows,s,t,c['block'],edge,mask)
            values = dict(p.transplant(s[i],mask,edits))
            values.update(teacher_before=t[i],teacher_after=t[j],zero=s[i],reencode=s[j],shared=s[j])
            anchors = {}
            for method in ('zero','reencode','shared'):
                r = dict(**scores.key(c,edge,0,0),method=method,
                         **scores.base.measure(values[method]-s[i],t[j]-t[i],edge[0]^edge[1],s[j]-s[i]))
                anchors[scores.anchor_key(r)] = r
            records.extend(scores.measurements(c,edge,0,0,values,1.,anchors))
    tests = scores.contrasts(pd.DataFrame(records))
    selected = ('ST_minus_SS','ST_minus_mean_S','ST_minus_norm_SS','ST_minus_random','TT_minus_TS')
    return dict(system=name,passed=all(r['passed'] for r in tests if r['required']),
                **{r['contrast']:r['estimate'] for r in tests if r['contrast'] in selected})


def run():
    """无效、仅幅度、仅去噪应拒绝；可正确移植的语境信息应通过。"""
    table = pd.DataFrame(_case(k) for k in ('additive','gain_only','student_noise','teacher_context'))
    if list(table.passed)!=[False,False,False,True]:
        raise AssertionError('已知机制未被判据正确区分')
    np.testing.assert_allclose(table.iloc[1].ST_minus_norm_SS,0,atol=1e-8)
    np.testing.assert_allclose(table.iloc[2].ST_minus_mean_S,0,atol=1e-8)
    return table


if __name__=='__main__':
    print('OPS-2 模拟系统。passed 只表示语境修复假说是否通过，不是实际模型成绩。')
    print(run().round(6).to_string(index=False))
