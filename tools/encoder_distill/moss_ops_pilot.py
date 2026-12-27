"""OPS-0：CPU 可复现的合成阳性、阴性与迁移反转对照。运行 python moss_ops_pilot.py。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import moss_ops_design as design
import moss_ops_scores as scores


def _cube(interaction, third=0., *, silent=False):
    # 各阶用正交通道，以便把观察到的误差与解析值逐项核对。
    coeff = np.zeros((8,4,8), np.float32)
    if not silent:
        coeff[1,0,1] = coeff[2,1,2] = coeff[4,2,4] = 1.
        coeff[3,0,3] = coeff[5,2,5] = coeff[6,1,6] = .5*interaction
        coeff[7,3,7] = third
    cube = (design.SIGNS @ coeff.reshape(8,-1)).reshape(coeff.shape)
    np.testing.assert_allclose(design.walsh(cube),coeff,atol=1e-7)
    return cube


def _trial(name, calibration, transfer, third=0., *, silent=False):
    source = _cube(calibration,third)
    op = design.Dictionary.fit([source+i for i in range(len(design.CALIBRATION))])
    # 每次改变语境的常数偏置和每个区域的 Token 数。它们均不应影响解析响应。
    rows = []
    for block in range(scores.BLOCKS):
        held = _cube(transfer,third,silent=silent) + block
        masks = np.repeat(np.eye(4,dtype=np.float32),[1,1+block%3,2,3],axis=1)
        for i,j in design.SINGLES+design.JOINT:
            x = masks.T @ held[i]
            candidates = dict(op.interventions(x,masks,i,i^j),zero=x,reencode=masks.T@held[j])
            target = held[j]-held[i]
            for method, value in candidates.items():
                actual = design.pool(masks,value)-held[i]
                rows.append(dict(stage='refiner',arm=design.PRIMARY,language='zh',family='inventory',
                                 block=block,source=i,target=j,seed=None,method=method,
                                 **scores.measure(actual,target,i^j,target)))
    scores.validate(rows,'refiner',design.PRIMARY,'zh','inventory')
    frame = pd.DataFrame([r for r in rows if (r['source'],r['target']) in design.SINGLES])
    summary = scores.summarize(frame,['method']).set_index('method').skill
    # 每条边翻转一个主效应和两个二阶项；常数项消失，三阶项只出现一次。
    if not silent:
        total = 1 + .5*transfer**2 + third**2
        for method,amp in [('shared',0.),('pair',calibration),('wrong_context',-calibration),('triple',calibration)]:
            error = .5*(transfer-amp)**2 + (0. if method=='triple' else third**2)
            np.testing.assert_allclose(summary[method],1-error/total,atol=1e-7)
    elif not summary.isna().all():
        raise AssertionError('无响应时不应报告成功')
    passed = all(row['passed'] for row in scores.contrasts(frame) if not row['contrast'].startswith('self_'))
    return dict(system=name,calibration=calibration,transfer=transfer,third=third,
                **{k:summary[k] for k in ('shared','pair','triple','wrong_context')},passed=passed)


def run():
    """验证交互项的迁移强度越过 1/2 才抵消盲写入代价；此边界仅适用于本合成系统。"""
    rows = [_trial('additive',0.,0.),_trial('null',1.,0.,silent=True),_trial('cubic',1.,1.,.25)]
    rows += [_trial('transfer',1.,a) for a in (-1.,0.,.25,.5,.75,1.)]
    if [r['passed'] for r in rows]!=[False,False,True,False,False,False,False,True,True]:
        raise AssertionError('合成门槛没有正确区分可迁移、无效和反向操作')
    t = np.eye(4); own = np.roll(t,1,axis=1)
    correct,backwards = (scores.measure(r,t,1,own) for r in (own,-own))
    if correct['error']!=backwards['error'] or not correct['self_error']<backwards['self_error']:
        raise AssertionError('教师等距时必须保留学生自复现信息')
    return pd.DataFrame(rows)


if __name__=='__main__':
    print('OPS-0 合成真值自检，不是 MOSS 模型成绩。')
    print(run().round(6).to_string(index=False))
