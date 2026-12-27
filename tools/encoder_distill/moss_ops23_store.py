"""OPS-2.3 双种子断点与可复核归档。每个场景语种只提交一个文件。"""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pandas as pd

import moss_ops23_design as d
import moss_ops23_scores as scores
from moss_ops23_math import validate_arrays


def _json(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)


def _digest(arrays,header):
    digest = hashlib.sha256(_json(header).encode())
    for key,value in sorted(arrays.items()):
        digest.update(_json([key,value.dtype.str,value.shape]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _validate(cube,arrays,meta):
    seeds = d.SEEDS[cube['split']]
    expected = set()
    for arm in ('teacher','student'):
        for step in d.STEPS:
            paired = {'bf16','fp16'}
            for i in range(len(seeds)):
                prefix = f'{arm}_{i}_{step}_'
                data = {k[len(prefix):]:v for k,v in arrays.items() if k.startswith(prefix)}
                deep = cube['deep'] and i==0 and arm=='teacher'
                validate_arrays(data,deep)
                keys = {'mean','gram','cov','cross','reference','faces','modes'}
                if deep:
                    keys.update(('layer_gram','layer_mean','layer_ref','layer_lag','layer_valid'))
                    if data['layer_valid'].tolist()!=[True,'fp16' in data['modes']]:
                        raise ValueError('逐层有效位与 FP16 路径不一致')
                expected.update(prefix+k for k in keys)
                paired.intersection_update(data['modes'].tolist())
            for mode in paired:
                key = f'{arm}_paired_{step}_{mode}'
                expected.add(key)
                g = arrays[key]
                if g.shape!=(16,16) or not np.isfinite(g).all() or not np.allclose(g,g.T):
                    raise ValueError('两噪声配对矩阵不完整')
    if set(arrays)!=expected:
        raise ValueError('断点含缺漏或额外路径')
    rows = meta['amplitudes']
    if {(r['seed'],r['step']) for r in rows}!={(s,t) for s in seeds for t in d.STEPS}:
        raise ValueError('幅度扫描缺少时间步或噪声')
    for seed in seeds:
        for step in d.STEPS:
            group = [r for r in rows if (r['seed'],r['step'])==(seed,step)]
            chosen = [r for r in group if r['chosen']]
            if (tuple(r['alpha'] for r in group if r['grid'])!=d.LEVELS or len(chosen)!=1 or
                    len(group)>len(d.LEVELS)+8 or len({r['alpha'] for r in group})!=len(group)):
                raise ValueError('幅度网格或选点数错误')
            dist = lambda r: abs(r['signal_rms']-d.TARGET)
            if dist(chosen[0])!=min(map(dist,group)):
                raise ValueError('幅度没有按 FP32 参考响应选取')
            for r in group:
                if r['matched']!=(r['chosen'] and dist(r)<=d.TOLERANCE*d.TARGET):
                    raise ValueError('等信号匹配标记错误')
                if r['grid'] or r['chosen']:
                    if not np.isfinite(r['bf16_error_rms']) or 'fp16_error_rms' not in r:
                        raise ValueError('缺少幅度误差读数')
    if meta['calls']['teacher_source']!=40 or meta['calls']['negative']!=38 or meta['calls']['student_check']!=6:
        raise ValueError('教师推进或学生重放次数错误')
    if meta['path']['path'] not in ('layered','resident') or meta['seconds']<=0 or meta['peak_gib']<=0:
        raise ValueError('缺少实际执行路径或资源计数')


def path_for(plan,cube):
    return plan.root/'parts'/(cube['id']+'.npz')


def _load(path,plan,cube):
    with np.load(path,allow_pickle=False) as z:
        header = json.loads(z['header'].item())
        arrays = {k:z[k] for k in z.files if k!='header'}
    check = header.pop('sha256')
    if header['run']!=plan.root.name or header['case']!=cube or _digest(arrays,header)!=check:
        raise ValueError(f'{path} 的签名或内容不符，未覆盖')
    _validate(cube,arrays,header['meta'])
    return cube,arrays,header['meta']


def pending(plan,cubes):
    missing = []
    for cube in cubes:
        path = path_for(plan,cube)
        if path.is_file():
            _load(path,plan,cube)
        else:
            missing.append(cube)
    return missing


def save(plan,cube,arrays,meta):
    path = path_for(plan,cube)
    if path.exists():
        raise FileExistsError(f'{path} 已存在，不覆盖其他会话的分段')
    header = dict(run=plan.root.name,case=cube,meta=meta)
    header['sha256'] = _digest(arrays,header)
    def write(tmp):
        # 直接写文件对象，避免 NumPy 给临时文件额外追加 .npz。
        with tmp.open('wb') as f:
            np.savez_compressed(f,header=_json(header),**arrays)
        _load(tmp,plan,cube)
    plan.ctx.atomic(path,write)


def export(plan,cubes,profile,control):
    parts = (_load(path_for(plan,c),plan,c) for c in cubes)
    result,tables = scores.report(parts,profile)
    result.update(run=plan.root.name,profile=profile,seft_checks=len(control['seft']['checks']),
                  seft_rows=len(control['seft']['rows']),call_scope='已提交的双种子段，含 hook 自检，不含选档、失败尝试和编码')
    tables['seft'] = pd.DataFrame(control['seft']['rows'])
    archive = plan.root/f'OPS-2.3-Blackwell-{profile}.zip'
    def bundle(tmp):
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as z:
            for name in ('manifest.json','excluded.json','grids.json','controls.json'):
                z.write(plan.root/name,name)
            z.writestr('result.json',_json(result))
            for name,table in tables.items():
                if len(table.columns):
                    z.writestr(name+'.csv',table.to_csv(index=False))
            for c in cubes:
                path = path_for(plan,c)
                z.write(path,'parts/'+path.name,compress_type=ZIP_STORED)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise OSError('归档 CRC 校验失败，未替换已有归档')
    plan.ctx.atomic(archive,bundle)
    print('主检验：',result['primary'],flush=True)
    print('已验证归档：',archive,flush=True)
    return SimpleNamespace(root=plan.root,archive=archive,result=result,**tables)
