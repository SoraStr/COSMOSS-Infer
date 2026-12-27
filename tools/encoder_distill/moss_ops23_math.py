"""CUDA 上的端点统计和四阶有限差分。小矩阵保留原始均值、中心化协方差和响应交叉项。"""
from __future__ import annotations

import numpy as np

import moss_ops23_design as d


class Geometry:
    def __init__(self,torch,device):
        self.torch = torch
        self.labels,values = d.faces()
        self.w = torch.tensor(values,dtype=torch.float64,device=device)
        self.slices = [slice(0,32),slice(32,56),slice(56,64),slice(64,65)]

    def gram(self,x):
        return (x @ x.T)/x.shape[-1]

    def energy(self,g):
        return ((self.w @ g)*self.w).sum(-1)

    def contrast(self,g):
        vals = self.energy(g)
        return self.torch.stack([vals[...,s].mean(-1) for s in self.slices],dim=-1)

    def record(self,ref,observed):
        """矩阵的轴是角点，平均维是输出坐标。误差在相减之前转双精度。"""
        if ref.shape!=observed.shape or ref.ndim!=2 or ref.shape[0]!=16:
            raise ValueError('需要 16 个相同读出维数的角点')
        r = ref.double()
        err = observed.double()-r
        mean = err.mean(1)
        G = self.gram(err)
        C = self.gram(err-mean[:,None])
        H = self.gram(r)
        X = (err @ r.T)/r.shape[1]
        # 独立在向量上做差，不用 wᵀGw 作为它自身的验证。
        v = self.w @ err
        s = self.w @ r
        direct = (v*v).mean(1)
        reference = (s*s).mean(1)
        cross = (s*v).mean(1)
        return dict(mean=mean,gram=G,cov=C,reference=H,cross=X,
                    faces=self.torch.stack((direct,reference,cross),1)),err

    def collect(self,rows):
        # 每个键只传一次紧凑统计，不回传全部速度向量。
        return {k:self.torch.stack([r[k] for r in rows]).cpu().numpy() for k in rows[0]}


def round_bits(torch,x,bits):
    """FP32 中仿真保留 bits 个小数位，尾数就近取偶。对次正规数不模拟其他格式的下溢。"""
    if x.dtype!=torch.float32 or not 0<=bits<=22:
        raise ValueError('尾数对照必须从 FP32 开始')
    frac,exp = torch.frexp(x)
    return torch.ldexp(torch.round(frac*(1<<(bits+1))),exp-(bits+1))


def as_arrays(records,geometry):
    valid = [(k,row) for k,row in records.items() if row is not None]
    if not valid:
        raise ValueError('所有角点路径均无效')
    result = geometry.collect([row for _,row in valid])
    result['modes'] = np.array([k for k,_ in valid])
    return result


def validate_arrays(a,deep):
    modes = a['modes'].tolist()
    if modes!=[k for k in d.methods(deep) if k!='fp16' or k in modes]:
        raise ValueError('角点路径缺失或顺序不符')
    n = len(modes)
    shapes = dict(mean=(n,16),gram=(n,16,16),cov=(n,16,16),reference=(n,16,16),cross=(n,16,16),faces=(n,65,3))
    for k,shape in shapes.items():
        if a[k].shape!=shape or not np.isfinite(a[k]).all():
            raise ValueError(f'{k} 统计量形状或数值错误')
    np.testing.assert_allclose(a['gram'],a['cov']+a['mean'][:,:,None]*a['mean'][:,None,:],rtol=1e-7,atol=1e-12)
    w = np.asarray(d.faces()[1],dtype='d')
    for idx,key in enumerate(('gram','reference','cross')):
        predicted = ((w@a[key])*w).sum(-1)
        np.testing.assert_allclose(predicted,a['faces'][:,:,idx],rtol=1e-6,atol=1e-11)
    if (a['faces'][:,:,:2]<0).any():
        raise ValueError('角点差分能量为负')
    if deep:
        for key in ('layer_gram','layer_ref','layer_mean','layer_lag'):
            shape = (2,42,16) if key in ('layer_mean','layer_lag') else (2,42,16,16)
            if a[key].shape!=shape or not np.isfinite(a[key]).all():
                raise ValueError(f'逐层记录 {key} 不完整')


def width_check(torch,device):
    """在实际设备上检查舍入规则、共享误差抵消、非零协方差和高阶纯信号。"""
    x = torch.tensor([0.,1.,-1.,.125,1.00390625,1.01171875,2.71828,-17.431],dtype=torch.float32,device=device)
    if not torch.equal(round_bits(torch,x,7),x.bfloat16().float()):
        raise ArithmeticError('尾数 7 位的舍入没有复现正常范围 BF16')
    geo = Geometry(torch,device)
    v = geo.w[-1].reshape(16,1)
    y = torch.eye(16,dtype=torch.float64,device=device)
    noise = torch.ones_like(y)
    point,_ = geo.record(y,y+noise)
    if point['faces'][:,0].abs().max().item()!=0.:
        raise ArithmeticError('公共偏差没有在有限差分中抵消')
    expected = torch.tensor([2.,4.,8.,16.],device=device,dtype=torch.float64)
    torch.testing.assert_close(geo.contrast(y),expected)
    torch.testing.assert_close((geo.w@v)[-1].abs(),expected[-1:])
    test = geo.record(y,y+.125*y+v)[0]
    np.testing.assert_allclose(geo.energy(test['gram']).cpu().numpy(),test['faces'][:,0].cpu().numpy(),atol=1e-11)
    return dict(device=str(device),counts=[32,24,8,1],rounding=True,common_cancel=True,gram=True)
