"""SEFT-12 动力学对照。所有设备、初态、控制序列和阶次都在同一块 CUDA 卡上计算。"""
from __future__ import annotations

import itertools
import math

from moss_ops23_math import round_bits


PARAMS = ((.5,2.6),(1.2,1.9),(1.9,1.2),(2.6,.5))
FIELDS = (0.,1.8,-1.2)
SUBSTEPS = (4,16)
KICKS = (.05,.25,.5)
SEED = 92601
MODES = ('fp64','out7','out10','state7','state10')


def _initial(torch,device):
    gen = torch.Generator(device=device).manual_seed(SEED)
    def draw(n,lo,hi):
        return torch.empty((n,2),device=device,dtype=torch.float64).uniform_(lo,hi,generator=gen)
    q,v = draw(128,-.7,.7),draw(128,-1.1,1.1)
    sign = torch.where(draw(64,0,1)<.5,-1.,1.)
    q[1::2] = sign*draw(64,.98,1.21)
    v[1::2] = sign*draw(64,.8,2.55)
    return torch.cat((q,v),dim=1)


def _roll(torch,z,cmd,k,B,steps,amp,wall,bits=None):
    # 与 orders.rollout12 相同：每段先踢 vx，再用更新后的速度推进位置。
    x,y,vx,vy = (a[None,:,None] for a in z.T)
    touched = torch.zeros((len(k),len(z),len(cmd)),device=z.device,dtype=torch.bool)
    dt = .2/steps
    for t in range(8):
        vx = vx+amp*cmd[:,t]
        u,w = (k[:,0,None,None],k[:,1,None,None]) if t in (0,4) else (3.45,3.)
        for _ in range(steps):
            ax,ay = -u*x-.18*vx+B*vy,-w*y-.22*vy-B*vx
            if wall:
                touched |= (x.abs()>1.25)|(y.abs()>1.25)
                ax = ax-20*x.sign()*(x.abs()-1.25).clamp_min(0)**3
                ay = ay-20*y.sign()*(y.abs()-1.25).clamp_min(0)**3
            vx,vy = vx+dt*ax/.85,vy+dt*ay/1.15
            x,y = x+dt*vx,y+dt*vy
            if bits is not None:
                x,y,vx,vy = (round_bits(torch,a.float(),bits).double() for a in (x,y,vx,vy))
    return y,touched


def _linear(torch,z,cmd,k,B,steps,amp):
    """独立的线性状态转移矩阵解，不用数值解拟合系数。"""
    eye = torch.eye(4,device=z.device,dtype=z.dtype)
    dt = .2/steps
    drift = eye.clone()
    drift[0,2] = drift[1,3] = dt
    def transition(u,w):
        accel = eye.repeat(len(k),1,1)
        accel[:,2,0],accel[:,2,2],accel[:,2,3] = -dt*u/.85,1-dt*.18/.85,dt*B/.85
        accel[:,3,1],accel[:,3,2],accel[:,3,3] = -dt*w/1.15,-dt*B/1.15,1-dt*.22/1.15
        return torch.linalg.matrix_power(drift@accel,steps)
    special,regular = transition(k[:,0],k[:,1]),transition(3.45,3.)
    row = eye[1].expand(len(k),1,4)
    weights = []
    for t in reversed(range(8)):
        row = row@(special if t in (0,4) else regular)
        weights.append(row[:,0,2]*amp)
    return (row[:,0]@z.T)[:,:,None]+(torch.stack(weights[::-1],1)@cmd.T)[:,None,:]


def _spectrum(x):
    # 归一化 Walsh 系数平方的分阶和。信号与误差各自变换，避免从大数差中恢复微小能量。
    v = x
    for i in range(8):
        u,w = v.reshape(*x.shape[:-1],-1,2,1<<i).unbind(-2)
        v = x.new_empty((*u.shape[:-1],2,u.shape[-1]))
        v[...,0,:],v[...,1,:] = (u+w)*.5,(u-w)*.5
        v = v.reshape(x.shape)
    return v.square()


def _weights(torch,device):
    # 一个 s 阶 Walsh 项在 C(s,r) 个 r 维方向上存活，每次差分使振幅乘 2。
    return torch.tensor([[4**r*math.comb(i.bit_count(),r)/math.comb(8,r) for r in range(1,9)]
                         for i in range(256)],device=device,dtype=torch.float64)


def run(torch,device):
    if torch.device(device).type!='cuda':
        raise RuntimeError('SEFT 对照只允许在本轮 Blackwell CUDA 会话运行')
    z = _initial(torch,device)
    k = torch.tensor(PARAMS,device=device,dtype=z.dtype)
    cmd = (((torch.arange(256,device=device)[:,None]>>torch.arange(8,device=device))&1)*2-1).double()
    weights = _weights(torch,device)
    # 最高阶纯信号和一阶纯信号有不同的低阶面能量，必须分别通过。
    test = torch.stack((cmd[:,0],cmd.prod(1)))
    torch.testing.assert_close(_spectrum(test)@weights,weights[[1,255]])
    rows,checks = [],[]
    for B,steps,amp,wall in itertools.product(FIELDS,SUBSTEPS,KICKS,(False,True)):
        ref,touch = _roll(torch,z,cmd,k,B,steps,amp,wall)
        signal = _spectrum(ref)@weights
        if not wall:
            exact = _linear(torch,z,cmd,k,B,steps,amp)
            diff = (ref-exact).abs().max().item()
            high = signal[...,1:].max().sqrt().item()
            if not (diff<=2e-12 and high<=2e-11):
                raise ArithmeticError('无墙线性解析对照或高阶消失检查失败')
            checks.append(dict(B=B,steps=steps,amp=amp,max_absolute=diff,max_high_rms=high))
        values = [ref,*(round_bits(torch,ref.float(),b).double() for b in (7,10)),
                  *(_roll(torch,z,cmd,k,B,steps,amp,wall,b)[0] for b in (7,10))]
        obs = torch.stack(values)
        if not torch.isfinite(obs).all():
            raise FloatingPointError('SEFT 轨迹非有限')
        err = obs-ref
        error,measured = _spectrum(err)@weights,_spectrum(obs)@weights
        # 初态按原有奇偶分层，前半估计端点误差，后半留作独立检验。每组均含近墙和内部初态。
        cal = err[:,:,:64].square().mean((1,2,3)).tolist()
        contact = touch[:,64:].double().mean().item()
        actual = error[:,:,64:].mean((1,2)).tolist()
        readout = measured[:,:,64:].mean((1,2)).tolist()
        power = signal[:,64:].mean((0,1)).tolist()
        for j,mode in enumerate(MODES):
            for r,sig in enumerate(power,1):
                # 无墙或无磁场时的理论零由方程决定，实测 FP64 浮点残余单列保留。
                null = (not wall and r>1) or B==0
                e = actual[j][r-1]
                rows.append(dict(B=B,steps=steps,amp=amp,wall=wall,contact=contact,mode=mode,order=r,
                                 analytic_zero=null,fp64_rms=math.sqrt(sig),observed_rms=math.sqrt(readout[j][r-1]),
                                 error_rms=math.sqrt(e),diagonal_prediction=math.sqrt(2**r*cal[j]),
                                 snr_db=10*math.log10(sig/e) if not null and sig>0 and e>0 else None))
    if not any(r['wall'] and r['order']==2 and r['fp64_rms']>1e-8 for r in rows):
        raise ArithmeticError('有墙非线性阳性对照无响应')
    return dict(seed=SEED,initial=z.tolist(),params=PARAMS,checks=checks,rows=rows,
                precision='FP64 方程；out 仅末端，state 每子步对四个状态先转 FP32 再舍入尾数。均非原生低精度。')
