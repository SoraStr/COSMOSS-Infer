"""Optional isolated Blackwell GEMM timing. Its outputs never enter H2.3 scores."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from moss_h23_backend import measure


def pack4(x):
    """E2M1 pairs, E4M3 scale per 16 elements, FP32 tensor scale. 128-row tiles."""
    m, k = x.shape
    if m % 128 or k % 64:
        raise ValueError("un-padded probe requires complete scale tiles")
    x = x.float().reshape(m, k // 16, 16)
    peaks = x.abs().amax(-1)
    scale = peaks.max().clamp_min(1e-20) / (448 * 6)
    blocks = (peaks / (6 * scale)).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    q = (x / (blocks.float() * scale).unsqueeze(-1)).reshape(m, k)
    mag = q.abs()
    # Nearest, ties to even. Codebook 0,.5,1,1.5,2,3,4,6.
    limits = mag.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    ix = torch.bucketize(mag, limits, out_int32=True)
    tie = (ix % 2 == 1) & (mag == limits[ix.clamp_max(6)])
    code = (ix + tie.int()).clamp_max(7).to(torch.uint8) | ((q < 0).byte() << 3)
    packed = (code[:, ::2] | (code[:, 1::2] << 4)).view(torch.float4_e2m1fn_x2)
    # cuBLAS scale order: outer tile, K tile, row mod 32, row // 32, K mod 4.
    swizzled = blocks.view(m // 128, 4, 32, k // 64, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()
    return packed, [swizzled, scale]


def pack8(x):
    y = x.float()
    s = y.abs().amax().clamp_min(1e-12) / 448
    return (y / s).clamp(-448, 448).to(torch.float8_e4m3fn), s


def native(a, b, fmt):
    x, xs = a
    w, ws = b
    if fmt == "nvfp4":
        recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
        swizzle = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
        args = dict(swizzle_a=swizzle, swizzle_b=swizzle)
    else:
        recipe = F.ScalingType.TensorWise
        args = {}
    return F.scaled_mm(
        x,
        w.t(),
        scale_a=xs,
        scale_recipe_a=recipe,
        scale_b=ws,
        scale_recipe_b=recipe,
        output_dtype=torch.bfloat16,
        **args,
    )


def unpack(a, fmt):
    x, scale = a
    if fmt == "fp8":
        return x.float() * scale
    m, k2 = x.shape
    bits = x.view(torch.uint8)
    codes = torch.stack((bits & 15, bits >> 4), dim=-1).flatten(1)
    lut = torch.tensor([0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    z = lut[(codes & 7).long()] * torch.where(codes < 8, 1.0, -1.0)
    block, global_scale = scale
    s = block.float().view(m // 128, k2 // 32, 32, 4, 4).transpose(1, 3)
    return z * s.reshape(m, -1).repeat_interleave(16, dim=1) * global_scale


def benchmark(reader, x):
    """Real 4096→3072 projection without bias. Prepack W only once for deployment timing."""
    if not x.is_cuda:
        return {"status": "skipped_cpu"}
    w = reader.modules[torch.bfloat16].proj.weight.contiguous()
    rows = []
    for n in (128, 512):
        a = x[:n].contiguous().bfloat16()
        reference = a.float() @ w.float().T
        baseline = measure(lambda: a @ w.T, 20)
        for fmt, pack in [("fp8", pack8), ("nvfp4", pack4)]:
            row = dict(format=fmt, m=n, k=w.shape[1], n=w.shape[0], bf16_ms=baseline)
            try:
                aa, bb = pack(a), pack(w)
                out = native(aa, bb, fmt).float()
                check = unpack(aa, fmt) @ unpack(bb, fmt).T
                err = float((out - check).norm() / check.norm().clamp_min(1e-9))
                if not err <= 0.01:
                    raise ValueError("native GEMM disagrees with explicitly dequantized operands")
                mm = measure(lambda: native(aa, bb, fmt), 20)
                end = measure(lambda: native(pack(a), bb, fmt))
                row.update(
                    status="ok",
                    native_check=err,
                    mm_ms=mm,
                    with_input_pack_ms=end,
                    speedup_with_input_pack=baseline / end,
                    relative_l2=float((out - reference).norm() / reference.norm().clamp_min(1e-9)),
                )
            except (AttributeError, RuntimeError, TypeError, ValueError, NotImplementedError) as e:
                row.update(status="unavailable_or_rejected", error=str(e)[:300])
            print(f"独立投影测速 {row}", flush=True)
            rows.append(row)
    return {"status": "probe_only", "rows": rows}
