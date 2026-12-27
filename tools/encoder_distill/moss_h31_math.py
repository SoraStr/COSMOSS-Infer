"""Paired response geometry and a cross-fitted teacher-direction readout.
All axes use FP64 reductions over the original FP32 regional readout.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import torch

from moss_h2_response import EDGES, differences
from moss_h23_data import require
from moss_h31_design import NS, NX, NY

ARMS = ("H2-0", "H2-E", "H2-F", "E-local")
AXES = ("first", "x", "y", "second")
RIDGE = 1.0
SIGN_SEED = 310113
PROBES = (
    "fit_scale",
    "mean",
    "linear",
    "product",
    "direction",
    "signed",
    "same_x",
    "same_y",
    "same_xy",
    "in_template",
)


def components(p):
    """Input [quad,corner,teacher+arm,region,width]. Return the two main effects and the mixed response."""
    a, b, c, d = p.unbind(1)
    return ((b - a) + (d - c)) / 2, ((c - a) + (d - b)) / 2, (d - b) + (a - c)


def measures(target, predicted, scale):
    """Scale normalized inner products; the zero null is computed before the model comparison."""

    def energy(z):
        return z.square().mean(-1) / scale[:, None, :]

    zero = energy(target)
    power = energy(predicted)
    dot = (target * predicted).mean(-1) / scale[:, None, :]
    err = energy(predicted - target)
    return {
        "zero": zero.mean(-1).expand_as(err[..., 0]),
        "student": power.mean(-1),
        "dot": dot.mean(-1),
        "loss": err.mean(-1),
        "loss_x": err[..., 0],
        "loss_y": err[..., 1],
        "loss_rest": err[..., 2],
    }


def as_numpy(d):
    t = torch.stack(list(d.values()), dim=-1).cpu().numpy()
    require(np.isfinite(t).all(), "Nonfinite response geometry")
    out = dict(zip(d, np.moveaxis(t, -1, 0), strict=True))
    require(
        np.allclose(out["loss"], out["zero"] + out["student"] - 2 * out["dot"], rtol=1e-10, atol=1e-12),
        "Nonconserving geometry",
    )
    return out


def scores(pool):
    require(pool.ndim == 5 and pool.shape[1:4] == (4, 1 + len(ARMS), 3), "Wrong regional tensor")
    p = pool.double()
    levels = p[:, :, 0].square().mean(-1)

    def score(z, den):
        return measures(z[:, :1], z[:, 1:], den.clamp_min(1e-6))

    edges = [score(p[:, j] - p[:, i], (levels[:, j] + levels[:, i]) * 0.5) for i, j in EDGES]
    out = {"first": as_numpy({k: sum(e[k] for e in edges) * 0.25 for k in edges[0]})}
    for name, v in zip(AXES[1:], components(p), strict=True):
        out[name] = as_numpy(score(v, levels.mean(1)))
    for i in (0, len(pool) - 1):
        for j, arm in enumerate(ARMS):
            ref = differences(pool[i, :, j + 1], pool[i, :, 0])
            for k, y in zip(("first", "second"), ref, strict=True):
                require(
                    np.isclose(float(y), out[k]["loss"][i, j], rtol=3e-5, atol=2e-8),
                    f"{arm} H2 loss mismatch",
                )
    return out


def folds(nx=NX, ny=NY, ns=NS):
    """16 two-way folds. Both translations of an edit get identical assignments.
    Pairing familiar and form-only Y values by parity prevents a synonym crossing a strict fold.
    """
    if any(v < 2 or v % 2 for v in (nx, ny, ns)):
        raise ValueError("Even factor counts required")
    grid = np.indices((2, nx, ny, ns)).reshape(4, -1)
    t, x, y, s = grid
    for tag in product(range(2), repeat=4):
        ft, fx, fy, fs = tag
        temp = t == ft
        ix = x % 2 == fx
        iy = y % 2 == fy
        scene = s // (ns // 2) == fs
        test = np.flatnonzero(temp & ix & iy & scene)
        train = {
            "strict": np.flatnonzero(~temp & ~ix & ~iy & ~scene),
            "same_x": np.flatnonzero(~temp & ix & ~iy & ~scene),
            "same_y": np.flatnonzero(~temp & ~ix & iy & ~scene),
            "same_xy": np.flatnonzero(~temp & ix & iy & ~scene),
            "in_template": np.flatnonzero(temp & ~ix & ~iy & ~scene),
        }
        yield tag, test, train


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def project(sx, sy, sm, teacher, tx, ty, tm, seed, only_mix=False):
    """Fit on source rows only. No target teacher vectors or magnitudes enter this function.
    Inputs are raw flattened features. Kernels are invariant to amplitude; odd under reversal of one edit.
    """

    def gram(v, w):
        u = unit(v)
        return u @ u.T, unit(w) @ u.T

    kx, qx = gram(sx, tx)
    ky, qy = gram(sy, ty)
    kd, qd = gram(sm, tm)
    kp, qp = kx * ky, qx * qy
    labels = unit(teacher) * teacher.norm(dim=1).mean()
    eye = torch.eye(len(teacher), dtype=teacher.dtype, device=teacher.device)

    def weights(k, q):
        # Fixed ridge on unit-diagonal Gram. Never tune it on evaluation cells.
        return torch.linalg.solve(k + RIDGE * eye, q.T).T

    mix = weights(0.5 * (kd + kp), 0.5 * (qd + qp))
    if only_mix:
        return {"direction": mix @ labels}
    rng = np.random.default_rng(seed)
    signs = torch.as_tensor(
        rng.choice([-1.0, 1.0], size=(len(teacher), 1)), device=teacher.device, dtype=teacher.dtype
    )
    fitted = (sm * teacher).sum() / sm.square().sum().clamp_min(1e-12)
    return {
        "fit_scale": fitted * tm,
        "mean": teacher.mean(0, keepdim=True).expand_as(tm),
        "linear": weights(kd, qd) @ labels,
        "product": weights(kp, qp) @ labels,
        "direction": mix @ labels,
        "signed": mix @ (signs * labels),
    }


def fold_evidence(x, y, mixed, target, scale, source, test):
    """Post-hoc cross-products for CPU refitting of one fixed fold. No hidden vectors are exported."""
    i = torch.as_tensor(source, device=x.device)
    j = torch.as_tensor(test, device=x.device)
    ij = torch.cat([i, j])
    out = {"source": source, "test": test}
    for k, u in [("x", x), ("y", y), ("mixed", mixed)]:
        out[k] = (unit(u[ij]) @ unit(u[i]).T).cpu().numpy()
    # Regional inner products are sufficient to rescore any combination of source labels.
    left = target[ij].transpose(0, 1)
    out["labels"] = (left @ left[:, : len(i)].transpose(1, 2) / target.shape[-1]).cpu().numpy()
    out["target"] = target[j].square().mean(-1).cpu().numpy()
    out["scale"] = scale[j].cpu().numpy()
    out["scalar"] = (
        torch.stack([(mixed[i] * target[i].flatten(1)).sum(), mixed[i].square().sum()]).cpu().numpy()
    )
    return out


def probes(pool, nx=NX, ny=NY, ns=NS, *, evidence=None):
    """Return held-out scalar sufficient statistics. Never update the frozen student or generator."""
    require(len(pool) == 2 * nx * ny * ns, "Incomplete cross-fitting grid")
    teacher = pool[:, :, 0].double()
    target = components(teacher)[-1]
    scale = teacher.square().mean(-1).mean(1).clamp_min(1e-6)
    student = pool[:, :, 1 + ARMS.index("H2-E")].double()
    x, y, mixed = [v.flatten(1) for v in components(student)]
    gt = target.flatten(1)
    out = {}
    ids = np.full(len(pool), -1, dtype=np.int32)
    for num, (_, test, train) in enumerate(folds(nx, ny, ns)):
        require((ids[test] == -1).all(), "Repeated target")
        ids[test] = num
        ti = torch.as_tensor(test, device=pool.device)
        targets = (x[ti], y[ti], mixed[ti])
        for fold, source in train.items():
            si = torch.as_tensor(source, device=pool.device)
            preds = project(
                x[si], y[si], mixed[si], gt[si], *targets, seed=SIGN_SEED + num, only_mix=fold != "strict"
            )
            if fold != "strict":
                preds = {fold: preds["direction"]}
            # Only evaluation below this point can see each target's teacher and normalization.
            values = torch.stack(list(preds.values()), dim=1).reshape(
                len(ti), len(preds), *target.shape[1:]
            )
            metrics = as_numpy(measures(target[ti, None], values, scale[ti]))
            if evidence is not None and num == 15 and fold == "strict":
                evidence.update(fold_evidence(x, y, mixed, target, scale, source, test))
            for j, name in enumerate(preds):
                row = out.setdefault(name, {k: np.full(len(pool), np.nan) for k in metrics})
                for k, v in metrics.items():
                    row[k][test] = v[:, j]
    require((ids >= 0).all() and set(out) == set(PROBES), "Incomplete solver output")
    require(all(np.isfinite(v).all() for r in out.values() for v in r.values()), "Missing prediction")
    return out, ids
